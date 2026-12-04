use std::sync::Arc;

use crate::{NexusParticleTool, NexusParticleToolStatus};
use khal::backend::GpuBackend;
use nexus2d::mpm::pipeline::{MpmPointToolMotion, MpmState};

use bevy::prelude::*;
use bevy_nexus_shared::picking::{
    PICK_BYTES, PendingPick, PickGeometry, PickPass, PickSample, Ray,
};
use bytemuck::{Pod, Zeroable};
use nexus2d::rbd::{LocalMassProperties, PaddedVector, Velocity, pipeline::RbdState};

use crate::{
    BodySlots, NexusInteractions, NexusPickHit, NexusPickOutcome, NexusPointSpring, NexusRigidBody,
    interaction::PickRequest, raw,
};

const _: () = assert!(size_of::<PaddedVector>() == 8);
const _: () = assert!(size_of::<Velocity>() == 16 && std::mem::offset_of!(Velocity, angular) == 8);
const _: () = assert!(
    size_of::<LocalMassProperties>() == 24 && std::mem::offset_of!(LocalMassProperties, com) == 8
);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpringInput {
    local_point: [f32; 2],
    goal: [f32; 2],
    slot: u32,
    dt: f32,
    stiffness: f32,
    damping: f32,
    max_force: f32,
    padding: u32,
}

struct Pending {
    request: PickRequest,
    tick: u64,
    identities: Arc<Vec<Entity>>,
    mapping: PendingPick,
}

struct SpringPass {
    pipeline: wgpu::ComputePipeline,
    input: wgpu::Buffer,
}

pub(crate) struct Interactions {
    shared: NexusInteractions,
    pending: Option<Pending>,
    picking: Option<PickPass>,
    spring: Option<SpringPass>,
    previously_applied: bool,
    point_tool: Option<NexusParticleToolStatus>,
}

impl Interactions {
    pub(crate) fn new(shared: NexusInteractions) -> Self {
        Self {
            shared,
            pending: None,
            picking: None,
            spring: None,
            previously_applied: false,
            point_tool: None,
        }
    }

    pub(super) fn point_tool(
        &mut self,
        backend: &GpuBackend,
        mpm: Option<&mut MpmState>,
        tick: u64,
        dt: f32,
        substeps: u32,
        authoring: Option<(Entity, NexusParticleTool)>,
    ) -> Result<(), String> {
        let Some(mpm) = mpm else { return Ok(()) };
        let Some((entity, authoring)) = authoring else {
            if self.point_tool.take().is_some() {
                mpm.set_point_tool(backend, None)
                    .map_err(|error| error.to_string())?;
                self.shared.release_tool(tick);
            }
            return Ok(());
        };
        mpm.base_dt = dt;
        let previous = self.point_tool.filter(|tool| tool.entity == entity);
        let start = previous.map_or(authoring.target, |tool| tool.center);
        let motion = MpmPointToolMotion::toward(
            start,
            authoring.target,
            authoring.radius,
            mpm.grid.cpu_meta.cell_width,
            substeps,
        );
        mpm.set_point_tool(backend, Some(motion))
            .map_err(|error| error.to_string())?;
        let receipt = NexusParticleToolStatus {
            entity,
            center: motion.end,
            velocity: (motion.end - motion.start) / dt,
            radius: motion.radius,
            first_applied_tick: previous.map_or(tick, |tool| tool.first_applied_tick),
            last_applied_tick: tick,
            released_tick: None,
        };
        self.point_tool = Some(receipt);
        self.shared.report_tool(receipt);
        Ok(())
    }

    pub(crate) fn pick(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: Option<&RbdState>,
        bodies: &BodySlots,
        tick: u64,
    ) {
        self.poll_pick(bodies);
        let Some(request) = self.shared.take_pick() else {
            return;
        };
        let Some(state) = state.filter(|state| state.num_active_colliders() != 0) else {
            self.shared
                .complete_pick(request, tick, NexusPickOutcome::Miss, None, 0);
            return;
        };
        if let Err(error) = self.submit_pick(device, queue, state, bodies, request, tick) {
            self.shared.warn(error);
            self.shared
                .complete_pick(request, tick, NexusPickOutcome::Error, None, 0);
        }
    }

    fn submit_pick(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: &RbdState,
        bodies: &BodySlots,
        request: PickRequest,
        tick: u64,
    ) -> Result<(), &'static str> {
        let error = |_| "Nexus planar picking requires shared WebGPU buffers";
        let geometry = PickGeometry {
            count: state.num_active_colliders(),
            poses: raw(state.body_poses().buffer()).map_err(error)?,
            local_poses: raw(state.collider_local_poses().buffer()).map_err(error)?,
            shapes: raw(state.shapes().buffer()).map_err(error)?,
            parents: raw(state.collider_parent().buffer()).map_err(error)?,
            vertices: raw(state.shape_vertices().buffer()).map_err(error)?,
            indices: raw(state.shape_indices().buffer()).map_err(error)?,
            mass: Some(raw(state.local_mass_properties().buffer()).map_err(error)?),
        };
        let picker = self
            .picking
            .get_or_insert_with(|| PickPass::new(device, include_str!("pick.wgsl")));
        let mapping = picker.submit(
            device,
            queue,
            geometry,
            Ray {
                origin: request.query.extend(0.0).to_array(),
                max_distance: 0.0,
                direction: [0.0; 3],
            },
        );
        self.pending = Some(Pending {
            request,
            tick,
            identities: bodies.entities.clone(),
            mapping,
        });
        Ok(())
    }

    fn poll_pick(&mut self, bodies: &BodySlots) {
        let Some(sample) = self
            .pending
            .as_ref()
            .and_then(|pending| pending.mapping.poll())
        else {
            return;
        };
        let pending = self.pending.take().expect("Nexus planar pick completed");
        let (outcome, hit) = sample.map_or((NexusPickOutcome::Error, None), |sample| {
            decode_hit(sample, &pending, bodies)
        });
        self.shared.complete_pick(
            pending.request,
            pending.tick,
            outcome,
            hit,
            if sample.is_some() { PICK_BYTES } else { 0 },
        );
    }

    pub(crate) fn spring(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: Option<&RbdState>,
        bodies: &BodySlots,
        step: (u64, f32),
        spring: Option<NexusPointSpring>,
    ) {
        let (tick, dt) = step;
        let applied = spring.filter(|spring| {
            match self.apply_spring(device, queue, state, bodies, dt, *spring) {
                Ok(()) => true,
                Err(error) => {
                    self.shared.warn(error);
                    false
                }
            }
        });
        if self.previously_applied || applied.is_some() {
            self.shared.report_spring(tick, applied);
        }
        self.previously_applied = applied.is_some();
    }

    fn apply_spring(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: Option<&RbdState>,
        bodies: &BodySlots,
        dt: f32,
        spring: NexusPointSpring,
    ) -> Result<(), &'static str> {
        let state = state.ok_or("Nexus planar point spring requires a rigid-body world")?;
        let slot = bodies
            .positions
            .get(&spring.entity)
            .filter(|slot| {
                slot.created_tick == spring.created_tick && slot.kind == NexusRigidBody::Dynamic
            })
            .ok_or("Nexus planar point spring body has retired")?;
        let error = |_| "Nexus planar point spring requires shared WebGPU buffers";
        let pass = self.spring.get_or_insert_with(|| SpringPass::new(device));
        let buffers = [
            raw(state.body_poses().buffer()).map_err(error)?,
            raw(state.local_mass_properties().buffer()).map_err(error)?,
            raw(state.vels().buffer()).map_err(error)?,
            &pass.input,
        ];
        let input = SpringInput {
            local_point: spring.local_point.to_array(),
            goal: spring.target.to_array(),
            slot: slot.index,
            dt,
            stiffness: spring.stiffness,
            damping: spring.damping,
            max_force: spring.max_force,
            padding: 0,
        };
        pass.submit(device, queue, buffers, input);
        Ok(())
    }
}

impl SpringPass {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Nexus planar point spring"),
            source: wgpu::ShaderSource::Wgsl(include_str!("point_spring.wgsl").into()),
        });
        Self {
            pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Nexus planar point spring"),
                layout: None,
                module: &shader,
                entry_point: Some("apply_spring"),
                compilation_options: Default::default(),
                cache: None,
            }),
            input: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nexus planar point spring input"),
                size: size_of::<SpringInput>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    fn submit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: [&wgpu::Buffer; 4],
        input: SpringInput,
    ) {
        queue.write_buffer(&self.input, 0, bytemuck::bytes_of(&input));
        let entries = std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nexus planar point spring"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &binding, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
    }
}

fn decode_hit(
    sample: PickSample,
    pending: &Pending,
    bodies: &BodySlots,
) -> (NexusPickOutcome, Option<NexusPickHit>) {
    if sample.slot == u32::MAX {
        return (NexusPickOutcome::Miss, None);
    }
    let Some(&entity) = pending.identities.get(sample.slot as usize) else {
        return (NexusPickOutcome::Error, None);
    };
    let Some(slot) = bodies
        .positions
        .get(&entity)
        .filter(|slot| slot.created_tick <= pending.tick)
    else {
        return (NexusPickOutcome::Stale, None);
    };
    let local_point = Vec3::from_array(sample.local_point).truncate();
    let world_point = Vec3::from_array(sample.world_point).truncate();
    if !local_point.is_finite() || !world_point.is_finite() {
        return (NexusPickOutcome::Error, None);
    }
    let outcome = if slot.kind == NexusRigidBody::Dynamic {
        NexusPickOutcome::Hit
    } else {
        NexusPickOutcome::Fixed
    };
    (
        outcome,
        Some(NexusPickHit {
            request_id: pending.request.id,
            entity,
            created_tick: slot.created_tick,
            local_point,
            world_point,
            distance: 0.0,
        }),
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn planar_gpu_pick_prioritizes_dynamic_and_spring_applies_torque() {
        use bevy::render::{renderer::initialize_renderer, settings::RenderResources};
        use wgpu::util::DeviceExt;

        let RenderResources(device, queue, ..) = bevy::tasks::block_on(initialize_renderer(
            wgpu::Backends::PRIMARY,
            None,
            &crate::nexus_wgpu_settings(),
        ));
        let device = device.wgpu_device();
        let buffer = |contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Nexus planar interaction test"),
                contents,
                usage,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let identity = [1_f32, 0., 0., 0.];
        let body_data = [identity; 2];
        let collider_data = [identity, [1., 0., 1., 1.]];
        let shape_data = [
            [[5_f32, 5., 0., f32::from_bits(1)], [0.; 4], [0.; 4]],
            [[0.5_f32, 0., 0., 0.], [0.; 4], [0.; 4]],
        ];
        let parents_data = [0_u32, 1];
        let mass_data = [
            LocalMassProperties {
                inv_mass: Vec2::ZERO,
                ..default()
            },
            LocalMassProperties::default(),
        ];
        let velocity_data = [Velocity::default(); 2];
        let poses = buffer(bytemuck::cast_slice(&body_data), storage);
        let local_poses = buffer(bytemuck::cast_slice(&collider_data), storage);
        let shapes = buffer(bytemuck::cast_slice(&shape_data), storage);
        let parents = buffer(bytemuck::cast_slice(&parents_data), storage);
        let vertices = buffer(&[0; 8], storage);
        let indices = buffer(&[0; 4], storage);
        let masses = buffer(bytemuck::cast_slice(&mass_data), storage);
        let velocities = buffer(
            bytemuck::cast_slice(&velocity_data),
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let wait = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(10)),
                })
                .unwrap()
        };

        let picker = PickPass::new(device, include_str!("pick.wgsl"));
        let sample = |x, y| {
            let pending = picker.submit(
                device,
                &queue,
                PickGeometry {
                    count: 2,
                    poses: &poses,
                    local_poses: &local_poses,
                    shapes: &shapes,
                    parents: &parents,
                    vertices: &vertices,
                    indices: &indices,
                    mass: Some(&masses),
                },
                Ray {
                    origin: [x, y, 0.],
                    direction: [0.; 3],
                    max_distance: 0.,
                },
            );
            wait();
            pending.poll().unwrap().unwrap()
        };
        let hit = sample(1., 1.);
        assert_eq!(hit.slot, 1);
        assert_eq!(hit.local_point, [1., 1., 0.]);
        assert_eq!(sample(0., 1.).slot, 0);
        assert_eq!(sample(6., 6.).slot, u32::MAX);

        let spring = SpringPass::new(device);
        spring.submit(
            device,
            &queue,
            [&poses, &masses, &velocities, &spring.input],
            SpringInput {
                local_point: [1., 1.],
                goal: [1., 2.],
                slot: 1,
                dt: 0.1,
                stiffness: 10.,
                damping: 0.,
                max_force: 100.,
                padding: 0,
            },
        );
        let bytes = 2 * size_of::<Velocity>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus planar interaction test output"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&velocities, 0, &staging, 0, bytes);
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        wait();
        let mapped = staging.slice(..).get_mapped_range().unwrap();
        let result: [Velocity; 2] = bytemuck::pod_read_unaligned(&mapped);
        assert_eq!(result[0], Velocity::default());
        assert!((result[1].linear - Vec2::Y).length() < 1e-6);
        assert!((result[1].angular - 1.0).abs() < 1e-6);
    }
}
