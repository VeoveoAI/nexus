use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use bytemuck::{Pod, Zeroable};
use nexus_rbd3d::{LocalMassProperties, Velocity, math::Pose, pipeline::RbdState};
use wgpu::util::DeviceExt;

use super::BodySlots;
use crate::{
    NexusInteractions, NexusPickHit, NexusPickOutcome, NexusPointSpring, NexusRigidBody,
    graphics::{compute, raw, storage_group, submit_compute},
    interaction::PickRequest,
};

const _: () = assert!(size_of::<Pose>() == 32 && std::mem::offset_of!(Pose, translation) == 16);
const _: () = assert!(size_of::<Velocity>() == 32 && std::mem::offset_of!(Velocity, angular) == 16);
const _: () = assert!(
    size_of::<LocalMassProperties>() == 64 && std::mem::offset_of!(LocalMassProperties, com) == 48
);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RayInput {
    origin: [f32; 3],
    max_distance: f32,
    direction: [f32; 3],
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Hit {
    local_point: [f32; 3],
    distance: f32,
    world_point: [f32; 3],
    slot: u32,
    padding: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpringInput {
    local_point: [f32; 3],
    slot: u32,
    goal: [f32; 3],
    dt: f32,
    stiffness: f32,
    damping: f32,
    max_force: f32,
    padding: f32,
}

const HIT_BYTES: u64 = size_of::<Hit>() as u64;
type Mapping = Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>;

struct Pending {
    request: PickRequest,
    sampled_tick: u64,
    identity: Arc<Vec<Entity>>,
    staging: wgpu::Buffer,
    mapping: Mapping,
}

struct SpringPass {
    pipeline: wgpu::ComputePipeline,
    binding: wgpu::BindGroup,
    input: wgpu::Buffer,
}

pub(super) struct Interactions {
    shared: NexusInteractions,
    pending: Option<Pending>,
    picking: Option<wgpu::ComputePipeline>,
    spring: Option<SpringPass>,
    previously_applied: bool,
}

impl Interactions {
    pub(super) fn new(shared: NexusInteractions) -> Self {
        Self {
            shared,
            pending: None,
            picking: None,
            spring: None,
            previously_applied: false,
        }
    }

    pub(super) fn pick(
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
        let Some(state) = state else {
            self.shared
                .complete_pick(request, tick, NexusPickOutcome::Unsupported, None, 0);
            return;
        };
        if state.num_active_colliders() == 0 {
            self.shared
                .complete_pick(request, tick, NexusPickOutcome::Miss, None, 0);
            return;
        }
        if let Err(message) = self.submit_pick(device, queue, state, bodies, request, tick) {
            self.shared.warn(message);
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
        let pipeline = self.picking.get_or_insert_with(|| {
            compute(
                device,
                "Nexus pick primitives",
                include_str!("pick.wgsl"),
                "pick",
            )
        });
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nexus pick ray"),
            contents: bytemuck::bytes_of(&RayInput {
                origin: request.ray.origin.to_array(),
                max_distance: request.max_distance,
                direction: request.ray.direction.as_vec3().to_array(),
                count: state.num_active_colliders(),
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus compact hit"),
            size: HIT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let error = |_| "Nexus pick requires the shared WebGPU buffers";
        let binding = storage_group(
            device,
            pipeline,
            &[
                raw(state.body_poses().buffer()).map_err(error)?,
                raw(state.collider_local_poses().buffer()).map_err(error)?,
                raw(state.shapes().buffer()).map_err(error)?,
                raw(state.collider_parent().buffer()).map_err(error)?,
                &input,
                &output,
            ],
        );
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus pick staging"),
            size: HIT_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Nexus pick and bounded copy"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &binding, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, HIT_BYTES);
        queue.submit([encoder.finish()]);
        let mapping = Arc::new(Mutex::new(None));
        let callback = mapping.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *callback.lock().expect("Nexus pick map lock") = Some(result);
            });
        self.pending = Some(Pending {
            request,
            sampled_tick: tick,
            identity: bodies.in_slot.clone(),
            staging,
            mapping,
        });
        Ok(())
    }

    fn poll_pick(&mut self, bodies: &BodySlots) {
        let Some(pending) = &self.pending else { return };
        let result = pending.mapping.lock().expect("Nexus pick map lock").take();
        let Some(result) = result else { return };
        let pending = self.pending.take().expect("completed Nexus pick");
        let mapped = result.is_ok();
        let sample = result.ok().and_then(|()| {
            let bytes = pending.staging.slice(..).get_mapped_range().ok()?;
            Some(bytemuck::pod_read_unaligned::<Hit>(&bytes))
        });
        if mapped {
            pending.staging.unmap();
        }
        let (outcome, hit) = sample.map_or((NexusPickOutcome::Error, None), |sample| {
            decode_hit(
                sample,
                pending.request.id,
                pending.sampled_tick,
                &pending.identity,
                bodies,
            )
        });
        self.shared.complete_pick(
            pending.request,
            pending.sampled_tick,
            outcome,
            hit,
            if sample.is_some() { HIT_BYTES } else { 0 },
        );
    }

    pub(super) fn spring(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: Option<&RbdState>,
        bodies: &BodySlots,
        step: (u64, f32),
        spring: Option<NexusPointSpring>,
    ) {
        let (tick, dt) = step;
        let applied =
            spring.filter(|spring| self.apply_spring(device, queue, state, bodies, dt, *spring));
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
    ) -> bool {
        let Some(state) = state else {
            self.shared
                .warn("Nexus point springs require a free rigid-body world");
            return false;
        };
        let Some(slot) = bodies.by_entity.get(&spring.entity).filter(|slot| {
            slot.created_tick == spring.created_tick && slot.body == NexusRigidBody::Dynamic
        }) else {
            self.shared.warn("Nexus point spring body has retired");
            return false;
        };
        if self.spring.is_none() {
            let Ok(pass) = SpringPass::new(device, state) else {
                self.shared
                    .warn("Nexus point spring requires shared WebGPU buffers");
                return false;
            };
            self.spring = Some(pass);
        }
        let pass = self.spring.as_ref().expect("initialized spring pass");
        let input = SpringInput {
            local_point: spring.local_point.to_array(),
            slot: slot.index,
            goal: spring.target.to_array(),
            dt,
            stiffness: spring.stiffness,
            damping: spring.damping,
            max_force: spring.max_force,
            padding: 0.,
        };
        queue.write_buffer(&pass.input, 0, bytemuck::bytes_of(&input));
        submit_compute(
            device,
            queue,
            &pass.pipeline,
            &pass.binding,
            "Nexus fixed-tick point spring",
            1,
            None,
        );
        true
    }
}

impl SpringPass {
    fn new(device: &wgpu::Device, state: &RbdState) -> Result<Self, String> {
        let pipeline = compute(
            device,
            "Nexus point spring",
            include_str!("point_spring.wgsl"),
            "apply_spring",
        );
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus point spring parameters"),
            size: size_of::<SpringInput>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let binding = storage_group(
            device,
            &pipeline,
            &[
                raw(state.body_poses().buffer())?,
                raw(state.local_mass_properties().buffer())?,
                raw(state.vels().buffer())?,
                &input,
            ],
        );
        Ok(Self {
            pipeline,
            binding,
            input,
        })
    }
}

fn decode_hit(
    sample: Hit,
    request_id: u64,
    tick: u64,
    identity: &[Entity],
    bodies: &BodySlots,
) -> (NexusPickOutcome, Option<NexusPickHit>) {
    if sample.slot == u32::MAX {
        return (NexusPickOutcome::Miss, None);
    }
    let Some(&entity) = identity.get(sample.slot as usize) else {
        return (NexusPickOutcome::Error, None);
    };
    let Some(body) = bodies
        .by_entity
        .get(&entity)
        .filter(|body| body.created_tick <= tick)
    else {
        return (NexusPickOutcome::Stale, None);
    };
    let local_point = Vec3::from_array(sample.local_point);
    let world_point = Vec3::from_array(sample.world_point);
    if !local_point.is_finite() || !world_point.is_finite() || !sample.distance.is_finite() {
        return (NexusPickOutcome::Error, None);
    }
    let outcome = if body.body == NexusRigidBody::Dynamic {
        NexusPickOutcome::Hit
    } else {
        NexusPickOutcome::Fixed
    };
    (
        outcome,
        Some(NexusPickHit {
            request_id,
            entity,
            created_tick: body.created_tick,
            local_point,
            world_point,
            distance: sample.distance,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::super::Slot;
    use super::*;

    #[test]
    fn pick_resolves_original_identity_and_rejects_recreated_body() {
        let mut world = World::new();
        let retired = world.spawn_empty().id();
        let survivor = world.spawn_empty().id();
        let mut bodies = BodySlots::default();
        let sampled_identities = [retired, survivor];
        let slot = |created_tick| Slot {
            index: 0,
            created_tick,
            body: NexusRigidBody::Dynamic,
            collider: None,
            child_colliders: Vec::new(),
            visual: None,
            scale: Vec3::ONE,
            velocity: default(),
            #[cfg(feature = "mpm")]
            boundary: None,
        };
        bodies.by_entity.insert(survivor, slot(1));
        let sample = Hit {
            local_point: [1., 0., 0.],
            distance: 2.,
            world_point: [1., 0., 0.],
            slot: 1,
            padding: [0; 4],
        };
        let (outcome, hit) = decode_hit(sample, 1, 2, &sampled_identities, &bodies);
        assert_eq!(outcome, NexusPickOutcome::Hit);
        assert_eq!(hit.unwrap().entity, survivor);

        let sample = Hit { slot: 0, ..sample };
        assert_eq!(
            decode_hit(sample, 1, 2, &sampled_identities, &bodies).0,
            NexusPickOutcome::Stale
        );
        bodies.by_entity.insert(retired, slot(3));
        assert_eq!(
            decode_hit(sample, 1, 2, &sampled_identities, &bodies).0,
            NexusPickOutcome::Stale
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn point_spring_shader_applies_angular_impulse_at_an_offset() {
        use bevy::render::{renderer::initialize_renderer, settings::RenderResources};
        use nexus_rbd3d::math::Vector;

        let RenderResources(device, queue, ..) = bevy::tasks::block_on(initialize_renderer(
            wgpu::Backends::PRIMARY,
            None,
            &crate::nexus_wgpu_settings(),
        ));
        let device = device.wgpu_device();
        let pose = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spring test poses"),
            contents: bytemuck::cast_slice(&[Pose::IDENTITY; 2]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mass = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spring test masses"),
            contents: bytemuck::cast_slice(&[LocalMassProperties::default(); 2]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let initial = Velocity::new(Vector::ZERO, Vector::ZERO);
        let velocities = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spring test velocities"),
            contents: bytemuck::cast_slice(&[initial; 2]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spring test input"),
            size: size_of::<SpringInput>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pipeline = compute(
            device,
            "spring torque test",
            include_str!("point_spring.wgsl"),
            "apply_spring",
        );
        let binding = storage_group(device, &pipeline, &[&pose, &mass, &velocities, &input]);
        for slot in 0..2 {
            let offset = slot as f32;
            queue.write_buffer(
                &input,
                0,
                bytemuck::bytes_of(&SpringInput {
                    local_point: [offset, 0., 0.],
                    slot,
                    goal: [offset, 1., 0.],
                    dt: 0.1,
                    stiffness: 10.,
                    damping: 0.,
                    max_force: 100.,
                    padding: 0.,
                }),
            );
            submit_compute(
                device,
                &queue,
                &pipeline,
                &binding,
                "spring test step",
                1,
                None,
            );
        }
        let bytes = (2 * size_of::<Velocity>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spring test staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&velocities, 0, &staging, 0, bytes);
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(10)),
            })
            .unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(1))
            .unwrap()
            .unwrap();
        let data = staging.slice(..).get_mapped_range().unwrap();
        let result: [Velocity; 2] = bytemuck::pod_read_unaligned(&data);
        for velocity in result {
            assert!((velocity.linear - Vector::Y).length() < 1e-6);
        }
        assert!(result[0].angular.length() < 1e-6);
        assert!((result[1].angular - Vector::Z).length() < 1e-6);
    }
}
