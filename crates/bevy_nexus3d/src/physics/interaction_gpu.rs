use std::sync::Arc;

#[cfg(feature = "mpm")]
use crate::{NexusParticleTool, NexusParticleToolStatus};
#[cfg(feature = "mpm")]
use khal::backend::GpuBackend;
#[cfg(feature = "mpm")]
use nexus3d::mpm::pipeline::{MpmPointToolMotion, MpmState};

use bevy::prelude::*;
use bevy_nexus_shared::picking::{
    BufferBindCache, PICK_BYTES, PendingPick, PickGeometry, PickPass, PickSample, Ray,
};
use bytemuck::{Pod, Zeroable};
use nexus_rbd3d::shaders::dynamics::{
    WS_EXT_FORCE, WS_EXT_TORQUE, WS_RB_VELS, WS_WORLD_COM, WsAddr,
};
use nexus_rbd3d::{LocalMassProperties, Velocity, math::Pose, pipeline::RbdState};

use super::BodySlots;
use crate::{
    NexusInteractions, NexusPickHit, NexusPickOutcome, NexusPointSpring, NexusRigidBody,
    graphics::{compute, raw, submit_compute},
    interaction::PickRequest,
};

const _: () = assert!(size_of::<Pose>() == 32 && std::mem::offset_of!(Pose, translation) == 16);
const _: () = assert!(size_of::<Velocity>() == 32 && std::mem::offset_of!(Velocity, angular) == 16);
const _: () = assert!(
    size_of::<LocalMassProperties>() == 64 && std::mem::offset_of!(LocalMassProperties, com) == 48
);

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

struct Pending {
    request: PickRequest,
    sampled_tick: u64,
    identity: Arc<Vec<Entity>>,
    mapping: PendingPick,
}

struct SpringPass {
    pipeline: wgpu::ComputePipeline,
    binding: BufferBindCache<4>,
    input: wgpu::Buffer,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WrenchInput {
    local_point: [f32; 3],
    body: u32,
    goal: [f32; 3],
    stiffness: f32,
    damping: f32,
    max_force: f32,
    com: u32,
    velocity: u32,
    force: u32,
    padding: [u32; 3],
}

struct WrenchPass {
    pipeline: wgpu::ComputePipeline,
    binding: BufferBindCache<3>,
    input: wgpu::Buffer,
    saved: wgpu::Buffer,
}

const WRENCH_BYTES: u64 = 2 * size_of::<[f32; 4]>() as u64;
const _: () = assert!(WS_EXT_TORQUE == WS_EXT_FORCE + 1);

pub(super) struct WrenchRestore {
    workspace: wgpu::Buffer,
    saved: wgpu::Buffer,
    offset: u64,
}

pub(super) struct Interactions {
    shared: NexusInteractions,
    pending: Option<Pending>,
    picking: Option<PickPass>,
    spring: Option<SpringPass>,
    wrench: Option<WrenchPass>,
    previously_applied: bool,
    #[cfg(feature = "mpm")]
    point_tool: Option<NexusParticleToolStatus>,
}

impl Interactions {
    pub(super) fn new(shared: NexusInteractions) -> Self {
        Self {
            shared,
            pending: None,
            picking: None,
            spring: None,
            wrench: None,
            previously_applied: false,
            #[cfg(feature = "mpm")]
            point_tool: None,
        }
    }

    #[cfg(feature = "mpm")]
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
        if request
            .query
            .environment
            .is_some_and(|env| env.0 >= state.num_batches())
        {
            self.shared
                .complete_pick(request, tick, NexusPickOutcome::Unsupported, None, 0);
            return;
        }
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
        let error = |_| "Nexus pick requires the shared WebGPU buffers";
        let per_environment = state.num_active_colliders();
        let environments = state.num_batches();
        let (count, indices) = request
            .query
            .environment
            .map_or((per_environment * environments, (0, 1)), |env| {
                (per_environment, (env.0, environments))
            });
        let geometry = PickGeometry {
            count,
            poses: raw(state.body_poses().buffer()).map_err(error)?,
            local_poses: raw(state.collider_local_poses().buffer()).map_err(error)?,
            shapes: raw(state.shapes().buffer()).map_err(error)?,
            parents: raw(state.collider_parent().buffer()).map_err(error)?,
            vertices: raw(state.shape_vertices().buffer()).map_err(error)?,
            indices: raw(state.shape_indices().buffer()).map_err(error)?,
            mass: None,
        };
        let picking = self
            .picking
            .get_or_insert_with(|| PickPass::new(device, include_str!("pick.wgsl")));
        let mapping = picking.submit_indexed(
            device,
            queue,
            geometry,
            Ray {
                origin: request.query.ray.origin.to_array(),
                max_distance: request.query.max_distance,
                direction: request.query.ray.direction.as_vec3().to_array(),
            },
            indices,
        );
        self.pending = Some(Pending {
            request,
            sampled_tick: tick,
            identity: bodies.in_slot.clone(),
            mapping,
        });
        Ok(())
    }

    fn poll_pick(&mut self, bodies: &BodySlots) {
        let Some(pending) = &self.pending else { return };
        let Some(sample) = pending.mapping.poll() else {
            return;
        };
        let pending = self.pending.take().expect("completed Nexus pick");
        let (outcome, hit) = sample.map_or((NexusPickOutcome::Error, None), |sample| {
            decode_hit(
                sample,
                pending.request.id,
                pending.sampled_tick,
                &pending.identity,
                bodies,
            )
        });
        let (outcome, hit) = match (pending.request.query.environment, hit) {
            (Some(expected), Some(hit)) if hit.environment != expected => {
                (NexusPickOutcome::Error, None)
            }
            _ => (outcome, hit),
        };
        self.shared.complete_pick(
            pending.request,
            pending.sampled_tick,
            outcome,
            hit,
            if sample.is_some() { PICK_BYTES } else { 0 },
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
    ) -> Option<WrenchRestore> {
        let (tick, dt) = step;
        let mut restore = None;
        let applied = spring.filter(|spring| {
            match self.apply_spring(device, queue, state, bodies, dt, *spring) {
                Ok(saved) => {
                    restore = saved;
                    true
                }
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
        restore
    }

    fn apply_spring(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: Option<&RbdState>,
        bodies: &BodySlots,
        dt: f32,
        spring: NexusPointSpring,
    ) -> Result<Option<WrenchRestore>, &'static str> {
        let state = state.ok_or("Nexus point spring requires a rigid-body world")?;
        let slot = bodies
            .by_entity
            .get(&spring.entity)
            .filter(|slot| {
                slot.created_tick == spring.created_tick
                    && slot.environment == spring.environment
                    && slot.body == NexusRigidBody::Dynamic
            })
            .ok_or("Nexus point spring body has retired")?;
        let multibodies = state.multibodies();
        let [body, link] = if state.num_batches() == 1 {
            multibodies.link_of_body(0, slot.index)
        } else {
            [u32::MAX; 2]
        };
        if body != u32::MAX {
            let layout = multibodies
                .multibody_layout(0, body)
                .ok_or("Nexus multibody spring has an invalid link mapping")?;
            let address = WsAddr::new(layout.first_link as usize, 1, 0);
            let offsets = |quad| address.at(link, quad) as u32;
            let error = |_| "Nexus multibody spring requires shared WebGPU buffers";
            let pass = self.wrench.get_or_insert_with(|| WrenchPass::new(device));
            return Ok(Some(pass.apply(
                device,
                queue,
                raw(state.body_poses().buffer()).map_err(error)?,
                raw(multibodies.links_workspace().buffer()).map_err(error)?,
                WrenchInput {
                    local_point: spring.local_point.to_array(),
                    body: slot.index,
                    goal: spring.target.to_array(),
                    stiffness: spring.stiffness,
                    damping: spring.damping,
                    max_force: spring.max_force,
                    com: offsets(WS_WORLD_COM),
                    velocity: offsets(WS_RB_VELS),
                    force: offsets(WS_EXT_FORCE),
                    padding: [0; 3],
                },
            )));
        }
        let error = |_| "Nexus point spring requires shared WebGPU buffers";
        let pass = self.spring.get_or_insert_with(|| SpringPass::new(device));
        let binding = pass.binding.get(
            device,
            &pass.pipeline,
            [
                raw(state.body_poses().buffer()).map_err(error)?,
                raw(state.local_mass_properties().buffer()).map_err(error)?,
                raw(state.vels().buffer()).map_err(error)?,
                &pass.input,
            ],
        );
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
            binding,
            "Nexus fixed-tick point spring",
            1,
            None,
        );
        Ok(None)
    }
}

impl WrenchPass {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            binding: BufferBindCache::default(),
            pipeline: compute(
                device,
                "Nexus articulated point spring",
                include_str!("articulated_spring.wgsl"),
                "apply_wrench",
            ),
            input: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nexus articulated spring input"),
                size: size_of::<WrenchInput>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            saved: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nexus authored wrench backup"),
                size: WRENCH_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        }
    }

    fn apply(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        poses: &wgpu::Buffer,
        workspace: &wgpu::Buffer,
        input: WrenchInput,
    ) -> WrenchRestore {
        let offset = u64::from(input.force) * size_of::<[f32; 4]>() as u64;
        queue.write_buffer(&self.input, 0, bytemuck::bytes_of(&input));
        let binding = self
            .binding
            .get(device, &self.pipeline, [poses, workspace, &self.input]);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(workspace, offset, &self.saved, 0, WRENCH_BYTES);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
        WrenchRestore {
            workspace: workspace.clone(),
            saved: self.saved.clone(),
            offset,
        }
    }
}

impl WrenchRestore {
    /// Restore the preexisting user wrench after the solver consumes this tick.
    pub(super) fn restore(self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.saved, 0, &self.workspace, self.offset, WRENCH_BYTES);
        queue.submit([encoder.finish()]);
    }
}

impl SpringPass {
    fn new(device: &wgpu::Device) -> Self {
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
        Self {
            pipeline,
            binding: BufferBindCache::default(),
            input,
        }
    }
}

fn decode_hit(
    sample: PickSample,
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
            environment: body.environment,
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
            environment: crate::NexusEnvironment(1),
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
        let sample = PickSample {
            local_point: [1., 0., 0.],
            distance: 2.,
            world_point: [1., 0., 0.],
            slot: 1,
            padding: [0; 4],
        };
        let (outcome, hit) = decode_hit(sample, 1, 2, &sampled_identities, &bodies);
        assert_eq!(outcome, NexusPickOutcome::Hit);
        let hit = hit.unwrap();
        assert_eq!(hit.entity, survivor);
        assert_eq!(hit.environment, crate::NexusEnvironment(1));

        let sample = PickSample { slot: 0, ..sample };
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
    fn pick_crosses_workgroups_and_respects_composed_collider_poses() {
        use bevy::render::{renderer::initialize_renderer, settings::RenderResources};
        use wgpu::util::DeviceExt;

        let RenderResources(device, queue, ..) = bevy::tasks::block_on(initialize_renderer(
            wgpu::Backends::PRIMARY,
            None,
            &crate::nexus_wgpu_settings(),
        ));
        let device = device.wgpu_device();
        let buffer = |label, contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let pose = |position: [f32; 4]| [[0., 0., 0., 1.], position];
        let live_poses = [pose([10_f32, 0., 0., 0.]), pose([0., 0., 0., 0.])];
        let poses = buffer("body pose", bytemuck::cast_slice(&live_poses));
        let mut local_poses = [pose([0_f32, 0., 4., 0.]); 65];
        local_poses[0] = pose([-5., 0., 0., 0.]);
        local_poses[64] = pose([3., 0., 0., 0.]);
        let local_poses = buffer("collider poses", bytemuck::cast_slice(&local_poses));
        let mut shapes = [[[0.5_f32, 0., 0., 0.], [0.; 4], [0.; 4]]; 65];
        shapes[64] = [[0.5, 0.5, 0.5, f32::from_bits(1)], [0.; 4], [0.; 4]];
        let shapes = buffer("collider shapes", bytemuck::cast_slice(&shapes));
        let mut parents = [0_u32; 65];
        parents[64] = 1;
        let parents = buffer("collider parents", bytemuck::cast_slice(&parents));
        let vertices = buffer("unused vertices", &[0; 16]);
        let indices = buffer("unused indices", &[0; 4]);
        let pass = PickPass::new(device, include_str!("pick.wgsl"));
        let sample = |z, count, indices_range| {
            let pending = pass.submit_indexed(
                device,
                &queue,
                PickGeometry {
                    count,
                    poses: &poses,
                    local_poses: &local_poses,
                    shapes: &shapes,
                    parents: &parents,
                    vertices: &vertices,
                    indices: &indices,
                    mass: None,
                },
                Ray {
                    origin: [0., 0., z],
                    max_distance: 30.,
                    direction: [1., 0., 0.],
                },
                indices_range,
            );
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(10)),
                })
                .unwrap();
            pending.poll().unwrap().unwrap()
        };
        let nearest = sample(0., 65, (0, 1));
        assert_eq!(nearest.slot, 1);
        assert_eq!(nearest.distance, 2.5);
        assert_eq!(nearest.local_point, [2.5, 0., 0.]);
        assert_eq!(sample(12., 65, (0, 1)).slot, u32::MAX);
        // Collider 0 is at distance 4.5, while collider 64 is closer. An indexed
        // query visits only the requested world-local range and returns a global slot.
        assert_eq!(sample(0., 1, (0, 2)).slot, 0);
        assert_eq!(sample(0., 33, (0, 2)).slot, 1);
        assert_eq!(sample(0., 32, (1, 2)).slot, u32::MAX);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn articulated_spring_moves_a_hinged_link_and_restores_authored_wrench() {
        use bevy::render::{renderer::initialize_renderer, settings::RenderResources};
        use khal::backend::{Backend, GpuBackend, webgpu::WebGpu};
        use nexus_rbd3d::rapier::prelude::{
            ColliderBuilder, RevoluteJointBuilder, RigidBodyBuilder,
        };
        use nexus3d::prelude::{BuiltInNexusPipeline, NexusCapacities, NexusState, RbdCoupling};

        bevy::tasks::block_on(async {
            let RenderResources(device, queue, _, adapter, instance, ..) =
                initialize_renderer(wgpu::Backends::PRIMARY, None, &crate::nexus_wgpu_settings())
                    .await;
            let raw_device = device.wgpu_device();
            let backend = GpuBackend::WebGpu(WebGpu::from_device(
                (*instance).clone(),
                (*adapter).clone(),
                raw_device.clone(),
                (*queue).clone(),
            ));
            let mut pipeline = BuiltInNexusPipeline::default();
            let mut wrench = WrenchPass::new(raw_device);
            let mut end_y = Vec::new();
            for apply_spring in [false, true] {
                let mut scene = NexusState::new(
                    NexusCapacities::default()
                        .rbd_bodies(2)
                        .rbd_collisions(1024),
                );
                scene.set_rbd_gravity(&backend, [0.0; 3]);
                scene.set_rbd_timestep(1.0 / 60.0, 4);
                scene.set_deterministic(&backend, true);
                let root = scene.insert_body(RigidBodyBuilder::fixed().build(), RbdCoupling::None);
                let link = scene.insert_body(
                    RigidBodyBuilder::dynamic().translation(Vec3::X).build(),
                    RbdCoupling::None,
                );
                scene.insert_collider_in(0, ColliderBuilder::ball(0.1).build(), Some(root));
                scene.insert_collider_in(
                    0,
                    ColliderBuilder::cuboid(0.5, 0.17, 0.17).build(),
                    Some(link),
                );
                scene
                    .insert_multibody_joint(
                        root,
                        link,
                        RevoluteJointBuilder::new(Vec3::Z).local_anchor2(-Vec3::X),
                    )
                    .unwrap();
                scene.finalize_now(&backend).unwrap();
                let slot = scene.rigid_body_gpu_index(0, link).unwrap();
                let rbd = scene.rbd.as_mut().unwrap();
                let [mb, link] = rbd.multibodies().link_of_body(0, slot);
                assert_ne!(mb, u32::MAX);
                let layout = rbd.multibodies().multibody_layout(0, mb).unwrap();
                let address = WsAddr::new(layout.first_link as usize, 1, 0);
                let at = |quad| address.at(link, quad);
                rbd.multibodies_mut()
                    .set_link_external_wrench(
                        &backend,
                        0,
                        mb,
                        link,
                        Vec3::X * 0.08,
                        Vec3::ZERO,
                        0.75,
                    )
                    .unwrap();

                for tick in 0..20 {
                    let restore = (apply_spring && tick < 16).then(|| {
                        let rbd = scene.rbd.as_ref().unwrap();
                        wrench.apply(
                            raw_device,
                            &queue,
                            raw(rbd.body_poses().buffer()).unwrap(),
                            raw(rbd.multibodies().links_workspace().buffer()).unwrap(),
                            WrenchInput {
                                local_point: [0.; 3],
                                body: slot,
                                goal: [0.9, 0.7, 0.0],
                                stiffness: 30.0,
                                damping: 2.0,
                                max_force: 40.0,
                                com: at(WS_WORLD_COM) as u32,
                                velocity: at(WS_RB_VELS) as u32,
                                force: at(WS_EXT_FORCE) as u32,
                                padding: [0; 3],
                            },
                        )
                    });
                    pipeline.simulate_step(&backend, &mut scene, None).unwrap();
                    if let Some(restore) = restore {
                        restore.restore(raw_device, &queue);
                    }
                    if tick == 15 || tick == 19 {
                        let rbd = scene.rbd.as_ref().unwrap();
                        let workspace = backend
                            .slow_read_vec(rbd.multibodies().links_workspace().buffer())
                            .await
                            .unwrap();
                        assert_eq!(workspace[at(WS_EXT_FORCE)], Vec4::new(0.08, 0.0, 0.0, 0.75));
                        assert_eq!(workspace[at(WS_EXT_TORQUE)], Vec4::ZERO);
                    }
                }
                let poses = backend
                    .slow_read_vec(scene.rbd.as_ref().unwrap().body_poses().buffer())
                    .await
                    .unwrap();
                let pose = poses[slot as usize];
                let anchor_error = (pose.translation + pose.rotation * -Vec3::X).length();
                assert!(anchor_error < 0.01, "hinge anchor error: {anchor_error}");
                end_y.push(pose.translation.y);
            }
            println!("hinged link final Y, authored wrench only then dragged/released: {end_y:?}");
            assert!(end_y[1] - end_y[0] > 0.15);
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn point_spring_shader_applies_angular_impulse_at_an_offset() {
        use crate::graphics::storage_group;
        use bevy::render::{renderer::initialize_renderer, settings::RenderResources};
        use nexus_rbd3d::math::Vector;
        use wgpu::util::DeviceExt;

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
