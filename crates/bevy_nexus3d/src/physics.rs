use std::sync::{Arc, Mutex};

use bevy::{
    ecs::entity::EntityHashMap,
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        error_handler::{RenderErrorHandler, RenderErrorPolicy},
        renderer::{RenderAdapter, RenderDevice, RenderInstance, RenderQueue},
    },
};
use khal::backend::{GpuBackend, GpuTimestamps, webgpu::WebGpu};
use nexus_rbd3d::{
    dynamics::FrictionModel,
    math::{Pose, Rotation, Vector},
    pipeline::{RbdCapacities, RbdPipeline, RbdResizePolicy, RbdState},
    rapier::prelude::{Collider, ColliderBuilder, RigidBody, RigidBodyBuilder},
};

#[path = "physics/audit.rs"]
mod audit;

const AUDIT_INTERVAL: u64 = 60;

use crate::{
    WORKGROUP_STORAGE_BYTES,
    fixed_input::{
        self, BodyDescription, BodyEdit, FixedPacket, FixedQueue, NexusCollider,
        NexusColliderShape, NexusRigidBody, NexusVisual,
    },
};

#[cfg(feature = "mesh")]
#[path = "physics/visual.rs"]
mod visual;

/// Reservations for a single live, primitive rigid-body scene.
#[derive(Clone, Resource)]
pub struct NexusPhysicsSettings {
    pub body_capacity: u32,
    pub collision_pair_capacity: u32,
    pub solver_colors: u32,
    pub substeps: u32,
    pub pending_ticks: usize,
    pub gravity: Vec3,
    pub friction_model: FrictionModel,
    /// Include GPU-reduced body-origin bounds in each asynchronous observation.
    pub observe_body_bounds: bool,
}

impl Default for NexusPhysicsSettings {
    fn default() -> Self {
        Self {
            body_capacity: 128,
            collision_pair_capacity: 8_192,
            solver_colors: 63,
            substeps: 4,
            pending_ticks: 32,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            friction_model: FrictionModel::Coulomb,
            observe_body_bounds: false,
        }
    }
}

/// Current progress for the composable fixed-tick scene.
#[derive(Clone, Debug, Default)]
pub struct NexusPhysicsProgress {
    pub ready: bool,
    pub submitted_tick: u64,
    pub active_bodies: usize,
    pub additions: u64,
    pub removals: u64,
    pub moved_slots: u64,
    pub shared_device: bool,
    pub encode_submit_cpu_ms: f64,
    pub gpu_step: Option<(u64, f64)>,
    pub mapped_readback_bytes: u64,
    pub latest_observation: Option<NexusPhysicsObservation>,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct NexusObservedPose {
    pub entity: Entity,
    pub translation: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Debug)]
pub struct NexusPhysicsObservation {
    pub tick: u64,
    pub poses: Vec<NexusObservedPose>,
    pub missing: Vec<Entity>,
    pub discarded: Vec<Entity>,
    pub readback_bytes: u64,
    pub last_collision_pairs: u32,
    pub peak_collision_pairs: u32,
    pub collision_pair_capacity: u32,
    pub first_invalid_tick: Option<u64>,
    pub invalid_reason: Option<&'static str>,
    /// World-space minimum and maximum body origins, when enabled and nonempty.
    pub body_bounds: Option<(Vec3, Vec3)>,
}

#[derive(Default)]
struct Selection {
    entities: Vec<Entity>,
    requested: bool,
}

#[derive(Clone, Default, Resource)]
pub struct NexusPhysicsStatus {
    input: Arc<Mutex<FixedQueue>>,
    progress: Arc<Mutex<NexusPhysicsProgress>>,
    selection: Arc<Mutex<Selection>>,
}

impl NexusPhysicsStatus {
    pub fn progress(&self) -> NexusPhysicsProgress {
        let mut result = self.progress.lock().expect("Nexus progress lock").clone();
        result.error = self
            .input
            .lock()
            .expect("Nexus fixed input lock")
            .error
            .clone();
        result
    }

    /// Request up to four distinct current entities. The selection also applies
    /// to the periodic per-scene audit. Poses carry their actual submitted tick.
    pub fn observe(&self, entities: &[Entity]) -> Result<(), &'static str> {
        if entities.len() > 4
            || entities
                .iter()
                .enumerate()
                .any(|(index, entity)| entities[..index].contains(entity))
        {
            return Err("select at most four distinct body entities");
        }
        let mut selection = self
            .selection
            .lock()
            .expect("Nexus observation selection lock");
        selection.entities = entities.to_vec();
        selection.requested = true;
        Ok(())
    }

    fn fail(&self, message: impl Into<String>) {
        let mut input = self.input.lock().expect("Nexus fixed input lock");
        input.error.get_or_insert_with(|| message.into());
    }

    fn failed(&self) -> bool {
        self.input
            .lock()
            .expect("Nexus fixed input lock")
            .error
            .is_some()
    }
}

/// Runs composable Nexus rigid bodies with the app's existing Bevy fixed clock.
/// Add after Bevy's render plugins. Configure the existing device with
/// [`crate::nexus_wgpu_settings`].
pub struct NexusPhysicsPlugin;

impl Plugin for NexusPhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NexusPhysicsSettings>()
            .init_resource::<NexusPhysicsStatus>()
            .insert_resource(RenderErrorHandler(|error, world, _| {
                world
                    .resource::<NexusPhysicsStatus>()
                    .fail(format!("wgpu {:?}: {}", error.ty, error.description));
                RenderErrorPolicy::StopRendering
            }));
        let settings = app.world().resource::<NexusPhysicsSettings>().clone();
        let status = app.world().resource::<NexusPhysicsStatus>().clone();
        fixed_input::install(app, status.input.clone(), settings.pending_ticks);
        app.sub_app_mut(RenderApp)
            .insert_resource(settings)
            .insert_resource(status)
            .add_systems(RenderStartup, initialize)
            .add_systems(Render, advance.in_set(RenderSystems::PrepareResources));
        #[cfg(feature = "mesh")]
        visual::install(app);
    }
}

#[derive(Resource)]
struct Runtime {
    backend: GpuBackend,
    pipeline: RbdPipeline,
    state: RbdState,
    slots: BodySlots,
    next_tick: u64,
    audit: audit::Audit,
    timestamps: GpuTimestamps,
    timed_tick: Option<u64>,
    last_sampled_tick: Option<u64>,
    #[cfg(feature = "mesh")]
    changed_visual_slots: Vec<u32>,
    #[cfg(feature = "mesh")]
    retired_visual_entities: Vec<Entity>,
}

#[derive(Default)]
struct BodySlots {
    by_entity: EntityHashMap<Slot>,
    in_slot: Vec<Entity>,
}

struct Slot {
    index: u32,
    body: NexusRigidBody,
    collider: NexusCollider,
    visual: Option<NexusVisual>,
    scale: Vec3,
}

fn initialize(
    mut commands: Commands,
    instance: Res<RenderInstance>,
    adapter: Res<RenderAdapter>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
) {
    if settings.body_capacity == 0
        || settings.collision_pair_capacity == 0
        || !(1..=63).contains(&settings.solver_colors)
        || settings.substeps == 0
        || settings.pending_ticks == 0
    {
        status.fail("Nexus requires positive capacities and substeps, with 1 to 63 solver colors");
        return;
    }
    if !settings.gravity.is_finite() {
        status.fail("Nexus gravity must be finite");
        return;
    }
    let raw = device.wgpu_device();
    if raw.limits().max_compute_workgroup_storage_size < WORKGROUP_STORAGE_BYTES
        || raw.limits().max_storage_buffers_per_shader_stage < 8
        || adapter.get_info().device_type == wgpu::DeviceType::Cpu
    {
        status.fail("the Bevy device does not meet Nexus WebGPU requirements");
        return;
    }
    let shared = WebGpu::from_device(
        (**instance).clone(),
        (**adapter).clone(),
        raw.clone(),
        (**queue).clone(),
    );
    if shared.device() != raw || shared.queue() != &**queue {
        status.fail("Nexus and Bevy must use identical wgpu handles");
        return;
    }
    let backend = GpuBackend::WebGpu(shared);
    let pipeline = match RbdPipeline::new(&backend) {
        Ok(pipeline) => pipeline,
        Err(error) => {
            status.fail(format!("Nexus pipeline initialization: {error}"));
            return;
        }
    };
    let mut state = RbdState::empty(
        &backend,
        RbdCapacities {
            body_capacity: settings.body_capacity,
            collisions_capacity: settings.collision_pair_capacity,
            collisions_resize_policy: RbdResizePolicy::Fixed,
            solver_colors: settings.solver_colors,
            solver_colors_resize_policy: RbdResizePolicy::Fixed,
            ..Default::default()
        },
    );
    if state.collision_pairs_capacity() < settings.collision_pair_capacity {
        status.fail(format!(
            "Nexus device supports {} collision-pair slots, requested {}",
            state.collision_pairs_capacity(),
            settings.collision_pair_capacity
        ));
        return;
    }
    state.set_gravity(&backend, settings.gravity.to_array());
    state.set_friction_model(&backend, settings.friction_model);
    let audit = match audit::Audit::new(raw, &state, settings.observe_body_bounds) {
        Ok(audit) => audit,
        Err(error) => {
            status.fail(error);
            return;
        }
    };
    let timestamps = GpuTimestamps::new(&backend, 64);
    commands.insert_resource(Runtime {
        backend,
        pipeline,
        state,
        slots: BodySlots::default(),
        next_tick: 1,
        audit,
        timestamps,
        timed_tick: None,
        last_sampled_tick: None,
        #[cfg(feature = "mesh")]
        changed_visual_slots: Vec::new(),
        #[cfg(feature = "mesh")]
        retired_visual_entities: Vec::new(),
    });
    let mut progress = status.progress.lock().expect("Nexus progress lock");
    progress.shared_device = true;
    progress.ready = true;
}

fn advance(
    runtime: Option<ResMut<Runtime>>,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let Some(mut runtime) = runtime else {
        return;
    };
    if status.failed() {
        return;
    }
    let device = device.wgpu_device();
    if let Err(error) = device.poll(wgpu::PollType::Poll) {
        status.fail(format!("Nexus device poll: {error}"));
        return;
    }
    if let Err(error) = runtime.collect(&status) {
        status.fail(error);
        return;
    }
    let budget = status
        .input
        .lock()
        .expect("Nexus fixed input lock")
        .packets
        .len();
    for _ in 0..budget {
        let packet = {
            let mut input = status.input.lock().expect("Nexus fixed input lock");
            if input.error.is_some() {
                return;
            }
            input
                .packets
                .pop_front()
                .expect("the runtime owns consumption")
        };
        let tick = packet.tick;
        let result = runtime
            .apply(packet, &settings, &status, device, &queue)
            .and_then(|()| runtime.request_sample(device, &queue, &status, tick));
        if let Err(error) = result {
            status.fail(format!("Nexus fixed tick {tick}: {error}"));
            return;
        }
    }
    let last_tick = runtime.next_tick - 1;
    if last_tick > 0
        && let Err(error) = runtime.request_sample(device, &queue, &status, last_tick)
    {
        status.fail(error);
    }
}

#[derive(Default)]
struct Edits {
    remove: Vec<(Entity, u32)>,
    append: Vec<BodyDescription>,
    visuals: Vec<(Entity, Option<NexusVisual>, Vec3)>,
}

impl BodySlots {
    fn plan(&self, edits: Vec<BodyEdit>, capacity: u32) -> Result<Edits, String> {
        let mut plan = Edits::default();
        for edit in edits {
            match edit {
                BodyEdit::Capture(body) => {
                    if let Some(existing) = self.by_entity.get(&body.entity) {
                        if existing.body != body.body || existing.collider != body.collider {
                            return Err(format!(
                                "live body or collider edit is unsupported for {}",
                                body.entity
                            ));
                        }
                        if existing.visual != body.visual
                            || existing.scale != body.initial_pose.scale
                        {
                            plan.visuals
                                .push((body.entity, body.visual, body.initial_pose.scale));
                        }
                    } else {
                        plan.append.push(body);
                    }
                }
                BodyEdit::Remove(entity) => {
                    if let Some(existing) = self.by_entity.get(&entity) {
                        plan.remove.push((entity, existing.index));
                    }
                }
            }
        }
        let count = self.in_slot.len() - plan.remove.len() + plan.append.len();
        if count > capacity as usize {
            return Err(format!(
                "body reservation exceeded ({count} bodies, capacity {capacity})"
            ));
        }
        Ok(plan)
    }

    fn remove(&mut self, removed: &[(Entity, u32)], remaps: &[(u32, u32)]) {
        for &(entity, _) in removed {
            self.by_entity.remove(&entity);
        }
        for &(from, to) in remaps {
            let survivor = self.in_slot[from as usize];
            self.in_slot[to as usize] = survivor;
            self.by_entity
                .get_mut(&survivor)
                .expect("live survivor")
                .index = to;
        }
        self.in_slot.truncate(self.in_slot.len() - removed.len());
    }

    fn add(&mut self, body: BodyDescription, index: u32) {
        debug_assert_eq!(self.in_slot.len(), index as usize);
        self.in_slot.push(body.entity);
        self.by_entity.insert(
            body.entity,
            Slot {
                index,
                body: body.body,
                collider: body.collider,
                visual: body.visual,
                scale: body.initial_pose.scale,
            },
        );
    }
}

impl Runtime {
    fn apply(
        &mut self,
        packet: FixedPacket,
        settings: &NexusPhysicsSettings,
        status: &NexusPhysicsStatus,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), String> {
        let started = web_time::Instant::now();
        if packet.tick != self.next_tick {
            return Err(format!("expected input for tick {}", self.next_tick));
        }
        let plan = self.slots.plan(packet.edits, settings.body_capacity)?;
        let pairs: Vec<_> = plan
            .append
            .iter()
            .map(build_body)
            .collect::<Result<_, _>>()?;

        let mut moves = 0;
        if !plan.remove.is_empty() {
            #[cfg(feature = "mesh")]
            let previous_count = self.slots.in_slot.len() as u32;
            let indices: Vec<_> = plan.remove.iter().map(|&(_, index)| index).collect();
            let remaps = self
                .state
                .remove_bodies(&self.backend, &indices)
                .map_err(|error| error.to_string())?;
            moves = remaps.len() as u64;
            self.slots.remove(&plan.remove, &remaps);
            #[cfg(feature = "mesh")]
            {
                self.changed_visual_slots
                    .extend(remaps.iter().map(|&(_, to)| to));
                self.changed_visual_slots
                    .extend(self.slots.in_slot.len() as u32..previous_count);
                self.retired_visual_entities
                    .extend(plan.remove.iter().map(|&(entity, _)| entity));
            }
        }
        if !pairs.is_empty() {
            let slots = self
                .state
                .append_bodies_with_local_poses(&self.backend, &pairs)
                .map_err(|error| error.to_string())?;
            for (body, index) in plan.append.into_iter().zip(slots) {
                self.slots.add(body, index);
                #[cfg(feature = "mesh")]
                self.changed_visual_slots.push(index);
            }
        }
        for (entity, visual, scale) in plan.visuals {
            let slot = self
                .slots
                .by_entity
                .get_mut(&entity)
                .expect("existing body");
            slot.visual = visual;
            slot.scale = scale;
            #[cfg(feature = "mesh")]
            self.changed_visual_slots.push(slot.index);
        }
        if !self.slots.in_slot.is_empty() {
            self.state.set_timestep(
                &self.backend,
                packet.duration.as_secs_f32(),
                settings.substeps,
            );
            let timed = (packet.tick == 1 || packet.tick.is_multiple_of(AUDIT_INTERVAL))
                && self.timestamps.is_enabled()
                && self.timestamps.is_idle();
            if timed {
                self.timestamps.reset();
            }
            self.pipeline
                .step(
                    &self.backend,
                    &mut self.state,
                    timed.then_some(&mut self.timestamps),
                )
                .map_err(|error| error.to_string())?;
            if timed {
                self.timestamps.request_read(&self.backend);
                self.timed_tick = Some(packet.tick);
            }
        }
        self.audit.record(
            device,
            queue,
            self.slots.in_slot.is_empty(),
            self.state.rb_contacts_inert(),
        );

        let mut progress = status.progress.lock().expect("Nexus progress lock");
        progress.submitted_tick = packet.tick;
        progress.active_bodies = self.slots.in_slot.len();
        progress.additions += pairs.len() as u64;
        progress.removals += plan.remove.len() as u64;
        progress.moved_slots += moves;
        progress.encode_submit_cpu_ms += started.elapsed().as_secs_f64() * 1_000.0;
        self.next_tick += 1;
        Ok(())
    }

    fn collect(&mut self, status: &NexusPhysicsStatus) -> Result<(), String> {
        let mut progress = status.progress.lock().expect("Nexus progress lock");
        if let Some(tick) = self.timed_tick
            && let Some(samples) = self.timestamps.try_take(&self.backend)
        {
            self.timed_tick = None;
            if !samples.is_empty() {
                progress.gpu_step =
                    Some((tick, samples.iter().map(|sample| sample.duration_ms).sum()));
            }
        }
        if let Some(observation) = self.audit.poll(&self.slots)? {
            let invalid = observation
                .first_invalid_tick
                .zip(observation.invalid_reason);
            progress.mapped_readback_bytes += observation.readback_bytes;
            progress.latest_observation = Some(observation);
            if let Some((tick, reason)) = invalid {
                return Err(format!(
                    "Nexus invalid physical interval at tick {tick}: {reason}"
                ));
            }
        }
        Ok(())
    }

    fn request_sample(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        status: &NexusPhysicsStatus,
        tick: u64,
    ) -> Result<(), String> {
        if self.audit.busy() {
            return Ok(());
        }
        let selected = {
            let mut selection = status
                .selection
                .lock()
                .expect("Nexus observation selection lock");
            if !std::mem::take(&mut selection.requested)
                && (self.last_sampled_tick == Some(tick)
                    || !(tick == 1 || tick.is_multiple_of(AUDIT_INTERVAL)))
            {
                return Ok(());
            }
            selection.entities.clone()
        };
        self.audit
            .sample(device, queue, &self.state, &self.slots, tick, &selected)?;
        self.last_sampled_tick = Some(tick);
        Ok(())
    }
}

fn build_body(desc: &BodyDescription) -> Result<(RigidBody, Collider, Pose), String> {
    let pose = desc.initial_pose;
    let material = desc.collider;
    if !pose.translation.is_finite()
        || !pose.rotation.is_normalized()
        || !material.density.is_finite()
        || material.density < 0.0
        || (desc.body == NexusRigidBody::Dynamic && material.density == 0.0)
        || !material.friction.is_finite()
        || material.friction < 0.0
        || !(0.0..=1.0).contains(&material.restitution)
        || !material.local_translation.is_finite()
        || !material.local_rotation.is_normalized()
    {
        return Err(format!(
            "invalid body pose or collider material for {}",
            desc.entity
        ));
    }
    let collider = match material.shape {
        NexusColliderShape::Ball { radius } if radius.is_finite() && radius > 0.0 => {
            ColliderBuilder::ball(radius)
        }
        NexusColliderShape::Cuboid { half_extents }
            if half_extents.is_finite() && half_extents.min_element() > 0.0 =>
        {
            ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
        }
        _ => return Err(format!("invalid collider dimensions for {}", desc.entity)),
    };
    let body = match desc.body {
        NexusRigidBody::Fixed => RigidBodyBuilder::fixed(),
        NexusRigidBody::Dynamic => RigidBodyBuilder::dynamic(),
    };
    Ok((
        body.pose(Pose::from_parts(
            Vector::from_array(pose.translation.to_array()),
            Rotation::from_array(pose.rotation.to_array()),
        ))
        .build(),
        collider
            .density(material.density)
            .friction(material.friction)
            .friction_combine_rule(material.friction_combine_rule)
            .restitution(material.restitution)
            .collision_groups(material.collision_groups)
            .build(),
        Pose::from_parts(
            Vector::from_array(material.local_translation.to_array()),
            Rotation::from_array(material.local_rotation.to_array()),
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn description(world: &mut World) -> BodyDescription {
        BodyDescription {
            entity: world.spawn_empty().id(),
            body: NexusRigidBody::Dynamic,
            collider: NexusCollider::ball(0.5),
            initial_pose: Transform::IDENTITY,
            visual: None,
        }
    }

    #[test]
    fn preflight_and_swap_removal_preserve_survivor_lookup() {
        let mut world = World::new();
        let mut slots = BodySlots::default();
        let first = description(&mut world);
        let second = description(&mut world);
        let third = description(&mut world);
        let fourth = description(&mut world);
        slots.add(first.clone(), 0);
        slots.add(second.clone(), 1);
        slots.add(third.clone(), 2);

        let rejected = slots.plan(vec![BodyEdit::Capture(fourth.clone())], 3);
        assert!(rejected.is_err());
        assert_eq!(slots.by_entity[&third.entity].index, 2);
        assert_eq!(slots.in_slot.len(), 3);

        let plan = slots
            .plan(
                vec![
                    BodyEdit::Remove(first.entity),
                    BodyEdit::Capture(fourth.clone()),
                ],
                3,
            )
            .unwrap();
        slots.remove(&plan.remove, &[(2, 0)]);
        slots.add(fourth.clone(), 2);
        assert!(!slots.by_entity.contains_key(&first.entity));
        assert_eq!(slots.in_slot, [third.entity, second.entity, fourth.entity]);
        assert_eq!(slots.by_entity[&third.entity].index, 0);
        assert_eq!(slots.by_entity[&second.entity].index, 1);
        assert_eq!(slots.by_entity[&fourth.entity].index, 2);
    }
}
