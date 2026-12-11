use std::sync::{Arc, Mutex};

use bevy::{
    ecs::{entity::EntityHashMap, system::SystemParam},
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        error_handler::RenderError,
        renderer::{RenderAdapter, RenderDevice, RenderInstance, RenderQueue},
    },
};
use bevy_nexus_shared::timing::GpuStepTimer;
pub use bevy_nexus_shared::timing::NexusGpuStepTiming;
use khal::backend::{GpuBackend, webgpu::WebGpu};
use nexus_rbd3d::{
    dynamics::FrictionModel,
    math::{Pose, Rotation, Vector},
    pipeline::{RbdCapacities, RbdResizePolicy, RbdState, max_collision_pairs},
    rapier::prelude::{Collider, ColliderBuilder, RigidBody, RigidBodyBuilder},
};
use nexus3d::prelude::{
    BuiltInNexusPipeline, NexusCapacities, NexusPipelineMask, NexusState, RbdCoupling,
};

#[path = "physics/audit.rs"]
mod audit;
mod interaction_gpu;

const AUDIT_INTERVAL: u64 = 60;

use crate::{
    WORKGROUP_STORAGE_BYTES,
    fixed_input::{
        self, BodyDescription, ChildCollider, FixedPacket, FixedQueue, NexusCollider,
        NexusColliderShape, NexusEnvironment, NexusInitialVelocity, NexusJoint, NexusJointKind,
        NexusRigidBody, NexusVisual,
    },
    interaction::NexusInteractions,
};

#[cfg(feature = "mpm")]
use crate::particles::{NexusMpmBoundary, NexusMpmSettings, NexusParticleBatch};
#[cfg(feature = "mpm")]
use nexus3d::{
    mpm::solver::{MAX_COLLISION_BODIES, SimulationParams},
    prelude::NexusParticleChunk,
};

#[cfg(feature = "mpm")]
#[path = "physics/particle_draw.rs"]
mod particle_draw;
#[cfg(feature = "mesh")]
#[path = "physics/visual.rs"]
mod visual;

#[cfg(feature = "robots")]
pub(crate) use visual::install_robot_presentation;

/// Configuration for one Nexus simulation with independent RBD environments.
/// Insert before the app starts, either before or after plugin registration.
/// Friction mode is the only field sampled on every fixed tick.
#[derive(Clone, Resource)]
pub struct NexusPhysicsSettings {
    /// Number of independent RBD environments. Defaults to one.
    pub environment_count: u32,
    /// Maximum total authored body count across all environments.
    pub body_capacity: u32,
    /// Maximum authored collider count. Defaults to the body reservation.
    pub collider_capacity: Option<u32>,
    /// Pair reservation per environment. Nexus shares the resulting total across the batch.
    pub collision_pair_capacity: u32,
    /// Requested contact-constraint slots for reduced-coordinate multibodies.
    /// Nexus may increase the slab to satisfy its minimum per-assembly reserve.
    pub multibody_contact_capacity: u32,
    pub solver_colors: u32,
    /// Optional minimum Topo-GC round budget, independent of the color reservation.
    pub solver_coloring_round_floor: Option<u32>,
    pub substeps: u32,
    pub pending_ticks: usize,
    pub gravity: Vec3,
    /// Rigid contact mode for the next fixed packet sealed by the adapter.
    pub friction_model: FrictionModel,
    /// Include GPU-reduced body-origin bounds in each asynchronous observation.
    pub observe_body_bounds: bool,
    /// Audit active contacts skipped by the solve palette in a single environment.
    /// Multi-environment RBD always performs this check.
    pub audit_unsolved_contacts: bool,
    /// Enable Nexus's deterministic GPU scheduling for a fixed backend and input.
    pub deterministic: bool,
    #[cfg(feature = "mpm")]
    pub mpm: Option<NexusMpmSettings>,
}

impl Default for NexusPhysicsSettings {
    fn default() -> Self {
        Self {
            environment_count: 1,
            body_capacity: 128,
            collider_capacity: None,
            collision_pair_capacity: 8_192,
            multibody_contact_capacity: RbdCapacities::default().mb_contact_constraints_capacity,
            solver_colors: 63,
            solver_coloring_round_floor: None,
            substeps: 4,
            pending_ticks: 32,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            friction_model: FrictionModel::Coulomb,
            observe_body_bounds: false,
            audit_unsolved_contacts: false,
            deterministic: false,
            #[cfg(feature = "mpm")]
            mpm: None,
        }
    }
}

/// Current progress for the composable fixed-tick scene.
#[derive(Clone, Debug, Default)]
pub struct NexusPhysicsProgress {
    pub ready: bool,
    /// Actual active environment count after the first fixed tick.
    pub environment_count: u32,
    pub submitted_tick: u64,
    pub active_bodies: usize,
    pub active_colliders: u32,
    pub collision_geometry: crate::CollisionGeometryStats,
    pub additions: u64,
    pub removals: u64,
    pub moved_slots: u64,
    pub shared_device: bool,
    pub deterministic: bool,
    /// Rigid contact mode recorded for the latest submitted tick.
    pub friction_model: Option<FrictionModel>,
    /// Scheduled Topo-GC rounds for the latest tick, if it used rigid contact coloring.
    pub coloring_round_budget: Option<u32>,
    pub impulse_joints: usize,
    pub multibody_joints: usize,
    pub multibodies: usize,
    pub multibody_dofs: usize,
    /// Rigid-only impulse joints. Nexus routes joints touching an articulation separately.
    pub gpu_rigid_impulse_joints: u32,
    pub gpu_multibody_dof_slots_per_batch: u32,
    /// Number of changed robot joint motor targets submitted since startup.
    #[cfg(feature = "robots")]
    pub robot_motor_targets: u64,
    /// Number of robot motor uploads, one per changed environment and tick.
    #[cfg(feature = "robots")]
    pub robot_motor_uploads: u64,
    pub particles: usize,
    pub encode_submit_cpu_ms: f64,
    /// Host elapsed time for the latest submitted tick, including topology work.
    pub last_cpu_step_ms: Option<f64>,
    pub gpu_step: Option<NexusGpuStepTiming>,
    pub mapped_readback_bytes: u64,
    pub latest_observation: Option<NexusPhysicsObservation>,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct NexusObservedPose {
    pub entity: Entity,
    pub environment: NexusEnvironment,
    pub translation: Vec3,
    pub rotation: Quat,
}

/// Demand for reduced-coordinate contact-constraint slots through the observation tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub struct NexusMultibodyContactAudit {
    /// Actual slab capacity after Nexus applies the minimum per-assembly reserve.
    pub capacity: u32,
    /// Largest unclamped demand, including normal and friction slots.
    pub peak_demand: u32,
    pub first_overflow_tick: Option<u64>,
}

/// Audit of skipped active contact constraints across a batch of environments.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct NexusBatchContactAudit {
    /// Largest skipped-contact total across all environments in any observed tick.
    pub peak_unsolved_constraints: u32,
    /// First fixed tick with an active contact outside the solve palette.
    pub first_unsolved_tick: Option<u64>,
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
    /// Present only for worlds with active reduced-coordinate multibodies.
    pub multibody_contacts: Option<NexusMultibodyContactAudit>,
    /// Present for multiple rigid-body environments or opt-in single-world audits.
    pub batch_contacts: Option<NexusBatchContactAudit>,
    /// World-space minimum and maximum body origins, when enabled and nonempty.
    pub body_bounds: Option<(Vec3, Vec3)>,
    /// Selected particle buffer slots and world positions, when enabled.
    pub particle_positions: Vec<(u32, Vec3)>,
    #[cfg(feature = "mpm")]
    pub measured_particles: Vec<crate::NexusParticlePosition>,
    #[cfg(feature = "mpm")]
    pub particle_regions: Vec<crate::NexusParticleRegionSample>,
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
    /// Latest fixed tick submitted on the shared device.
    pub fn submitted_tick(&self) -> u64 {
        self.progress
            .lock()
            .expect("Nexus progress lock")
            .submitted_tick
    }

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
        validate_selection(entities)?;
        let mut selection = self
            .selection
            .lock()
            .expect("Nexus observation selection lock");
        selection.entities = entities.to_vec();
        selection.requested = true;
        Ok(())
    }

    /// Reserve a sample for a future physics tick. Call before that tick has
    /// been claimed by the render world. One exact observation may be queued.
    pub fn observe_at(&self, tick: u64, entities: &[Entity]) -> Result<(), &'static str> {
        validate_selection(entities)?;
        let mut input = self.input.lock().expect("Nexus fixed input lock");
        if input.error.is_some() {
            return Err("Nexus cannot observe a failed world");
        }
        input.exact.request(tick, entities.to_vec())
    }

    fn fail(&self, message: impl Into<String>) {
        let mut input = self.input.lock().expect("Nexus fixed input lock");
        input.error.get_or_insert_with(|| message.into());
    }

    /// Publish a renderer error when the app's own error policy stops the world.
    pub fn report_render_error(&self, error: &RenderError) {
        self.fail(format!("wgpu {:?}: {}", error.ty, error.description));
    }

    fn failed(&self) -> bool {
        self.input
            .lock()
            .expect("Nexus fixed input lock")
            .error
            .is_some()
    }
}

fn validate_selection(entities: &[Entity]) -> Result<(), &'static str> {
    if entities.len() > 4
        || entities
            .iter()
            .enumerate()
            .any(|(index, entity)| entities[..index].contains(entity))
    {
        Err("select at most four distinct body entities")
    } else {
        Ok(())
    }
}

/// Runs composable Nexus rigid bodies with the app's existing Bevy fixed clock.
/// Add after Bevy's render plugins. Configure the existing device with
/// [`crate::nexus_wgpu_settings`].
pub struct NexusPhysicsPlugin;

impl Plugin for NexusPhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NexusPhysicsSettings>()
            .init_resource::<NexusPhysicsStatus>();
        app.sub_app_mut(RenderApp)
            .add_systems(RenderStartup, initialize)
            .add_systems(Render, advance.in_set(RenderSystems::PrepareResources));
        #[cfg(feature = "mesh")]
        visual::install(app);
        #[cfg(feature = "mpm")]
        particle_draw::install(app);
    }

    fn finish(&self, app: &mut App) {
        let settings = app.world().resource::<NexusPhysicsSettings>().clone();
        let status = app.world().resource::<NexusPhysicsStatus>().clone();
        fixed_input::install(app, status.input.clone(), settings.pending_ticks);
        app.sub_app_mut(RenderApp)
            .insert_resource(settings)
            .insert_resource(status);
    }
}

#[derive(Resource)]
struct Runtime {
    backend: GpuBackend,
    pipeline: BuiltInNexusPipeline,
    scene: NexusState,
    capacities: NexusCapacities,
    sealed_topology: bool,
    #[cfg(feature = "robots")]
    robot_motors: crate::robots::RobotMotors,
    #[cfg(feature = "mpm")]
    chunks: EntityHashMap<NexusParticleChunk>,
    #[cfg(feature = "mpm")]
    particle_draw: Option<particle_draw::ParticleDraw>,
    slots: BodySlots,
    next_tick: u64,
    audit: Option<audit::Audit>,
    interactions: Option<interaction_gpu::Interactions>,
    timing: GpuStepTimer,
    last_sampled_tick: Option<u64>,
    #[cfg(feature = "mesh")]
    changed_visual_slots: Vec<u32>,
    #[cfg(feature = "mesh")]
    retired_visual_entities: Vec<Entity>,
}

#[derive(Default)]
struct BodySlots {
    by_entity: EntityHashMap<Slot>,
    in_slot: Arc<Vec<Entity>>,
}

struct Slot {
    index: u32,
    environment: NexusEnvironment,
    created_tick: u64,
    body: NexusRigidBody,
    collider: Option<NexusCollider>,
    child_colliders: Vec<ChildCollider>,
    visual: Option<NexusVisual>,
    scale: Vec3,
    velocity: NexusInitialVelocity,
    #[cfg(feature = "mpm")]
    boundary: Option<NexusMpmBoundary>,
}

#[derive(SystemParam)]
struct RuntimeSettings<'w> {
    physics: Res<'w, NexusPhysicsSettings>,
    interactions: Option<Res<'w, NexusInteractions>>,
}

fn initialize(
    mut commands: Commands,
    instance: Res<RenderInstance>,
    adapter: Res<RenderAdapter>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    configuration: RuntimeSettings,
    status: Res<NexusPhysicsStatus>,
) {
    let RuntimeSettings {
        physics: settings,
        interactions,
    } = configuration;
    if settings.body_capacity == 0
        || settings.collision_pair_capacity == 0
        || !(1..=63).contains(&settings.solver_colors)
        || settings.substeps == 0
        || settings.pending_ticks == 0
    {
        status.fail("Nexus requires positive capacities and substeps, with 1 to 63 solver colors");
        return;
    }
    if settings.environment_count == 0
        || settings.environment_count > settings.body_capacity
        || settings
            .collision_pair_capacity
            .checked_mul(settings.environment_count)
            .is_none()
    {
        status.fail("Nexus requires positive environment count, body slots for every environment and a representable total pair reservation");
        return;
    }
    #[cfg(feature = "mpm")]
    if settings.environment_count > 1 && settings.mpm.is_some() {
        status.fail("Nexus MPM requires a single environment");
        return;
    }
    if !settings.gravity.is_finite() {
        status.fail("Nexus gravity must be finite");
        return;
    }
    let raw = device.wgpu_device();
    if settings.environment_count > raw.limits().max_compute_workgroups_per_dimension {
        status.fail("Nexus environment count exceeds the Bevy device's compute dispatch limit");
        return;
    }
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
    let requested_pairs = settings.collision_pair_capacity * settings.environment_count;
    let supported_pairs = max_collision_pairs(&backend);
    if requested_pairs > supported_pairs {
        status.fail(format!(
            "Nexus requires {requested_pairs} collision-pair slots, but the shared device supports {supported_pairs}"
        ));
        return;
    }
    let mut pipeline = BuiltInNexusPipeline::default();
    if let Err(error) = pipeline.preload_pipelines(&backend, NexusPipelineMask::RBD) {
        status.fail(format!("Nexus pipeline initialization: {error}"));
        return;
    }
    let capacities = NexusCapacities {
        rbd: RbdCapacities {
            body_capacity: settings.body_capacity,
            collisions_capacity: settings.collision_pair_capacity,
            collisions_resize_policy: RbdResizePolicy::Fixed,
            mb_contact_constraints_capacity: settings.multibody_contact_capacity,
            solver_colors: settings.solver_colors,
            solver_coloring_round_floor: settings.solver_coloring_round_floor,
            solver_colors_resize_policy: RbdResizePolicy::Fixed,
            scheduling_feedback: cfg!(target_arch = "wasm32"),
            ..Default::default()
        },
        #[cfg(feature = "mpm")]
        mpm: default(),
    };
    #[cfg(feature = "mpm")]
    let capacities = if let Some(mpm) = &settings.mpm {
        if mpm.particle_capacity == 0
            || mpm.grid_capacity == 0
            || mpm.substeps == 0
            || !mpm.gravity.is_finite()
            || !mpm.cell_width.is_finite()
            || mpm.cell_width <= 0.0
        {
            status.fail("Nexus MPM settings require finite gravity and positive capacities, substeps and cell width");
            return;
        }
        if mpm
            .particle_measurements
            .as_ref()
            .is_some_and(|config| !config.validate(mpm.particle_capacity))
        {
            status.fail(
                "Nexus particle measurements require at most 16 valid slots and 4 valid regions",
            );
            return;
        }
        capacities
            .mpm_particles(mpm.particle_capacity)
            .mpm_grid_size(mpm.grid_capacity)
    } else {
        capacities
    };
    let timing = GpuStepTimer::new(&backend);
    let initial_timing = timing.unavailable();
    commands.insert_resource(Runtime {
        backend,
        pipeline,
        scene: NexusState::new(capacities),
        capacities,
        sealed_topology: false,
        #[cfg(feature = "robots")]
        robot_motors: Default::default(),
        #[cfg(feature = "mpm")]
        chunks: EntityHashMap::default(),
        #[cfg(feature = "mpm")]
        particle_draw: None,
        slots: BodySlots::default(),
        next_tick: 1,
        audit: None,
        interactions: interactions
            .map(|resource| interaction_gpu::Interactions::new((*resource).clone())),
        timing,
        last_sampled_tick: None,
        #[cfg(feature = "mesh")]
        changed_visual_slots: Vec::new(),
        #[cfg(feature = "mesh")]
        retired_visual_entities: Vec::new(),
    });
    let mut progress = status.progress.lock().expect("Nexus progress lock");
    progress.shared_device = true;
    progress.deterministic = settings.deterministic;
    progress.gpu_step = initial_timing;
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
    let previous_tick = runtime.next_tick - 1;
    if previous_tick != 0 {
        let runtime = &mut *runtime;
        if let Some(interactions) = &mut runtime.interactions {
            interactions.pick(
                device,
                &queue,
                runtime.scene.rbd.as_ref(),
                &runtime.slots,
                previous_tick,
            );
        }
    }
    if previous_tick != 0
        && let Err(error) = runtime.request_sample(device, &queue, &status, previous_tick)
    {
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
            if !input.exact.claim_step(runtime.next_tick) {
                break;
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
    fn plan(
        &self,
        captures: Vec<BodyDescription>,
        removals: &[Entity],
        capacity: u32,
    ) -> Result<Edits, String> {
        let mut plan = Edits {
            remove: removals
                .iter()
                .filter_map(|&entity| self.by_entity.get(&entity).map(|slot| (entity, slot.index)))
                .collect(),
            ..Edits::default()
        };
        for body in captures {
            let Some(existing) = self.by_entity.get(&body.entity) else {
                plan.append.push(body);
                continue;
            };
            let physical_changed = existing.body != body.body
                || existing.environment != body.environment()
                || existing.collider != body.collider
                || existing.child_colliders != body.child_colliders
                || existing.velocity != body.velocity
                || body.parented;
            #[cfg(feature = "mpm")]
            let physical_changed = physical_changed || existing.boundary != body.boundary;
            if physical_changed {
                return Err(format!(
                    "live body or collider edit is unsupported for {}",
                    body.entity
                ));
            }
            if existing.visual != body.visual || existing.scale != body.initial_pose.scale {
                plan.visuals
                    .push((body.entity, body.visual, body.initial_pose.scale));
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
        let slots = Arc::make_mut(&mut self.in_slot);
        for &(from, to) in remaps {
            let survivor = slots[from as usize];
            slots[to as usize] = survivor;
            self.by_entity
                .get_mut(&survivor)
                .expect("live survivor")
                .index = to;
        }
        slots.truncate(slots.len() - removed.len());
    }

    fn add(&mut self, body: BodyDescription, index: u32, created_tick: u64) {
        debug_assert_eq!(self.in_slot.len(), index as usize);
        Arc::make_mut(&mut self.in_slot).push(body.entity);
        self.by_entity.insert(
            body.entity,
            Slot {
                index,
                environment: body.environment(),
                created_tick,
                body: body.body,
                collider: body.collider,
                child_colliders: body.child_colliders,
                visual: body.visual,
                scale: body.initial_pose.scale,
                velocity: body.velocity,
                #[cfg(feature = "mpm")]
                boundary: body.boundary,
            },
        );
    }
}

impl Runtime {
    fn step(
        &mut self,
        tick: u64,
        seconds: f32,
        substeps: u32,
        friction_model: FrictionModel,
    ) -> Result<(), String> {
        #[cfg(feature = "mpm")]
        let has_mpm = self.scene.mpm.is_some();
        #[cfg(not(feature = "mpm"))]
        let has_mpm = false;
        if self.slots.in_slot.is_empty() && !has_mpm {
            return Ok(());
        }
        let rbd = self.scene.rbd.as_mut().expect("Nexus rigid-body state");
        rbd.set_timestep(&self.backend, seconds, substeps);
        if rbd.friction_model() != friction_model {
            rbd.set_friction_model(&self.backend, friction_model);
            // Coupled steps call finalize_now, which reapplies this model.
            self.scene.set_rbd_friction_model(friction_model);
        }
        let timestamps = self.timing.begin(tick);
        let timed = timestamps.is_some();
        if has_mpm {
            #[cfg(feature = "mpm")]
            if let Some(mpm) = &mut self.scene.mpm {
                mpm.base_dt = seconds;
            }
            self.pipeline
                .simulate_step(&self.backend, &mut self.scene, timestamps)
                .map_err(|error| error.to_string())?;
        } else {
            let pipeline = self
                .pipeline
                .rbd_pipeline
                .as_mut()
                .expect("Nexus RBD pipeline");
            let rbd = self.scene.rbd.as_mut().expect("Nexus rigid-body state");
            self.scene.run_stats = pipeline
                .step(&self.backend, rbd, timestamps)
                .map_err(|error| error.to_string())?;
            #[cfg(target_arch = "wasm32")]
            pipeline
                .auto_resize_buffers(&self.backend, rbd)
                .map_err(|error| error.to_string())?;
            if timed {
                self.timing.request_read(&self.backend);
            }
        }
        Ok(())
    }

    #[cfg(feature = "mpm")]
    fn validate_particle_batches(
        &self,
        batches: &[NexusParticleBatch],
        settings: Option<&NexusMpmSettings>,
    ) -> Result<(), String> {
        if batches.is_empty() {
            return Ok(());
        }
        let settings = settings.ok_or("particle emission requires NexusPhysicsSettings::mpm")?;
        let active = self
            .scene
            .mpm
            .as_ref()
            .map_or(0, |state| state.particles.len());
        let count = batches
            .iter()
            .map(|batch| batch.particles.len())
            .sum::<usize>();
        if active + count > settings.particle_capacity as usize {
            return Err(format!(
                "particle reservation exceeded ({} particles, capacity {})",
                active + count,
                settings.particle_capacity
            ));
        }
        for batch in batches {
            if batch.particles.iter().any(|particle| {
                let state = particle.dynamics;
                !particle.position.is_finite()
                    || !state.velocity.is_finite()
                    || !state.init_radius.is_finite()
                    || state.init_radius <= 0.0
                    || !state.mass.is_finite()
                    || state.mass <= 0.0
            }) {
                return Err(format!(
                    "invalid particle data for emitter {}",
                    batch.emitter
                ));
            }
        }
        Ok(())
    }

    #[cfg(feature = "mpm")]
    fn add_particle_batches(
        &mut self,
        batches: Vec<NexusParticleBatch>,
        settings: Option<&NexusMpmSettings>,
        seconds: f32,
    ) -> Result<(), String> {
        if batches.iter().all(|batch| batch.particles.is_empty()) {
            return Ok(());
        }
        if self.scene.mpm.is_none() {
            let settings = settings.expect("particle batch was preflighted");
            self.scene
                .set_mpm_params(
                    &self.backend,
                    SimulationParams {
                        gravity: Vector::from_array(settings.gravity.to_array()),
                        dt: seconds,
                    },
                    settings.cell_width,
                )
                .map_err(|error| error.to_string())?;
            self.scene.set_mpm_substeps(settings.substeps);
        }
        for batch in batches
            .into_iter()
            .filter(|batch| !batch.particles.is_empty())
        {
            if let Some(&chunk) = self.chunks.get(&batch.emitter) {
                self.scene
                    .extend_chunk(&self.backend, chunk, batch.particles)
                    .map_err(|error| error.to_string())?;
            } else {
                let chunk = self
                    .scene
                    .add_particles(&self.backend, batch.particles)
                    .map_err(|error| error.to_string())?;
                self.chunks.insert(batch.emitter, chunk);
            }
        }
        Ok(())
    }

    fn begin_world(
        &mut self,
        settings: &NexusPhysicsSettings,
        device: &wgpu::Device,
        bodies: &[BodyDescription],
        sealed: bool,
        packet: &FixedPacket,
        seconds: f32,
    ) -> Result<(), String> {
        validate_environment_topology(bodies, &packet.joints, settings.environment_count)?;
        self.sealed_topology = sealed;
        if self.sealed_topology {
            let prepared = bodies
                .iter()
                .map(|desc| {
                    #[cfg(feature = "robots")]
                    if let Some(imported) = packet.robot.bodies.get(&desc.entity) {
                        return prepare_body_colliders(desc, imported.build_body(desc)?);
                    }
                    prepare_sealed_body(desc)
                })
                .collect::<Result<Vec<_>, _>>()?;
            for _ in 1..settings.environment_count {
                self.scene.add_environment();
            }
            self.scene.set_rbd_timestep(seconds, settings.substeps);
            let mut handles = EntityHashMap::default();
            for (description, prepared) in bodies.iter().zip(prepared) {
                let env = description.environment().0 as usize;
                let handle = self
                    .scene
                    .insert_body_in(env, prepared.body, description.coupling());
                for collider in prepared.colliders {
                    self.scene.insert_collider_in(env, collider, Some(handle));
                }
                handles.insert(description.entity, (env, handle));
            }
            #[cfg(feature = "robots")]
            let mut robot_joints = Vec::with_capacity(packet.robot.joints.len());
            for &(entity, joint) in &packet.joints {
                let Some(joint) = joint else { continue };
                let (env, parent) = handles[&joint.parent];
                let (_, child) = handles[&joint.child];
                match joint.kind {
                    NexusJointKind::Impulse => {
                        self.scene
                            .insert_impulse_joint_in(env, parent, child, joint.data);
                    }
                    NexusJointKind::Multibody => {
                        #[cfg_attr(not(feature = "robots"), allow(unused_variables))]
                        let handle = self
                            .scene
                            .insert_multibody_joint_in(env, parent, child, joint.data)
                            .ok_or_else(|| {
                                format!("joint {entity} cannot be added to the multibody topology")
                            })?;
                        #[cfg(feature = "robots")]
                        if let Some(imported) = packet.robot.joints.get(&entity) {
                            robot_joints.push((env, child, handle, *imported));
                            self.robot_motors.bind(entity, env, handle);
                        }
                    }
                }
            }
            #[cfg(feature = "robots")]
            crate::robots::restore_joint_state(&mut self.scene, &robot_joints)?;
            self.scene
                .finalize_now(&self.backend)
                .map_err(|error| error.to_string())?;
            let expected_colliders = bodies
                .iter()
                .map(BodyDescription::collider_count)
                .sum::<usize>();
            let state = self.scene.rbd.as_ref().expect("sealed RBD");
            let active_colliders = (state.num_active_colliders() * state.num_batches()) as usize;
            if active_colliders != expected_colliders {
                return Err(format!(
                    "Nexus collider allocation mismatch: authored {expected_colliders}, GPU {active_colliders}",
                ));
            }
            let mut ordered = Vec::with_capacity(bodies.len());
            for body in bodies {
                let (env, handle) = handles[&body.entity];
                let index = self
                    .scene
                    .rigid_body_gpu_index(env, handle)
                    .ok_or_else(|| {
                        format!("Nexus did not allocate a GPU slot for {}", body.entity)
                    })?;
                ordered.push((index, body.clone()));
            }
            ordered.sort_unstable_by_key(|(index, _)| *index);
            if ordered
                .iter()
                .enumerate()
                .any(|(expected, (slot, _))| expected != *slot as usize)
            {
                return Err("Nexus did not allocate a contiguous active rigid-body prefix".into());
            }
            for (index, body) in ordered {
                self.slots.add(body, index, 1);
                #[cfg(feature = "mesh")]
                self.changed_visual_slots.push(index);
            }
        } else {
            self.scene.rbd = Some(RbdState::empty(&self.backend, self.capacities.rbd));
        }
        let state = self
            .scene
            .rbd
            .as_mut()
            .expect("Nexus rigid-body state initialized");
        let requested_pairs = settings.collision_pair_capacity * settings.environment_count;
        if state.collision_pairs_capacity() < requested_pairs {
            return Err(format!(
                "Nexus device supports {} collision-pair slots, requested {}",
                state.collision_pairs_capacity(),
                requested_pairs,
            ));
        }
        state.set_gravity(&self.backend, settings.gravity.to_array());
        self.scene
            .set_deterministic(&self.backend, settings.deterministic);
        self.audit = Some(audit::Audit::new(
            device,
            self.scene.rbd.as_ref().expect("Nexus rigid-body state"),
            settings,
        )?);
        Ok(())
    }

    fn apply(
        &mut self,
        mut packet: FixedPacket,
        settings: &NexusPhysicsSettings,
        status: &NexusPhysicsStatus,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), String> {
        let started = web_time::Instant::now();
        if packet.tick != self.next_tick {
            return Err(format!("expected input for tick {}", self.next_tick));
        }
        let plan = self.slots.plan(
            std::mem::take(&mut packet.captures),
            &packet.removals,
            settings.body_capacity,
        )?;
        for body in &plan.append {
            if body.environment().0 >= settings.environment_count {
                return Err(format!(
                    "Nexus body {} belongs to absent environment {}",
                    body.entity,
                    body.environment().0
                ));
            }
        }
        let wants_sealed_layout = !packet.joints.is_empty()
            || plan.append.iter().any(|body| {
                body.environment.is_some()
                    || body.is_coupled()
                    || body.has_collider_children()
                    || body.has_shared_geometry()
            });
        #[cfg(feature = "robots")]
        let wants_sealed_layout = wants_sealed_layout || !packet.robot.bodies.is_empty();
        if packet.tick != 1
            && (wants_sealed_layout
                || (self.sealed_topology && (!plan.append.is_empty() || !plan.remove.is_empty())))
        {
            return Err(
                "live rigid-body topology edits are unsupported with explicit environments, joints, compound colliders, shared geometry or MPM boundaries".into(),
            );
        }
        let sealed = settings.environment_count > 1 || self.sealed_topology || wants_sealed_layout;
        if packet.tick == 1 || !plan.append.is_empty() || !plan.remove.is_empty() {
            let collider_count = self.slots.in_slot.len() - plan.remove.len()
                + plan
                    .append
                    .iter()
                    .map(BodyDescription::collider_count)
                    .sum::<usize>();
            let capacity = settings.collider_capacity.unwrap_or(settings.body_capacity) as usize;
            if collider_count > capacity {
                return Err(format!(
                    "collider reservation exceeded ({collider_count} colliders, capacity {capacity})"
                ));
            }
        }
        let pairs = if sealed {
            Vec::new()
        } else {
            plan.append
                .iter()
                .map(prepare_free_body)
                .collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(feature = "mpm")]
        {
            if plan.append.iter().filter(|body| body.is_coupled()).count() > MAX_COLLISION_BODIES {
                return Err(format!(
                    "MPM supports up to {MAX_COLLISION_BODIES} coupled boundary colliders"
                ));
            }
            if settings.mpm.is_none() && plan.append.iter().any(BodyDescription::is_coupled) {
                return Err("MPM boundaries require NexusPhysicsSettings::mpm".into());
            }
            self.validate_particle_batches(&packet.particles, settings.mpm.as_ref())?;
        }
        let seconds = packet.duration.as_secs_f32();
        if packet.tick == 1 {
            self.scene.set_rbd_friction_model(packet.friction_model);
            self.begin_world(settings, device, &plan.append, sealed, &packet, seconds)?;
        }

        #[cfg(feature = "robots")]
        let (motor_targets, motor_uploads) =
            self.robot_motors
                .apply(&self.backend, &mut self.scene, &packet.motor_targets)?;

        let mut moves = 0;
        if !plan.remove.is_empty() {
            #[cfg(feature = "mesh")]
            let previous_count = self.slots.in_slot.len() as u32;
            let indices: Vec<_> = plan.remove.iter().map(|&(_, index)| index).collect();
            let remaps = self
                .scene
                .rbd
                .as_mut()
                .expect("Nexus rigid-body state")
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
        if !pairs.is_empty() && !self.sealed_topology {
            let slots = self
                .scene
                .rbd
                .as_mut()
                .expect("Nexus rigid-body state")
                .append_bodies_with_local_poses(&self.backend, &pairs)
                .map_err(|error| error.to_string())?;
            for (body, index) in plan.append.into_iter().zip(slots) {
                self.slots.add(body, index, packet.tick);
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
        #[cfg(feature = "mpm")]
        self.add_particle_batches(packet.particles, settings.mpm.as_ref(), seconds)?;
        #[cfg(feature = "mpm")]
        if let Some(interactions) = &mut self.interactions {
            interactions.point_tool(
                &self.backend,
                self.scene.mpm.as_mut(),
                packet.tick,
                seconds,
                settings.mpm.as_ref().map_or(1, |mpm| mpm.substeps),
                packet.tool,
            )?;
        }
        let restore = self.interactions.as_mut().and_then(|interactions| {
            interactions.spring(
                device,
                queue,
                self.scene.rbd.as_ref(),
                &self.slots,
                (packet.tick, seconds),
                packet.spring,
            )
        });
        let stepped = self.step(
            packet.tick,
            seconds,
            settings.substeps,
            packet.friction_model,
        );
        if let Some(wrench) = restore {
            wrench.restore(device, queue);
        }
        stepped?;
        self.audit.as_ref().expect("Nexus tick audit").record(
            device,
            queue,
            self.slots.in_slot.is_empty(),
            self.scene
                .rbd
                .as_ref()
                .expect("Nexus rigid-body state")
                .rb_contacts_inert(),
        );

        let mut progress = status.progress.lock().expect("Nexus progress lock");
        progress.submitted_tick = packet.tick;
        progress.friction_model = Some(packet.friction_model);
        progress.coloring_round_budget = if self.slots.in_slot.is_empty() {
            None
        } else {
            self.scene.run_stats.coloring_round_budget
        };
        progress.active_bodies = self.slots.in_slot.len();
        #[cfg(feature = "robots")]
        {
            progress.robot_motor_targets += motor_targets;
            progress.robot_motor_uploads += motor_uploads;
        }
        let gpu = self.scene.rbd.as_ref().expect("active RBD");
        progress.environment_count = gpu.num_batches();
        progress.active_colliders = gpu.num_active_colliders() * gpu.num_batches();
        progress.additions += if packet.tick == 1 && self.sealed_topology {
            progress.active_bodies as u64
        } else {
            pairs.len() as u64
        };
        if packet.tick == 1 && self.sealed_topology {
            let counts = self.scene.counts();
            progress.impulse_joints = counts.impulse_joints;
            progress.collision_geometry = gpu.collision_geometry();
            progress.multibodies = counts.multibodies;
            progress.multibody_dofs = counts.multibody_dofs;
            progress.multibody_joints = self
                .scene
                .rbd_world(0)
                .multibody_joints
                .multibodies()
                .map(|body| body.links().count().saturating_sub(1))
                .sum();
            progress.gpu_rigid_impulse_joints =
                gpu.joints().num_active_joints() * gpu.num_batches();
            progress.gpu_multibody_dof_slots_per_batch = gpu.multibodies().dofs_per_batch();
        }
        #[cfg(feature = "mpm")]
        {
            progress.particles = self.scene.mpm.as_ref().map_or(0, |mpm| mpm.particles.len());
        }
        progress.removals += plan.remove.len() as u64;
        progress.moved_slots += moves;
        let cpu_ms = started.elapsed().as_secs_f64() * 1_000.0;
        progress.encode_submit_cpu_ms += cpu_ms;
        progress.last_cpu_step_ms = Some(cpu_ms);
        self.next_tick += 1;
        Ok(())
    }

    fn collect(&mut self, status: &NexusPhysicsStatus) -> Result<(), String> {
        let mut progress = status.progress.lock().expect("Nexus progress lock");
        if let Some(sample) = self.timing.collect(&self.backend) {
            progress.gpu_step = Some(sample);
        }
        let sample = self
            .audit
            .as_mut()
            .map(|audit| audit.poll(&self.slots))
            .transpose()?
            .flatten();
        if let Some(observation) = sample {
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
        let Some(audit) = self.audit.as_mut() else {
            return Ok(());
        };
        if audit.busy() {
            return Ok(());
        }
        let exact = status
            .input
            .lock()
            .expect("Nexus fixed input lock")
            .exact
            .take_due(tick, false);
        let (selected, measure_particles) = if let Some(selection) = exact {
            (selection, true)
        } else {
            let mut selection = status
                .selection
                .lock()
                .expect("Nexus observation selection lock");
            let requested = std::mem::take(&mut selection.requested);
            if !requested
                && (self.last_sampled_tick == Some(tick)
                    || !(tick == 1 || tick.is_multiple_of(AUDIT_INTERVAL)))
            {
                return Ok(());
            }
            (selection.entities.clone(), requested)
        };
        audit.sample(
            device,
            queue,
            &self.scene,
            &self.slots,
            tick,
            (&selected, measure_particles),
        )?;
        self.last_sampled_tick = Some(tick);
        Ok(())
    }
}

impl BodyDescription {
    fn is_coupled(&self) -> bool {
        #[cfg(feature = "mpm")]
        return self.boundary.is_some();
        #[cfg(not(feature = "mpm"))]
        false
    }

    fn coupling(&self) -> RbdCoupling {
        #[cfg(feature = "mpm")]
        if let Some(boundary) = self.boundary.and_then(NexusMpmBoundary::condition) {
            return RbdCoupling::MpmOneWay(boundary);
        }
        RbdCoupling::None
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EnvironmentTopology {
    bodies: usize,
    colliders: usize,
    impulse_joints: usize,
}

fn validate_environment_topology(
    bodies: &[BodyDescription],
    joints: &[(Entity, Option<NexusJoint>)],
    count: u32,
) -> Result<(), String> {
    let mut topology = vec![EnvironmentTopology::default(); count as usize];
    for body in bodies {
        let env = topology
            .get_mut(body.environment().0 as usize)
            .ok_or_else(|| {
                format!(
                    "Nexus body {} belongs to absent environment {}",
                    body.entity,
                    body.environment().0
                )
            })?;
        env.bodies += 1;
        env.colliders += body.collider_count();
    }
    if !joints.is_empty() {
        let environments: EntityHashMap<_> = bodies
            .iter()
            .map(|body| (body.entity, body.environment().0))
            .collect();
        for &(entity, joint) in joints {
            let Some(joint) = joint else { continue };
            validate_joint_descriptor(&joint.data)
                .map_err(|error| format!("unsupported Nexus joint {entity}: {error}"))?;
            let (&parent_env, &child_env) = environments
                .get(&joint.parent)
                .zip(environments.get(&joint.child))
                .filter(|_| joint.parent != joint.child)
                .ok_or_else(|| {
                    format!("joint {entity} must connect two distinct authored bodies")
                })?;
            if parent_env != child_env {
                return Err(format!(
                    "joint {entity} connects Nexus environments {parent_env} and {child_env}"
                ));
            }
            if joint.kind == NexusJointKind::Impulse {
                topology[parent_env as usize].impulse_joints += 1;
            } else if count > 1 {
                return Err(format!(
                    "reduced-coordinate joint {entity} requires one Nexus environment"
                ));
            }
        }
    }
    if count > 1 {
        let first = topology[0];
        if first.bodies == 0 || first.colliders == 0 {
            return Err("batched Nexus environment zero requires bodies and colliders".into());
        }
        if let Some((env, actual)) = topology
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, env)| **env != first)
        {
            return Err(format!(
                "batched Nexus environment {env} must match environment zero: {actual:?} versus {first:?}"
            ));
        }
    }
    Ok(())
}

fn validate_joint_descriptor(joint: &crate::GenericJoint) -> Result<(), &'static str> {
    if !joint.is_enabled() {
        return Err("disabled joints are unsupported");
    }
    if !joint.contacts_enabled() {
        return Err("joint contact suppression is unsupported");
    }
    if joint.softness != crate::GenericJoint::default().softness {
        return Err("custom joint softness is unsupported");
    }
    Ok(())
}

fn build_rigid_body(desc: &BodyDescription) -> Result<RigidBody, String> {
    if desc.parented {
        return Err(format!(
            "Nexus body {} must have a root world transform",
            desc.entity
        ));
    }
    let pose = desc.initial_pose;
    if !pose.translation.is_finite()
        || !pose.rotation.is_normalized()
        || !desc.velocity.linear.is_finite()
        || !desc.velocity.angular.is_finite()
    {
        return Err(format!(
            "invalid initial rigid-body pose or velocity for {}",
            desc.entity
        ));
    }
    #[cfg(feature = "mpm")]
    if let Some(boundary) = desc.boundary
        && (desc.body == NexusRigidBody::Dynamic
            || desc.collider.is_none()
            || desc.has_collider_children()
            || boundary.condition().is_none())
    {
        return Err(format!(
            "MPM boundary {} requires a fixed or velocity-driven body, one inline collider and valid boundary mode",
            desc.entity
        ));
    }
    if desc.body == NexusRigidBody::KinematicVelocity && !desc.is_coupled() {
        return Err(format!(
            "Nexus velocity-driven body {} needs a one-way MPM boundary",
            desc.entity
        ));
    }
    let has_mass = desc.collider.iter().any(|collider| collider.density > 0.0)
        || desc
            .child_colliders
            .iter()
            .any(|child| child.collider.density > 0.0);
    if desc.body == NexusRigidBody::Dynamic && !has_mass {
        return Err(format!(
            "dynamic body {} requires at least one collider with positive density",
            desc.entity
        ));
    }
    let body = match desc.body {
        NexusRigidBody::Fixed => RigidBodyBuilder::fixed(),
        NexusRigidBody::Dynamic => RigidBodyBuilder::dynamic(),
        NexusRigidBody::KinematicVelocity => RigidBodyBuilder::kinematic_velocity_based(),
    };
    Ok(body
        .pose(Pose::from_parts(
            Vector::from_array(pose.translation.to_array()),
            Rotation::from_array(pose.rotation.to_array()),
        ))
        .linvel(Vector::from_array(desc.velocity.linear.to_array()))
        .angvel(Vector::from_array(desc.velocity.angular.to_array()))
        .build())
}

fn build_collider(
    entity: Entity,
    material: &NexusCollider,
    body: NexusRigidBody,
) -> Result<(Collider, Pose), String> {
    if !material.density.is_finite()
        || material.density < 0.0
        || !material.friction.is_finite()
        || material.friction < 0.0
        || !(0.0..=1.0).contains(&material.restitution)
        || !material.local_translation.is_finite()
        || !material.local_rotation.is_normalized()
    {
        return Err(format!(
            "invalid collider local pose or material for {entity}"
        ));
    }
    let capsule = |half_height: f32, radius: f32| {
        half_height.is_finite() && half_height > 0.0 && radius.is_finite() && radius > 0.0
    };
    let collider = match &material.shape {
        NexusColliderShape::Ball { radius } if radius.is_finite() && *radius > 0.0 => {
            ColliderBuilder::ball(*radius)
        }
        NexusColliderShape::Cuboid { half_extents }
            if half_extents.is_finite() && half_extents.min_element() > 0.0 =>
        {
            ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
        }
        NexusColliderShape::CapsuleY {
            half_height,
            radius,
        } if capsule(*half_height, *radius) => ColliderBuilder::capsule_y(*half_height, *radius),
        NexusColliderShape::CapsuleZ {
            half_height,
            radius,
        } if capsule(*half_height, *radius) => ColliderBuilder::capsule_z(*half_height, *radius),
        NexusColliderShape::Shared(geometry) => {
            if geometry.requires_fixed_body() && body != NexusRigidBody::Fixed {
                return Err(format!(
                    "Nexus trimesh collider {entity} requires a fixed body"
                ));
            }
            ColliderBuilder::new(geometry.shape().clone())
        }
        _ => return Err(format!("invalid collider dimensions for {entity}")),
    };
    Ok((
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

fn prepare_free_body(desc: &BodyDescription) -> Result<(RigidBody, Collider, Pose), String> {
    let body = build_rigid_body(desc)?;
    let (collider, local_pose) = build_collider(
        desc.entity,
        desc.collider
            .as_ref()
            .expect("free body has one inline collider"),
        desc.body,
    )?;
    Ok((body, collider, local_pose))
}

struct PreparedSealedBody {
    body: RigidBody,
    colliders: Vec<Collider>,
}

fn prepare_sealed_body(desc: &BodyDescription) -> Result<PreparedSealedBody, String> {
    prepare_body_colliders(desc, build_rigid_body(desc)?)
}

fn prepare_body_colliders(
    desc: &BodyDescription,
    body: RigidBody,
) -> Result<PreparedSealedBody, String> {
    let mut colliders = Vec::with_capacity(desc.collider_count());
    if let Some(material) = &desc.collider {
        let (mut collider, pose) = build_collider(desc.entity, material, desc.body)?;
        collider.set_position(pose);
        colliders.push(collider);
    }
    for child in &desc.child_colliders {
        let local = child.local_pose;
        if local.scale != Vec3::ONE
            || !local.translation.is_finite()
            || !local.rotation.is_normalized()
        {
            return Err(format!(
                "collider child {} requires a finite rigid local Transform with unit scale",
                child.entity
            ));
        }
        let child_pose = Pose::from_parts(
            Vector::from_array(local.translation.to_array()),
            Rotation::from_array(local.rotation.to_array()),
        );
        let (mut collider, shape_pose) = build_collider(child.entity, &child.collider, desc.body)?;
        collider.set_position(child_pose * shape_pose);
        colliders.push(collider);
    }
    Ok(PreparedSealedBody { body, colliders })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn rejects_unsupported_pair_reservation_before_creating_runtime() {
        use bevy::render::{renderer::initialize_renderer, settings::RenderResources};

        let RenderResources(device, queue, _, adapter, instance, ..) = bevy::tasks::block_on(
            initialize_renderer(wgpu::Backends::PRIMARY, None, &crate::nexus_wgpu_settings()),
        );
        let backend = GpuBackend::WebGpu(WebGpu::from_device(
            (*instance).clone(),
            (*adapter).clone(),
            device.wgpu_device().clone(),
            (*queue).clone(),
        ));
        let supported = max_collision_pairs(&backend);
        let settings = NexusPhysicsSettings {
            environment_count: 2,
            collision_pair_capacity: supported / 2 + 1,
            ..default()
        };
        let requested = settings.collision_pair_capacity * settings.environment_count;
        let status = NexusPhysicsStatus::default();
        let mut world = World::new();
        world.insert_resource(device);
        world.insert_resource(queue);
        world.insert_resource(instance);
        world.insert_resource(adapter);
        world.insert_resource(settings);
        world.insert_resource(status.clone());
        world.run_system_cached(initialize).unwrap();
        assert!(!world.contains_resource::<Runtime>());
        assert_eq!(status.progress().error.as_deref(), Some(format!(
            "Nexus requires {requested} collision-pair slots, but the shared device supports {supported}"
        ).as_str()));
    }

    #[test]
    fn settings_snapshot_accepts_configuration_after_plugin_registration() {
        for early in [false, true] {
            let mut app = App::new();
            app.insert_sub_app(RenderApp, bevy::app::SubApp::new());
            let settings = NexusPhysicsSettings {
                body_capacity: 20,
                pending_ticks: 5,
                deterministic: true,
                ..default()
            };
            if early {
                app.insert_resource(settings.clone());
            }
            app.add_plugins(NexusPhysicsPlugin);
            if !early {
                app.insert_resource(settings);
            }
            app.finish();
            let selected = app
                .sub_app(RenderApp)
                .world()
                .resource::<NexusPhysicsSettings>();
            assert_eq!(selected.body_capacity, 20);
            assert_eq!(selected.pending_ticks, 5);
            assert!(selected.deterministic);
        }
    }

    #[test]
    fn accepts_default_joint_behavior_and_rejects_unsupported_solver_options() {
        let supported = crate::FixedJointBuilder::new().build().data;
        assert_eq!(validate_joint_descriptor(&supported), Ok(()));
        let mut disabled = supported;
        disabled.set_enabled(false);
        assert_eq!(
            validate_joint_descriptor(&disabled),
            Err("disabled joints are unsupported")
        );
        let mut suppresses_contacts = supported;
        suppresses_contacts.set_contacts_enabled(false);
        assert_eq!(
            validate_joint_descriptor(&suppresses_contacts),
            Err("joint contact suppression is unsupported")
        );
        let mut custom_softness = supported;
        custom_softness.softness.natural_frequency *= 2.0;
        assert_eq!(
            validate_joint_descriptor(&custom_softness),
            Err("custom joint softness is unsupported")
        );
    }

    fn description(world: &mut World) -> BodyDescription {
        BodyDescription {
            entity: world.spawn_empty().id(),
            environment: None,
            body: NexusRigidBody::Dynamic,
            collider: Some(NexusCollider::ball(0.5)),
            child_colliders: Vec::new(),
            initial_pose: Transform::IDENTITY,
            visual: None,
            velocity: NexusInitialVelocity::default(),
            parented: false,
            #[cfg(feature = "mpm")]
            boundary: None,
        }
    }

    #[test]
    fn batched_preflight_requires_equal_populations_and_local_joint_endpoints() {
        let mut world = World::new();
        let mut bodies = std::array::from_fn::<_, 4, _>(|_| description(&mut world));
        for body in &mut bodies[2..] {
            body.environment = Some(NexusEnvironment(1));
        }
        let fixed = crate::FixedJointBuilder::new().build().data;
        let mut joints = [
            (
                world.spawn_empty().id(),
                Some(NexusJoint {
                    parent: bodies[0].entity,
                    child: bodies[1].entity,
                    kind: NexusJointKind::Impulse,
                    data: fixed,
                }),
            ),
            (
                world.spawn_empty().id(),
                Some(NexusJoint {
                    parent: bodies[2].entity,
                    child: bodies[3].entity,
                    kind: NexusJointKind::Impulse,
                    data: fixed,
                }),
            ),
        ];
        assert_eq!(validate_environment_topology(&bodies, &joints, 2), Ok(()));
        assert!(
            validate_environment_topology(&bodies, &joints[..1], 2)
                .unwrap_err()
                .contains("must match")
        );
        assert!(
            validate_environment_topology(&bodies[..3], &[], 2)
                .unwrap_err()
                .contains("must match")
        );
        joints[1].1.as_mut().unwrap().child = bodies[0].entity;
        assert!(
            validate_environment_topology(&bodies, &joints, 2)
                .unwrap_err()
                .contains("connects Nexus environments 1 and 0")
        );
        bodies[2].environment = Some(NexusEnvironment(2));
        assert!(
            validate_environment_topology(&bodies, &[], 2)
                .unwrap_err()
                .contains("absent environment 2")
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn batched_fixed_packets_keep_overlapping_environments_isolated() {
        use bevy::render::{renderer::initialize_renderer, settings::RenderResources};

        let RenderResources(device, queue, _, adapter, instance, ..) = bevy::tasks::block_on(
            initialize_renderer(wgpu::Backends::PRIMARY, None, &crate::nexus_wgpu_settings()),
        );
        let settings = NexusPhysicsSettings {
            environment_count: 2,
            body_capacity: 4,
            collision_pair_capacity: 256,
            deterministic: true,
            ..default()
        };
        let status = NexusPhysicsStatus::default();
        let mut world = World::new();
        world.insert_resource(device.clone());
        world.insert_resource(queue.clone());
        world.insert_resource(instance);
        world.insert_resource(adapter);
        world.insert_resource(settings.clone());
        world.insert_resource(status.clone());
        world.run_system_cached(initialize).unwrap();
        assert!(
            status.progress().shared_device,
            "{:?}",
            status.progress().error
        );
        let mut runtime = world.remove_resource::<Runtime>().unwrap();
        let (mut captures, mut selected) = (Vec::new(), Vec::new());
        for (environment, floor_x) in [(NexusEnvironment(0), 0.0), (NexusEnvironment(1), 20.0)] {
            let mut floor = description(&mut world);
            floor.environment = Some(environment);
            floor.body = NexusRigidBody::Fixed;
            floor.initial_pose = Transform::from_xyz(floor_x, -0.5, 0.0);
            floor.collider = Some(NexusCollider::cuboid(Vec3::new(3.0, 0.5, 3.0)));
            captures.push(floor);

            let mut body = description(&mut world);
            body.environment = Some(environment);
            body.initial_pose = Transform::from_xyz(0.0, 1.5, 0.0);
            selected.push(body.entity);
            captures.push(body);
        }
        let raw = device.wgpu_device();
        status.observe_at(60, &selected).unwrap();
        for tick in 1..=60 {
            runtime
                .apply(
                    FixedPacket {
                        tick,
                        duration: std::time::Duration::from_secs_f64(1.0 / 60.0),
                        friction_model: FrictionModel::Simplified,
                        captures: std::mem::take(&mut captures),
                        removals: Vec::new(),
                        joints: Vec::new(),
                        #[cfg(feature = "robots")]
                        robot: Default::default(),
                        #[cfg(feature = "robots")]
                        motor_targets: Vec::new(),
                        spring: None,
                        #[cfg(feature = "mpm")]
                        tool: None,
                        #[cfg(feature = "mpm")]
                        particles: Vec::new(),
                    },
                    &settings,
                    &status,
                    raw,
                    &queue,
                )
                .unwrap();
        }
        assert_eq!(runtime.slots.by_entity[&selected[0]].index, 2);
        assert_eq!(runtime.slots.by_entity[&selected[1]].index, 3);

        runtime.request_sample(raw, &queue, &status, 60).unwrap();
        raw.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(30)),
        })
        .unwrap();
        runtime.collect(&status).unwrap();
        let progress = status.progress();
        assert_eq!(
            (
                progress.environment_count,
                progress.active_bodies,
                progress.active_colliders
            ),
            (2, 4, 4)
        );
        let observation = progress.latest_observation.unwrap();
        assert_eq!(observation.tick, 60);
        assert!(observation.missing.is_empty() && observation.discarded.is_empty());
        assert_eq!(
            observation.readback_bytes,
            28 + 2 * std::mem::size_of::<Pose>() as u64 + 16
        );
        assert_eq!(
            observation
                .batch_contacts
                .unwrap()
                .peak_unsolved_constraints,
            0
        );
        let (supported, falling) = (&observation.poses[0], &observation.poses[1]);
        assert_eq!(
            (supported.entity, supported.environment),
            (selected[0], NexusEnvironment(0))
        );
        assert_eq!(
            (falling.entity, falling.environment),
            (selected[1], NexusEnvironment(1))
        );
        assert!(
            (supported.translation.y - 0.5).abs() < 0.04,
            "{supported:?}"
        );
        assert!(falling.translation.y < -2.0, "{falling:?}");
    }

    #[test]
    fn live_body_environment_cannot_be_reassigned() {
        let mut world = World::new();
        let mut body = description(&mut world);
        let mut slots = BodySlots::default();
        slots.add(body.clone(), 0, 1);
        body.environment = Some(NexusEnvironment(1));
        assert!(slots.plan(vec![body], &[], 1).is_err());
    }

    #[cfg(feature = "mpm")]
    #[test]
    fn kinematic_boundary_keeps_spatial_axis_and_sticking_mode() {
        let mut world = World::new();
        let mut body = description(&mut world);
        body.body = NexusRigidBody::KinematicVelocity;
        body.velocity.angular = -Vec3::Y;
        body.boundary = Some(NexusMpmBoundary::Stick);
        let prepared = prepare_sealed_body(&body).unwrap();
        assert!(prepared.body.is_kinematic());
        assert_eq!(prepared.body.angvel(), -Vector::Y);
        assert!(matches!(body.coupling(), RbdCoupling::MpmOneWay(condition)
            if condition == nexus3d::mpm::solver::BoundaryCondition::stick()));
        body.boundary = Some(NexusMpmBoundary::Separate { friction: -1.0 });
        assert!(prepare_sealed_body(&body).is_err());
    }

    #[test]
    fn compound_preflight_composes_child_pose_without_changing_root_origin() {
        let mut world = World::new();
        let mut root = description(&mut world);
        root.initial_pose = Transform::from_xyz(7.0, 8.0, 9.0);
        root.child_colliders.push(ChildCollider {
            entity: world.spawn_empty().id(),
            collider: NexusCollider {
                local_translation: Vec3::X * 0.4,
                ..NexusCollider::cuboid(Vec3::splat(0.5))
            },
            local_pose: Transform::from_xyz(1.0, 2.0, 0.0)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
        });

        let prepared = prepare_sealed_body(&root).unwrap();
        assert_eq!(
            prepared.body.position().translation.to_array(),
            [7.0, 8.0, 9.0]
        );
        assert_eq!(prepared.colliders.len(), 2);
        let actual = Vec3::from_array(prepared.colliders[1].position().translation.to_array());
        assert!(actual.abs_diff_eq(Vec3::new(1.0, 2.4, 0.0), 1.0e-6));

        let mut slots = BodySlots::default();
        slots.add(root.clone(), 0, 1);
        root.child_colliders[0].local_pose.scale = Vec3::splat(2.0);
        assert!(prepare_sealed_body(&root).is_err());
        assert!(slots.plan(vec![root], &[], 2).is_err());
        assert_eq!(slots.in_slot.len(), 1);
    }

    #[test]
    fn shared_surface_preflight_distinguishes_geometry_and_capacity() {
        let mut world = World::new();
        let mut body = description(&mut world);
        let vertices = vec![Vec3::ZERO, Vec3::X, Vec3::Z];
        assert_eq!(
            crate::NexusCollisionGeometry::trimesh(
                vertices.clone(),
                vec![[0, 1, 3]],
                crate::TriMeshFlags::MERGE_DUPLICATE_VERTICES,
            )
            .unwrap_err(),
            "Nexus trimesh index is out of bounds",
        );
        let terrain = crate::NexusCollisionGeometry::trimesh(
            vertices,
            vec![[0, 1, 2]],
            crate::TriMeshFlags::MERGE_DUPLICATE_VERTICES,
        )
        .unwrap();
        let terrain_clone = terrain.clone();
        assert_eq!(terrain, terrain_clone);
        body.collider = Some(NexusCollider::shared(terrain));
        assert!(body.has_shared_geometry());
        let error = prepare_sealed_body(&body).err().unwrap();
        assert!(error.contains("requires a fixed body"));
        body.body = NexusRigidBody::Fixed;
        assert!(prepare_sealed_body(&body).is_ok());
        let error = BodySlots::default().plan(vec![body], &[], 0).err().unwrap();
        assert!(error.contains("body reservation exceeded"));
    }

    #[test]
    fn preflight_and_swap_removal_preserve_survivor_lookup() {
        let mut world = World::new();
        let mut slots = BodySlots::default();
        let first = description(&mut world);
        let second = description(&mut world);
        let third = description(&mut world);
        let fourth = description(&mut world);
        slots.add(first.clone(), 0, 1);
        slots.add(second.clone(), 1, 1);
        slots.add(third.clone(), 2, 1);

        let rejected = slots.plan(vec![fourth.clone()], &[], 3);
        assert!(rejected.is_err());
        assert_eq!(slots.by_entity[&third.entity].index, 2);
        assert_eq!(slots.in_slot.len(), 3);

        let sampled_identity = slots.in_slot.clone();
        let plan = slots
            .plan(vec![fourth.clone()], &[first.entity], 3)
            .unwrap();
        slots.remove(&plan.remove, &[(2, 0)]);
        slots.add(fourth.clone(), 2, 3);
        assert_eq!(
            sampled_identity.as_slice(),
            [first.entity, second.entity, third.entity]
        );
        assert_eq!(slots.by_entity[&fourth.entity].created_tick, 3);
        assert!(!slots.by_entity.contains_key(&first.entity));
        assert_eq!(
            slots.in_slot.as_slice(),
            [third.entity, second.entity, fourth.entity]
        );
        assert_eq!(slots.by_entity[&third.entity].index, 0);
        assert_eq!(slots.by_entity[&second.entity].index, 1);
        assert_eq!(slots.by_entity[&fourth.entity].index, 2);
    }
}
