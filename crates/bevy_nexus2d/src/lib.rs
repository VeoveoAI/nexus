//! Fixed-tick planar Nexus physics using Bevy 0.20.1's WebGPU device.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};

use bevy::{
    ecs::{
        entity::{EntityHashMap, EntityHashSet},
        system::SystemParam,
    },
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        error_handler::RenderError,
        renderer::{RenderAdapter, RenderDevice, RenderInstance, RenderQueue},
        settings::{WgpuSettings, WgpuSettingsPriority},
    },
};
#[cfg(feature = "gpu-timing")]
use bevy_nexus_shared::timing::GpuStepTimer;
#[cfg(feature = "gpu-timing")]
pub use bevy_nexus_shared::timing::NexusGpuStepTiming;
use khal::backend::{DeviceValue, GpuBackend, GpuBuffer, webgpu::WebGpu};
use nexus2d::{
    mpm::solver::{BoundaryCondition, MAX_COLLISION_BODIES, SimulationParams},
    prelude::{NexusCapacities, NexusPipeline, NexusPipelineMask, NexusState, RbdCoupling},
    rapier::prelude::{Collider, ColliderBuilder, FixedJointBuilder, RigidBody, RigidBodyBuilder},
    rbd::{
        math::Pose,
        pipeline::{RbdCapacities, RbdResizePolicy, RbdState},
    },
};

mod observation;
mod presentation;

pub use nexus2d::{
    mpm::solver::{Particle, ParticleModel},
    rapier::prelude::{CoefficientCombineRule, Group, InteractionGroups, InteractionTestMode},
};
pub use observation::SurgeFront;
pub use presentation::NexusVisual;

#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[component(immutable)]
#[require(Transform)]
pub enum NexusRigidBody {
    Fixed,
    Dynamic,
}

#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[component(immutable)]
pub struct NexusCollider {
    pub shape: NexusColliderShape,
    pub density: f32,
    pub friction: f32,
    pub friction_combine_rule: CoefficientCombineRule,
    pub collision_groups: InteractionGroups,
    /// Translation relative to the body origin.
    pub local_translation: Vec2,
    /// Counterclockwise rotation in radians, relative to the body.
    pub local_angle: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NexusColliderShape {
    Rectangle { half_extents: Vec2 },
    Ball { radius: f32 },
}

impl NexusCollider {
    pub fn rectangle(half_extents: Vec2) -> Self {
        Self::new(NexusColliderShape::Rectangle { half_extents })
    }

    pub fn ball(radius: f32) -> Self {
        Self::new(NexusColliderShape::Ball { radius })
    }

    fn new(shape: NexusColliderShape) -> Self {
        Self {
            shape,
            density: 1.0,
            friction: 0.5,
            friction_combine_rule: CoefficientCombineRule::Average,
            collision_groups: InteractionGroups::all(),
            local_translation: Vec2::ZERO,
            local_angle: 0.0,
        }
    }
}

#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[component(immutable)]
pub struct NexusMpmBoundary {
    pub friction: f32,
}

#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[component(immutable)]
pub struct NexusFixedJoint {
    #[entities]
    pub first: Entity,
    #[entities]
    pub second: Entity,
    pub anchor_first: Vec2,
    pub anchor_second: Vec2,
}

#[derive(Component)]
pub struct NexusParticleEmitter;

#[derive(Message)]
pub struct NexusParticleBatch {
    pub emitter: Entity,
    pub particles: Vec<Particle>,
}

#[derive(Clone, Debug)]
pub struct NexusMpmSettings {
    pub particle_capacity: u32,
    pub grid_capacity: u32,
    pub cell_width: f32,
    pub substeps: u32,
    pub colors: Vec<Color>,
    /// Range and resolution for the optional surge-front observation.
    pub surge_histogram: Option<SurgeHistogram>,
}

#[derive(Clone, Copy, Debug)]
pub struct SurgeHistogram {
    pub minimum_x: f32,
    pub bin_width: f32,
    pub bins: u32,
}

#[derive(Clone, Resource)]
pub struct NexusPhysicsSettings {
    pub body_capacity: u32,
    pub joint_capacity: u32,
    pub collision_pair_capacity: u32,
    pub solver_colors: u32,
    pub substeps: u32,
    pub pending_ticks: usize,
    pub gravity: Vec2,
    pub deterministic: bool,
    pub mpm: Option<NexusMpmSettings>,
}

impl Default for NexusPhysicsSettings {
    fn default() -> Self {
        Self {
            body_capacity: 128,
            joint_capacity: 128,
            collision_pair_capacity: 8192,
            solver_colors: 16,
            substeps: 4,
            pending_ticks: 32,
            gravity: Vec2::new(0.0, -9.81),
            deterministic: false,
            mpm: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NexusObservedPose {
    pub entity: Entity,
    /// Tick on which this physical incarnation of the entity was created.
    pub created_tick: u64,
    pub translation: Vec2,
    pub angle: f32,
}

#[derive(Clone, Debug)]
pub struct NexusPhysicsObservation {
    pub tick: u64,
    pub poses: Vec<NexusObservedPose>,
    pub missing: Vec<Entity>,
    pub readback_bytes: u64,
    pub peak_pairs: u32,
    pub first_invalid_tick: Option<u32>,
    pub surge: Option<SurgeFront>,
}

#[derive(Clone, Debug, Default)]
pub struct NexusPhysicsProgress {
    pub shared_device: bool,
    pub submitted_tick: u64,
    pub active_bodies: usize,
    pub active_colliders: u32,
    pub additions: u64,
    pub removals: u64,
    pub moved_slots: u64,
    pub impulse_joints: usize,
    pub gpu_rigid_impulse_joints: u32,
    pub particles: usize,
    pub deterministic: bool,
    pub mapped_readback_bytes: u64,
    pub encode_submit_cpu_ms: f64,
    /// Host elapsed time for the latest submitted tick, including topology work.
    pub last_cpu_step_ms: Option<f64>,
    #[cfg(feature = "gpu-timing")]
    pub gpu_step: Option<NexusGpuStepTiming>,
    pub latest_observation: Option<NexusPhysicsObservation>,
    pub error: Option<String>,
}

#[derive(Clone, Default, Resource)]
pub struct NexusPhysicsStatus(Arc<Mutex<Bridge>>);

impl NexusPhysicsStatus {
    pub fn progress(&self) -> NexusPhysicsProgress {
        self.0.lock().expect("Nexus planar bridge").progress.clone()
    }

    pub fn observe(&self, entities: &[Entity]) -> Result<(), &'static str> {
        validate_selection(entities)?;
        let mut bridge = self.0.lock().expect("Nexus planar bridge");
        bridge.selection = entities.to_vec();
        bridge.inspect = true;
        Ok(())
    }

    /// Reserve an observation before the render world claims the specified tick.
    pub fn observe_at(&self, tick: u64, entities: &[Entity]) -> Result<(), &'static str> {
        validate_selection(entities)?;
        let mut bridge = self.0.lock().expect("Nexus planar bridge");
        if bridge.progress.error.is_some() {
            return Err("Nexus cannot observe a failed world");
        }
        bridge.exact.request(tick, entities.to_vec())
    }

    pub fn report_render_error(&self, error: &RenderError) {
        self.fail(format!("wgpu {:?}: {}", error.ty, error.description));
    }

    fn fail(&self, error: impl Into<String>) {
        self.0
            .lock()
            .expect("Nexus planar bridge")
            .progress
            .error
            .get_or_insert_with(|| error.into());
    }
}

fn validate_selection(entities: &[Entity]) -> Result<(), &'static str> {
    if entities.len() > 4
        || entities
            .iter()
            .enumerate()
            .any(|(i, entity)| entities[..i].contains(entity))
    {
        Err("choose up to four distinct rigid-body entities")
    } else {
        Ok(())
    }
}

#[derive(Default)]
struct Bridge {
    progress: NexusPhysicsProgress,
    deck: VecDeque<Tick>,
    sealed: u64,
    selection: Vec<Entity>,
    inspect: bool,
    presentation: Option<presentation::Binding>,
    visual_slots: EntityHashMap<Option<u32>>,
    exact: bevy_nexus_shared::ExactObservation<Vec<Entity>>,
}

struct Tick {
    number: u64,
    duration: Duration,
    scene: Option<Scene>,
    edits: BodyEdits,
    batches: Vec<NexusParticleBatch>,
}

struct Scene {
    bodies: Vec<Body>,
    joints: Vec<NexusFixedJoint>,
}

#[derive(Default)]
struct BodyEdits {
    additions: Vec<Body>,
    removals: Vec<Entity>,
}

struct Body {
    entity: Entity,
    transform: Transform,
    topology: BodyTopology,
}

#[derive(Clone, Copy, PartialEq)]
struct BodyTopology {
    kind: NexusRigidBody,
    collider: NexusCollider,
    parented: bool,
    boundary: Option<NexusMpmBoundary>,
}

impl BodyTopology {
    fn capture(
        kind: &NexusRigidBody,
        collider: &NexusCollider,
        parented: bool,
        boundary: Option<&NexusMpmBoundary>,
    ) -> Self {
        Self {
            kind: *kind,
            collider: *collider,
            parented,
            boundary: boundary.copied(),
        }
    }
}

#[derive(Resource, Default)]
struct AuthoredTopology {
    dirty_body_order: Vec<Entity>,
    dirty_bodies: EntityHashSet,
    dirty_joints: EntityHashSet,
    bodies: EntityHashMap<BodyTopology>,
    joints: EntityHashMap<NexusFixedJoint>,
    sealed: bool,
}

impl AuthoredTopology {
    fn mark_body(&mut self, entity: Entity) {
        if self.dirty_bodies.insert(entity) {
            self.dirty_body_order.push(entity);
        }
    }
}

#[derive(Resource)]
struct PendingTicks(usize);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, SystemSet)]
pub struct NexusFixedInput;

pub struct NexusPhysicsPlugin;

impl Plugin for NexusPhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NexusPhysicsSettings>();
        install_input(app);
        app.sub_app_mut(RenderApp)
            .add_systems(RenderStartup, initialize)
            .add_systems(Render, advance.in_set(RenderSystems::PrepareResources));
        presentation::install(app);
    }

    fn finish(&self, app: &mut App) {
        let settings = app.world().resource::<NexusPhysicsSettings>().clone();
        let status = app.world().resource::<NexusPhysicsStatus>().clone();
        app.insert_resource(PendingTicks(settings.pending_ticks));
        app.sub_app_mut(RenderApp)
            .insert_resource(settings)
            .insert_resource(status);
    }
}

fn install_input(app: &mut App) {
    app.init_resource::<NexusPhysicsStatus>()
        .init_resource::<AuthoredTopology>()
        .add_message::<NexusParticleBatch>()
        .add_observer(body_inserted::<NexusRigidBody>)
        .add_observer(body_removed::<NexusRigidBody>)
        .add_observer(body_inserted::<NexusCollider>)
        .add_observer(body_removed::<NexusCollider>)
        .add_observer(body_inserted::<NexusMpmBoundary>)
        .add_observer(body_removed::<NexusMpmBoundary>)
        .add_observer(body_inserted::<ChildOf>)
        .add_observer(body_removed::<ChildOf>)
        .add_observer(body_inserted::<Transform>)
        .add_observer(body_removed::<Transform>)
        .add_observer(
            |event: On<Insert<NexusFixedJoint>>, mut topology: ResMut<AuthoredTopology>| {
                topology.dirty_joints.insert(event.entity);
            },
        )
        .add_observer(
            |event: On<Remove<NexusFixedJoint>>, mut topology: ResMut<AuthoredTopology>| {
                topology.dirty_joints.insert(event.entity);
            },
        )
        .configure_sets(FixedUpdate, NexusFixedInput.run_if(can_author))
        .add_systems(FixedPostUpdate, seal);
}

pub fn nexus_wgpu_settings() -> WgpuSettings {
    WgpuSettings {
        priority: WgpuSettingsPriority::Functionality,
        ..default()
    }
}

fn body_inserted<C: Component>(
    event: On<Insert<C>>,
    bodies: Query<(), With<NexusRigidBody>>,
    mut topology: ResMut<AuthoredTopology>,
) {
    if bodies.contains(event.entity) {
        topology.mark_body(event.entity);
    }
}

fn body_removed<C: Component>(
    event: On<Remove<C>>,
    bodies: Query<(), With<NexusRigidBody>>,
    mut topology: ResMut<AuthoredTopology>,
) {
    // Removal notifications precede component removal. The snapshot check also
    // catches a sealed body when several required components are removed together.
    if bodies.contains(event.entity) || topology.bodies.contains_key(&event.entity) {
        topology.mark_body(event.entity);
    }
}

fn can_author(status: Res<NexusPhysicsStatus>, limit: Res<PendingTicks>) -> bool {
    let mut bridge = status.0.lock().expect("Nexus planar bridge");
    check_capacity(&mut bridge, limit.0)
}

fn check_capacity(bridge: &mut Bridge, limit: usize) -> bool {
    if bridge.deck.len() >= limit {
        let tick = bridge.sealed + 1;
        bridge.progress.error.get_or_insert_with(|| {
            format!("Nexus planar input backlog is full before tick {tick}")
        });
    }
    bridge.progress.error.is_none()
}

type Bodies<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static NexusRigidBody,
        &'static NexusCollider,
        &'static Transform,
        Has<ChildOf>,
        Option<&'static NexusMpmBoundary>,
    ),
>;

#[derive(SystemParam)]
struct Authored<'w, 's> {
    bodies: Bodies<'w, 's>,
    joints: Query<'w, 's, (Entity, &'static NexusFixedJoint)>,
    emitters: Query<'w, 's, (), With<NexusParticleEmitter>>,
    batches: ResMut<'w, Messages<NexusParticleBatch>>,
}

fn seal(
    time: Res<Time<Fixed>>,
    status: Res<NexusPhysicsStatus>,
    limit: Res<PendingTicks>,
    mut topology: ResMut<AuthoredTopology>,
    mut authored: Authored,
) {
    let mut bridge = status.0.lock().expect("Nexus planar bridge");
    if !check_capacity(&mut bridge, limit.0) {
        return;
    }
    let mut edits = BodyEdits::default();
    let scene = if bridge.sealed == 0 {
        let bodies: Vec<_> = authored
            .bodies
            .iter()
            .map(
                |(entity, kind, collider, transform, parented, boundary)| Body {
                    entity,
                    transform: *transform,
                    topology: BodyTopology::capture(kind, collider, parented, boundary),
                },
            )
            .collect();
        topology
            .bodies
            .extend(bodies.iter().map(|body| (body.entity, body.topology)));
        let joints: Vec<_> = authored
            .joints
            .iter()
            .map(|(entity, joint)| {
                topology.joints.insert(entity, *joint);
                *joint
            })
            .collect();
        topology.sealed =
            !joints.is_empty() || bodies.iter().any(|body| body.topology.boundary.is_some());
        Some(Scene { bodies, joints })
    } else {
        match collect_body_edits(&topology, &authored) {
            Ok(next) => edits = next,
            Err(error) => {
                bridge.progress.error = Some(error);
                return;
            }
        }
        None
    };
    let batches: Vec<_> = authored.batches.drain().collect();
    if let Some(batch) = batches
        .iter()
        .find(|batch| !authored.emitters.contains(batch.emitter))
    {
        bridge.progress.error = Some(format!(
            "particle batch references absent emitter {}",
            batch.emitter
        ));
        return;
    }
    for entity in &edits.removals {
        topology.bodies.remove(entity);
    }
    topology.bodies.extend(
        edits
            .additions
            .iter()
            .map(|body| (body.entity, body.topology)),
    );
    bridge.sealed += 1;
    let number = bridge.sealed;
    bridge.deck.push_back(Tick {
        number,
        duration: time.delta(),
        scene,
        edits,
        batches,
    });
    topology.dirty_body_order.clear();
    topology.dirty_bodies.clear();
    topology.dirty_joints.clear();
}

fn collect_body_edits(
    topology: &AuthoredTopology,
    authored: &Authored,
) -> Result<BodyEdits, String> {
    if let Some(entity) = topology.dirty_joints.iter().copied().find(|&entity| {
        let current = authored.joints.get(entity).ok().map(|(_, joint)| joint);
        topology.joints.get(&entity) != current
    }) {
        return Err(format!(
            "Nexus planar joint {entity} must be authored before tick 1"
        ));
    }

    let mut edits = BodyEdits::default();
    for &entity in &topology.dirty_body_order {
        let previous = topology.bodies.get(&entity);
        let current = authored.bodies.get(entity).ok().map(
            |(entity, kind, collider, transform, parented, boundary)| Body {
                entity,
                transform: *transform,
                topology: BodyTopology::capture(kind, collider, parented, boundary),
            },
        );
        if previous == current.as_ref().map(|body| &body.topology) {
            continue;
        }
        if topology.sealed
            || current
                .as_ref()
                .is_some_and(|body| body.topology.boundary.is_some())
        {
            return Err(format!(
                "Nexus planar rigid topology is sealed after tick 1 (changed body {entity})"
            ));
        }
        match (previous, current) {
            (None, Some(body)) => edits.additions.push(body),
            (Some(_), None) => edits.removals.push(entity),
            (Some(_), Some(_)) => {
                return Err(format!(
                    "live planar body or collider edit is unsupported for {entity}"
                ));
            }
            (None, None) => unreachable!("unchanged membership was handled above"),
        }
    }
    Ok(edits)
}

#[derive(Clone, Copy)]
struct BodySlot {
    index: u32,
    created_tick: u64,
}

#[derive(Default)]
struct BodySlots {
    positions: EntityHashMap<BodySlot>,
    entities: Vec<Entity>,
}

impl BodySlots {
    fn add(&mut self, entity: Entity, index: u32, created_tick: u64) {
        debug_assert_eq!(self.entities.len(), index as usize);
        self.entities.push(entity);
        self.positions.insert(
            entity,
            BodySlot {
                index,
                created_tick,
            },
        );
    }

    fn remove(
        &mut self,
        entities: &[Entity],
        remaps: &[(u32, u32)],
        visual_deltas: &mut EntityHashMap<Option<u32>>,
    ) {
        for entity in entities {
            self.positions.remove(entity);
            visual_deltas.insert(*entity, None);
        }
        for &(from, into) in remaps {
            let entity = self.entities[from as usize];
            self.entities[into as usize] = entity;
            self.positions.get_mut(&entity).expect("live remap").index = into;
            visual_deltas.insert(entity, Some(into));
        }
        self.entities.truncate(self.entities.len() - entities.len());
    }
}

#[derive(Resource)]
struct Runtime {
    backend: GpuBackend,
    pipeline: NexusPipeline,
    state: NexusState,
    capacities: RbdCapacities,
    slots: BodySlots,
    render_tag_edits: EntityHashSet,
    tick: u64,
    joint_count: usize,
    gpu_joint_count: u32,
    audit: Option<observation::Audit>,
    #[cfg(feature = "gpu-timing")]
    timing: GpuStepTimer,
    presentation: Option<presentation::Particles>,
}

fn initialize(
    mut commands: Commands,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
    device: Res<RenderDevice>,
    adapter: Res<RenderAdapter>,
    instance: Res<RenderInstance>,
    queue: Res<RenderQueue>,
) {
    if settings.body_capacity == 0
        || settings.collision_pair_capacity == 0
        || settings.substeps == 0
        || !(1..=63).contains(&settings.solver_colors)
        || settings.pending_ticks == 0
        || !settings.gravity.is_finite()
    {
        status.fail(
            "Nexus planar physics requires finite gravity and positive reservations and substeps",
        );
        return;
    }
    let raw = device.wgpu_device();
    let backend = WebGpu::from_device(
        (**instance).clone(),
        (**adapter).clone(),
        raw.clone(),
        (**queue).clone(),
    );
    if backend.device() != raw
        || backend.queue() != &**queue
        || adapter.get_info().device_type == wgpu::DeviceType::Cpu
    {
        status.fail("Nexus planar physics requires Bevy's hardware WebGPU device");
        return;
    }
    let backend = GpuBackend::WebGpu(backend);
    let mut pipeline = NexusPipeline::default();
    if let Err(error) = pipeline.preload_pipelines(&backend, NexusPipelineMask::RBD) {
        status.fail(error.to_string());
        return;
    }
    let mut capacities = NexusCapacities::default()
        .rbd_bodies(settings.body_capacity)
        .rbd_collisions(settings.collision_pair_capacity)
        .rbd_resize_policy(RbdResizePolicy::Fixed);
    capacities.rbd.solver_colors_resize_policy = RbdResizePolicy::Fixed;
    capacities.rbd.solver_colors = settings.solver_colors;
    if let Some(mpm) = &settings.mpm {
        if mpm.particle_capacity == 0
            || mpm.grid_capacity == 0
            || mpm.substeps == 0
            || !mpm.cell_width.is_finite()
            || mpm.cell_width <= 0.
            || !observation::valid_histogram(mpm.surge_histogram)
        {
            status.fail("invalid Nexus planar MPM reservations or observation range");
            return;
        }
        capacities = capacities
            .mpm_particles(mpm.particle_capacity)
            .mpm_grid_size(mpm.grid_capacity);
    }
    #[cfg(feature = "gpu-timing")]
    let timing = GpuStepTimer::new(&backend);
    #[cfg(feature = "gpu-timing")]
    let initial_timing = timing.unavailable();
    commands.insert_resource(Runtime {
        backend,
        pipeline,
        state: NexusState::new(capacities),
        capacities: capacities.rbd,
        slots: BodySlots::default(),
        render_tag_edits: EntityHashSet::default(),
        tick: 0,
        joint_count: 0,
        gpu_joint_count: 0,
        audit: None,
        #[cfg(feature = "gpu-timing")]
        timing,
        presentation: None,
    });
    let mut bridge = status.0.lock().expect("Nexus planar bridge");
    bridge.progress.shared_device = true;
    #[cfg(feature = "gpu-timing")]
    {
        bridge.progress.gpu_step = initial_timing;
    }
    bridge.progress.deterministic = settings.deterministic;
}

fn prepare_body(body: &Body) -> Result<(RigidBody, Collider, RbdCoupling), String> {
    let entity = body.entity;
    let BodyTopology {
        kind,
        collider: shape,
        parented,
        boundary,
    } = body.topology;
    let rotation = body.transform.rotation.to_scaled_axis();
    if parented
        || !body.transform.rotation.is_normalized()
        || !rotation.is_finite()
        || rotation.truncate().length_squared() > 1.0e-10
        || !body.transform.translation.is_finite()
        || !shape.friction.is_finite()
        || shape.friction < 0.0
        || !shape.density.is_finite()
        || shape.density < 0.0
        || !shape.local_translation.is_finite()
        || !shape.local_angle.is_finite()
    {
        return Err(format!("invalid planar body {entity}"));
    }
    let builder = match kind {
        NexusRigidBody::Fixed => RigidBodyBuilder::fixed(),
        NexusRigidBody::Dynamic if shape.density > 0.0 => RigidBodyBuilder::dynamic(),
        NexusRigidBody::Dynamic => {
            return Err(format!("dynamic body {entity} requires positive density"));
        }
    };
    let coupling = match (kind, boundary) {
        (NexusRigidBody::Fixed, Some(boundary))
            if boundary.friction.is_finite() && boundary.friction >= 0.0 =>
        {
            RbdCoupling::MpmOneWay(BoundaryCondition::separate(boundary.friction))
        }
        (_, None) => RbdCoupling::None,
        _ => return Err(format!("invalid MPM boundary {entity}")),
    };
    let collider = match shape.shape {
        NexusColliderShape::Rectangle { half_extents }
            if half_extents.is_finite() && half_extents.min_element() > 0.0 =>
        {
            ColliderBuilder::cuboid(half_extents.x, half_extents.y)
        }
        NexusColliderShape::Ball { radius } if radius.is_finite() && radius > 0.0 => {
            ColliderBuilder::ball(radius)
        }
        _ => return Err(format!("invalid planar collider dimensions for {entity}")),
    }
    .density(shape.density)
    .friction(shape.friction)
    .friction_combine_rule(shape.friction_combine_rule)
    .collision_groups(shape.collision_groups)
    .translation(shape.local_translation)
    .rotation(shape.local_angle)
    .build();
    let rigid_body = builder
        .translation(body.transform.translation.truncate())
        .rotation(rotation.z)
        .build();
    Ok((rigid_body, collider, coupling))
}

fn prepare_free_body(body: &Body) -> Result<(RigidBody, Collider, Pose), String> {
    let (rigid_body, collider, _) = prepare_body(body)?;
    let local_pose = *collider.position();
    Ok((rigid_body, collider, local_pose))
}

impl Runtime {
    fn begin_world(
        &mut self,
        scene: Scene,
        settings: &NexusPhysicsSettings,
        device: &wgpu::Device,
        dt: f32,
    ) -> Result<presentation::Binding, String> {
        if scene.bodies.len() > settings.body_capacity as usize
            || scene.joints.len() > settings.joint_capacity as usize
        {
            return Err("Nexus planar rigid body or joint reservation exceeded".into());
        }
        let boundary_count = scene
            .bodies
            .iter()
            .filter(|body| body.topology.boundary.is_some())
            .count();
        if boundary_count > MAX_COLLISION_BODIES || (boundary_count > 0 && settings.mpm.is_none()) {
            return Err("invalid Nexus planar MPM boundary reservation".into());
        }
        if boundary_count != 0 || !scene.joints.is_empty() {
            self.build_sealed(scene, dt, settings)?;
        } else {
            let pairs = scene
                .bodies
                .iter()
                .map(prepare_free_body)
                .collect::<Result<Vec<_>, _>>()?;
            self.state.rbd = Some(RbdState::empty(&self.backend, self.capacities));
            self.append_bodies(scene.bodies, &pairs, 1)?;
            self.state
                .set_deterministic(&self.backend, settings.deterministic);
        }
        self.state
            .set_rbd_gravity(&self.backend, [settings.gravity.x, settings.gravity.y, 0.0]);
        let rbd = self
            .state
            .rbd
            .as_ref()
            .expect("planar world has rigid-body slots");
        if rbd.collision_pairs_capacity() < settings.collision_pair_capacity {
            return Err("Nexus planar collision reservation exceeds device limits".into());
        }
        self.audit = Some(observation::Audit::new(device, rbd, settings)?);
        Ok(presentation::Binding {
            slots: self
                .slots
                .positions
                .iter()
                .map(|(&entity, slot)| (entity, slot.index))
                .collect(),
            poses: raw(rbd.body_poses().buffer())?.clone(),
        })
    }

    fn build_sealed(
        &mut self,
        scene: Scene,
        dt: f32,
        settings: &NexusPhysicsSettings,
    ) -> Result<(), String> {
        let mut ids = EntityHashMap::default();
        for body in &scene.bodies {
            let (rigid_body, collider, coupling) = prepare_body(body)?;
            ids.insert(
                body.entity,
                self.state.insert_rigid_body(rigid_body, collider, coupling),
            );
        }
        let authored_joints = scene.joints.len();
        for joint in scene.joints {
            let Some((&first, &second)) = ids
                .get(&joint.first)
                .zip(ids.get(&joint.second))
                .filter(|(a, b)| a != b)
            else {
                return Err("Nexus planar fixed joint requires two distinct live bodies".into());
            };
            if !joint.anchor_first.is_finite() || !joint.anchor_second.is_finite() {
                return Err("Nexus planar joint anchors must be finite".into());
            }
            self.state.insert_impulse_joint(
                first,
                second,
                FixedJointBuilder::new()
                    .local_anchor1(joint.anchor_first)
                    .local_anchor2(joint.anchor_second),
            );
        }
        self.state.set_rbd_timestep(dt, settings.substeps);
        self.state
            .set_deterministic(&self.backend, settings.deterministic);
        self.state
            .finalize_now(&self.backend)
            .map_err(|error| error.to_string())?;
        let mut ordered_slots = Vec::with_capacity(ids.len());
        for (entity, handle) in ids {
            let slot = self
                .state
                .rigid_body_gpu_index(0, handle)
                .ok_or_else(|| format!("missing planar body GPU slot for {entity}"))?;
            ordered_slots.push((slot, entity));
        }
        ordered_slots.sort_unstable_by_key(|&(slot, _)| slot);
        for (slot, entity) in ordered_slots {
            self.slots.add(entity, slot, 1);
        }
        self.joint_count = self.state.counts().impulse_joints;
        self.gpu_joint_count = self
            .state
            .rbd
            .as_ref()
            .expect("sealed RBD")
            .joints()
            .num_active_joints();
        if self.joint_count != authored_joints || self.gpu_joint_count as usize != authored_joints {
            return Err(format!(
                "Nexus planar joint allocation mismatch: authored {authored_joints}, finalized {}, GPU {}",
                self.joint_count, self.gpu_joint_count,
            ));
        }
        Ok(())
    }

    fn append_bodies(
        &mut self,
        bodies: Vec<Body>,
        pairs: &[(RigidBody, Collider, Pose)],
        tick: u64,
    ) -> Result<(), String> {
        if pairs.is_empty() {
            return Ok(());
        }
        let slots = self
            .state
            .rbd
            .as_mut()
            .expect("begun planar world")
            .append_bodies_with_local_poses(&self.backend, pairs)
            .map_err(|error| error.to_string())?;
        for (body, slot) in bodies.into_iter().zip(slots) {
            self.slots.add(body.entity, slot, tick);
        }
        Ok(())
    }

    fn apply_body_edits(
        &mut self,
        edits: BodyEdits,
        tick: u64,
        visual_deltas: &mut EntityHashMap<Option<u32>>,
    ) -> Result<u64, String> {
        if edits.additions.is_empty() && edits.removals.is_empty() {
            return Ok(0);
        }
        let count = self.slots.entities.len() - edits.removals.len() + edits.additions.len();
        if count > self.capacities.body_capacity as usize {
            return Err(format!(
                "Nexus planar body reservation exceeded ({count} bodies, capacity {})",
                self.capacities.body_capacity,
            ));
        }
        let pairs = edits
            .additions
            .iter()
            .map(prepare_free_body)
            .collect::<Result<Vec<_>, _>>()?;
        let mut moved = 0;
        if !edits.removals.is_empty() {
            let slots: Vec<_> = edits
                .removals
                .iter()
                .map(|entity| self.slots.positions[entity].index)
                .collect();
            let remaps = self
                .state
                .rbd
                .as_mut()
                .expect("begun planar world")
                .remove_bodies(&self.backend, &slots)
                .map_err(|error| error.to_string())?;
            self.slots.remove(&edits.removals, &remaps, visual_deltas);
            moved = remaps.len() as u64;
        }
        let old_count = self.slots.entities.len();
        self.append_bodies(edits.additions, &pairs, tick)?;
        for &entity in &self.slots.entities[old_count..] {
            visual_deltas.insert(entity, Some(self.slots.positions[&entity].index));
        }
        Ok(moved)
    }

    fn step(
        &mut self,
        packet: Tick,
        settings: &NexusPhysicsSettings,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        status: &NexusPhysicsStatus,
    ) -> Result<(), String> {
        if packet.number != self.tick + 1 {
            return Err(format!("expected Nexus planar tick {}", self.tick + 1));
        }
        let started = web_time::Instant::now();
        let dt = packet.duration.as_secs_f32();
        let active = self.state.mpm.as_ref().map_or(0, |mpm| mpm.particles.len());
        let additions = packet
            .batches
            .iter()
            .map(|batch| batch.particles.len())
            .sum::<usize>();
        if additions > 0
            && settings
                .mpm
                .as_ref()
                .is_none_or(|mpm| active + additions > mpm.particle_capacity as usize)
        {
            return Err(format!(
                "Nexus planar MPM particle capacity exceeded at tick {}",
                packet.number
            ));
        }
        if packet
            .batches
            .iter()
            .flat_map(|batch| &batch.particles)
            .any(|particle| {
                !particle.position.is_finite()
                    || !particle.dynamics.velocity.is_finite()
                    || !particle.dynamics.mass.is_finite()
                    || particle.dynamics.mass <= 0.0
            })
        {
            return Err("Nexus planar particle batch contains invalid coordinates or mass".into());
        }
        let mut visual_deltas = EntityHashMap::default();
        let body_additions = packet
            .scene
            .as_ref()
            .map_or(packet.edits.additions.len(), |scene| scene.bodies.len());
        let body_removals = packet.edits.removals.len();
        let (initial_binding, moved_slots) = if let Some(scene) = packet.scene {
            (Some(self.begin_world(scene, settings, device, dt)?), 0)
        } else {
            (
                None,
                self.apply_body_edits(packet.edits, packet.number, &mut visual_deltas)?,
            )
        };
        if additions > 0 && self.state.mpm.is_none() {
            let mpm = settings
                .mpm
                .as_ref()
                .expect("particle configuration preflighted");
            self.state
                .set_mpm_params(
                    &self.backend,
                    SimulationParams {
                        gravity: settings.gravity,
                        padding: 0.0,
                        dt,
                    },
                    mpm.cell_width,
                )
                .map_err(|error| error.to_string())?;
            self.state.set_mpm_substeps(mpm.substeps);
        }
        for batch in packet
            .batches
            .into_iter()
            .filter(|batch| !batch.particles.is_empty())
        {
            self.state
                .add_particles(&self.backend, batch.particles)
                .map_err(|error| error.to_string())?;
        }
        if let Some(rbd) = &mut self.state.rbd {
            rbd.set_timestep(&self.backend, dt, settings.substeps);
        }
        if let Some(mpm) = &mut self.state.mpm {
            mpm.base_dt = dt;
        }
        if !self.slots.entities.is_empty() || self.state.mpm.is_some() {
            #[cfg(feature = "gpu-timing")]
            let timestamps = self.timing.begin(packet.number);
            #[cfg(not(feature = "gpu-timing"))]
            let timestamps = None;
            self.pipeline
                .simulate_step(&self.backend, &mut self.state, timestamps)
                .map_err(|error| error.to_string())?;
        }
        self.tick = packet.number;
        self.audit
            .as_ref()
            .expect("first tick builds audit")
            .record(
                device,
                queue,
                self.slots.entities.is_empty(),
                self.state
                    .rbd
                    .as_ref()
                    .expect("planar rigid state")
                    .rb_contacts_inert(),
            );
        let mut bridge = status.0.lock().expect("Nexus planar bridge");
        if let Some(binding) = initial_binding {
            bridge.presentation = Some(binding);
        }
        self.render_tag_edits.extend(visual_deltas.keys().copied());
        bridge.visual_slots.extend(visual_deltas);
        bridge.progress.submitted_tick = self.tick;
        bridge.progress.active_bodies = self.slots.entities.len();
        bridge.progress.active_colliders = self
            .state
            .rbd
            .as_ref()
            .expect("active planar RBD")
            .num_active_colliders();
        bridge.progress.additions += body_additions as u64;
        bridge.progress.removals += body_removals as u64;
        bridge.progress.moved_slots += moved_slots;
        bridge.progress.impulse_joints = self.joint_count;
        bridge.progress.gpu_rigid_impulse_joints = self.gpu_joint_count;
        bridge.progress.particles = active + additions;
        let cpu_ms = started.elapsed().as_secs_f64() * 1_000.0;
        bridge.progress.encode_submit_cpu_ms += cpu_ms;
        bridge.progress.last_cpu_step_ms = Some(cpu_ms);
        Ok(())
    }
}

fn sample_due(
    runtime: &mut Runtime,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    status: &NexusPhysicsStatus,
) -> Result<(), String> {
    let Runtime {
        audit,
        slots,
        state,
        tick,
        ..
    } = runtime;
    if let Some(audit) = audit
        && !audit.busy()
    {
        let mut bridge = status.0.lock().expect("Nexus planar bridge");
        let periodic = *tick == 1 || tick.is_multiple_of(60);
        let selection = bridge.exact.take_due(*tick, false).or_else(|| {
            (std::mem::take(&mut bridge.inspect) || (periodic && audit.last_tick() != *tick))
                .then(|| bridge.selection.clone())
        });
        drop(bridge);
        if let Some(selection) = selection {
            audit.sample(device, queue, state, &slots.positions, *tick, &selection)?;
        }
    }
    Ok(())
}

fn advance(
    runtime: Option<ResMut<Runtime>>,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let Some(mut runtime) = runtime else { return };
    let device = device.wgpu_device();
    let result = (|| {
        device
            .poll(wgpu::PollType::Poll)
            .map_err(|error| error.to_string())?;
        #[cfg(feature = "gpu-timing")]
        {
            let runtime = &mut *runtime;
            if let Some(sample) = runtime.timing.collect(&runtime.backend) {
                status
                    .0
                    .lock()
                    .expect("Nexus planar bridge")
                    .progress
                    .gpu_step = Some(sample);
            }
        }
        if let Some(observation) = runtime
            .audit
            .as_mut()
            .map(observation::Audit::poll)
            .transpose()?
            .flatten()
        {
            let invalid = observation.first_invalid_tick;
            let mut bridge = status.0.lock().expect("Nexus planar bridge");
            bridge.progress.mapped_readback_bytes += observation.readback_bytes;
            bridge.progress.latest_observation = Some(observation);
            if let Some(tick) = invalid {
                return Err(format!("Nexus planar physics audit failed at tick {tick}"));
            }
        }
        sample_due(&mut runtime, device, &queue, &status)?;
        let pending = status.0.lock().expect("Nexus planar bridge").deck.len();
        for _ in 0..pending {
            let packet = {
                let mut bridge = status.0.lock().expect("Nexus planar bridge");
                if bridge.progress.error.is_some() {
                    return Ok(());
                }
                if !bridge.exact.claim_step(runtime.tick + 1) {
                    break;
                }
                bridge
                    .deck
                    .pop_front()
                    .expect("render world owns planar consumption")
            };
            runtime.step(packet, &settings, device, &queue, &status)?;
            sample_due(&mut runtime, device, &queue, &status)?;
        }
        Ok::<_, String>(())
    })();
    if let Err(error) = result {
        status.fail(error);
    }
}

fn raw<T: DeviceValue>(buffer: &GpuBuffer<T>) -> Result<&wgpu::Buffer, String> {
    match buffer {
        GpuBuffer::WebGpu(buffer) => Ok(buffer),
        _ => Err("Nexus planar state supplied a non-WebGPU buffer".into()),
    }
}

const _: () = assert!(size_of::<Pose>() == 16 && std::mem::offset_of!(Pose, translation) == 8);

#[cfg(test)]
mod tests {
    use bevy::time::{TimePlugin, TimeUpdateStrategy};

    use super::*;

    fn app(frame_ms: u64, fixed_ms: u64) -> App {
        let mut app = App::new();
        app.add_plugins(TimePlugin)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                frame_ms,
            )))
            .insert_resource(Time::<Fixed>::from_duration(Duration::from_millis(
                fixed_ms,
            )))
            .insert_resource(PendingTicks(8));
        install_input(&mut app);
        app.update(); // Establish Bevy's real-time epoch.
        app
    }

    #[test]
    fn catch_up_uses_elapsed_delta_when_fixed_update_changes_the_timestep() {
        let mut app = app(40, 20);
        app.add_systems(
            FixedUpdate,
            (|mut clock: ResMut<Time<Fixed>>| clock.set_timestep(Duration::from_millis(10)))
                .in_set(NexusFixedInput),
        );

        app.update();

        let bridge = app
            .world()
            .resource::<NexusPhysicsStatus>()
            .0
            .lock()
            .unwrap();
        assert_eq!(bridge.sealed, 3);
        let elapsed: Vec<_> = bridge.deck.iter().map(|tick| tick.duration).collect();
        assert_eq!(elapsed, [20, 10, 10].map(Duration::from_millis));
    }

    #[test]
    fn unchanged_effective_topology_allows_helper_and_transient_entities() {
        let mut app = app(10, 10);
        let collider = NexusCollider::rectangle(Vec2::ONE);
        let body = app
            .world_mut()
            .spawn((NexusRigidBody::Fixed, collider))
            .id();
        let other = app
            .world_mut()
            .spawn((NexusRigidBody::Dynamic, collider))
            .id();
        let joint = NexusFixedJoint {
            first: body,
            second: other,
            anchor_first: Vec2::ZERO,
            anchor_second: Vec2::Y,
        };
        app.world_mut().spawn(joint);
        app.update();

        app.add_systems(
            FixedUpdate,
            (move |mut commands: Commands| {
                commands.spawn(collider);
                commands
                    .spawn((NexusRigidBody::Dynamic, collider))
                    .despawn();
                commands.spawn(joint).despawn();
                commands
                    .entity(body)
                    .remove::<NexusCollider>()
                    .insert(collider);
            })
            .in_set(NexusFixedInput),
        );
        app.update();

        let bridge = app
            .world()
            .resource::<NexusPhysicsStatus>()
            .0
            .lock()
            .unwrap();
        assert!(bridge.progress.error.is_none());
        assert_eq!(bridge.sealed, 2);
        assert!(bridge.deck[1].scene.is_none());
    }

    #[test]
    fn removing_a_required_component_from_a_sealed_body_is_rejected() {
        fn check<B: Bundle>() {
            let mut app = app(10, 10);
            let entity = app
                .world_mut()
                .spawn((NexusRigidBody::Fixed, NexusCollider::rectangle(Vec2::ONE)))
                .id();
            let other = app
                .world_mut()
                .spawn((NexusRigidBody::Dynamic, NexusCollider::ball(0.5)))
                .id();
            app.world_mut().spawn(NexusFixedJoint {
                first: entity,
                second: other,
                anchor_first: Vec2::ZERO,
                anchor_second: Vec2::ZERO,
            });
            app.update();
            app.world_mut().entity_mut(entity).remove::<B>();
            app.update();

            let bridge = app
                .world()
                .resource::<NexusPhysicsStatus>()
                .0
                .lock()
                .unwrap();
            assert_eq!(bridge.sealed, 1);
            assert_eq!(
                bridge.progress.error.as_deref(),
                Some(
                    format!(
                        "Nexus planar rigid topology is sealed after tick 1 (changed body {entity})"
                    )
                    .as_str()
                )
            );
        }

        check::<Transform>();
        check::<NexusCollider>();
        check::<NexusRigidBody>();
    }

    #[test]
    fn collider_local_pose_does_not_shift_the_body_origin() {
        let entity = World::new().spawn_empty().id();
        let kind = NexusRigidBody::Fixed;
        let collider = NexusCollider {
            local_translation: Vec2::new(2.0, 3.0),
            local_angle: std::f32::consts::FRAC_PI_2,
            ..NexusCollider::rectangle(Vec2::ONE)
        };
        let body = Body {
            entity,
            transform: Transform::from_xyz(4.0, 5.0, 0.0),
            topology: BodyTopology::capture(&kind, &collider, false, None),
        };

        let (rigid, shape, local_pose) = prepare_free_body(&body).unwrap();
        assert_eq!(rigid.position().translation, Vec2::new(4.0, 5.0));
        assert_eq!(shape.position(), &local_pose);
        assert_eq!(local_pose.translation, collider.local_translation);
        assert!((local_pose.rotation.angle() - collider.local_angle).abs() < 1.0e-6);
    }

    #[test]
    fn free_planar_packets_keep_authored_order_and_retire_incomplete_bodies() {
        let mut app = app(10, 10);
        let mut first_batch = Vec::new();
        for index in 0..4 {
            first_batch.push(
                app.world_mut()
                    .spawn((
                        NexusRigidBody::Dynamic,
                        NexusCollider::ball(0.5),
                        Transform::from_xyz(index as f32, 2.0, 0.0),
                    ))
                    .id(),
            );
        }
        app.update();

        let retired = first_batch[1];
        app.world_mut().entity_mut(retired).remove::<Transform>();
        let capture_a = app
            .world_mut()
            .spawn((
                NexusRigidBody::Dynamic,
                NexusCollider::rectangle(Vec2::splat(0.4)),
            ))
            .id();
        let capture_b = app
            .world_mut()
            .spawn((NexusRigidBody::Dynamic, NexusCollider::ball(0.6)))
            .id();
        app.update();
        app.world_mut()
            .entity_mut(retired)
            .insert(Transform::from_xyz(9.0, 7.0, 0.0));
        app.update();

        let bridge = app
            .world()
            .resource::<NexusPhysicsStatus>()
            .0
            .lock()
            .unwrap();
        assert!(bridge.progress.error.is_none());
        assert_eq!(bridge.deck[1].edits.removals, [retired]);
        assert_eq!(
            bridge.deck[1]
                .edits
                .additions
                .iter()
                .map(|body| body.entity)
                .collect::<Vec<_>>(),
            [capture_a, capture_b]
        );
        let [replacement] = &bridge.deck[2].edits.additions[..] else {
            panic!("expected one restored physical body");
        };
        assert_eq!(replacement.entity, retired);
        assert_eq!(replacement.transform.translation, Vec3::new(9.0, 7.0, 0.0));

        let mut slots = BodySlots::default();
        for (index, &entity) in first_batch.iter().enumerate() {
            slots.add(entity, index as u32, 1);
        }
        let pending = slots.positions[&retired];
        let mut deltas = EntityHashMap::default();
        slots.remove(&[retired], &[(3, 1)], &mut deltas);
        slots.add(retired, 3, 3);
        assert_eq!(deltas[&first_batch[3]], Some(1));
        assert_eq!(deltas[&retired], None);
        assert_eq!(slots.positions[&first_batch[3]].created_tick, 1);
        assert_eq!(pending.created_tick, 1);
        assert_eq!(slots.positions[&retired].created_tick, 3);
    }
}
