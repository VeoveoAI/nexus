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
    prelude::{BuiltInNexusPipeline, NexusCapacities, NexusPipelineMask, NexusState, RbdCoupling},
    rapier::prelude::{
        Collider, ColliderBuilder, FixedJointBuilder, GenericJoint, PrismaticJointBuilder,
        RevoluteJointBuilder, RigidBody, RigidBodyBuilder,
    },
    rbd::{
        math::Pose,
        pipeline::{RbdCapacities, RbdResizePolicy, RbdState, max_collision_pairs},
    },
};

mod collision_geometry;
mod interaction;
mod interaction_gpu;
mod observation;
mod presentation;

pub use bevy_nexus_shared::particle_measurement::{
    NexusParticleMeasurements, NexusParticlePlane, NexusParticlePosition, NexusParticleProbe,
    NexusParticleRegion, NexusParticleRegionSample, NexusParticleSlot,
};
pub use collision_geometry::NexusCollisionGeometry;
pub use interaction::{
    NexusInteractionPlugin, NexusInteractionStatus, NexusInteractions, NexusParticleTool,
    NexusParticleToolStatus, NexusPick, NexusPickHit, NexusPickOutcome, NexusPointSpring,
    NexusSpringStatus,
};
pub use nexus2d::rbd::pipeline::CollisionGeometryStats;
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
    /// Velocity-driven body that moves a coupled one-way MPM boundary.
    KinematicVelocity,
}

#[derive(Component, Clone, Debug, PartialEq)]
#[component(immutable)]
/// A planar shape on its body root or a direct collider child.
/// Child entities supply a unit-scale XY `Transform` and use the sealed startup layout.
pub struct NexusCollider {
    pub shape: NexusColliderShape,
    pub density: f32,
    pub friction: f32,
    pub friction_combine_rule: CoefficientCombineRule,
    pub collision_groups: InteractionGroups,
    /// Translation in the body frame, or in the local frame of a collider child.
    pub local_translation: Vec2,
    /// Counterclockwise rotation in radians in the same frame as `local_translation`.
    pub local_angle: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum NexusColliderShape {
    Rectangle { half_extents: Vec2 },
    Ball { radius: f32 },
    CapsuleY { half_height: f32, radius: f32 },
    Shared(NexusCollisionGeometry),
}

impl NexusCollider {
    pub fn rectangle(half_extents: Vec2) -> Self {
        Self::new(NexusColliderShape::Rectangle { half_extents })
    }

    pub fn ball(radius: f32) -> Self {
        Self::new(NexusColliderShape::Ball { radius })
    }

    pub fn capsule_y(half_height: f32, radius: f32) -> Self {
        Self::new(NexusColliderShape::CapsuleY {
            half_height,
            radius,
        })
    }

    /// Create a collider that reuses prepared geometry in a sealed scene.
    pub fn shared(geometry: NexusCollisionGeometry) -> Self {
        Self::new(NexusColliderShape::Shared(geometry))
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
pub enum NexusMpmBoundary {
    Stick,
    Separate { friction: f32 },
}

impl NexusMpmBoundary {
    fn condition(self) -> Option<BoundaryCondition> {
        match self {
            Self::Stick => Some(BoundaryCondition::stick()),
            Self::Separate { friction } if friction.is_finite() && friction >= 0.0 => {
                Some(BoundaryCondition::separate(friction))
            }
            _ => None,
        }
    }
}

/// Starting velocity of a planar body, in world units and radians per second.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
#[component(immutable)]
pub struct NexusInitialVelocity {
    pub linear: Vec2,
    pub angular: f32,
}

/// A supported impulse constraint between two planar bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NexusJointKind {
    Fixed,
    Revolute {
        /// Optional angular travel in radians, in increasing order.
        limits: Option<[f32; 2]>,
    },
    Prismatic {
        /// Unit slide axis in both bodies' local frames.
        axis: Dir2,
        /// Optional signed travel in world units, in increasing order.
        limits: Option<[f32; 2]>,
    },
}

/// An immutable impulse joint authored with the scene before the first tick.
/// Each anchor is expressed in its corresponding body's local frame.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[component(immutable)]
pub struct NexusJoint {
    #[entities]
    pub parent: Entity,
    #[entities]
    pub child: Entity,
    pub anchor_parent: Vec2,
    pub anchor_child: Vec2,
    pub kind: NexusJointKind,
}

impl NexusJoint {
    fn descriptor(self) -> Result<GenericJoint, &'static str> {
        if !self.anchor_parent.is_finite() || !self.anchor_child.is_finite() {
            return Err("anchors must be finite");
        }

        let mut joint: GenericJoint = match self.kind {
            NexusJointKind::Fixed => FixedJointBuilder::new().into(),
            NexusJointKind::Revolute { limits } => {
                let mut builder = RevoluteJointBuilder::new();
                if let Some(limits) = limits {
                    validate_joint_limits(limits)?;
                    builder = builder.limits(limits);
                }
                builder.into()
            }
            NexusJointKind::Prismatic { axis, limits } => {
                let mut builder = PrismaticJointBuilder::new(axis.as_vec2());
                if let Some(limits) = limits {
                    validate_joint_limits(limits)?;
                    builder = builder.limits(limits);
                }
                builder.into()
            }
        };
        joint.set_local_anchor1(self.anchor_parent);
        joint.set_local_anchor2(self.anchor_child);
        Ok(joint)
    }
}

fn validate_joint_limits([minimum, maximum]: [f32; 2]) -> Result<(), &'static str> {
    if minimum.is_finite() && maximum.is_finite() && minimum <= maximum {
        Ok(())
    } else {
        Err("limits must be finite and in increasing order")
    }
}

/// Fixed impulse joint expressed with just two entities and local anchors.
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

impl From<NexusFixedJoint> for NexusJoint {
    fn from(joint: NexusFixedJoint) -> Self {
        Self {
            parent: joint.first,
            child: joint.second,
            anchor_parent: joint.anchor_first,
            anchor_child: joint.anchor_second,
            kind: NexusJointKind::Fixed,
        }
    }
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
    /// Named slots and region measurements on explicitly requested observations.
    pub particle_measurements: Option<NexusParticleMeasurements>,
}

impl Default for NexusMpmSettings {
    fn default() -> Self {
        Self {
            particle_capacity: 65_536,
            grid_capacity: 32_768,
            cell_width: 1.0,
            substeps: 20,
            colors: Vec::new(),
            surge_histogram: None,
            particle_measurements: None,
        }
    }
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
    /// Maximum authored collider count. Defaults to the body reservation.
    pub collider_capacity: Option<u32>,
    pub joint_capacity: u32,
    pub collision_pair_capacity: u32,
    pub solver_colors: u32,
    /// Optional minimum Topo-GC round budget, independent of the color reservation.
    pub solver_coloring_round_floor: Option<u32>,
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
            collider_capacity: None,
            joint_capacity: 128,
            collision_pair_capacity: 8192,
            solver_colors: 16,
            solver_coloring_round_floor: None,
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

#[derive(Clone, Debug, serde::Serialize)]
pub struct NexusContactHealth {
    /// Effective broad-phase candidate reservation.
    pub collision_pair_capacity: u32,
    /// Largest number of active constraints routed to the unsolved bucket in any tick.
    pub peak_unsolved_constraints: u32,
    /// First tick where pair demand reached or exceeded the reservation.
    pub first_pair_limit_tick: Option<u32>,
    /// First tick where the scheduled rounds did not confirm convergence.
    pub first_coloring_failure_tick: Option<u32>,
    /// First tick where any active constraints were routed to the unsolved bucket.
    pub first_unsolved_constraint_tick: Option<u32>,
}

impl NexusContactHealth {
    fn failures(&self) -> [(Option<u32>, &'static str); 3] {
        [
            (
                self.first_pair_limit_tick,
                "collision pair capacity reached",
            ),
            (
                self.first_coloring_failure_tick,
                "contact coloring failed to converge",
            ),
            (
                self.first_unsolved_constraint_tick,
                "active contact constraints entered the unsolved bucket",
            ),
        ]
    }

    fn first_invalid_tick(&self) -> Option<u32> {
        self.failures()
            .into_iter()
            .filter_map(|(tick, _)| tick)
            .min()
    }

    fn error_at(&self, tick: u32) -> String {
        let reasons = self
            .failures()
            .into_iter()
            .filter_map(|(failure, reason)| (failure == Some(tick)).then_some(reason))
            .collect::<Vec<_>>()
            .join(", ");
        format!("Nexus planar physics audit failed at tick {tick}: {reasons}")
    }
}

#[derive(Clone, Debug)]
pub struct NexusPhysicsObservation {
    pub tick: u64,
    pub poses: Vec<NexusObservedPose>,
    pub missing: Vec<Entity>,
    pub readback_bytes: u64,
    pub peak_pairs: u32,
    pub first_invalid_tick: Option<u32>,
    /// Contact audit over all submitted ticks through this observation.
    pub contact_health: NexusContactHealth,
    pub surge: Option<SurgeFront>,
    pub measured_particles: Vec<NexusParticlePosition>,
    pub particle_regions: Vec<NexusParticleRegionSample>,
}

#[derive(Clone, Debug, Default)]
pub struct NexusPhysicsProgress {
    pub shared_device: bool,
    pub submitted_tick: u64,
    pub active_bodies: usize,
    pub active_colliders: u32,
    pub collision_geometry: CollisionGeometryStats,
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
    /// Scheduled Topo-GC rounds for the latest tick if it used rigid contact coloring.
    pub coloring_round_budget: Option<u32>,
    #[cfg(feature = "gpu-timing")]
    pub gpu_step: Option<NexusGpuStepTiming>,
    pub latest_observation: Option<NexusPhysicsObservation>,
    pub error: Option<String>,
}

#[derive(Clone, Default, Resource)]
pub struct NexusPhysicsStatus(Arc<Mutex<Bridge>>);

impl NexusPhysicsStatus {
    /// Latest fixed tick submitted on the shared device.
    pub fn submitted_tick(&self) -> u64 {
        self.0
            .lock()
            .expect("Nexus planar bridge")
            .progress
            .submitted_tick
    }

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
    spring: Option<NexusPointSpring>,
    tool: Option<(Entity, NexusParticleTool)>,
}

struct Scene {
    bodies: Vec<Body>,
    joints: Vec<(Entity, NexusJoint)>,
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

#[derive(Clone, PartialEq)]
struct ChildCollider {
    entity: Entity,
    collider: NexusCollider,
    transform: Transform,
}

#[derive(Clone, PartialEq)]
struct BodyTopology {
    kind: NexusRigidBody,
    collider: Option<NexusCollider>,
    children: Vec<ChildCollider>,
    parented: bool,
    boundary: Option<NexusMpmBoundary>,
    velocity: NexusInitialVelocity,
}

impl BodyTopology {
    fn collider_count(&self) -> usize {
        usize::from(self.collider.is_some()) + self.children.len()
    }

    fn requires_sealed_world(&self) -> bool {
        self.boundary.is_some()
            || !self.children.is_empty()
            || self
                .collider
                .as_ref()
                .is_some_and(|c| matches!(c.shape, NexusColliderShape::Shared(_)))
    }
}

#[derive(Resource, Default)]
struct AuthoredTopology {
    dirty_body_order: Vec<Entity>,
    dirty_bodies: EntityHashSet,
    dirty_collider_children: EntityHashSet,
    replaced_child_transforms: EntityHashSet,
    collider_children: EntityHashMap<(Entity, ChildCollider)>,
    dirty_joint_order: Vec<Entity>,
    dirty_joints: EntityHashSet,
    bodies: EntityHashMap<BodyTopology>,
    joints: EntityHashMap<NexusJoint>,
    sealed: bool,
}

impl AuthoredTopology {
    fn mark_joint(&mut self, entity: Entity) {
        if self.dirty_joints.insert(entity) {
            self.dirty_joint_order.push(entity);
        }
    }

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
        .add_observer(collider_inserted::<NexusRigidBody>)
        .add_observer(collider_removed::<NexusRigidBody>)
        .add_observer(collider_inserted::<NexusCollider>)
        .add_observer(collider_removed::<NexusCollider>)
        .add_observer(body_inserted::<NexusMpmBoundary>)
        .add_observer(body_removed::<NexusMpmBoundary>)
        .add_observer(body_inserted::<NexusInitialVelocity>)
        .add_observer(body_removed::<NexusInitialVelocity>)
        .add_observer(collider_inserted::<ChildOf>)
        .add_observer(collider_removed::<ChildOf>)
        .add_observer(collider_inserted::<Transform>)
        .add_observer(collider_removed::<Transform>)
        .add_observer(joint_inserted::<NexusFixedJoint>)
        .add_observer(joint_removed::<NexusFixedJoint>)
        .add_observer(joint_inserted::<NexusJoint>)
        .add_observer(joint_removed::<NexusJoint>)
        .configure_sets(FixedUpdate, NexusFixedInput.run_if(can_author))
        .add_systems(FixedPostUpdate, seal);
}

pub fn nexus_wgpu_settings() -> WgpuSettings {
    WgpuSettings {
        priority: WgpuSettingsPriority::Functionality,
        ..default()
    }
}

fn joint_inserted<C: Component>(event: On<Insert<C>>, mut topology: ResMut<AuthoredTopology>) {
    topology.mark_joint(event.entity);
}

fn joint_removed<C: Component>(event: On<Remove<C>>, mut topology: ResMut<AuthoredTopology>) {
    topology.mark_joint(event.entity);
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

type ColliderEntities<'w, 's> =
    Query<'w, 's, (Has<NexusRigidBody>, Has<NexusCollider>, Has<ChildOf>)>;

fn collider_inserted<C: Component>(
    event: On<Insert<C>>,
    collider_entities: ColliderEntities,
    mut topology: ResMut<AuthoredTopology>,
) {
    mark_collider_event::<C>(event.entity, &collider_entities, &mut topology);
}

fn collider_removed<C: Component>(
    event: On<Remove<C>>,
    collider_entities: ColliderEntities,
    mut topology: ResMut<AuthoredTopology>,
) {
    mark_collider_event::<C>(event.entity, &collider_entities, &mut topology);
}

fn mark_collider_event<C: Component>(
    entity: Entity,
    entities: &ColliderEntities,
    topology: &mut AuthoredTopology,
) {
    let (body, collider, child) = entities.get(entity).unwrap_or_default();
    if body || topology.bodies.contains_key(&entity) {
        topology.mark_body(entity);
    }
    if (collider && child) || topology.collider_children.contains_key(&entity) {
        topology.dirty_collider_children.insert(entity);
        if std::any::TypeId::of::<C>() == std::any::TypeId::of::<Transform>() {
            topology.replaced_child_transforms.insert(entity);
        }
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
        Option<&'static NexusCollider>,
        &'static Transform,
        Has<ChildOf>,
        Option<&'static NexusMpmBoundary>,
        Option<&'static NexusInitialVelocity>,
        Option<&'static Children>,
    ),
>;

type ColliderChildren<'w, 's> = Query<
    'w,
    's,
    (&'static NexusCollider, &'static Transform, &'static ChildOf),
    Without<NexusRigidBody>,
>;

type JointEntities = Or<(With<NexusJoint>, With<NexusFixedJoint>)>;
type Joints<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Option<&'static NexusJoint>,
        Option<&'static NexusFixedJoint>,
    ),
    JointEntities,
>;

#[derive(SystemParam)]
struct Authored<'w, 's> {
    bodies: Bodies<'w, 's>,
    children: ColliderChildren<'w, 's>,
    joints: Joints<'w, 's>,
    emitters: Query<'w, 's, (), With<NexusParticleEmitter>>,
    batches: ResMut<'w, Messages<NexusParticleBatch>>,
    springs: Query<'w, 's, &'static NexusPointSpring>,
    tools: Query<'w, 's, (Entity, &'static NexusParticleTool)>,
}

impl Authored<'_, '_> {
    fn joint(&self, entity: Entity) -> Result<Option<NexusJoint>, String> {
        match self.joints.get(entity) {
            Ok((_, Some(_), Some(_))) => Err(format!(
                "Nexus planar joint {entity} has both NexusJoint and NexusFixedJoint"
            )),
            Ok((_, Some(joint), None)) => Ok(Some(*joint)),
            Ok((_, None, Some(joint))) => Ok(Some((*joint).into())),
            _ => Ok(None),
        }
    }

    fn child(&self, entity: Entity) -> Option<(Entity, ChildCollider)> {
        let (collider, transform, relation) = self.children.get(entity).ok()?;
        Some((
            relation.parent(),
            ChildCollider {
                entity,
                collider: collider.clone(),
                transform: *transform,
            },
        ))
    }

    fn capture_body(
        &self,
        entity: Entity,
        cached: &mut EntityHashMap<(Entity, ChildCollider)>,
    ) -> Option<Body> {
        let (_, kind, inline, transform, parented, boundary, velocity, children) =
            self.bodies.get(entity).ok()?;
        let children: Vec<_> = children
            .into_iter()
            .flat_map(|children| children.iter())
            .filter_map(|child| {
                if let Some((owner, descriptor)) = cached.get(&child)
                    && *owner == entity
                {
                    return Some(descriptor.clone());
                }
                let (owner, descriptor) = self.child(child)?;
                cached.insert(child, (owner, descriptor.clone()));
                Some(descriptor)
            })
            .collect();
        if inline.is_none() && children.is_empty() {
            return None;
        }
        Some(Body {
            entity,
            transform: *transform,
            topology: BodyTopology {
                kind: *kind,
                collider: inline.cloned(),
                children,
                parented,
                boundary: boundary.copied(),
                velocity: velocity.copied().unwrap_or_default(),
            },
        })
    }
}

fn refresh_collider_children(topology: &mut AuthoredTopology, authored: &Authored) {
    let mut dirty = std::mem::take(&mut topology.dirty_collider_children);
    for child in dirty.drain() {
        let previous = topology.collider_children.remove(&child);
        if let Some((owner, _)) = &previous {
            topology.mark_body(*owner);
        }
        if let Some((owner, mut descriptor)) = authored.child(child)
            && authored.bodies.contains(owner)
        {
            // Ordinary writes are initial-only. Only explicit transform
            // replacement or movement to another root refreshes the local pose.
            if let Some((old_owner, old_descriptor)) = previous
                && old_owner == owner
                && !topology.replaced_child_transforms.contains(&child)
            {
                descriptor.transform = old_descriptor.transform;
            }
            topology
                .collider_children
                .insert(child, (owner, descriptor));
            topology.mark_body(owner);
        }
    }
    topology.dirty_collider_children = dirty;
    topology.replaced_child_transforms.clear();
}

fn seal(
    time: Res<Time<Fixed>>,
    status: Res<NexusPhysicsStatus>,
    limit: Res<PendingTicks>,
    mut topology: ResMut<AuthoredTopology>,
    mut authored: Authored,
    interactions: Option<Res<NexusInteractions>>,
) {
    let mut bridge = status.0.lock().expect("Nexus planar bridge");
    if !check_capacity(&mut bridge, limit.0) {
        return;
    }
    refresh_collider_children(&mut topology, &authored);
    let mut edits = BodyEdits::default();
    let scene = if bridge.sealed == 0 {
        let bodies: Vec<_> = authored
            .bodies
            .iter()
            .filter_map(|(entity, ..)| {
                authored.capture_body(entity, &mut topology.collider_children)
            })
            .collect();
        topology.bodies.extend(
            bodies
                .iter()
                .map(|body| (body.entity, body.topology.clone())),
        );
        let preexisting = authored
            .joints
            .iter()
            .map(|(entity, ..)| entity)
            .filter(|entity| !topology.dirty_joints.contains(entity));
        let mut joints = Vec::with_capacity(topology.dirty_joint_order.len());
        for entity in preexisting.chain(topology.dirty_joint_order.iter().copied()) {
            match authored.joint(entity) {
                Ok(Some(joint)) => joints.push((entity, joint)),
                Ok(None) => {}
                Err(error) => {
                    bridge.progress.error = Some(error);
                    return;
                }
            }
        }
        topology.joints.extend(joints.iter().copied());
        topology.sealed = !joints.is_empty()
            || bodies
                .iter()
                .any(|body| body.topology.requires_sealed_world());
        Some(Scene { bodies, joints })
    } else {
        match collect_body_edits(&mut topology, &authored) {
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
            .map(|body| (body.entity, body.topology.clone())),
    );
    bridge.sealed += 1;
    let number = bridge.sealed;
    let spring = interactions.as_ref().and_then(|interactions| {
        let mut springs = authored.springs.iter().copied();
        let spring = springs.next();
        if springs.next().is_some() {
            interactions.warn("Nexus supports one active planar point spring");
            None
        } else if spring.is_some_and(|spring| !spring.valid()) {
            interactions.warn("invalid Nexus planar point spring parameters");
            None
        } else {
            spring
        }
    });
    let tool = interactions.as_ref().and_then(|interactions| {
        let mut tools = authored.tools.iter();
        let tool = tools.next().map(|(entity, tool)| (entity, *tool));
        if tools.next().is_some() {
            interactions.warn("Nexus supports one active planar particle tool");
            None
        } else if tool.is_some_and(|(_, tool)| !tool.valid()) {
            interactions.warn("invalid Nexus planar particle tool parameters");
            None
        } else {
            tool
        }
    });
    bridge.deck.push_back(Tick {
        number,
        duration: time.delta(),
        scene,
        edits,
        batches,
        spring,
        tool,
    });
    topology.dirty_body_order.clear();
    topology.dirty_bodies.clear();
    topology.dirty_joint_order.clear();
    topology.dirty_joints.clear();
}

fn collect_body_edits(
    topology: &mut AuthoredTopology,
    authored: &Authored,
) -> Result<BodyEdits, String> {
    for &entity in &topology.dirty_joint_order {
        if topology.joints.get(&entity) != authored.joint(entity)?.as_ref() {
            return Err(format!(
                "Nexus planar joint {entity} must be authored before tick 1"
            ));
        }
    }

    let mut edits = BodyEdits::default();
    for &entity in &topology.dirty_body_order {
        let previous = topology.bodies.get(&entity);
        let current = authored.capture_body(entity, &mut topology.collider_children);
        if previous == current.as_ref().map(|body| &body.topology) {
            continue;
        }
        if topology.sealed
            || current
                .as_ref()
                .is_some_and(|body| body.topology.requires_sealed_world())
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
    kind: NexusRigidBody,
}

#[derive(Default)]
struct BodySlots {
    positions: EntityHashMap<BodySlot>,
    entities: Arc<Vec<Entity>>,
}

impl BodySlots {
    fn add(&mut self, entity: Entity, index: u32, created_tick: u64, kind: NexusRigidBody) {
        debug_assert_eq!(self.entities.len(), index as usize);
        Arc::make_mut(&mut self.entities).push(entity);
        self.positions.insert(
            entity,
            BodySlot {
                index,
                created_tick,
                kind,
            },
        );
    }

    fn remove(
        &mut self,
        entities: &[Entity],
        remaps: &[(u32, u32)],
        visual_deltas: &mut EntityHashMap<Option<u32>>,
    ) {
        let ordered = Arc::make_mut(&mut self.entities);
        for entity in entities {
            self.positions.remove(entity);
            visual_deltas.insert(*entity, None);
        }
        for &(from, into) in remaps {
            let entity = ordered[from as usize];
            ordered[into as usize] = entity;
            self.positions.get_mut(&entity).expect("live remap").index = into;
            visual_deltas.insert(entity, Some(into));
        }
        ordered.truncate(ordered.len() - entities.len());
    }
}

#[derive(Resource)]
struct Runtime {
    backend: GpuBackend,
    pipeline: BuiltInNexusPipeline,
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
    interactions: Option<interaction_gpu::Interactions>,
}

#[derive(SystemParam)]
struct InitializationDevice<'w> {
    device: Res<'w, RenderDevice>,
    adapter: Res<'w, RenderAdapter>,
    instance: Res<'w, RenderInstance>,
    queue: Res<'w, RenderQueue>,
}

fn initialize(
    mut commands: Commands,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
    graphics: InitializationDevice,
    interactions: Option<Res<NexusInteractions>>,
) {
    let InitializationDevice {
        device,
        adapter,
        instance,
        queue,
    } = graphics;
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
    let requested_pairs = settings.collision_pair_capacity;
    let supported_pairs = max_collision_pairs(&backend);
    if requested_pairs > supported_pairs {
        status.fail(format!(
            "Nexus requires {requested_pairs} collision-pair slots, but the shared device supports {supported_pairs}"
        ));
        return;
    }
    let mut pipeline = BuiltInNexusPipeline::default();
    if let Err(error) = pipeline.preload_pipelines(&backend, NexusPipelineMask::RBD) {
        status.fail(error.to_string());
        return;
    }
    let mut capacities = NexusCapacities::default()
        .rbd_bodies(settings.body_capacity)
        .rbd_collisions(settings.collision_pair_capacity)
        .rbd_resize_policy(RbdResizePolicy::Fixed);
    capacities.rbd.solver_colors_resize_policy = RbdResizePolicy::Fixed;
    capacities.rbd.scheduling_feedback = cfg!(target_arch = "wasm32");
    capacities.rbd.solver_colors = settings.solver_colors;
    capacities.rbd.solver_coloring_round_floor = settings.solver_coloring_round_floor;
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
        interactions: interactions.map(|hub| interaction_gpu::Interactions::new((*hub).clone())),
    });
    let mut bridge = status.0.lock().expect("Nexus planar bridge");
    bridge.progress.shared_device = true;
    #[cfg(feature = "gpu-timing")]
    {
        bridge.progress.gpu_step = initial_timing;
    }
    bridge.progress.deterministic = settings.deterministic;
}

fn planar_pose(transform: Transform) -> Option<Pose> {
    if !transform.rotation.is_normalized() || !transform.translation.is_finite() {
        return None;
    }
    let rotation = transform.rotation.to_scaled_axis();
    (rotation.is_finite() && rotation.truncate().length_squared() <= 1.0e-10)
        .then(|| Pose::new(transform.translation.truncate(), rotation.z))
}

fn build_body(body: &Body) -> Result<(RigidBody, RbdCoupling), String> {
    let entity = body.entity;
    let topology = &body.topology;
    let Some(pose) = planar_pose(body.transform).filter(|_| !topology.parented) else {
        return Err(format!("invalid planar body {entity}"));
    };
    let has_mass = topology
        .collider
        .as_ref()
        .is_some_and(|collider| collider.density > 0.0)
        || topology
            .children
            .iter()
            .any(|child| child.collider.density > 0.0);
    let velocity = topology.velocity;
    if !velocity.linear.is_finite() || !velocity.angular.is_finite() {
        return Err(format!("invalid initial planar velocity for {entity}"));
    }
    let builder = match topology.kind {
        NexusRigidBody::Fixed => RigidBodyBuilder::fixed(),
        NexusRigidBody::KinematicVelocity if topology.boundary.is_some() => {
            RigidBodyBuilder::kinematic_velocity_based()
        }
        NexusRigidBody::KinematicVelocity => {
            return Err(format!(
                "Nexus velocity-driven body {entity} needs a one-way MPM boundary"
            ));
        }
        NexusRigidBody::Dynamic if has_mass => RigidBodyBuilder::dynamic(),
        NexusRigidBody::Dynamic => {
            return Err(format!(
                "dynamic body {entity} requires a positive-density collider"
            ));
        }
    };
    let coupling = if let Some(boundary) = topology.boundary {
        let condition = boundary.condition().filter(|_| {
            topology.kind != NexusRigidBody::Dynamic
                && topology.collider.is_some()
                && topology.children.is_empty()
        });
        let Some(condition) = condition else {
            return Err(format!(
                "planar MPM boundary {entity} requires a fixed or velocity-driven body, one inline collider and valid boundary mode"
            ));
        };
        RbdCoupling::MpmOneWay(condition)
    } else {
        RbdCoupling::None
    };
    let rigid = builder
        .pose(pose)
        .linvel(velocity.linear)
        .angvel(velocity.angular)
        .build();
    Ok((rigid, coupling))
}

fn build_collider(
    entity: Entity,
    shape: &NexusCollider,
    body: NexusRigidBody,
) -> Result<Collider, String> {
    if !shape.friction.is_finite()
        || shape.friction < 0.0
        || !shape.density.is_finite()
        || shape.density < 0.0
        || !shape.local_translation.is_finite()
        || !shape.local_angle.is_finite()
    {
        return Err(format!("invalid planar collider {entity}"));
    }
    let collider = match &shape.shape {
        NexusColliderShape::Rectangle { half_extents }
            if half_extents.is_finite() && half_extents.min_element() > 0.0 =>
        {
            ColliderBuilder::cuboid(half_extents.x, half_extents.y)
        }
        NexusColliderShape::Ball { radius } if radius.is_finite() && *radius > 0.0 => {
            ColliderBuilder::ball(*radius)
        }
        NexusColliderShape::CapsuleY {
            half_height,
            radius,
        } if half_height.is_finite()
            && *half_height > 0.0
            && radius.is_finite()
            && *radius > 0.0 =>
        {
            ColliderBuilder::capsule_y(*half_height, *radius)
        }
        NexusColliderShape::Shared(geometry) => {
            if geometry.requires_fixed_body() && body != NexusRigidBody::Fixed {
                return Err(format!(
                    "Nexus polyline collider {entity} requires a fixed body"
                ));
            }
            ColliderBuilder::new(geometry.shape().clone())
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
    Ok(collider)
}

fn prepare_free_body(body: &Body) -> Result<(RigidBody, Collider, Pose), String> {
    let (rigid_body, _) = build_body(body)?;
    let collider = build_collider(
        body.entity,
        body.topology
            .collider
            .as_ref()
            .expect("free body needs an inline collider"),
        body.topology.kind,
    )?;
    let local_pose = *collider.position();
    Ok((rigid_body, collider, local_pose))
}

struct PreparedBody {
    rigid: RigidBody,
    colliders: Vec<Collider>,
    coupling: RbdCoupling,
}

fn prepare_sealed_body(body: &Body) -> Result<PreparedBody, String> {
    let (rigid, coupling) = build_body(body)?;
    let mut colliders = Vec::with_capacity(body.topology.collider_count());
    if let Some(shape) = &body.topology.collider {
        colliders.push(build_collider(body.entity, shape, body.topology.kind)?);
    }
    for child in &body.topology.children {
        let Some(local) = planar_pose(child.transform)
            .filter(|_| child.transform.scale == Vec3::ONE && child.transform.translation.z == 0.0)
        else {
            return Err(format!(
                "planar collider child {} requires a rigid local XY transform with unit scale",
                child.entity
            ));
        };
        let mut collider = build_collider(child.entity, &child.collider, body.topology.kind)?;
        collider.set_position(local * *collider.position());
        colliders.push(collider);
    }
    Ok(PreparedBody {
        rigid,
        colliders,
        coupling,
    })
}

fn validate_reservations(
    bodies: usize,
    colliders: usize,
    settings: &NexusPhysicsSettings,
) -> Result<(), String> {
    if bodies > settings.body_capacity as usize {
        return Err(format!(
            "Nexus planar body reservation exceeded ({bodies} bodies, capacity {})",
            settings.body_capacity,
        ));
    }
    let capacity = settings.collider_capacity.unwrap_or(settings.body_capacity);
    if colliders > capacity as usize {
        return Err(format!(
            "Nexus planar collider reservation exceeded ({colliders} colliders, capacity {capacity})",
        ));
    }
    Ok(())
}

impl Runtime {
    fn begin_world(
        &mut self,
        scene: Scene,
        settings: &NexusPhysicsSettings,
        device: &wgpu::Device,
        dt: f32,
    ) -> Result<presentation::Binding, String> {
        let collider_count: usize = scene
            .bodies
            .iter()
            .map(|body| body.topology.collider_count())
            .sum();
        validate_reservations(scene.bodies.len(), collider_count, settings)?;
        if scene.joints.len() > settings.joint_capacity as usize {
            return Err("Nexus planar joint reservation exceeded".into());
        }
        let boundary_count = scene
            .bodies
            .iter()
            .filter(|body| body.topology.boundary.is_some())
            .count();
        if boundary_count > MAX_COLLISION_BODIES || (boundary_count > 0 && settings.mpm.is_none()) {
            return Err("invalid Nexus planar MPM boundary reservation".into());
        }
        if !scene.joints.is_empty()
            || scene
                .bodies
                .iter()
                .any(|body| body.topology.requires_sealed_world())
        {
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
        if rbd.num_active_colliders() as usize != collider_count {
            return Err(format!(
                "Nexus planar collider allocation mismatch: authored {collider_count}, GPU {}",
                rbd.num_active_colliders(),
            ));
        }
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
        let prepared = scene
            .bodies
            .iter()
            .map(prepare_sealed_body)
            .collect::<Result<Vec<_>, _>>()?;
        let mut ids = EntityHashMap::default();
        for (body, prepared) in scene.bodies.iter().zip(prepared) {
            let handle = self.state.insert_body(prepared.rigid, prepared.coupling);
            for collider in prepared.colliders {
                self.state.insert_collider_in(0, collider, Some(handle));
            }
            ids.insert(body.entity, (handle, body.topology.kind));
        }
        let authored_joints = scene.joints.len();
        for (entity, joint) in scene.joints {
            let Some((&(first, _), &(second, _))) = ids
                .get(&joint.parent)
                .zip(ids.get(&joint.child))
                .filter(|(a, b)| a.0 != b.0)
            else {
                return Err(format!(
                    "Nexus planar joint {entity} requires two distinct live bodies"
                ));
            };
            let data = joint
                .descriptor()
                .map_err(|reason| format!("invalid Nexus planar joint {entity}: {reason}"))?;
            self.state.insert_impulse_joint(first, second, data);
        }
        self.state.set_rbd_timestep(dt, settings.substeps);
        self.state
            .set_deterministic(&self.backend, settings.deterministic);
        self.state
            .finalize_now(&self.backend)
            .map_err(|error| error.to_string())?;
        let mut ordered_slots = Vec::with_capacity(ids.len());
        for (entity, (handle, kind)) in ids {
            let slot = self
                .state
                .rigid_body_gpu_index(0, handle)
                .ok_or_else(|| format!("missing planar body GPU slot for {entity}"))?;
            ordered_slots.push((slot, entity, kind));
        }
        ordered_slots.sort_unstable_by_key(|&(slot, _, _)| slot);
        for (slot, entity, kind) in ordered_slots {
            self.slots.add(entity, slot, 1, kind);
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
            self.slots.add(body.entity, slot, tick, body.topology.kind);
        }
        Ok(())
    }

    fn apply_body_edits(
        &mut self,
        edits: BodyEdits,
        tick: u64,
        settings: &NexusPhysicsSettings,
        visual_deltas: &mut EntityHashMap<Option<u32>>,
    ) -> Result<u64, String> {
        if edits.additions.is_empty() && edits.removals.is_empty() {
            return Ok(0);
        }
        let count = self.slots.entities.len() - edits.removals.len() + edits.additions.len();
        validate_reservations(count, count, settings)?;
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
                self.apply_body_edits(packet.edits, packet.number, settings, &mut visual_deltas)?,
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
        if let Some(interactions) = &mut self.interactions {
            interactions.point_tool(
                &self.backend,
                self.state.mpm.as_mut(),
                packet.number,
                dt,
                settings.mpm.as_ref().map_or(1, |mpm| mpm.substeps),
                packet.tool,
            )?;
            interactions.spring(
                device,
                queue,
                self.state.rbd.as_ref(),
                &self.slots,
                (packet.number, dt),
                packet.spring,
            );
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
        bridge.progress.coloring_round_budget = if self.slots.entities.is_empty() {
            None
        } else {
            self.state.run_stats.coloring_round_budget
        };
        bridge.progress.active_bodies = self.slots.entities.len();
        bridge.progress.active_colliders = self
            .state
            .rbd
            .as_ref()
            .expect("active planar RBD")
            .num_active_colliders();
        if self.tick == 1 {
            bridge.progress.collision_geometry = self
                .state
                .rbd
                .as_ref()
                .expect("active planar RBD")
                .collision_geometry();
        }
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
        let selection = bridge
            .exact
            .take_due(*tick, false)
            .map(|entities| (entities, true))
            .or_else(|| {
                let requested = std::mem::take(&mut bridge.inspect);
                (requested || (periodic && audit.last_tick() != *tick))
                    .then(|| (bridge.selection.clone(), requested))
            });
        drop(bridge);
        if let Some((selection, measure_particles)) = selection {
            audit.sample(
                device,
                queue,
                state,
                &slots.positions,
                *tick,
                (&selection, measure_particles),
            )?;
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
            let error = observation
                .first_invalid_tick
                .map(|tick| observation.contact_health.error_at(tick));
            let mut bridge = status.0.lock().expect("Nexus planar bridge");
            bridge.progress.mapped_readback_bytes += observation.readback_bytes;
            bridge.progress.latest_observation = Some(observation);
            if let Some(error) = error {
                return Err(error);
            }
        }
        {
            let runtime = &mut *runtime;
            if runtime.tick != 0
                && let Some(interactions) = &mut runtime.interactions
            {
                interactions.pick(
                    device,
                    &queue,
                    runtime.state.rbd.as_ref(),
                    &runtime.slots,
                    runtime.tick,
                );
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
            collision_pair_capacity: supported + 1,
            ..default()
        };
        let requested = settings.collision_pair_capacity;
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
            .spawn((NexusRigidBody::Fixed, collider.clone()))
            .id();
        let other = app
            .world_mut()
            .spawn((NexusRigidBody::Dynamic, collider.clone()))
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
                commands.spawn(collider.clone());
                commands
                    .spawn((NexusRigidBody::Dynamic, collider.clone()))
                    .despawn();
                commands.spawn(joint).despawn();
                commands
                    .entity(body)
                    .remove::<NexusCollider>()
                    .insert(collider.clone());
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
    fn typed_joint_descriptors_preserve_anchors_axes_and_limits() {
        let mut joint = NexusJoint {
            parent: Entity::PLACEHOLDER,
            child: Entity::PLACEHOLDER,
            anchor_parent: Vec2::new(2.0, 3.0),
            anchor_child: Vec2::new(-4.0, 5.0),
            kind: NexusJointKind::Prismatic {
                axis: Dir2::new(Vec2::new(-1.0, 1.0)).unwrap(),
                limits: Some([-1.5, 1.5]),
            },
        };
        let data = joint.descriptor().unwrap();
        let expected: GenericJoint = PrismaticJointBuilder::new(Vec2::new(-1.0, 1.0).normalize())
            .local_anchor1(joint.anchor_parent)
            .local_anchor2(joint.anchor_child)
            .limits([-1.5, 1.5])
            .into();
        assert_eq!(data, expected);

        joint.kind = NexusJointKind::Revolute {
            limits: Some([0.2, -0.2]),
        };
        assert!(joint.descriptor().is_err());
        joint.kind = NexusJointKind::Revolute {
            limits: Some([-0.2, 0.2]),
        };
        assert!(joint.descriptor().is_ok());
        joint.anchor_child = Vec2::splat(f32::NAN);
        assert!(joint.descriptor().is_err());
    }

    #[test]
    fn planar_joint_input_keeps_spawn_order_and_checks_only_effective_edits() {
        let mut app = app(20, 10);
        let bodies: Vec<_> = (0..3)
            .map(|_| {
                app.world_mut()
                    .spawn((NexusRigidBody::Dynamic, NexusCollider::ball(0.4)))
                    .id()
            })
            .collect();
        let hinge = NexusJoint {
            parent: bodies[0],
            child: bodies[1],
            anchor_parent: Vec2::ZERO,
            anchor_child: Vec2::Y,
            kind: NexusJointKind::Revolute { limits: None },
        };
        let hinge_entity = app.world_mut().spawn(hinge).id();
        let weld = NexusFixedJoint {
            first: bodies[1],
            second: bodies[2],
            anchor_first: Vec2::ZERO,
            anchor_second: Vec2::X,
        };
        let weld_entity = app.world_mut().spawn(weld).id();
        app.update();
        let status = app.world().resource::<NexusPhysicsStatus>().clone();
        {
            let bridge = status.0.lock().unwrap();
            assert_eq!(bridge.sealed, 2);
            assert_eq!(
                bridge.deck[0].scene.as_ref().unwrap().joints,
                [(hinge_entity, hinge), (weld_entity, weld.into())]
            );
            assert!(bridge.deck[1].scene.is_none());
        }

        let mut entity = app.world_mut().entity_mut(weld_entity);
        entity
            .remove::<NexusFixedJoint>()
            .insert(NexusJoint::from(weld));
        app.update();
        assert!(status.0.lock().unwrap().progress.error.is_none());

        app.world_mut().entity_mut(hinge_entity).insert(NexusJoint {
            anchor_child: Vec2::X,
            ..hinge
        });
        app.update();
        let bridge = status.0.lock().unwrap();
        assert_eq!(bridge.sealed, 4);
        assert!(
            bridge
                .progress
                .error
                .as_deref()
                .unwrap()
                .contains("must be authored before tick 1")
        );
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
    fn kinematic_boundary_preserves_signed_angular_velocity() {
        let mut body = Body {
            entity: Entity::PLACEHOLDER,
            transform: Transform::from_xyz(3., 1., 0.),
            topology: BodyTopology {
                kind: NexusRigidBody::KinematicVelocity,
                collider: Some(NexusCollider::rectangle(Vec2::ONE)),
                children: Vec::new(),
                parented: false,
                boundary: Some(NexusMpmBoundary::Stick),
                velocity: NexusInitialVelocity {
                    linear: Vec2::X,
                    angular: -2.0,
                },
            },
        };
        let prepared = prepare_sealed_body(&body).unwrap();
        assert!(prepared.rigid.is_kinematic());
        assert_eq!(prepared.rigid.linvel(), Vec2::X);
        assert_eq!(prepared.rigid.angvel(), -2.0);
        assert!(
            matches!(prepared.coupling, RbdCoupling::MpmOneWay(condition) if condition == BoundaryCondition::stick())
        );
        body.topology.boundary = None;
        assert!(prepare_sealed_body(&body).is_err());
    }

    #[test]
    fn shared_surface_preflight_distinguishes_geometry_and_capacity() {
        assert_eq!(
            NexusCollisionGeometry::polyline(vec![Vec2::ZERO, Vec2::X], Some(vec![[0, 2]]))
                .unwrap_err(),
            "Nexus polyline needs valid segment indices",
        );
        assert!(NexusCollisionGeometry::polyline(vec![Vec2::ZERO, Vec2::ZERO], None).is_err());
        let geometry = NexusCollisionGeometry::polyline(vec![Vec2::ZERO, Vec2::X], None).unwrap();
        assert_eq!(geometry, geometry.clone());
        let collider = NexusCollider::shared(geometry);
        let mut body = Body {
            entity: Entity::PLACEHOLDER,
            transform: Transform::default(),
            topology: BodyTopology {
                kind: NexusRigidBody::Dynamic,
                collider: Some(collider),
                children: Vec::new(),
                parented: false,
                boundary: None,
                velocity: NexusInitialVelocity::default(),
            },
        };
        assert!(body.topology.requires_sealed_world());
        let error = prepare_sealed_body(&body).err().unwrap();
        assert!(error.contains("requires a fixed body"));
        body.topology.kind = NexusRigidBody::Fixed;
        assert!(prepare_sealed_body(&body).is_ok());
        let settings = NexusPhysicsSettings {
            collider_capacity: Some(0),
            ..default()
        };
        let error =
            validate_reservations(1, body.topology.collider_count(), &settings).unwrap_err();
        assert!(error.contains("collider reservation exceeded"));
    }

    #[test]
    fn collider_local_pose_does_not_shift_the_body_origin() {
        let entity = World::new().spawn_empty().id();
        let collider = NexusCollider {
            local_translation: Vec2::new(2.0, 3.0),
            local_angle: std::f32::consts::FRAC_PI_2,
            ..NexusCollider::rectangle(Vec2::ONE)
        };
        let body = Body {
            entity,
            transform: Transform::from_xyz(4.0, 5.0, 0.0),
            topology: BodyTopology {
                kind: NexusRigidBody::Fixed,
                collider: Some(collider.clone()),
                children: Vec::new(),
                parented: false,
                boundary: None,
                velocity: NexusInitialVelocity::default(),
            },
        };

        let (rigid, shape, local_pose) = prepare_free_body(&body).unwrap();
        assert_eq!(rigid.position().translation, Vec2::new(4.0, 5.0));
        assert_eq!(shape.position(), &local_pose);
        assert_eq!(local_pose.translation, collider.local_translation);
        assert!((local_pose.rotation.angle() - collider.local_angle).abs() < 1.0e-6);
    }

    #[test]
    fn captures_child_only_and_inline_compounds_with_independent_reservations() {
        let mut app = app(10, 10);
        let inline = NexusCollider::rectangle(Vec2::ONE);
        let mixed = app.world_mut().spawn((NexusRigidBody::Fixed, inline)).id();
        let child_only = app
            .world_mut()
            .spawn((NexusRigidBody::Dynamic, Transform::from_xyz(7.0, 9.0, 0.0)))
            .id();
        for root in [mixed, child_only] {
            app.world_mut().spawn((
                NexusCollider {
                    local_translation: Vec2::X,
                    local_angle: -std::f32::consts::FRAC_PI_4,
                    ..NexusCollider::ball(0.5)
                },
                Transform::from_xyz(3.0, 4.0, 0.0)
                    .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                ChildOf(root),
            ));
        }
        app.update();

        let bridge = app
            .world()
            .resource::<NexusPhysicsStatus>()
            .0
            .lock()
            .unwrap();
        let scene = bridge.deck[0].scene.as_ref().unwrap();
        let collider_count = scene
            .bodies
            .iter()
            .map(|body| body.topology.collider_count())
            .sum();
        assert_eq!(scene.bodies.len(), 2);
        assert_eq!(collider_count, 3);
        let mut settings = NexusPhysicsSettings {
            body_capacity: 2,
            ..default()
        };
        assert!(
            validate_reservations(2, collider_count, &settings)
                .unwrap_err()
                .contains("collider reservation")
        );
        settings.collider_capacity = Some(3);
        assert!(validate_reservations(2, collider_count, &settings).is_ok());
        assert!(
            validate_reservations(3, collider_count, &settings)
                .unwrap_err()
                .contains("body reservation")
        );
        let prepare = |entity| {
            prepare_sealed_body(
                scene
                    .bodies
                    .iter()
                    .find(|body| body.entity == entity)
                    .unwrap(),
            )
            .unwrap()
        };
        let mixed = prepare(mixed);
        assert_eq!(mixed.colliders.len(), 2);
        assert_eq!(mixed.colliders[0].position(), &Pose::IDENTITY);
        let only = prepare(child_only);
        assert_eq!(only.rigid.position().translation, Vec2::new(7.0, 9.0));
        assert_eq!(only.colliders.len(), 1);
        let pose = only.colliders[0].position();
        assert!(pose.translation.abs_diff_eq(Vec2::new(3.0, 5.0), 1.0e-6));
        assert!((pose.rotation.angle() - std::f32::consts::FRAC_PI_4).abs() < 1.0e-6);
    }

    #[test]
    fn sealed_compounds_ignore_mutable_transforms_and_reject_child_reparenting() {
        let mut app = app(10, 10);
        let original = app.world_mut().spawn(NexusRigidBody::Fixed).id();
        let target = app
            .world_mut()
            .spawn((NexusRigidBody::Fixed, NexusCollider::ball(0.5)))
            .id();
        let child = app
            .world_mut()
            .spawn((
                NexusCollider::ball(0.5),
                Transform::IDENTITY,
                ChildOf(original),
            ))
            .id();
        app.update();
        app.world_mut()
            .get_mut::<Transform>(child)
            .unwrap()
            .translation
            .x = 7.0;
        app.world_mut()
            .entity_mut(original)
            .insert(Transform::IDENTITY);
        app.update();
        app.add_systems(
            FixedUpdate,
            (move |mut commands: Commands| {
                commands.entity(child).insert(ChildOf(target));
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
        assert_eq!(bridge.sealed, 2);
        let first_body = bridge.deck[0]
            .scene
            .as_ref()
            .unwrap()
            .bodies
            .iter()
            .find(|body| body.entity == original)
            .unwrap();
        assert_eq!(
            first_body.topology.children[0].transform,
            Transform::IDENTITY
        );
        assert!(
            bridge
                .progress
                .error
                .as_deref()
                .unwrap()
                .contains("sealed after tick 1")
        );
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
            slots.add(entity, index as u32, 1, NexusRigidBody::Dynamic);
        }
        let pending = slots.positions[&retired];
        let mut deltas = EntityHashMap::default();
        slots.remove(&[retired], &[(3, 1)], &mut deltas);
        slots.add(retired, 3, 3, NexusRigidBody::Dynamic);
        assert_eq!(deltas[&first_batch[3]], Some(1));
        assert_eq!(deltas[&retired], None);
        assert_eq!(slots.positions[&first_batch[3]].created_tick, 1);
        assert_eq!(pending.created_tick, 1);
        assert_eq!(slots.positions[&retired].created_tick, 3);
    }
}
