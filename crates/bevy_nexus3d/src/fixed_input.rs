use std::{collections::VecDeque, sync::Mutex, time::Duration};

use bevy::{
    camera::visibility::NoFrustumCulling,
    ecs::{
        entity::{EntityHashMap, EntityHashSet},
        system::SystemParam,
    },
    prelude::*,
};
use nexus_rbd3d::rapier::dynamics::GenericJoint;

use crate::{
    FrictionModel, NexusCollisionGeometry, NexusInteractions, NexusPhysicsSettings,
    NexusPointSpring,
};
use nexus_rbd3d::rapier::{dynamics::CoefficientCombineRule, geometry::InteractionGroups};

#[cfg(feature = "mpm")]
use crate::NexusParticleTool;
#[cfg(feature = "mpm")]
use crate::particles::{NexusMpmBoundary, NexusParticleBatch, NexusParticleEmitter};
#[cfg(feature = "robots")]
use crate::robots::{ImportedBody, ImportedJoint, NexusRobotMotorTarget, RobotStartup};

/// Rigid-body mode. Spawn with a [`NexusCollider`] and an initial world
/// [`Transform`] on an unparented entity.
#[derive(Clone, Copy, Component, Debug, PartialEq, Eq)]
#[component(immutable)]
#[require(Transform)]
pub enum NexusRigidBody {
    Fixed,
    Dynamic,
    /// Velocity-driven body that moves a coupled one-way MPM boundary.
    KinematicVelocity,
}

/// Index of a body's independent RBD environment. Omit this component for
/// environment zero. Membership is fixed once the body becomes live.
#[derive(Clone, Copy, Component, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[component(immutable)]
pub struct NexusEnvironment(pub u32);

/// Inline primitives and prepared, shared geometry.
#[derive(Clone, Debug, PartialEq)]
pub enum NexusColliderShape {
    Ball { radius: f32 },
    Cuboid { half_extents: Vec3 },
    CapsuleY { half_height: f32, radius: f32 },
    CapsuleZ { half_height: f32, radius: f32 },
    Shared(NexusCollisionGeometry),
}

/// Collider geometry and material. Dimensions do not inherit visual scale.
/// On a body root, the local pose is relative to the body. On a collider
/// child, it is relative to that child's initial local Transform.
#[derive(Clone, Component, Debug, PartialEq)]
#[component(immutable)]
pub struct NexusCollider {
    pub shape: NexusColliderShape,
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
    pub friction_combine_rule: CoefficientCombineRule,
    pub collision_groups: InteractionGroups,
    pub local_translation: Vec3,
    pub local_rotation: Quat,
}

impl NexusCollider {
    pub fn ball(radius: f32) -> Self {
        Self::new(NexusColliderShape::Ball { radius })
    }

    pub fn cuboid(half_extents: Vec3) -> Self {
        Self::new(NexusColliderShape::Cuboid { half_extents })
    }

    pub fn capsule_y(half_height: f32, radius: f32) -> Self {
        Self::new(NexusColliderShape::CapsuleY {
            half_height,
            radius,
        })
    }

    pub fn capsule_z(half_height: f32, radius: f32) -> Self {
        Self::new(NexusColliderShape::CapsuleZ {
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
            restitution: 0.0,
            friction_combine_rule: CoefficientCombineRule::Average,
            collision_groups: InteractionGroups::all(),
            local_translation: Vec3::ZERO,
            local_rotation: Quat::IDENTITY,
        }
    }
}

/// Uses a body-local transform to present the entity's usual Bevy mesh and material.
/// The body `Transform` supplies its initial physical pose and base mesh scale.
#[derive(Clone, Copy, Component, Debug, Default, PartialEq)]
#[component(immutable)]
#[require(NoFrustumCulling)]
pub struct NexusVisual(pub Transform);

/// Velocities at body creation, in world units per second and radians per second.
#[derive(Clone, Copy, Component, Debug, Default, PartialEq)]
#[component(immutable)]
pub struct NexusInitialVelocity {
    pub linear: Vec3,
    pub angular: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NexusJointKind {
    Impulse,
    Multibody,
}

/// Joint authored between two rigid-body entities before the first physics tick.
/// The descriptor must use enabled joints, default contact behavior and
/// default joint softness. Custom metadata belongs in an ECS component.
#[derive(Clone, Copy, Component, Debug, PartialEq)]
#[component(immutable)]
pub struct NexusJoint {
    #[entities]
    pub parent: Entity,
    #[entities]
    pub child: Entity,
    pub kind: NexusJointKind,
    pub data: GenericJoint,
}

/// Place fixed-tick physics authoring systems in this set in [`FixedUpdate`].
/// Commands are applied before the input packet is captured in `FixedPostUpdate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, SystemSet)]
pub struct NexusFixedInput;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ChildCollider {
    pub entity: Entity,
    pub collider: NexusCollider,
    pub local_pose: Transform,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BodyDescription {
    pub entity: Entity,
    pub environment: Option<NexusEnvironment>,
    pub body: NexusRigidBody,
    pub collider: Option<NexusCollider>,
    pub child_colliders: Vec<ChildCollider>,
    pub initial_pose: Transform,
    pub visual: Option<NexusVisual>,
    pub velocity: NexusInitialVelocity,
    pub parented: bool,
    #[cfg(feature = "mpm")]
    pub boundary: Option<NexusMpmBoundary>,
}

impl BodyDescription {
    pub fn environment(&self) -> NexusEnvironment {
        self.environment.unwrap_or_default()
    }

    pub fn collider_count(&self) -> usize {
        usize::from(self.collider.is_some()) + self.child_colliders.len()
    }

    pub fn has_shared_geometry(&self) -> bool {
        self.collider
            .as_ref()
            .is_some_and(|c| matches!(c.shape, NexusColliderShape::Shared(_)))
    }

    pub fn has_collider_children(&self) -> bool {
        !self.child_colliders.is_empty()
    }
}

#[derive(Debug)]
pub(crate) struct FixedPacket {
    pub tick: u64,
    pub duration: Duration,
    pub friction_model: FrictionModel,
    pub captures: Vec<BodyDescription>,
    pub removals: Vec<Entity>,
    pub joints: Vec<(Entity, Option<NexusJoint>)>,
    #[cfg(feature = "robots")]
    pub robot: RobotStartup,
    #[cfg(feature = "robots")]
    pub motor_targets: Vec<NexusRobotMotorTarget>,
    pub spring: Option<NexusPointSpring>,
    #[cfg(feature = "mpm")]
    pub tool: Option<(Entity, NexusParticleTool)>,
    #[cfg(feature = "mpm")]
    pub particles: Vec<NexusParticleBatch>,
}

#[derive(Default)]
pub(crate) struct FixedQueue {
    pub sealed: u64,
    pub packets: VecDeque<FixedPacket>,
    pub error: Option<String>,
    pub exact: bevy_nexus_shared::ExactObservation<Vec<Entity>>,
}

#[derive(Resource)]
struct InputQueue {
    shared: std::sync::Arc<Mutex<FixedQueue>>,
    capacity: usize,
}

#[derive(Default, Resource)]
struct DirtyBodies {
    initial: bool,
    order: Vec<Entity>,
    marked: EntityHashSet,
    collider_children: EntityHashMap<(Entity, ChildCollider)>,
    changed_colliders: EntityHashSet,
    replaced_child_transforms: EntityHashSet,
}

#[derive(Default, Resource)]
struct DirtyJoints {
    dirty: DirtyBodies,
    sealed: EntityHashMap<NexusJoint>,
}

impl DirtyBodies {
    fn mark(&mut self, entity: Entity) {
        if self.marked.insert(entity) {
            self.order.push(entity);
        }
    }

    fn mark_collider(&mut self, entity: Entity) {
        self.changed_colliders.insert(entity);
        self.mark(entity);
    }
}

type PhysicsTransformEntities<'w, 's> =
    Query<'w, 's, (), Or<(With<NexusRigidBody>, With<NexusCollider>)>>;

pub(crate) fn install(app: &mut App, shared: std::sync::Arc<Mutex<FixedQueue>>, capacity: usize) {
    app.init_resource::<NexusPhysicsSettings>()
        .insert_resource(InputQueue { shared, capacity })
        .init_resource::<DirtyBodies>()
        .init_resource::<DirtyJoints>()
        .add_observer(collider_inserted::<NexusRigidBody>)
        .add_observer(collider_inserted::<NexusCollider>)
        .add_observer(collider_removed::<NexusRigidBody>)
        .add_observer(collider_removed::<NexusCollider>)
        .add_observer(on_insert::<NexusVisual>)
        .add_observer(on_remove::<NexusVisual>)
        .add_observer(on_insert::<NexusInitialVelocity>)
        .add_observer(on_remove::<NexusInitialVelocity>)
        .add_observer(on_insert::<NexusEnvironment>)
        .add_observer(on_remove::<NexusEnvironment>)
        .add_observer(collider_inserted::<ChildOf>)
        .add_observer(collider_removed::<ChildOf>)
        .add_observer(
            |event: On<Insert<Transform>>,
             bodies: PhysicsTransformEntities,
             mut dirty: ResMut<DirtyBodies>| {
                if bodies.contains(event.entity) {
                    dirty.replaced_child_transforms.insert(event.entity);
                    dirty.mark_collider(event.entity);
                }
            },
        )
        .add_observer(
            |event: On<Remove<Transform>>,
             bodies: PhysicsTransformEntities,
             mut dirty: ResMut<DirtyBodies>| {
                if bodies.contains(event.entity) {
                    dirty.replaced_child_transforms.insert(event.entity);
                    dirty.mark_collider(event.entity);
                }
            },
        )
        .add_observer(
            |event: On<Insert<NexusJoint>>, mut dirty: ResMut<DirtyJoints>| {
                dirty.dirty.mark(event.entity)
            },
        )
        .add_observer(
            |event: On<Remove<NexusJoint>>, mut dirty: ResMut<DirtyJoints>| {
                dirty.dirty.mark(event.entity)
            },
        )
        .configure_sets(FixedUpdate, NexusFixedInput.run_if(can_author))
        .add_systems(FixedPostUpdate, seal_tick);
    #[cfg(feature = "robots")]
    app.add_message::<NexusRobotMotorTarget>();
    #[cfg(feature = "mpm")]
    app.add_message::<NexusParticleBatch>()
        .add_observer(on_insert::<NexusMpmBoundary>)
        .add_observer(on_remove::<NexusMpmBoundary>);
}

fn on_insert<C: Component>(event: On<Insert<C>>, mut dirty: ResMut<DirtyBodies>) {
    dirty.mark(event.entity);
}

fn on_remove<C: Component>(event: On<Remove<C>>, mut dirty: ResMut<DirtyBodies>) {
    dirty.mark(event.entity);
}

fn collider_inserted<C: Component>(event: On<Insert<C>>, mut dirty: ResMut<DirtyBodies>) {
    dirty.mark_collider(event.entity);
}

fn collider_removed<C: Component>(event: On<Remove<C>>, mut dirty: ResMut<DirtyBodies>) {
    dirty.mark_collider(event.entity);
}

fn can_author(input: Res<InputQueue>) -> bool {
    let mut shared = input.shared.lock().expect("Nexus fixed input lock");
    check_capacity(&mut shared, input.capacity)
}

fn check_capacity(shared: &mut FixedQueue, capacity: usize) -> bool {
    if shared.error.is_some() {
        return false;
    }
    if shared.packets.len() == capacity {
        shared.error = Some(format!(
            "Nexus fixed input backlog is full before tick {} ({capacity} pending ticks); increase NexusPhysicsSettings::pending_ticks or reduce app catch-up",
            shared.sealed + 1
        ));
        return false;
    }
    true
}

type AuthoredBodyQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static NexusRigidBody,
        Option<&'static NexusCollider>,
        &'static Transform,
        Option<&'static NexusVisual>,
        Option<&'static NexusInitialVelocity>,
        Has<ChildOf>,
        Option<&'static Children>,
        Option<&'static NexusEnvironment>,
    ),
>;

type ColliderChildQuery<'w, 's> = Query<
    'w,
    's,
    (&'static NexusCollider, &'static Transform, &'static ChildOf),
    Without<NexusRigidBody>,
>;

#[derive(SystemParam)]
struct AuthoredInputs<'w, 's> {
    bodies: AuthoredBodyQuery<'w, 's>,
    collider_children: ColliderChildQuery<'w, 's>,
    joints: Query<'w, 's, (Entity, &'static NexusJoint)>,
    #[cfg(feature = "robots")]
    robot_bodies: Query<'w, 's, &'static ImportedBody>,
    #[cfg(feature = "robots")]
    robot_joints: Query<'w, 's, &'static ImportedJoint>,
    #[cfg(feature = "robots")]
    motor_targets: ResMut<'w, Messages<NexusRobotMotorTarget>>,
    interactions: Option<Res<'w, NexusInteractions>>,
    springs: Query<'w, 's, &'static NexusPointSpring>,
    #[cfg(feature = "mpm")]
    tools: Query<'w, 's, (Entity, &'static NexusParticleTool)>,
    #[cfg(feature = "mpm")]
    particles: ResMut<'w, Messages<NexusParticleBatch>>,
    #[cfg(feature = "mpm")]
    emitters: Query<'w, 's, (), With<NexusParticleEmitter>>,
    #[cfg(feature = "mpm")]
    boundaries: Query<'w, 's, &'static NexusMpmBoundary>,
}

fn seal_tick(
    time: Res<Time<Fixed>>,
    settings: Res<NexusPhysicsSettings>,
    input: Res<InputQueue>,
    mut dirty: ResMut<DirtyBodies>,
    mut dirty_joints: ResMut<DirtyJoints>,
    authored: AuthoredInputs,
) {
    let AuthoredInputs {
        bodies,
        collider_children,
        joints,
        #[cfg(feature = "robots")]
        robot_bodies,
        #[cfg(feature = "robots")]
        robot_joints,
        #[cfg(feature = "robots")]
        mut motor_targets,
        interactions,
        springs,
        #[cfg(feature = "mpm")]
        tools,
        #[cfg(feature = "mpm")]
        mut particles,
        #[cfg(feature = "mpm")]
        emitters,
        #[cfg(feature = "mpm")]
        boundaries,
    } = authored;
    let mut shared = input.shared.lock().expect("Nexus fixed input lock");
    if !check_capacity(&mut shared, input.capacity) {
        return;
    }

    let initial = !dirty.initial;
    #[cfg(feature = "robots")]
    let mut robot = RobotStartup::default();
    #[cfg(feature = "robots")]
    let has_robot_bodies = !robot_bodies.is_empty();
    if initial {
        for (entity, ..) in &bodies {
            dirty.mark(entity);
        }
        dirty.initial = true;
        for (joint, _) in &joints {
            dirty_joints.dirty.mark(joint);
        }
    }

    // Only collider, relationship, and explicit Transform lifecycle events
    // refresh child descriptors. Mutable Transform writes are initial-only
    // authoring data and unrelated root edits must not promote them.
    for entity in std::mem::take(&mut dirty.changed_colliders) {
        let previous = dirty.collider_children.remove(&entity);
        if let Some((owner, _)) = &previous {
            dirty.mark(*owner);
        }
        if let Ok((collider, transform, child_of)) = collider_children.get(entity)
            && bodies.contains(child_of.parent())
        {
            let owner = child_of.parent();
            let retained_transform = previous
                .filter(|(original_owner, _)| {
                    *original_owner == owner && !dirty.replaced_child_transforms.contains(&entity)
                })
                .map_or(*transform, |(_, child)| child.local_pose);
            dirty.collider_children.insert(
                entity,
                (
                    owner,
                    ChildCollider {
                        entity,
                        collider: collider.clone(),
                        local_pose: retained_transform,
                    },
                ),
            );
            dirty.mark(owner);
        }
    }
    dirty.replaced_child_transforms.clear();

    let mut captures = Vec::new();
    let mut removals = Vec::new();
    let DirtyBodies {
        order,
        marked,
        collider_children: cached_children,
        ..
    } = &mut *dirty;
    for entity in order.drain(..) {
        let Ok((
            _,
            body,
            collider,
            initial_pose,
            visual,
            velocity,
            parented,
            children,
            environment,
        )) = bodies.get(entity)
        else {
            removals.push(entity);
            continue;
        };
        let child_colliders: Vec<_> = children
            .into_iter()
            .flat_map(|children| children.iter())
            .filter_map(|child| {
                if let Some((owner, description)) = cached_children.get(&child)
                    && *owner == entity
                {
                    return Some(description.clone());
                }
                let (collider, local_pose, _) = collider_children.get(child).ok()?;
                let description = ChildCollider {
                    entity: child,
                    collider: collider.clone(),
                    local_pose: *local_pose,
                };
                cached_children.insert(child, (entity, description.clone()));
                Some(description)
            })
            .collect();
        #[cfg(feature = "robots")]
        let imported = if has_robot_bodies && let Ok(body) = robot_bodies.get(entity) {
            if initial {
                robot.bodies.insert(entity, body.clone());
            }
            true
        } else {
            false
        };
        #[cfg(not(feature = "robots"))]
        let imported = false;
        if !imported && collider.is_none() && child_colliders.is_empty() {
            removals.push(entity);
            continue;
        }
        captures.push(BodyDescription {
            entity,
            environment: environment.copied(),
            body: *body,
            collider: collider.cloned(),
            child_colliders,
            initial_pose: *initial_pose,
            visual: visual.copied(),
            velocity: velocity.copied().unwrap_or_default(),
            parented,
            #[cfg(feature = "mpm")]
            boundary: boundaries.get(entity).ok().copied(),
        });
    }
    marked.clear();
    let DirtyJoints { dirty, sealed } = &mut *dirty_joints;
    let joints = dirty
        .order
        .drain(..)
        .filter_map(|entity| {
            let current = joints.get(entity).ok().map(|(_, joint)| *joint);
            if current == sealed.get(&entity).copied() {
                return None;
            }
            if initial && let Some(joint) = current {
                sealed.insert(entity, joint);
                #[cfg(feature = "robots")]
                if let Ok(joint) = robot_joints.get(entity) {
                    robot.joints.insert(entity, *joint);
                }
            }
            Some((entity, current))
        })
        .collect();
    dirty.marked.clear();
    #[cfg(feature = "mpm")]
    let particles: Vec<_> = particles.drain().collect();
    #[cfg(feature = "mpm")]
    if let Some(batch) = particles
        .iter()
        .find(|batch| !emitters.contains(batch.emitter))
    {
        shared.error = Some(format!(
            "Nexus particle batch references absent emitter {}",
            batch.emitter
        ));
        return;
    }
    let tick = shared.sealed + 1;
    let spring = interactions.as_ref().and_then(|interactions| {
        let mut springs = springs.iter().copied();
        let spring = springs.next();
        if springs.next().is_some() {
            interactions.warn("Nexus supports one active point spring");
            None
        } else if spring.is_some_and(|spring| !spring.valid()) {
            interactions.warn("invalid Nexus point spring parameters");
            None
        } else {
            spring
        }
    });
    #[cfg(feature = "mpm")]
    let tool = interactions.as_ref().and_then(|interactions| {
        let mut tools = tools.iter();
        let tool = tools.next().map(|(entity, tool)| (entity, *tool));
        if tools.next().is_some() {
            interactions.warn("Nexus supports one active particle tool");
            None
        } else if tool.is_some_and(|(_, tool)| !tool.valid()) {
            interactions.warn("invalid Nexus particle tool parameters");
            None
        } else {
            tool
        }
    });
    shared.packets.push_back(FixedPacket {
        tick,
        duration: time.delta(),
        friction_model: settings.friction_model,
        captures,
        removals,
        joints,
        #[cfg(feature = "robots")]
        robot,
        #[cfg(feature = "robots")]
        motor_targets: motor_targets.drain().collect(),
        spring,
        #[cfg(feature = "mpm")]
        tool,
        #[cfg(feature = "mpm")]
        particles,
    });
    shared.sealed = tick;
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bevy::time::{TimePlugin, TimeUpdateStrategy};

    use super::*;

    #[cfg(feature = "robots")]
    #[test]
    fn robot_motor_messages_are_consumed_on_their_fixed_tick() {
        let (mut app, shared) = app(8);
        app.add_systems(
            FixedUpdate,
            (|mut tick: Local<u64>, mut targets: MessageWriter<NexusRobotMotorTarget>| {
                *tick += 1;
                if *tick == 2 {
                    targets.write(NexusRobotMotorTarget {
                        joint: Entity::PLACEHOLDER,
                        axis: crate::JointAxis::AngX,
                        position: 0.25,
                    });
                }
            })
            .in_set(NexusFixedInput),
        );
        for _ in 0..3 {
            app.update();
        }
        let queue = shared.lock().unwrap();
        assert_eq!(queue.packets.len(), 3);
        assert!(queue.packets[0].motor_targets.is_empty());
        assert_eq!(queue.packets[1].tick, 2);
        assert_eq!(queue.packets[1].motor_targets.len(), 1);
        assert_eq!(queue.packets[1].motor_targets[0].position, 0.25);
        assert_eq!(
            queue.packets[1].motor_targets[0].axis,
            crate::JointAxis::AngX
        );
        assert!(queue.packets[2].motor_targets.is_empty());
    }

    fn app(capacity: usize) -> (App, Arc<Mutex<FixedQueue>>) {
        let mut app = App::new();
        app.add_plugins(TimePlugin)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                10,
            )))
            .insert_resource(Time::<Fixed>::from_hz(100.0));
        let shared = Arc::new(Mutex::new(FixedQueue::default()));
        install(&mut app, shared.clone(), capacity);
        app.update(); // Establish Bevy's real-time epoch before running fixed iterations.
        (app, shared)
    }

    #[test]
    fn deferred_body_edits_keep_their_tick_across_fixed_updates() {
        let (mut app, shared) = app(8);
        app.add_systems(
            FixedUpdate,
            (|mut commands: Commands, mut prior: Local<Option<Entity>>| {
                if let Some(old) = prior.take() {
                    commands.entity(old).despawn();
                }
                *prior = Some(
                    commands
                        .spawn((NexusRigidBody::Dynamic, NexusCollider::ball(0.5)))
                        .id(),
                );
            })
            .in_set(NexusFixedInput),
        );

        for _ in 0..3 {
            app.update();
        }

        let shared = shared.lock().unwrap();
        let packet_entities: Vec<_> = shared
            .packets
            .iter()
            .map(|packet| {
                assert_eq!(packet.duration, Duration::from_millis(10));
                assert_eq!(packet.captures.len(), 1);
                packet.captures[0].entity
            })
            .collect();
        assert_eq!(shared.packets.len(), 3);
        assert!(shared.packets[0].removals.is_empty());
        for index in 1..3 {
            assert_eq!(shared.packets[index].tick, index as u64 + 1);
            assert_eq!(shared.packets[index].removals, [packet_entities[index - 1]]);
            assert_ne!(packet_entities[index], packet_entities[index - 1]);
        }
    }

    #[test]
    fn catch_up_uses_elapsed_delta_when_fixed_update_changes_the_timestep() {
        let (mut app, shared) = app(8);
        app.world_mut()
            .resource_mut::<Time<Fixed>>()
            .set_timestep(Duration::from_millis(20));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            40,
        )));
        app.add_systems(
            FixedUpdate,
            (|mut clock: ResMut<Time<Fixed>>| clock.set_timestep(Duration::from_millis(10)))
                .in_set(NexusFixedInput),
        );

        app.update();

        let shared = shared.lock().unwrap();
        assert_eq!(shared.sealed, 3);
        let elapsed: Vec<_> = shared.packets.iter().map(|tick| tick.duration).collect();
        assert_eq!(elapsed, [20, 10, 10].map(Duration::from_millis));
    }

    #[test]
    fn catch_up_preserves_the_requested_friction_model_on_each_tick() {
        let (mut app, shared) = app(8);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            30,
        )));
        app.add_systems(
            FixedUpdate,
            (|mut tick: Local<u64>, mut settings: ResMut<NexusPhysicsSettings>| {
                *tick += 1;
                if *tick == 2 {
                    settings.friction_model = FrictionModel::Simplified;
                }
            })
            .in_set(NexusFixedInput),
        );

        app.update();

        let shared = shared.lock().unwrap();
        let models: Vec<_> = shared
            .packets
            .iter()
            .map(|tick| tick.friction_model)
            .collect();
        assert_eq!(
            models,
            [
                FrictionModel::Coulomb,
                FrictionModel::Simplified,
                FrictionModel::Simplified,
            ]
        );
    }

    #[test]
    fn removing_transform_retires_body_and_restoring_it_captures_new_pose() {
        let (mut app, shared) = app(8);
        let entity = app
            .world_mut()
            .spawn((NexusRigidBody::Dynamic, NexusCollider::ball(0.5)))
            .id();
        app.update();
        app.world_mut().entity_mut(entity).remove::<Transform>();
        app.update();
        let pose = Transform::from_xyz(2.0, 3.0, 4.0);
        app.world_mut().entity_mut(entity).insert(pose);
        app.update();

        let shared = shared.lock().unwrap();
        assert_eq!(shared.packets[0].captures[0].entity, entity);
        assert_eq!(shared.packets[1].removals, [entity]);
        assert!(shared.packets[1].captures.is_empty());
        assert_eq!(shared.packets[2].captures[0].initial_pose, pose);
    }

    #[test]
    fn a_collider_child_reparent_updates_both_owners_and_removal_retires_empty_root() {
        let (mut app, shared) = app(8);
        let inline = NexusCollider::ball(0.5);
        let original = app
            .world_mut()
            .spawn((NexusRigidBody::Dynamic, inline.clone()))
            .id();
        let target = app.world_mut().spawn(NexusRigidBody::Dynamic).id();
        let local = Transform::from_xyz(2.0, 0.0, 0.0);
        let child = app
            .world_mut()
            .spawn((NexusCollider::cuboid(Vec3::ONE), local, ChildOf(original)))
            .id();
        app.update();
        app.world_mut().entity_mut(child).insert(ChildOf(target));
        app.update();
        app.world_mut().entity_mut(child).remove::<Transform>();
        app.update();

        let shared = shared.lock().unwrap();
        let find = |packet: usize, entity| {
            shared.packets[packet]
                .captures
                .iter()
                .find(|body| body.entity == entity)
        };
        let first = find(0, original).expect("original compound root");
        assert_eq!(first.collider, Some(inline));
        assert_eq!(first.child_colliders[0].entity, child);
        assert_eq!(first.child_colliders[0].local_pose, local);
        assert!(find(0, target).is_none());
        assert!(find(1, original).unwrap().child_colliders.is_empty());
        assert_eq!(find(1, target).unwrap().child_colliders[0].entity, child);
        assert!(shared.packets[2].removals.contains(&target));
    }

    #[test]
    fn unrelated_root_edits_do_not_recapture_mutated_child_transform() {
        let (mut app, shared) = app(8);
        let root = app.world_mut().spawn(NexusRigidBody::Dynamic).id();
        let local = Transform::from_xyz(2.0, 0.0, 0.0);
        let child = app
            .world_mut()
            .spawn((NexusCollider::ball(0.5), local, ChildOf(root)))
            .id();
        app.update();

        let new_x = 3.0;
        app.world_mut()
            .entity_mut(child)
            .get_mut::<Transform>()
            .unwrap()
            .translation
            .x = new_x;
        app.world_mut()
            .entity_mut(root)
            .insert(NexusVisual::default());
        app.update();

        app.world_mut()
            .entity_mut(child)
            .insert(Transform::from_xyz(new_x, 0.0, 0.0));
        app.update();

        let shared = shared.lock().unwrap();
        let child_at = |index: usize| &shared.packets[index].captures[0].child_colliders[0];
        assert_eq!(child_at(0).local_pose, local);
        assert_eq!(child_at(1).local_pose, local);
        assert_eq!(child_at(2).local_pose.translation.x, new_x);
    }

    #[test]
    fn coalesces_joint_replacement_and_temporary_joint_at_seal() {
        let (mut app, shared) = app(8);
        let parent = app.world_mut().spawn_empty().id();
        let child = app.world_mut().spawn_empty().id();
        let description = NexusJoint {
            parent,
            child,
            kind: NexusJointKind::Impulse,
            data: GenericJoint::default(),
        };
        let joint = app.world_mut().spawn(description).id();
        app.update();
        app.add_systems(
            FixedUpdate,
            (move |mut commands: Commands, mut once: Local<bool>| {
                if std::mem::replace(&mut *once, true) {
                    return;
                }
                commands.spawn(description).despawn();
                commands
                    .entity(joint)
                    .remove::<NexusJoint>()
                    .insert(description);
            })
            .in_set(NexusFixedInput),
        );
        app.update();
        app.world_mut().entity_mut(joint).remove::<NexusJoint>();
        app.update();

        let shared = shared.lock().unwrap();
        assert_eq!(shared.packets[0].joints, [(joint, Some(description))]);
        assert!(shared.packets[1].joints.is_empty());
        assert_eq!(shared.packets[2].joints, [(joint, None)]);
    }

    #[test]
    fn backlog_stops_authoring_without_dropping_sealed_ticks() {
        let (mut app, shared) = app(2);
        app.add_systems(
            FixedUpdate,
            (|mut commands: Commands| {
                commands.spawn((NexusRigidBody::Fixed, NexusCollider::cuboid(Vec3::ONE)));
            })
            .in_set(NexusFixedInput),
        );
        for _ in 0..4 {
            app.update();
        }

        let shared = shared.lock().unwrap();
        assert_eq!(shared.sealed, 2);
        assert_eq!(shared.packets[0].tick, 1);
        assert_eq!(shared.packets[1].tick, 2);
        assert!(shared.error.as_ref().unwrap().contains("before tick 3"));
        assert_eq!(
            app.world_mut()
                .query::<&NexusRigidBody>()
                .iter(app.world())
                .count(),
            2
        );
    }
}
