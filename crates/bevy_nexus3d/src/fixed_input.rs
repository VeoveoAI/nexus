use std::{collections::VecDeque, sync::Mutex, time::Duration};

use bevy::{camera::visibility::NoFrustumCulling, ecs::entity::EntityHashSet, prelude::*};
use nexus_rbd3d::rapier::{dynamics::CoefficientCombineRule, geometry::InteractionGroups};

/// Rigid-body mode. Spawn with a [`NexusCollider`] and an initial [`Transform`].
#[derive(Clone, Copy, Component, Debug, PartialEq, Eq)]
#[component(immutable)]
#[require(Transform)]
pub enum NexusRigidBody {
    Fixed,
    Dynamic,
}

/// Shapes supported by the incremental rigid-body path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NexusColliderShape {
    Ball { radius: f32 },
    Cuboid { half_extents: Vec3 },
}

/// Collider geometry and material. Dimensions and body-local pose do not
/// inherit visual scale.
#[derive(Clone, Copy, Component, Debug, PartialEq)]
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

/// Place fixed-tick physics authoring systems in this set in [`FixedUpdate`].
/// Commands are applied before the input packet is captured in `FixedPostUpdate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, SystemSet)]
pub struct NexusFixedInput;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BodyDescription {
    pub entity: Entity,
    pub body: NexusRigidBody,
    pub collider: NexusCollider,
    pub initial_pose: Transform,
    pub visual: Option<NexusVisual>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum BodyEdit {
    Capture(BodyDescription),
    Remove(Entity),
}

#[derive(Debug)]
pub(crate) struct FixedPacket {
    pub tick: u64,
    pub duration: Duration,
    pub edits: Vec<BodyEdit>,
}

#[derive(Default)]
pub(crate) struct FixedQueue {
    pub sealed: u64,
    pub packets: VecDeque<FixedPacket>,
    pub error: Option<String>,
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
}

impl DirtyBodies {
    fn mark(&mut self, entity: Entity) {
        if self.marked.insert(entity) {
            self.order.push(entity);
        }
    }
}

pub(crate) fn install(app: &mut App, shared: std::sync::Arc<Mutex<FixedQueue>>, capacity: usize) {
    app.insert_resource(InputQueue { shared, capacity })
        .init_resource::<DirtyBodies>()
        .add_observer(on_insert::<NexusRigidBody>)
        .add_observer(on_insert::<NexusCollider>)
        .add_observer(on_remove::<NexusRigidBody>)
        .add_observer(on_remove::<NexusCollider>)
        .add_observer(on_insert::<NexusVisual>)
        .add_observer(on_remove::<NexusVisual>)
        .configure_sets(FixedUpdate, NexusFixedInput.run_if(can_author))
        .add_systems(FixedPostUpdate, seal_tick);
}

fn on_insert<C: Component>(event: On<Insert<C>>, mut dirty: ResMut<DirtyBodies>) {
    dirty.mark(event.entity);
}

fn on_remove<C: Component>(event: On<Remove<C>>, mut dirty: ResMut<DirtyBodies>) {
    dirty.mark(event.entity);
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

fn seal_tick(
    time: Res<Time<Fixed>>,
    input: Res<InputQueue>,
    mut dirty: ResMut<DirtyBodies>,
    bodies: Query<(
        Entity,
        &NexusRigidBody,
        &NexusCollider,
        &Transform,
        Option<&NexusVisual>,
    )>,
) {
    let mut shared = input.shared.lock().expect("Nexus fixed input lock");
    if !check_capacity(&mut shared, input.capacity) {
        return;
    }

    if !dirty.initial {
        for (entity, ..) in &bodies {
            dirty.mark(entity);
        }
        dirty.initial = true;
    }

    let edits = dirty
        .order
        .drain(..)
        .map(|entity| match bodies.get(entity) {
            Ok((_, body, collider, initial_pose, visual)) => BodyEdit::Capture(BodyDescription {
                entity,
                body: *body,
                collider: *collider,
                initial_pose: *initial_pose,
                visual: visual.copied(),
            }),
            Err(_) => BodyEdit::Remove(entity),
        })
        .collect();
    dirty.marked.clear();
    let tick = shared.sealed + 1;
    shared.packets.push_back(FixedPacket {
        tick,
        duration: time.timestep(),
        edits,
    });
    shared.sealed = tick;
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bevy::app::FixedMain;

    use super::*;

    fn app(capacity: usize) -> (App, Arc<Mutex<FixedQueue>>) {
        let mut app = App::new();
        app.insert_resource(Time::<Fixed>::from_hz(100.0));
        let shared = Arc::new(Mutex::new(FixedQueue::default()));
        install(&mut app, shared.clone(), capacity);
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
            app.world_mut().run_schedule(FixedMain);
        }

        let shared = shared.lock().unwrap();
        let packet_entities: Vec<_> = shared
            .packets
            .iter()
            .map(|packet| {
                assert_eq!(packet.duration, Duration::from_millis(10));
                match packet.edits.last().unwrap() {
                    BodyEdit::Capture(body) => body.entity,
                    BodyEdit::Remove(_) => panic!("missing spawned body"),
                }
            })
            .collect();
        assert_eq!(shared.packets.len(), 3);
        assert_eq!(shared.packets[0].edits.len(), 1);
        for index in 1..3 {
            assert_eq!(shared.packets[index].tick, index as u64 + 1);
            assert_eq!(shared.packets[index].edits.len(), 2);
            assert_eq!(
                shared.packets[index].edits[0],
                BodyEdit::Remove(packet_entities[index - 1])
            );
            assert_ne!(packet_entities[index], packet_entities[index - 1]);
        }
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
            app.world_mut().run_schedule(FixedMain);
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
