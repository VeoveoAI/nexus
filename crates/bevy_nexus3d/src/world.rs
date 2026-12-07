use std::collections::{BTreeMap, BTreeSet};

use bevy::prelude::{Component, Entity, Quat, Resource, Vec3};
use khal::backend::GpuBackend;
use nexus_rbd3d::{
    dynamics::RbdSimParams,
    math::{Pose, Rotation, Vector},
    pipeline::{RbdCapacities, RbdResizePolicy, RbdState},
    rapier::prelude::{
        Collider, ColliderBuilder, PhysicsWorld, RevoluteJointBuilder, RigidBody, RigidBodyBuilder,
    },
};
use serde::Serialize;

pub const MAX_BODIES: u32 = 128;

/// Stable scene identity. Bevy entities and GPU slots are resolved separately.
pub type BodyId = u32;

/// One body with a cuboid collider and a cuboid visual, in meters.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct NexusBox {
    pub id: BodyId,
    pub fixed: bool,
    pub translation: Vec3,
    pub rotation: Quat,
    pub size: Vec3,
    pub visual_offset: Vec3,
    pub visual_rotation: Quat,
    pub color: [f32; 4],
}

impl NexusBox {
    pub fn new(id: BodyId, fixed: bool, translation: Vec3, size: Vec3, color: [f32; 4]) -> Self {
        Self {
            id,
            fixed,
            translation,
            rotation: Quat::IDENTITY,
            size,
            visual_offset: Vec3::ZERO,
            visual_rotation: Quat::IDENTITY,
            color,
        }
    }

    fn valid(&self) -> bool {
        [self.translation, self.visual_offset]
            .into_iter()
            .all(|v| v.is_finite() && v.abs().max_element() <= 100.0)
            && self.size.is_finite()
            && self.size.min_element() >= 0.01
            && self.size.max_element() <= 100.0
            && self.rotation.is_finite()
            && self.rotation.is_normalized()
            && self.visual_rotation.is_finite()
            && self.visual_rotation.is_normalized()
            && self.color.iter().all(|&c| (0.0..=1.0).contains(&c))
    }

    fn build(&self) -> (RigidBody, Collider) {
        let body = if self.fixed {
            RigidBodyBuilder::fixed()
        } else {
            RigidBodyBuilder::dynamic()
        };
        let size = self.size * 0.5;
        (
            body.pose(Pose::from_parts(
                Vector::from_array(self.translation.to_array()),
                Rotation::from_array(self.rotation.to_array()),
            ))
            .build(),
            ColliderBuilder::cuboid(size.x, size.y, size.z)
                .friction(0.6)
                .build(),
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NexusHinge {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub axis: Vec3,
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
    pub target_velocity: f32,
    pub damping: f32,
    pub max_force: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    Jointed,
    Reserved { slots: u32 },
}

/// Authored scene parameters used at initialization and explicit reset.
#[derive(Resource, Clone, Debug, PartialEq)]
pub struct NexusScene {
    pub name: String,
    pub topology: Topology,
    pub hinges: Vec<NexusHinge>,
    pub tick_limit: u32,
}

pub(crate) const STEP_SECONDS: f32 = 1.0 / 60.0;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AuthoredBody {
    pub entity: Entity,
    pub body: NexusBox,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AuthoredScene {
    pub config: NexusScene,
    pub bodies: Vec<AuthoredBody>,
}

impl AuthoredScene {
    fn capacity(&self) -> Result<u32, String> {
        match self.config.topology {
            Topology::Jointed if self.config.hinges.len() == 1 => Ok(self.bodies.len() as u32),
            Topology::Jointed => Err("a jointed scene requires exactly one impulse hinge".into()),
            Topology::Reserved { slots } if self.config.hinges.is_empty() => Ok(slots),
            Topology::Reserved { .. } => Err("reserved cuboid scenes cannot author joints".into()),
        }
    }

    fn validate(&self, body_limit: u32) -> Result<(), String> {
        if !(2..=MAX_BODIES).contains(&body_limit)
            || self.bodies.is_empty()
            || self.bodies.len() > body_limit as usize
        {
            return Err(format!(
                "scene body capacity exceeded (limit {body_limit}, allowed 2–{MAX_BODIES})"
            ));
        }
        if self.config.tick_limit == 0 || self.config.name.trim().is_empty() {
            return Err("scene needs a name and positive tick limit".into());
        }
        let mut ids = BTreeSet::new();
        for entry in &self.bodies {
            if !entry.body.valid() || !ids.insert(entry.body.id) {
                return Err(format!(
                    "invalid cuboid or duplicate body ID {}",
                    entry.body.id
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Slot {
    pub source: AuthoredBody,
    pub index: u32,
}

pub(crate) struct SceneState {
    pub state: RbdState,
    pub config: NexusScene,
    pub bodies: BTreeMap<BodyId, Slot>,
    body_limit: u32,
}

impl SceneState {
    pub fn new(backend: &GpuBackend, authored: &AuthoredScene) -> Result<Self, String> {
        let body_limit = authored.capacity()?;
        authored.validate(body_limit)?;
        // Each possible unordered pair of cuboids occupies at most one broad-phase
        // pair and one direct manifold. The extra slot distinguishes saturation.
        let pairs = body_limit * (body_limit - 1) / 2 + 1;
        let capacities = RbdCapacities {
            body_capacity: body_limit,
            collisions_capacity: pairs,
            collisions_resize_policy: RbdResizePolicy::Fixed,
            solver_colors: 63,
            solver_colors_resize_policy: RbdResizePolicy::Fixed,
            scheduling_feedback: cfg!(target_arch = "wasm32"),
            ..Default::default()
        };
        let mut state = match authored.config.topology {
            Topology::Jointed => {
                let mut world = PhysicsWorld::default();
                let mut handles = BTreeMap::new();
                for entry in &authored.bodies {
                    let (body, collider) = entry.body.build();
                    let (handle, _) = world.insert(body, collider);
                    world.bodies[handle].recompute_mass_properties_from_colliders(&world.colliders);
                    handles.insert(entry.body.id, handle);
                }
                let hinge = &authored.config.hinges[0];
                if hinge.body_a == hinge.body_b
                    || !hinge.axis.is_normalized()
                    || !hinge.anchor_a.is_finite()
                    || !hinge.anchor_b.is_finite()
                    || !hinge.target_velocity.is_finite()
                    || !hinge.max_force.is_finite()
                    || !hinge.damping.is_finite()
                    || hinge.damping < 0.0
                    || hinge.max_force <= 0.0
                {
                    return Err("invalid impulse hinge parameters".into());
                }
                let a = *handles
                    .get(&hinge.body_a)
                    .ok_or("hinge body A is missing")?;
                let b = *handles
                    .get(&hinge.body_b)
                    .ok_or("hinge body B is missing")?;
                let joint = RevoluteJointBuilder::new(hinge.axis.to_array().into())
                    .local_anchor1(hinge.anchor_a.to_array().into())
                    .local_anchor2(hinge.anchor_b.to_array().into())
                    .motor_velocity(hinge.target_velocity, hinge.damping)
                    .motor_max_force(hinge.max_force)
                    .build();
                world.impulse_joints.insert(a, b, joint, true);
                RbdState::from_rapier(
                    backend,
                    &[(
                        &world.bodies,
                        &world.colliders,
                        &world.impulse_joints,
                        &world.multibody_joints,
                        &RbdSimParams::default(),
                    )],
                    capacities,
                )
            }
            Topology::Reserved { .. } => {
                let mut state = RbdState::empty(backend, capacities);
                let entries: Vec<_> = authored
                    .bodies
                    .iter()
                    .map(|entry| entry.body.build())
                    .collect();
                if !entries.is_empty() {
                    state
                        .append_bodies(backend, &entries)
                        .map_err(|err| err.to_string())?;
                }
                state
            }
        };
        if state.collision_pairs_capacity() < pairs {
            return Err(format!(
                "adapter can allocate {} collision pairs but this scene requires {pairs}",
                state.collision_pairs_capacity()
            ));
        }
        state.set_timestep(backend, STEP_SECONDS, 4);
        state.set_deterministic(backend, true);
        // One collider per inserted body, so Nexus's initial collider walk and
        // its reserved append path both assign slots in this order.
        let bodies = authored
            .bodies
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                (
                    entry.body.id,
                    Slot {
                        source: entry.clone(),
                        index: index as u32,
                    },
                )
            })
            .collect();
        Ok(Self {
            state,
            config: authored.config.clone(),
            bodies,
            body_limit,
        })
    }

    pub fn reconcile(
        &mut self,
        backend: &GpuBackend,
        authored: &AuthoredScene,
    ) -> Result<SceneChange, String> {
        let plan = edits(&self.config, &self.bodies, self.body_limit, authored)?;
        let removals = plan.removals.len() as u32;
        let additions = plan.additions.len() as u32;
        let mut moved = 0;
        if !plan.removals.is_empty() {
            let indices: Vec<_> = plan
                .removals
                .iter()
                .map(|id| self.bodies[id].index)
                .collect();
            let remaps = self
                .state
                .remove_bodies(backend, &indices)
                .map_err(|err| err.to_string())?;
            for id in plan.removals {
                self.bodies.remove(&id);
            }
            moved = remaps.len() as u32;
            for (from, to) in remaps {
                // A later swap can move a body already relocated by an earlier swap.
                if let Some(body) = self.bodies.values_mut().find(|body| body.index == from) {
                    body.index = to;
                }
            }
        }
        if !plan.additions.is_empty() {
            let entries: Vec<_> = plan
                .additions
                .iter()
                .map(|entry| entry.body.build())
                .collect();
            let slots = self
                .state
                .append_bodies(backend, &entries)
                .map_err(|err| err.to_string())?;
            for (entry, index) in plan.additions.into_iter().zip(slots) {
                self.bodies.insert(
                    entry.body.id,
                    Slot {
                        source: entry,
                        index,
                    },
                );
            }
        }
        Ok(SceneChange {
            additions,
            removals,
            moved,
        })
    }
}

pub(crate) struct SceneChange {
    pub additions: u32,
    pub removals: u32,
    pub moved: u32,
}

struct Edits {
    removals: Vec<BodyId>,
    additions: Vec<AuthoredBody>,
}

fn edits(
    config: &NexusScene,
    bodies: &BTreeMap<BodyId, Slot>,
    body_limit: u32,
    authored: &AuthoredScene,
) -> Result<Edits, String> {
    if *config != authored.config {
        return Err("scene settings changed; reset is required".into());
    }
    authored.validate(body_limit)?;
    let desired: BTreeMap<_, _> = authored
        .bodies
        .iter()
        .map(|entry| (entry.body.id, entry))
        .collect();
    let mut removals = Vec::new();
    let mut additions = Vec::new();
    for (&id, slot) in bodies {
        match desired.get(&id) {
            Some(current) if current.entity == slot.source.entity => {
                if current.body != slot.source.body {
                    return Err(format!("authored body {id} changed; reset is required"));
                }
            }
            _ => removals.push(id),
        }
    }
    for (&id, &entry) in &desired {
        if bodies
            .get(&id)
            .is_none_or(|slot| slot.source.entity != entry.entity)
        {
            additions.push(entry.clone());
        }
    }
    if config.topology == Topology::Jointed && (!removals.is_empty() || !additions.is_empty()) {
        return Err(
            "the jointed scene rejects live insertion and removal; restore the scene and reset"
                .into(),
        );
    }
    Ok(Edits {
        removals,
        additions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacement_despawn_cannot_delete_the_fresh_entity() {
        let mut world = bevy::prelude::World::new();
        let old = world.spawn_empty().id();
        world.despawn(old);
        let fresh = world.spawn_empty().id();
        let original = AuthoredBody {
            entity: old,
            body: NexusBox::new(5, false, Vec3::ZERO, Vec3::ONE, [1.0; 4]),
        };
        let replacement = AuthoredBody {
            entity: fresh,
            body: original.body.clone(),
        };
        let mut scene = AuthoredScene {
            config: NexusScene {
                name: "test".into(),
                topology: Topology::Reserved { slots: 4 },
                hinges: vec![],
                tick_limit: 8,
            },
            bodies: vec![replacement.clone()],
        };
        let bodies = BTreeMap::from([(
            5,
            Slot {
                source: original,
                index: 2,
            },
        )]);
        let change = edits(&scene.config, &bodies, 4, &scene).unwrap();
        assert_eq!(change.removals, [5]);
        assert_eq!(change.additions, [replacement]);
        scene.config.topology = Topology::Jointed;
        assert!(edits(&scene.config, &bodies, 4, &scene).is_err());
    }
}
