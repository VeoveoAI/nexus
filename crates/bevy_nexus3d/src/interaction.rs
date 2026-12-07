//! Opt-in fixed-tick interactions for spatial Nexus rigid bodies.

use std::sync::Arc;
#[cfg(feature = "mpm")]
use std::sync::Mutex;

use bevy::{prelude::*, render::RenderApp};
pub use bevy_nexus_shared::interaction::PickOutcome as NexusPickOutcome;
use bevy_nexus_shared::interaction::{InteractionStatus, PickCommand, PickHub, PickReport};
use serde::{Serialize, Serializer};

use crate::{NexusEnvironment, NexusPhysicsStatus};

/// Enables GPU ray queries and fixed-tick ECS point springs for a Nexus world.
/// Add after the app's render and physics plugins.
pub struct NexusInteractionPlugin;

impl Plugin for NexusInteractionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NexusPhysicsStatus>();
        let interactions = NexusInteractions {
            physics: app.world().resource::<NexusPhysicsStatus>().clone(),
            shared: Arc::default(),
            #[cfg(feature = "mpm")]
            tool: Arc::default(),
        };
        app.insert_resource(interactions.clone());
        app.sub_app_mut(RenderApp).insert_resource(interactions);
    }
}

/// Main-world handle for one outstanding ray query on the shared device.
#[derive(Clone, Resource)]
pub struct NexusInteractions {
    physics: NexusPhysicsStatus,
    shared: Arc<PickHub<RayQuery, NexusPickHit, NexusSpringStatus>>,
    #[cfg(feature = "mpm")]
    tool: Arc<Mutex<Option<NexusParticleToolStatus>>>,
}

/// Snapshot of the most recent pick and spring receipts and cumulative readback costs.
pub type NexusInteractionStatus = InteractionStatus<NexusPickHit, NexusSpringStatus>;

/// Result of one tagged GPU collision query.
pub type NexusPick = PickReport<NexusPickHit>;

/// A hit on a live rigid body's collider at its sampled pose.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct NexusPickHit {
    pub request_id: u64,
    #[serde(serialize_with = "serialize_entity")]
    pub entity: Entity,
    pub environment: NexusEnvironment,
    pub created_tick: u64,
    #[serde(serialize_with = "serialize_vector")]
    pub local_point: Vec3,
    #[serde(serialize_with = "serialize_vector")]
    pub world_point: Vec3,
    pub distance: f32,
}

/// A damped spring from a body-local point to a world-space target. Use one
/// spring entity at a time. Despawn it to release without resetting velocity.
#[derive(Clone, Copy, Component, Debug)]
pub struct NexusPointSpring {
    request_id: u64,
    pub(crate) entity: Entity,
    pub(crate) environment: NexusEnvironment,
    pub(crate) created_tick: u64,
    pub(crate) local_point: Vec3,
    pub target: Vec3,
    /// Force per meter of error.
    pub stiffness: f32,
    /// Force per meter per second at the grab point.
    pub damping: f32,
    /// Maximum force magnitude before fixed-tick integration.
    pub max_force: f32,
}

impl NexusPointSpring {
    pub fn from_hit(hit: NexusPickHit, target: Vec3) -> Self {
        Self {
            request_id: hit.request_id,
            entity: hit.entity,
            environment: hit.environment,
            created_tick: hit.created_tick,
            local_point: hit.local_point,
            target,
            stiffness: 40.0,
            damping: 6.0,
            max_force: 60.0,
        }
    }

    pub fn body(&self) -> Entity {
        self.entity
    }

    pub(crate) fn valid(self) -> bool {
        self.local_point.is_finite()
            && self.target.is_finite()
            && [self.stiffness, self.damping, self.max_force]
                .into_iter()
                .all(|value| value.is_finite() && value >= 0.0)
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct NexusSpringStatus {
    pub request_id: u64,
    #[serde(serialize_with = "serialize_entity")]
    pub entity: Entity,
    pub environment: NexusEnvironment,
    pub created_tick: u64,
    #[serde(serialize_with = "serialize_vector")]
    pub local_point: Vec3,
    #[serde(serialize_with = "serialize_vector")]
    pub target: Vec3,
    pub first_applied_tick: u64,
    pub last_applied_tick: u64,
    pub released_tick: Option<u64>,
    pub applied_ticks: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct RayQuery {
    pub ray: Ray3d,
    pub max_distance: f32,
    pub environment: Option<NexusEnvironment>,
}

pub(crate) type PickRequest = PickCommand<RayQuery>;

#[cfg(feature = "mpm")]
/// A world-space kinematic sphere that pushes MPM particles while this component exists.
/// An app can author one tool in each fixed-tick packet.
#[derive(Clone, Copy, Component, Debug)]
pub struct NexusParticleTool {
    /// Requested world-space center. Abrupt target changes are speed-limited.
    pub target: Vec3,
    /// Positive contact radius in world units.
    pub radius: f32,
}

#[cfg(feature = "mpm")]
impl NexusParticleTool {
    pub(crate) fn valid(self) -> bool {
        self.target.is_finite() && self.radius.is_finite() && self.radius > 0.0
    }
}

#[cfg(feature = "mpm")]
/// Latest fixed-tick motion of the particle tool.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct NexusParticleToolStatus {
    #[serde(serialize_with = "serialize_entity")]
    pub entity: Entity,
    /// World-space center actually reached by the solver.
    #[serde(serialize_with = "serialize_vector")]
    pub center: Vec3,
    #[serde(serialize_with = "serialize_vector")]
    pub velocity: Vec3,
    pub radius: f32,
    pub first_applied_tick: u64,
    pub last_applied_tick: u64,
    pub released_tick: Option<u64>,
}

impl NexusInteractions {
    #[cfg(feature = "mpm")]
    /// Applied tool pose and exact fixed-step lifetime, without a GPU readback.
    pub fn particle_tool_status(&self) -> Option<NexusParticleToolStatus> {
        *self.tool.lock().expect("Nexus particle tool status lock")
    }

    #[cfg(feature = "mpm")]
    pub(crate) fn report_tool(&self, status: NexusParticleToolStatus) {
        *self.tool.lock().expect("Nexus particle tool status lock") = Some(status);
    }

    #[cfg(feature = "mpm")]
    pub(crate) fn release_tool(&self, tick: u64) {
        if let Some(status) = &mut *self.tool.lock().expect("Nexus particle tool status lock") {
            status.released_tick.get_or_insert(tick);
        }
    }

    pub fn status(&self) -> NexusInteractionStatus {
        self.shared.status()
    }

    /// Sample the nearest collider across all environments at the next render-side query opportunity.
    pub fn request_pick(&self, ray: Ray3d, max_distance: f32) -> Result<u64, &'static str> {
        self.request_pick_filtered(None, ray, max_distance)
    }

    /// Sample one environment, even when other environments overlap its geometry.
    /// The asynchronous receipt reports `Unsupported` for an absent environment.
    pub fn request_pick_in(
        &self,
        environment: NexusEnvironment,
        ray: Ray3d,
        max_distance: f32,
    ) -> Result<u64, &'static str> {
        self.request_pick_filtered(Some(environment), ray, max_distance)
    }

    fn request_pick_filtered(
        &self,
        environment: Option<NexusEnvironment>,
        ray: Ray3d,
        max_distance: f32,
    ) -> Result<u64, &'static str> {
        if !ray.origin.is_finite()
            || !ray.direction.as_vec3().is_normalized()
            || !max_distance.is_finite()
            || max_distance <= 0.0
        {
            return Err("Nexus ray and range must be finite with positive range");
        }
        self.shared.request(
            RayQuery {
                ray,
                max_distance,
                environment,
            },
            self.physics.submitted_tick(),
        )
    }

    /// Discard this request's hit even if its GPU copy has already been queued.
    pub fn cancel_pick(&self, id: u64) {
        self.shared.cancel(id);
    }

    pub(crate) fn take_pick(&self) -> Option<PickRequest> {
        self.shared.take()
    }

    pub(crate) fn complete_pick(
        &self,
        request: PickRequest,
        tick: u64,
        outcome: NexusPickOutcome,
        hit: Option<NexusPickHit>,
        bytes: u64,
    ) {
        self.shared.complete(request, tick, outcome, hit, bytes);
    }

    pub(crate) fn report_spring(&self, tick: u64, spring: Option<NexusPointSpring>) {
        self.shared.update_spring(|current| {
            let Some(spring) = spring else {
                if let Some(active) = current {
                    active.released_tick.get_or_insert(tick);
                }
                return;
            };
            match current {
                Some(active)
                    if active.request_id == spring.request_id && active.released_tick.is_none() =>
                {
                    active.target = spring.target;
                    active.last_applied_tick = tick;
                    active.applied_ticks += 1;
                }
                current => {
                    *current = Some(NexusSpringStatus {
                        request_id: spring.request_id,
                        entity: spring.entity,
                        environment: spring.environment,
                        created_tick: spring.created_tick,
                        local_point: spring.local_point,
                        target: spring.target,
                        first_applied_tick: tick,
                        last_applied_tick: tick,
                        released_tick: None,
                        applied_ticks: 1,
                    });
                }
            }
        });
    }

    pub(crate) fn warn(&self, message: &'static str) {
        self.shared.warn(message);
    }
}

fn serialize_entity<S: Serializer>(entity: &Entity, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&entity.to_bits().to_string())
}

fn serialize_vector<S: Serializer>(value: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
    value.to_array().serialize(serializer)
}
