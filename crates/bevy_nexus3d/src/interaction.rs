//! Opt-in fixed-tick interactions for free Nexus rigid bodies.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use bevy::{prelude::*, render::RenderApp};
use serde::{Serialize, Serializer};
use web_time::Instant;

use crate::NexusPhysicsStatus;

/// Enables GPU ray queries and fixed-tick ECS point springs for a Nexus world.
/// Add after the app's render and physics plugins.
pub struct NexusInteractionPlugin;

impl Plugin for NexusInteractionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NexusPhysicsStatus>();
        let interactions = NexusInteractions {
            physics: app.world().resource::<NexusPhysicsStatus>().clone(),
            shared: Arc::default(),
        };
        app.insert_resource(interactions.clone());
        app.sub_app_mut(RenderApp).insert_resource(interactions);
    }
}

/// Main-world handle for one outstanding ray query on the shared device.
#[derive(Clone, Resource)]
pub struct NexusInteractions {
    physics: NexusPhysicsStatus,
    shared: Arc<InteractionHub>,
}

#[derive(Default)]
struct InteractionHub {
    state: Mutex<InteractionState>,
    queued: AtomicBool,
}

#[derive(Default)]
struct InteractionState {
    status: NexusInteractionStatus,
    pending: Option<PickRequest>,
    in_flight: Option<u64>,
    cancelled: bool,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct NexusInteractionStatus {
    pub pick_requests: u64,
    pub pick_completions: u64,
    pub pick_readback_bytes: u64,
    pub pick: Option<NexusPick>,
    pub spring: Option<NexusSpringStatus>,
    pub warning: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct NexusPick {
    pub request_id: u64,
    pub requested_after_tick: u64,
    pub sampled_tick: Option<u64>,
    pub latency_ms: f64,
    pub outcome: NexusPickOutcome,
    pub hit: Option<NexusPickHit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NexusPickOutcome {
    Hit,
    Miss,
    Fixed,
    Stale,
    Cancelled,
    Unsupported,
    Error,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct NexusPickHit {
    pub request_id: u64,
    #[serde(serialize_with = "serialize_entity")]
    pub entity: Entity,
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
pub(crate) struct PickRequest {
    pub id: u64,
    pub ray: Ray3d,
    pub max_distance: f32,
    after_tick: u64,
    issued: Instant,
}

impl NexusInteractions {
    pub fn status(&self) -> NexusInteractionStatus {
        self.shared
            .state
            .lock()
            .expect("Nexus interaction lock")
            .status
    }

    /// Sample the current GPU scene at the next render-side query opportunity.
    pub fn request_pick(&self, ray: Ray3d, max_distance: f32) -> Result<u64, &'static str> {
        if !ray.origin.is_finite()
            || !ray.direction.as_vec3().is_normalized()
            || !max_distance.is_finite()
            || max_distance <= 0.0
        {
            return Err("Nexus ray and range must be finite with positive range");
        }
        let after_tick = self.physics.submitted_tick();
        let mut state = self.shared.state.lock().expect("Nexus interaction lock");
        if state.pending.is_some() || state.in_flight.is_some() {
            return Err("Nexus already has an outstanding ray query");
        }
        let id = state.status.pick_requests + 1;
        state.status.pick_requests = id;
        state.pending = Some(PickRequest {
            id,
            ray,
            max_distance,
            after_tick,
            issued: Instant::now(),
        });
        self.shared.queued.store(true, Ordering::Release);
        Ok(id)
    }

    /// Discard this request's hit even if its GPU copy has already been queued.
    pub fn cancel_pick(&self, id: u64) {
        let mut state = self.shared.state.lock().expect("Nexus interaction lock");
        if state.pending.is_some_and(|request| request.id == id) {
            let request = state.pending.take().expect("queued request");
            self.shared.queued.store(false, Ordering::Release);
            state.complete(request, None, NexusPickOutcome::Cancelled, None, 0);
        } else if state.in_flight == Some(id) {
            state.cancelled = true;
        }
    }

    pub(crate) fn take_pick(&self) -> Option<PickRequest> {
        if !self.shared.queued.load(Ordering::Acquire) {
            return None;
        }
        let mut state = self.shared.state.lock().expect("Nexus interaction lock");
        let request = state.pending.take()?;
        state.in_flight = Some(request.id);
        self.shared.queued.store(false, Ordering::Release);
        Some(request)
    }

    pub(crate) fn complete_pick(
        &self,
        request: PickRequest,
        tick: u64,
        outcome: NexusPickOutcome,
        hit: Option<NexusPickHit>,
        bytes: u64,
    ) {
        let mut state = self.shared.state.lock().expect("Nexus interaction lock");
        state.complete(request, Some(tick), outcome, hit, bytes);
        state.in_flight = None;
        state.cancelled = false;
    }

    pub(crate) fn report_spring(&self, tick: u64, spring: Option<NexusPointSpring>) {
        let mut state = self.shared.state.lock().expect("Nexus interaction lock");
        let Some(spring) = spring else {
            if let Some(active) = &mut state.status.spring {
                active.released_tick.get_or_insert(tick);
            }
            return;
        };
        match &mut state.status.spring {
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
    }

    pub(crate) fn warn(&self, message: &'static str) {
        self.shared
            .state
            .lock()
            .expect("Nexus interaction lock")
            .status
            .warning = Some(message);
    }
}

impl InteractionState {
    fn complete(
        &mut self,
        request: PickRequest,
        tick: Option<u64>,
        outcome: NexusPickOutcome,
        hit: Option<NexusPickHit>,
        bytes: u64,
    ) {
        let (outcome, hit) = if self.cancelled {
            (NexusPickOutcome::Cancelled, None)
        } else {
            (outcome, hit)
        };
        self.status.pick_completions += 1;
        self.status.pick_readback_bytes += bytes;
        self.status.pick = Some(NexusPick {
            request_id: request.id,
            requested_after_tick: request.after_tick,
            sampled_tick: tick,
            latency_ms: request.issued.elapsed().as_secs_f64() * 1000.0,
            outcome,
            hit,
        });
    }
}

fn serialize_entity<S: Serializer>(entity: &Entity, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&entity.to_bits().to_string())
}

fn serialize_vector<S: Serializer>(value: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
    value.to_array().serialize(serializer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_cancels_queued_and_in_flight_rays() {
        let interactions = NexusInteractions {
            physics: NexusPhysicsStatus::default(),
            shared: Arc::default(),
        };
        let ray = Ray3d::new(Vec3::ZERO, Dir3::X);
        let queued = interactions.request_pick(ray, 2.0).unwrap();
        assert!(interactions.request_pick(ray, 2.0).is_err());
        interactions.cancel_pick(queued);
        assert!(interactions.take_pick().is_none());
        let cancelled = interactions.status().pick.unwrap();
        assert_eq!(cancelled.request_id, queued);
        assert_eq!(cancelled.outcome, NexusPickOutcome::Cancelled);
        assert_eq!(cancelled.sampled_tick, None);
        assert_eq!(interactions.status().pick_readback_bytes, 0);

        let dispatched = interactions.request_pick(ray, 2.0).unwrap();
        let request = interactions.take_pick().unwrap();
        interactions.cancel_pick(dispatched);
        let hit = NexusPickHit {
            request_id: dispatched,
            entity: Entity::PLACEHOLDER,
            created_tick: 1,
            local_point: Vec3::X,
            world_point: Vec3::X,
            distance: 1.0,
        };
        interactions.complete_pick(request, 7, NexusPickOutcome::Hit, Some(hit), 48);
        let status = interactions.status();
        let cancelled = status.pick.unwrap();
        assert_eq!(cancelled.request_id, dispatched);
        assert_eq!(cancelled.outcome, NexusPickOutcome::Cancelled);
        assert_eq!(cancelled.sampled_tick, Some(7));
        assert!(cancelled.hit.is_none());
        assert_eq!(status.pick_readback_bytes, 48);
        assert_eq!(status.pick_completions, 2);
        assert!(interactions.request_pick(ray, 2.0).is_ok());
    }
}
