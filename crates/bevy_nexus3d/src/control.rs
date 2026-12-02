use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex, MutexGuard},
};

use bevy::prelude::Resource;
use serde::Serialize;

use crate::world::{AuthoredScene, BodyId, Topology};

pub(crate) const MAX_IN_FLIGHT_TICKS: u32 = 4;
pub(crate) const SAMPLE_INTERVAL: u32 = 60;
pub(crate) const MAX_SELECTED_BODIES: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Loading,
    Paused,
    Running,
    Complete,
    Error,
}

#[derive(Clone, Debug, Serialize)]
pub struct ObservedBody {
    pub id: BodyId,
    pub entity_instance: String,
    pub translation: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub render_translation: [f32; 3],
    pub render_rotation_xyzw: [f32; 4],
    pub render_position_error_m: f32,
    pub render_rotation_error: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Observation {
    pub generation: u64,
    pub tick: u32,
    pub bodies: Vec<ObservedBody>,
    pub missing_body_ids: Vec<BodyId>,
    pub discarded_body_ids: Vec<BodyId>,
    pub collision_pairs: u32,
    pub peak_collision_pairs: u32,
    pub pair_capacity: u32,
    pub first_invalid_tick: Option<u32>,
    pub invalid_reason: Option<&'static str>,
    pub bytes: u64,
    pub latency_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GpuInfo {
    pub adapter: String,
    pub wgpu_backend: String,
    pub device_type: String,
    pub max_buffer_size: u64,
    pub max_storage_binding_size: u64,
    pub max_workgroup_storage_size: u32,
    pub storage_buffers_per_shader_stage: u32,
    pub timestamp_query_supported: bool,
    pub timestamp_query_unavailable_reason: Option<&'static str>,
    pub same_device_handle: bool,
    pub same_queue_handle: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Metrics {
    pub pipeline_init_cpu_ms: Option<f64>,
    pub scene_init_cpu_ms: Option<f64>,
    pub physics_encode_submit_cpu_ms: f64,
    pub audit_encode_submit_cpu_ms: f64,
    pub conversion_encode_submit_cpu_ms: f64,
    pub draw_encode_cpu_ms: f64,
    pub mapped_readback_bytes: u64,
    pub gpu_physics_ms: Option<f64>,
    pub gpu_physics_tick: Option<u32>,
    pub gpu_conversion_ms: Option<f64>,
    pub gpu_conversion_tick: Option<u32>,
    pub gpu_conversion_clock: Option<PassClock>,
    pub gpu_draw_ms: Option<f64>,
    pub gpu_draw_tick: Option<u32>,
    pub gpu_draw_clock: Option<PassClock>,
    pub gpu_timestamp_readback_bytes: u64,
    pub adapter_instances_allocations: u32,
    pub draw_calls: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct PassClock {
    pub begin: String,
    pub end: String,
    pub period_ns: f32,
    pub unavailable_reason: Option<&'static str>,
}

/// Runtime evidence for the current scene generation.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Status {
    pub generation: u64,
    pub scenario: String,
    pub topology: Option<Topology>,
    pub phase: Phase,
    pub error: Option<String>,
    pub tick_limit: u32,
    pub submitted_tick: u32,
    pub observed_tick: Option<u32>,
    pub last_draw_tick: Option<u32>,
    pub active_instances: u32,
    pub active_hinges: u32,
    pub added_bodies: u32,
    pub removed_bodies: u32,
    pub moved_body_slots: u32,
    pub gpu: Option<GpuInfo>,
    pub metrics: Metrics,
    pub observations: Vec<Observation>,
}

impl Status {
    pub fn latest_observation(&self) -> Option<&Observation> {
        self.observations.last()
    }
}

#[derive(Default)]
pub(crate) struct Clock {
    generation: u64,
    queued: u32,
    issued: u32,
    play: bool,
}

pub(crate) struct TickBatch {
    pub first: u32,
    pub count: u32,
}

impl Clock {
    fn reset(&mut self) -> u64 {
        self.pause();
        self.generation += 1;
        self.issued = 0;
        self.generation
    }

    fn pause(&mut self) {
        self.play = false;
        self.queued = 0;
    }

    fn step(&mut self) {
        self.pause();
        self.queued = 1;
    }

    fn fixed_update(&mut self) {
        if self.play {
            self.queued = (self.queued + 1).min(MAX_IN_FLIGHT_TICKS);
        }
    }

    fn take(&mut self, max: u32) -> TickBatch {
        let batch = TickBatch {
            first: self.issued.saturating_add(1),
            count: self.queued.min(max),
        };
        self.queued -= batch.count;
        self.issued += batch.count;
        batch
    }
}

#[derive(Default)]
pub(crate) struct Shared {
    clock: Clock,
    pub status: Status,
    authored: Option<Arc<AuthoredScene>>,
    authored_revision: u64,
    selection: Vec<BodyId>,
    inspect: bool,
}

impl Shared {
    fn usable(&self) -> bool {
        matches!(self.status.phase, Phase::Paused | Phase::Running)
    }

    pub fn fail(&mut self, message: impl Into<String>) {
        self.clock.pause();
        self.status.phase = Phase::Error;
        self.status.error = Some(message.into());
    }

    pub fn fail_generation(&mut self, generation: u64, message: impl Into<String>) {
        if self.clock.generation == generation {
            self.fail(message);
        }
    }

    pub fn request(&mut self, generation: u64, available: u32) -> TickBatch {
        if self.clock.generation != generation || !self.usable() {
            return TickBatch { first: 0, count: 0 };
        }
        self.clock.take(available)
    }

    pub fn authored(&self) -> Option<(u64, u64, Arc<AuthoredScene>)> {
        Some((
            self.clock.generation,
            self.authored_revision,
            self.authored.clone()?,
        ))
    }

    pub fn needs_authored_snapshot(&self) -> bool {
        self.authored.is_none()
    }

    pub fn update_authored(&mut self, generation: u64, authored: AuthoredScene) {
        if self.clock.generation == generation && self.authored.as_deref() != Some(&authored) {
            self.authored = Some(Arc::new(authored));
            self.authored_revision += 1;
        }
    }

    pub fn take_inspection(&mut self) -> bool {
        std::mem::take(&mut self.inspect)
    }

    pub fn selection(&self) -> &[BodyId] {
        &self.selection
    }

    pub fn generation(&self) -> u64 {
        self.clock.generation
    }

    pub fn complete(&mut self) {
        self.clock.pause();
        self.status.phase = Phase::Complete;
    }
}

/// Main-world handle for fixed time, selected observations and diagnostics.
#[derive(Clone, Default, Resource)]
pub struct NexusController(Arc<Mutex<Shared>>);

impl NexusController {
    pub fn status(&self) -> Status {
        self.lock().status.clone()
    }

    pub fn play(&self) -> bool {
        let mut shared = self.lock();
        if !shared.usable() {
            return false;
        }
        shared.clock.play = true;
        shared.status.phase = Phase::Running;
        true
    }

    pub fn pause(&self) {
        let mut shared = self.lock();
        shared.clock.pause();
        if shared.usable() {
            shared.status.phase = Phase::Paused;
            shared.inspect = true;
        }
    }

    /// Pauses play, then requests exactly one tick when the scene is ready.
    pub fn step(&self) -> bool {
        let mut shared = self.lock();
        if !shared.usable() {
            return false;
        }
        shared.clock.step();
        shared.status.phase = Phase::Paused;
        true
    }

    /// Restarts from authored body poses captured at the end of the main frame.
    /// Live poses never become authored poses.
    pub fn reset(&self) {
        let mut shared = self.lock();
        let generation = shared.clock.reset();
        shared.authored = None;
        shared.inspect = false;
        shared.status = Status {
            generation,
            ..Default::default()
        };
    }

    /// Request a snapshot of stable IDs. The list persists for periodic reports.
    pub fn observe(&self, ids: &[BodyId]) -> Result<(), &'static str> {
        let unique: BTreeSet<_> = ids.iter().copied().collect();
        if ids.len() > MAX_SELECTED_BODIES || unique.len() != ids.len() {
            return Err("select up to four distinct body IDs");
        }
        let mut shared = self.lock();
        shared.selection = ids.to_vec();
        shared.inspect = true;
        Ok(())
    }

    pub(crate) fn fixed_update(&self) {
        self.lock().clock.fixed_update();
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, Shared> {
        self.0.lock().expect("Nexus controller lock")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_requests_are_bounded_and_pause_discards_them() {
        let controller = NexusController::default();
        controller.lock().status.phase = Phase::Paused;
        assert!(controller.play());
        for _ in 0..300 {
            controller.fixed_update();
        }
        let first = controller.lock().request(0, 2);
        assert_eq!((first.first, first.count), (1, 2));
        controller.pause();
        assert_eq!(controller.lock().request(0, 99).count, 0);
        assert!(controller.step());
        let second = controller.lock().request(0, 99);
        assert_eq!((second.first, second.count), (3, 1));
        assert_eq!(controller.lock().request(0, 99).count, 0);
    }

    #[test]
    fn reset_disqualifies_old_requests_and_clears_failed_interval() {
        let controller = NexusController::default();
        controller.lock().status.phase = Phase::Paused;
        assert!(controller.step());
        controller.lock().fail("unconverged at tick 3");
        controller.reset();
        controller.lock().status.phase = Phase::Paused;
        assert!(controller.step());
        assert_eq!(controller.lock().request(0, 99).count, 0);
        let restarted = controller.lock().request(1, 99);
        assert_eq!((restarted.first, restarted.count), (1, 1));
        controller
            .lock()
            .fail_generation(0, "late GPU error from discarded scene");
        assert!(controller.status().error.is_none());
        assert!(controller.status().observations.is_empty());
    }
}
