use std::time::Duration;

use bevy::prelude::Resource;
use bevy_nexus3d::{NexusController, Phase, Status};
use web_time::Instant;

use super::JOINTED_SELECTION;

const FINALIZATION_WAIT: Duration = Duration::from_secs(10);
const HINGE_INSPECTION_INTERVAL: u32 = 15;

#[derive(Default, Resource)]
pub(super) struct Probe {
    last_inspection_bucket: u32,
    last_progress: Option<Progress>,
    completed_at: Option<Instant>,
}

#[derive(PartialEq, Eq)]
struct Progress {
    generation: u64,
    phase: Phase,
    observed_tick: Option<u32>,
    final_drawn: bool,
    clock_ticks: [Option<u32>; 3],
    capture: Option<&'static str>,
}

impl Probe {
    pub fn inspect_hinge(&mut self, status: &Status, controller: &NexusController) {
        let bucket = status.submitted_tick / HINGE_INSPECTION_INTERVAL;
        if status.phase == Phase::Running
            && status.submitted_tick < status.tick_limit
            && bucket != self.last_inspection_bucket
        {
            self.last_inspection_bucket = bucket;
            controller
                .observe(JOINTED_SELECTION)
                .expect("valid hinge probe selection");
        }
    }

    pub fn record_progress(&mut self, status: &Status, capture: Option<&'static str>) {
        let progress = Progress {
            generation: status.generation,
            phase: status.phase,
            observed_tick: status.observed_tick,
            final_drawn: status.last_draw_tick == Some(status.tick_limit),
            clock_ticks: [
                status.metrics.gpu_physics_tick,
                status.metrics.gpu_conversion_tick,
                status.metrics.gpu_draw_tick,
            ],
            capture,
        };
        if self.last_progress.as_ref() != Some(&progress) {
            println!(
                "NEXUS_BEVY_PROGRESS {}",
                serde_json::json!({
                    "generation": progress.generation,
                    "scenario": status.scenario,
                    "phase": progress.phase,
                    "submitted_tick": status.submitted_tick,
                    "observed_tick": progress.observed_tick,
                    "last_draw_tick": status.last_draw_tick,
                    "gpu_physics_tick": progress.clock_ticks[0],
                    "gpu_conversion_tick": progress.clock_ticks[1],
                    "gpu_draw_tick": progress.clock_ticks[2],
                    "capture": progress.capture,
                })
            );
            self.last_progress = Some(progress);
        }
    }

    pub fn finish(
        &mut self,
        status: &Status,
        capture_pending: bool,
        now: Instant,
    ) -> Option<Result<(), String>> {
        if status.phase == Phase::Error {
            return Some(Ok(()));
        }
        if status.phase != Phase::Complete {
            self.completed_at = None;
            return None;
        }
        let final_tick = status.tick_limit;
        let completed_at = *self.completed_at.get_or_insert(now);
        let timed_out = now.duration_since(completed_at) >= FINALIZATION_WAIT;
        if status.last_draw_tick != Some(final_tick) {
            return timed_out.then(|| Err(format!("final tick {final_tick} was not drawn")));
        }
        if capture_pending {
            return None;
        }
        if status
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.timestamp_query_supported)
        {
            let missing: Vec<_> = [
                ("physics", status.metrics.gpu_physics_tick),
                ("conversion", status.metrics.gpu_conversion_tick),
                ("draw", status.metrics.gpu_draw_tick),
            ]
            .into_iter()
            .filter_map(|(stage, tick)| (tick != Some(final_tick)).then_some(stage))
            .collect();
            if !missing.is_empty() {
                return timed_out.then(|| {
                    Err(format!(
                        "GPU timing samples missing at tick {final_tick} for {}",
                        missing.join(", ")
                    ))
                });
            }
        }
        Some(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use bevy_nexus3d::GpuInfo;

    use super::*;

    #[test]
    fn finalization_requires_final_draw_and_timestamp_tags() {
        let start = Instant::now();
        let deadline = start + FINALIZATION_WAIT;
        let mut status = Status {
            phase: Phase::Complete,
            tick_limit: 600,
            submitted_tick: 600,
            observed_tick: Some(600),
            gpu: Some(GpuInfo {
                adapter: String::new(),
                wgpu_backend: String::new(),
                device_type: String::new(),
                max_buffer_size: 0,
                max_storage_binding_size: 0,
                max_workgroup_storage_size: 0,
                storage_buffers_per_shader_stage: 0,
                timestamp_query_supported: true,
                timestamp_query_unavailable_reason: None,
                same_device_handle: true,
                same_queue_handle: true,
            }),
            ..Default::default()
        };
        let mut probe = Probe::default();
        assert_eq!(probe.finish(&status, true, start), None);
        assert_eq!(
            probe.finish(&status, true, deadline),
            Some(Err("final tick 600 was not drawn".into()))
        );

        status.last_draw_tick = Some(600);
        status.metrics.gpu_physics_tick = Some(600);
        status.metrics.gpu_conversion_tick = Some(600);
        assert_eq!(probe.finish(&status, true, deadline), None);
        assert_eq!(
            probe.finish(&status, false, deadline),
            Some(Err("GPU timing samples missing at tick 600 for draw".into()))
        );

        // A returned clock can have insufficient resolution to report a duration.
        status.metrics.gpu_draw_tick = Some(600);
        assert_eq!(probe.finish(&status, false, deadline), Some(Ok(())));
    }
}
