use khal::backend::{GpuBackend, GpuTimestamps};
use web_time::Instant;

const TIMED_PASS_CAPACITY: u32 = 2048;

/// Sampled GPU pass timing, independent of CPU submission and frame intervals.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "gallery", derive(serde::Serialize))]
pub struct NexusGpuStepTiming {
    pub tick: Option<u64>,
    pub pass_count: u32,
    pub pass_capacity: u32,
    pub pass_sum_ms: Option<f64>,
    pub unavailable: Option<&'static str>,
}

impl NexusGpuStepTiming {
    fn completed(tick: u64, pass_count: u32, pass_sum_ms: f64, elapsed_ms: f64) -> Self {
        let unavailable = if pass_count == 0 {
            Some("no GPU timestamp results")
        } else if pass_count >= TIMED_PASS_CAPACITY {
            Some("query capacity reached; full pass coverage unknown")
        } else if !pass_sum_ms.is_finite() {
            Some("non-finite GPU pass sum")
        } else if pass_sum_ms > elapsed_ms + 1.0 {
            Some("GPU pass durations exceed the elapsed wall interval")
        } else if pass_sum_ms <= 0.0 {
            Some("GPU pass durations below the exposed clock resolution")
        } else {
            None
        };
        Self {
            tick: Some(tick),
            pass_count,
            pass_capacity: TIMED_PASS_CAPACITY,
            pass_sum_ms: unavailable.is_none().then_some(pass_sum_ms),
            unavailable,
        }
    }
}

/// Bounded pass timestamps for one whole Nexus solver step.
pub struct GpuStepTimer {
    timestamps: GpuTimestamps,
    pending: Option<(u64, Instant)>,
}

impl GpuStepTimer {
    pub fn new(backend: &GpuBackend) -> Self {
        Self {
            timestamps: GpuTimestamps::new(backend, TIMED_PASS_CAPACITY),
            pending: None,
        }
    }

    pub fn unavailable(&self) -> Option<NexusGpuStepTiming> {
        (!self.timestamps.is_enabled()).then_some(NexusGpuStepTiming {
            tick: None,
            pass_count: 0,
            pass_capacity: TIMED_PASS_CAPACITY,
            pass_sum_ms: None,
            unavailable: Some("GPU timestamp queries unavailable on the Bevy device"),
        })
    }

    pub fn begin(&mut self, tick: u64) -> Option<&mut GpuTimestamps> {
        if !(tick == 1 || tick.is_multiple_of(60))
            || self.pending.is_some()
            || !self.timestamps.is_enabled()
            || !self.timestamps.is_idle()
        {
            return None;
        }
        self.timestamps.reset();
        self.pending = Some((tick, Instant::now()));
        Some(&mut self.timestamps)
    }

    /// The umbrella Nexus pipeline already resolves its own timestamps.
    /// Call this after passing the timer to a bare RBD pipeline step.
    pub fn request_read(&mut self, backend: &GpuBackend) {
        self.timestamps.request_read(backend);
    }

    pub fn collect(&mut self, backend: &GpuBackend) -> Option<NexusGpuStepTiming> {
        let (tick, started) = self.pending?;
        let samples = self.timestamps.try_take(backend)?;
        self.pending = None;
        Some(NexusGpuStepTiming::completed(
            tick,
            samples.len() as u32,
            samples.iter().map(|sample| sample.duration_ms).sum(),
            started.elapsed().as_secs_f64() * 1_000.0,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_timing_distinguishes_valid_durations_from_saturated_and_wrapped_samples() {
        let valid = NexusGpuStepTiming::completed(60, 100, 12.0, 20.0);
        assert_eq!(valid.tick, Some(60));
        assert_eq!(valid.pass_count, 100);
        assert_eq!(valid.pass_sum_ms, Some(12.0));
        let saturated = NexusGpuStepTiming::completed(120, TIMED_PASS_CAPACITY, 100.0, 200.0);
        assert!(saturated.pass_sum_ms.is_none());
        assert!(saturated.unavailable.unwrap().contains("capacity"));
        let wrapped = NexusGpuStepTiming::completed(180, 10, 1e12, 100.0);
        assert!(wrapped.pass_sum_ms.is_none());
        assert!(wrapped.unavailable.unwrap().contains("elapsed wall"));
    }
}
