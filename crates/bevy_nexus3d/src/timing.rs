use std::sync::{Arc, Mutex};

use khal::backend::{GpuBackend, GpuTimestamps};
use wgpu as gpu;

use crate::control::{PassClock, SAMPLE_INTERVAL};

fn sample_tick(tick: u32) -> bool {
    tick == 1 || tick != 0 && tick.is_multiple_of(SAMPLE_INTERVAL)
}

pub(crate) struct Timers {
    pub physics: PhysicsTimer,
    pub conversion: Option<PassTimer>,
    pub draw: Option<PassTimer>,
}

impl Timers {
    pub fn new(device: &gpu::Device, backend: &GpuBackend) -> Self {
        let supported = device.features().contains(gpu::Features::TIMESTAMP_QUERY);
        Self {
            physics: PhysicsTimer {
                timestamps: GpuTimestamps::new(backend, 64),
                pending: None,
            },
            conversion: supported
                .then(|| PassTimer::new(device, "Nexus pose conversion timestamps")),
            draw: supported.then(|| PassTimer::new(device, "Nexus Bevy draw timestamps")),
        }
    }
}

pub(crate) struct PhysicsTimer {
    timestamps: GpuTimestamps,
    pending: Option<u32>,
}

pub(crate) struct Timing {
    pub tick: u32,
    pub ms: Option<f64>,
    pub bytes: u64,
    pub raw: Option<PassClock>,
}

impl PhysicsTimer {
    pub fn begin(&mut self, tick: u32) -> Option<&mut GpuTimestamps> {
        if self.pending.is_some() || !sample_tick(tick) || !self.timestamps.is_enabled() {
            return None;
        }
        self.timestamps.reset();
        self.pending = Some(tick);
        Some(&mut self.timestamps)
    }

    pub fn submitted(&mut self, backend: &GpuBackend, tick: u32) {
        if self.pending == Some(tick) {
            self.timestamps.request_read(backend);
        }
    }

    pub fn poll(&mut self, backend: &GpuBackend) -> Result<Option<Timing>, String> {
        let Some(tick) = self.pending else {
            return Ok(None);
        };
        let Some(samples) = self.timestamps.try_take(backend) else {
            return Ok(None);
        };
        self.pending = None;
        if samples.is_empty() {
            return Err(format!(
                "Nexus physics timestamp result is empty at tick {tick}"
            ));
        }
        let ms = samples.iter().map(|sample| sample.duration_ms).sum();
        Ok(Some(Timing {
            tick,
            ms: Some(ms),
            bytes: samples.len() as u64 * 16,
            raw: None,
        }))
    }
}

type Mapped = Arc<Mutex<Option<Result<(), gpu::BufferAsyncError>>>>;

enum State {
    Idle,
    Encoded(u32),
    Mapping(u32, Mapped),
}

/// One in-flight query for a single WGPU pass. The resolve and map are separate
/// because Bevy submits its draw encoder after the camera schedule runs.
pub(crate) struct PassTimer {
    query: gpu::QuerySet,
    resolve: gpu::Buffer,
    staging: gpu::Buffer,
    state: State,
    last_tick: Option<u32>,
    label: &'static str,
}

impl PassTimer {
    fn new(device: &gpu::Device, label: &'static str) -> Self {
        let query = device.create_query_set(&gpu::QuerySetDescriptor {
            label: Some(label),
            ty: gpu::QueryType::Timestamp,
            count: 2,
        });
        let buffer = |usage| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            query,
            resolve: buffer(gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC),
            staging: buffer(gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ),
            state: State::Idle,
            last_tick: None,
            label,
        }
    }

    pub fn begin(&mut self, tick: u32) -> bool {
        if !sample_tick(tick) || self.last_tick == Some(tick) || !matches!(self.state, State::Idle)
        {
            return false;
        }
        self.state = State::Encoded(tick);
        self.last_tick = Some(tick);
        true
    }

    pub fn compute_writes(&self) -> gpu::ComputePassTimestampWrites<'_> {
        gpu::ComputePassTimestampWrites {
            query_set: &self.query,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }

    pub fn draw_writes(&self) -> gpu::RenderPassTimestampWrites<'_> {
        gpu::RenderPassTimestampWrites {
            query_set: &self.query,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }

    pub fn resolve(&self, encoder: &mut gpu::CommandEncoder) {
        encoder.resolve_query_set(&self.query, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, 16);
    }

    pub fn submitted(&mut self) {
        if let State::Encoded(tick) = self.state {
            let mapped = Arc::new(Mutex::new(None));
            let callback = mapped.clone();
            self.staging
                .slice(..)
                .map_async(gpu::MapMode::Read, move |result| {
                    *callback.lock().unwrap() = Some(result);
                });
            self.state = State::Mapping(tick, mapped);
        }
    }

    pub fn poll(&mut self, queue: &gpu::Queue) -> Result<Option<Timing>, String> {
        let State::Mapping(tick, mapped) = &self.state else {
            return Ok(None);
        };
        let Some(result) = mapped.lock().unwrap().take() else {
            return Ok(None);
        };
        let tick = *tick;
        self.state = State::Idle;
        result.map_err(|error| format!("{} at tick {tick}: {error}", self.label))?;
        let bytes = match self.staging.slice(..).get_mapped_range() {
            Ok(bytes) => bytes,
            Err(error) => {
                self.staging.unmap();
                return Err(format!(
                    "{} mapped range at tick {tick}: {error}",
                    self.label
                ));
            }
        };
        let [begin, end]: [u64; 2] = bytemuck::pod_read_unaligned(&bytes);
        drop(bytes);
        self.staging.unmap();
        let period_ns = queue.get_timestamp_period();
        let unavailable_reason = match (begin, end) {
            (0, 0) => Some("device returned two zero clock values"),
            (begin, end) if end < begin => Some("end timestamp precedes start"),
            (begin, end) if end == begin => Some("below exposed timer resolution"),
            _ => None,
        };
        let ms = if unavailable_reason.is_none() {
            Some((end - begin) as f64 * f64::from(period_ns) / 1_000_000.0)
        } else {
            None
        };
        Ok(Some(Timing {
            tick,
            ms,
            bytes: 16,
            raw: Some(PassClock {
                begin: begin.to_string(),
                end: end.to_string(),
                period_ns,
                unavailable_reason,
            }),
        }))
    }
}
