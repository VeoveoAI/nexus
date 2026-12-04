use std::sync::{Arc, Mutex};

use bevy::{ecs::entity::EntityHashMap, prelude::*};
use bevy_nexus_shared::particle_measurement::{ParticleSampleLayout, ParticleSampler};
use nexus2d::{
    mpm::solver::ParticlePosition,
    prelude::NexusState,
    rbd::{math::Pose, pipeline::RbdState},
};
use wgpu::util::DeviceExt;

use super::{
    BodySlot, NexusObservedPose, NexusPhysicsObservation, NexusPhysicsSettings, SurgeHistogram, raw,
};

const HEALTH_BYTES: u64 = 16;
const POSE_BYTES: u64 = size_of::<Pose>() as u64;
const HISTOGRAM_HEADER: u32 = 8;
const PARTICLE_BYTES: u64 = size_of::<ParticlePosition>() as u64;

#[derive(Clone, Debug)]
pub struct SurgeFront {
    pub particles: u32,
    pub minimum_x: f32,
    pub maximum_x: f32,
    /// Inclusive lower and upper bin edges enclosing the 99th percentile.
    pub p99_bin: [f32; 2],
    pub bin_width: f32,
}

type Mapping = Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>;

struct Pending {
    tick: u64,
    entities: Vec<(Entity, BodySlot)>,
    missing: Vec<Entity>,
    buffer: wgpu::Buffer,
    mapping: Mapping,
    histogram_offset: Option<(u64, u64)>,
    particle_measurements: Option<(u64, ParticleSampleLayout)>,
}

pub(super) struct Audit {
    health: wgpu::Buffer,
    audit: AuditPass,
    inert: AuditPass,
    empty: AuditPass,
    histogram: Option<Histogram>,
    particle_measurements: Option<ParticleSampler>,
    pending: Option<Pending>,
    last_tick: u64,
}

struct AuditPass {
    pipeline: wgpu::ComputePipeline,
    binding: wgpu::BindGroup,
}

struct Histogram {
    settings: SurgeHistogram,
    buffer: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
}

pub(super) fn valid_histogram(histogram: Option<SurgeHistogram>) -> bool {
    histogram.is_none_or(|h| {
        h.minimum_x.is_finite()
            && h.bin_width.is_finite()
            && h.bin_width > 0.0
            && (1..=4096).contains(&h.bins)
            && (h.minimum_x + h.bin_width * h.bins as f32).is_finite()
    })
}

fn pipeline(device: &wgpu::Device, entry: &str) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Nexus planar observation"),
        source: wgpu::ShaderSource::Wgsl(include_str!("observation.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Nexus planar observation"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn encode(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    binding: &wgpu::BindGroup,
    groups: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Nexus planar qualification"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, binding, &[]);
    pass.dispatch_workgroups(groups, 1, 1);
}

impl Audit {
    pub(super) fn new(
        device: &wgpu::Device,
        rbd: &RbdState,
        settings: &NexusPhysicsSettings,
    ) -> Result<Self, String> {
        let capacity = rbd.collision_pairs_capacity();
        let health = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nexus planar health"),
            contents: bytemuck::cast_slice(&[0u32, 0, 0, capacity]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let pairs = raw(rbd.collision_pairs_len_gpu().buffer())?;
        let coloring = raw(rbd.coloring_converged_gpu().buffer())?;
        let audit = |entry, buffers: &[(u32, &wgpu::Buffer)]| {
            let pipeline = pipeline(device, entry);
            let binding = bind(device, &pipeline, buffers);
            AuditPass { pipeline, binding }
        };
        let full = audit("record", &[(0, pairs), (1, coloring), (2, &health)]);
        let inert = audit("inert", &[(0, pairs), (2, &health)]);
        let empty = audit("empty", &[(2, &health)]);
        let histogram = settings
            .mpm
            .as_ref()
            .and_then(|mpm| mpm.surge_histogram)
            .map(|settings| Histogram {
                settings,
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Nexus planar surge histogram"),
                    size: u64::from(settings.bins + HISTOGRAM_HEADER) * 4,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                pipeline: pipeline(device, "surge"),
            });
        Ok(Self {
            health,
            audit: full,
            inert,
            empty,
            histogram,
            particle_measurements: settings
                .mpm
                .as_ref()
                .and_then(|options| options.particle_measurements.clone())
                .map(|config| ParticleSampler::new(device, config, PARTICLE_BYTES)),
            pending: None,
            last_tick: 0,
        })
    }

    pub(super) fn busy(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn last_tick(&self) -> u64 {
        self.last_tick
    }

    pub(super) fn record(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        empty: bool,
        inert: bool,
    ) {
        let pass = if empty {
            &self.empty
        } else if inert {
            &self.inert
        } else {
            &self.audit
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Nexus planar tick audit"),
        });
        encode(&mut encoder, &pass.pipeline, &pass.binding, 1);
        queue.submit([encoder.finish()]);
    }

    pub(super) fn sample(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        state: &NexusState,
        slots: &EntityHashMap<BodySlot>,
        tick: u64,
        selection: (&[Entity], bool),
    ) -> Result<(), String> {
        let mut entities = Vec::with_capacity(selection.0.len());
        let mut missing = Vec::new();
        for &entity in selection.0 {
            if let Some(&slot) = slots.get(&entity) {
                entities.push((entity, slot));
            } else {
                missing.push(entity);
            }
        }
        let rigid_bytes = HEALTH_BYTES + entities.len() as u64 * POSE_BYTES;
        let histogram = self
            .histogram
            .as_ref()
            .zip(state.mpm.as_ref())
            .filter(|(_, mpm)| !mpm.particles.is_empty());
        let histogram_bytes = histogram.map_or(0, |(h, _)| {
            u64::from(h.settings.bins + HISTOGRAM_HEADER) * 4
        });
        let base_size = rigid_bytes + histogram_bytes;
        let measurements = self
            .particle_measurements
            .as_ref()
            .filter(|_| selection.1)
            .zip(state.mpm.as_ref())
            .filter(|(_, mpm)| !mpm.particles.is_empty())
            .map(|(sampler, mpm)| (sampler, mpm, sampler.layout(mpm.particles.len() as u32)));
        let measurement_bytes = measurements
            .as_ref()
            .map_or(0, |(_, _, layout)| layout.bytes());
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus planar sampled data"),
            size: base_size + measurement_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Nexus planar observation copy"),
        });
        encoder.copy_buffer_to_buffer(&self.health, 0, &buffer, 0, HEALTH_BYTES);
        if let Some(rbd) = &state.rbd {
            let poses = raw(rbd.body_poses().buffer())?;
            for (target, (_, slot)) in entities.iter().enumerate() {
                encoder.copy_buffer_to_buffer(
                    poses,
                    u64::from(slot.index) * POSE_BYTES,
                    &buffer,
                    HEALTH_BYTES + target as u64 * POSE_BYTES,
                    POSE_BYTES,
                );
            }
        }
        if let Some((histogram, mpm)) = histogram {
            let count = mpm.particles.len() as u32;
            let mut words = vec![0u32; (histogram.settings.bins + HISTOGRAM_HEADER) as usize];
            words[..4].copy_from_slice(&[
                count,
                histogram.settings.minimum_x.to_bits(),
                histogram.settings.bin_width.to_bits(),
                u32::MAX,
            ]);
            queue.write_buffer(&histogram.buffer, 0, bytemuck::cast_slice(&words));
            let positions = raw(mpm.particles.positions.buffer())?;
            let binding = bind(
                device,
                &histogram.pipeline,
                &[(3, positions), (4, &histogram.buffer)],
            );
            encode(
                &mut encoder,
                &histogram.pipeline,
                &binding,
                count.div_ceil(64),
            );
            encoder.copy_buffer_to_buffer(
                &histogram.buffer,
                0,
                &buffer,
                rigid_bytes,
                histogram_bytes,
            );
        }
        let particle_measurements = if let Some((sampler, mpm, layout)) = measurements {
            let positions = raw(mpm.particles.positions.buffer())?;
            sampler.encode(
                device,
                &mut encoder,
                &layout,
                positions,
                (&buffer, base_size),
            );
            Some((base_size, layout))
        } else {
            None
        };
        queue.submit([encoder.finish()]);
        let mapping = Arc::new(Mutex::new(None));
        let callback = mapping.clone();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *callback.lock().expect("Nexus planar map") = Some(result);
            });
        self.pending = Some(Pending {
            tick,
            entities,
            missing,
            buffer,
            mapping,
            histogram_offset: (histogram_bytes != 0).then_some((rigid_bytes, histogram_bytes)),
            particle_measurements,
        });
        self.last_tick = tick;
        Ok(())
    }

    pub(super) fn poll(&mut self) -> Result<Option<NexusPhysicsObservation>, String> {
        let Some(pending) = &self.pending else {
            return Ok(None);
        };
        let result = pending.mapping.lock().expect("Nexus planar map").take();
        let Some(result) = result else {
            return Ok(None);
        };
        result.map_err(|error| error.to_string())?;
        let pending = self.pending.take().expect("pending planar observation");
        let bytes = pending
            .buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|error| error.to_string())?;
        let [tick, peak_pairs, invalid, _]: [u32; 4] =
            bytemuck::pod_read_unaligned(&bytes[..HEALTH_BYTES as usize]);
        let mut bodies = Vec::new();
        for (index, (entity, slot)) in pending.entities.into_iter().enumerate() {
            let start = (HEALTH_BYTES + index as u64 * POSE_BYTES) as usize;
            let pose: Pose =
                bytemuck::pod_read_unaligned(&bytes[start..start + POSE_BYTES as usize]);
            bodies.push(NexusObservedPose {
                entity,
                created_tick: slot.created_tick,
                translation: pose.translation,
                angle: pose.rotation.angle(),
            });
        }
        let surge = pending
            .histogram_offset
            .map(|(offset, size)| {
                let words: &[u32] =
                    bytemuck::cast_slice(&bytes[offset as usize..(offset + size) as usize]);
                surge_front(words)
            })
            .transpose();
        let measured = pending
            .particle_measurements
            .map(|(offset, layout)| layout.decode(&bytes[offset as usize..]))
            .transpose();
        let count = bytes.len() as u64;
        drop(bytes);
        pending.buffer.unmap();
        let measured = measured?.unwrap_or_default();
        if u64::from(tick) != pending.tick
            || bodies
                .iter()
                .any(|b| !b.translation.is_finite() || !b.angle.is_finite())
        {
            return Err(format!(
                "invalid Nexus planar pose sample at tick {}",
                pending.tick
            ));
        }
        Ok(Some(NexusPhysicsObservation {
            tick: pending.tick,
            poses: bodies,
            missing: pending.missing,
            readback_bytes: count,
            peak_pairs,
            first_invalid_tick: (invalid != 0).then_some(invalid),
            surge: surge?,
            measured_particles: measured.positions,
            particle_regions: measured.regions,
        }))
    }
}

fn surge_front(words: &[u32]) -> Result<SurgeFront, String> {
    let [
        count,
        minimum,
        width,
        low,
        high,
        invalid,
        below,
        above,
        bins @ ..,
    ] = words
    else {
        return Err("incomplete Nexus planar surge histogram".into());
    };
    if *count == 0
        || *invalid != 0
        || *below != 0
        || *above != 0
        || bins.iter().sum::<u32>() != *count
    {
        return Err(format!(
            "invalid surge histogram: {count} particles, {invalid} nonfinite, {below} below range, {above} above"
        ));
    }
    let mut rank = (f64::from(*count - 1) * 0.99).round() as u32;
    let selected = bins
        .iter()
        .position(|&count| {
            if rank < count {
                true
            } else {
                rank -= count;
                false
            }
        })
        .expect("surge histogram count checked");
    let decode = |ordered: u32| {
        f32::from_bits(
            ordered
                ^ if ordered & 0x80000000 == 0 {
                    u32::MAX
                } else {
                    0x80000000
                },
        )
    };
    let min = f32::from_bits(*minimum);
    let width = f32::from_bits(*width);
    Ok(SurgeFront {
        particles: *count,
        minimum_x: decode(*low),
        maximum_x: decode(*high),
        p99_bin: [
            min + selected as f32 * width,
            min + (selected + 1) as f32 * width,
        ],
        bin_width: width,
    })
}

#[cfg(test)]
mod tests {
    use super::surge_front;

    #[test]
    fn histogram_reports_nearest_rank_and_rejects_unaccounted_particles() {
        let mut words = [
            200,
            (-1.0_f32).to_bits(),
            0.5_f32.to_bits(),
            0x407f_ffff,
            0xbfc0_0000,
            0,
            0,
            0,
            196,
            1,
            2,
            1,
        ];
        let front = surge_front(&words).unwrap();
        assert_eq!(front.p99_bin, [0.0, 0.5]);
        assert_eq!(front.minimum_x, -1.0);
        assert_eq!(front.maximum_x, 1.5);
        words[7] = 1;
        assert!(surge_front(&words).is_err());
    }
}
