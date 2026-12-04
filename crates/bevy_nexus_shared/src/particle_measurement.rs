//! Compact observations of append-only GPU particle positions.

use wgpu::util::DeviceExt;

/// Opt-in measurements included in a requested Nexus physics observation.
#[derive(Clone, Debug, Default)]
pub struct NexusParticleMeasurements {
    pub positions: Vec<NexusParticleProbe>,
    pub regions: Vec<NexusParticleRegion>,
}

impl NexusParticleMeasurements {
    pub fn validate(&self, capacity: u32) -> bool {
        self.positions.len() <= 16
            && self.regions.len() <= 4
            && self.positions.iter().all(|probe| match probe.slot {
                NexusParticleSlot::Index(slot) => slot < capacity,
                NexusParticleSlot::Latest => true,
            })
            && self.regions.iter().all(|region| {
                region.start < capacity
                    && region
                        .end
                        .is_none_or(|end| region.start < end && end <= capacity)
                    && region.below.is_none_or(|plane| {
                        plane.normal.into_iter().all(f32::is_finite)
                            && plane.normal != [0.; 3]
                            && plane.offset.is_finite()
                    })
            })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum NexusParticleSlot {
    Index(u32),
    Latest,
}

#[derive(Clone, Debug)]
pub struct NexusParticleProbe {
    pub name: String,
    pub slot: NexusParticleSlot,
}

impl NexusParticleProbe {
    /// Sample a stable append slot. It will be absent until that slot exists.
    pub fn at(name: impl Into<String>, slot: u32) -> Self {
        Self {
            name: name.into(),
            slot: NexusParticleSlot::Index(slot),
        }
    }

    /// Sample the last inserted particle at the time of observation.
    pub fn latest(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            slot: NexusParticleSlot::Latest,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NexusParticleRegion {
    pub name: String,
    pub start: u32,
    /// Exclusive end slot. Omit to include newly appended particles.
    pub end: Option<u32>,
    pub below: Option<NexusParticlePlane>,
}

impl NexusParticleRegion {
    pub fn all(name: impl Into<String>) -> Self {
        Self::from(name, 0)
    }

    pub fn from(name: impl Into<String>, start: u32) -> Self {
        Self {
            name: name.into(),
            start,
            end: None,
            below: None,
        }
    }

    pub fn range(name: impl Into<String>, slots: std::ops::Range<u32>) -> Self {
        Self {
            name: name.into(),
            start: slots.start,
            end: Some(slots.end),
            below: None,
        }
    }

    pub fn with_plane(mut self, normal: [f32; 3], offset: f32) -> Self {
        self.below = Some(NexusParticlePlane { normal, offset });
        self
    }
}

/// Counts finite positions satisfying `normal · position < offset`.
/// The Z coordinate is always zero in the planar adapter.
#[derive(Clone, Copy, Debug)]
pub struct NexusParticlePlane {
    pub normal: [f32; 3],
    pub offset: f32,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct NexusParticlePosition {
    pub slot: u32,
    pub name: String,
    /// World-space position, with Z = 0 for planar particles.
    pub translation: [f32; 3],
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct NexusParticleRegionSample {
    pub name: String,
    /// Effective slot range at this tick, clamped to the live population.
    pub start: u32,
    pub end: u32,
    pub count: u32,
    pub finite_count: u32,
    pub min: Option<[f32; 3]>,
    pub max: Option<[f32; 3]>,
    pub below_plane: Option<u32>,
}

const REDUCTION_BYTES: u64 = 32;
const LANES: u32 = 64;

pub struct ParticleSampler {
    measurements: NexusParticleMeasurements,
    pipeline: Option<wgpu::ComputePipeline>,
    stride: u64,
}

pub struct ParticleSampleLayout {
    positions: Vec<(String, u32)>,
    regions: Vec<NexusParticleRegion>,
    stride: u64,
}

/// Decoded positions and region reductions from a single staged sample.
#[derive(Default)]
pub struct ParticleSamples {
    pub positions: Vec<NexusParticlePosition>,
    pub regions: Vec<NexusParticleRegionSample>,
}

impl ParticleSampler {
    pub fn new(
        device: &wgpu::Device,
        measurements: NexusParticleMeasurements,
        stride: u64,
    ) -> Self {
        assert!(stride == 8 || stride == 16);
        let pipeline = (!measurements.regions.is_empty()).then(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Nexus MPM particle reductions"),
                source: wgpu::ShaderSource::Wgsl(include_str!("particle_measurement.wgsl").into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Nexus MPM particle reductions"),
                layout: None,
                module: &module,
                entry_point: Some("reduce"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Self {
            measurements,
            pipeline,
            stride,
        }
    }

    pub fn layout(&self, active: u32) -> ParticleSampleLayout {
        let positions = self
            .measurements
            .positions
            .iter()
            .filter_map(|probe| {
                let slot = match probe.slot {
                    NexusParticleSlot::Index(slot) if slot < active => slot,
                    NexusParticleSlot::Latest if active > 0 => active - 1,
                    _ => return None,
                };
                Some((probe.name.clone(), slot))
            })
            .collect();
        let regions = self
            .measurements
            .regions
            .iter()
            .map(|region| NexusParticleRegion {
                start: region.start.min(active),
                end: Some(region.end.unwrap_or(active).min(active)),
                ..region.clone()
            })
            .collect();
        ParticleSampleLayout {
            positions,
            regions,
            stride: self.stride,
        }
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        layout: &ParticleSampleLayout,
        positions: &wgpu::Buffer,
        staging: (&wgpu::Buffer, u64),
    ) {
        let (staging, offset) = staging;
        for (index, (_, slot)) in layout.positions.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                positions,
                u64::from(*slot) * self.stride,
                staging,
                offset + (index as u64) * self.stride,
                self.stride,
            );
        }
        let Some(pipeline) = &self.pipeline else {
            return;
        };
        for (index, region) in layout.regions.iter().enumerate() {
            let end = region.end.expect("layout resolves the current end slot");
            let result = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Nexus MPM region output"),
                contents: bytemuck::cast_slice(&[u32::MAX, u32::MAX, u32::MAX, 0, 0, 0, 0, 0]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let count = end - region.start;
            if count > 0 {
                let workgroups = count
                    .div_ceil(LANES)
                    .min(device.limits().max_compute_workgroups_per_dimension);
                let mut words = [region.start, count, (self.stride / 4) as u32, 0, 0, 0, 0, 0];
                if let Some(plane) = region.below {
                    words[4..7].copy_from_slice(&plane.normal.map(f32::to_bits));
                    words[7] = plane.offset.to_bits();
                }
                let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Nexus MPM region parameters"),
                    contents: bytemuck::cast_slice(&words),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Nexus MPM region parameters"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: positions.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: result.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            let start = offset + layout.positions.len() as u64 * self.stride;
            encoder.copy_buffer_to_buffer(
                &result,
                0,
                staging,
                start + index as u64 * REDUCTION_BYTES,
                REDUCTION_BYTES,
            );
        }
    }
}

impl ParticleSampleLayout {
    pub fn bytes(&self) -> u64 {
        self.positions.len() as u64 * self.stride + self.regions.len() as u64 * REDUCTION_BYTES
    }

    pub fn decode(self, bytes: &[u8]) -> Result<ParticleSamples, String> {
        let mut samples = ParticleSamples::default();
        let mut offset = 0;
        for (name, slot) in self.positions {
            let mut translation = [0.; 3];
            let words = if self.stride == 8 { 2 } else { 3 };
            for value in translation.iter_mut().take(words) {
                *value = bytemuck::pod_read_unaligned(&bytes[offset..offset + 4]);
                offset += 4;
            }
            if !translation.into_iter().all(f32::is_finite) {
                return Err(format!(
                    "Nexus particle {name} at slot {slot} has a non-finite position"
                ));
            }
            if self.stride == 16 {
                offset += 4;
            }
            samples.positions.push(NexusParticlePosition {
                name,
                slot,
                translation,
            });
        }
        for region in self.regions {
            let [
                min_x,
                min_y,
                min_z,
                max_x,
                max_y,
                max_z,
                finite_count,
                below,
            ]: [u32; 8] =
                bytemuck::pod_read_unaligned(&bytes[offset..offset + REDUCTION_BYTES as usize]);
            offset += REDUCTION_BYTES as usize;
            let end = region.end.expect("layout resolves the current end slot");
            let count = end - region.start;
            if finite_count > count || below > finite_count {
                return Err(format!(
                    "Nexus particle region {} returned invalid counts",
                    region.name
                ));
            }
            let extrema = |bits: [u32; 3]| (finite_count > 0).then(|| bits.map(decode_ordered));
            samples.regions.push(NexusParticleRegionSample {
                name: region.name,
                start: region.start,
                end,
                count,
                finite_count,
                min: extrema([min_x, min_y, min_z]),
                max: extrema([max_x, max_y, max_z]),
                below_plane: region.below.map(|_| below),
            });
        }
        Ok(samples)
    }
}

fn decode_ordered(bits: u32) -> f32 {
    f32::from_bits(
        bits ^ if bits & 0x8000_0000 == 0 {
            u32::MAX
        } else {
            0x8000_0000
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_reservation_and_decodes_named_planar_payload() {
        let settings = NexusParticleMeasurements {
            positions: vec![NexusParticleProbe::at("anchor", 2)],
            regions: vec![
                NexusParticleRegion::range("population", 0..15).with_plane([0., 1., 0.], 0.),
            ],
        };
        assert!(settings.validate(15));
        assert!(!settings.validate(14));
        let layout = ParticleSampleLayout {
            positions: vec![("anchor".into(), 2)],
            regions: settings.regions,
            stride: 8,
        };
        let ordered = |value: f32| {
            let bits = value.to_bits();
            if bits & 0x8000_0000 == 0 {
                bits ^ 0x8000_0000
            } else {
                !bits
            }
        };
        let bytes = [
            1.5_f32.to_bits(),
            (-2.0_f32).to_bits(),
            ordered(-3.),
            ordered(-5.),
            ordered(0.),
            ordered(2.),
            ordered(3.),
            ordered(0.),
            14,
            6,
        ];
        assert_eq!(layout.bytes(), 40);
        let decoded = layout.decode(bytemuck::cast_slice(&bytes)).unwrap();
        assert_eq!(decoded.positions[0].translation, [1.5, -2., 0.]);
        assert_eq!(decoded.regions[0].count, 15);
        assert_eq!(decoded.regions[0].finite_count, 14);
        assert_eq!(decoded.regions[0].min, Some([-3., -5., 0.]));
        assert_eq!(decoded.regions[0].max, Some([2., 3., 0.]));
        assert_eq!(decoded.regions[0].below_plane, Some(6));
    }
}
