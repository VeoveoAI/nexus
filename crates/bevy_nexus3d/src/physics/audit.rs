use std::{
    mem::size_of,
    sync::{Arc, Mutex},
};

use bevy::prelude::{Entity, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use nexus_rbd3d::{math::Pose, pipeline::RbdState};
use wgpu::util::DeviceExt;

use super::{
    BodySlots, NexusBatchContactAudit, NexusMultibodyContactAudit, NexusObservedPose,
    NexusPhysicsObservation, NexusPhysicsSettings,
};
use crate::graphics::{Health, compute, raw, storage_group, submit_compute};

const HEALTH_BYTES: u64 = size_of::<Health>() as u64;
const POSE_BYTES: u64 = size_of::<Pose>() as u64;
const BOUNDS_BYTES: u64 = size_of::<[u32; 8]>() as u64;
const MULTIBODY_HEALTH_BYTES: u64 = size_of::<MultibodyHealth>() as u64;
const BATCH_HEALTH_BYTES: u64 = size_of::<BatchHealth>() as u64;
#[cfg(feature = "mpm")]
use bevy_nexus_shared::particle_measurement::{ParticleSampleLayout, ParticleSampler};
#[cfg(feature = "mpm")]
use nexus3d::mpm::solver::ParticlePosition;
#[cfg(feature = "mpm")]
const PARTICLE_BYTES: u64 = size_of::<ParticlePosition>() as u64;

type Mapping = Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>;

pub(super) struct Audit {
    state: wgpu::Buffer,
    step: (wgpu::ComputePipeline, wgpu::BindGroup),
    pairs_only: (wgpu::ComputePipeline, wgpu::BindGroup),
    empty: (wgpu::ComputePipeline, wgpu::BindGroup),
    multibody: Option<ContactAudit>,
    batch: Option<ContactAudit>,
    pending: Option<Pending>,
    bounds: Option<Bounds>,
    #[cfg(feature = "mpm")]
    observe_particles: bool,
    #[cfg(feature = "mpm")]
    particle_measurements: Option<ParticleSampler>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MultibodyHealth {
    capacity: u32,
    peak_demand: u32,
    first_overflow_tick: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchHealth {
    environments: u32,
    bucket_end: u32,
    peak_unsolved: u32,
    first_unsolved_tick: u32,
}

struct ContactAudit {
    state: wgpu::Buffer,
    audit: (wgpu::ComputePipeline, wgpu::BindGroup),
}

impl ContactAudit {
    fn batched(
        device: &wgpu::Device,
        batch: wgpu::Buffer,
        pairs: &wgpu::Buffer,
        converged: &wgpu::Buffer,
        health: &wgpu::Buffer,
        buckets: &wgpu::Buffer,
        multibody: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) -> Self {
        let pipeline = compute(
            device,
            "Nexus batched tick audit",
            include_str!("../health.wgsl"),
            if multibody.is_some() {
                "audit_unsolved_and_multibody_tick"
            } else {
                "audit_batch_tick"
            },
        );
        let mut buffers = vec![
            (0, pairs),
            (1, converged),
            (2, health),
            (5, buckets),
            (6, &batch),
        ];
        if let Some((demand, health)) = multibody {
            buffers.extend([(3, demand), (4, health)]);
        }
        let entries: Vec<_> = buffers
            .into_iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nexus batched tick audit buffers"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            state: batch,
            audit: (pipeline, binding),
        }
    }
}

struct Bounds {
    buffer: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    binding: wgpu::BindGroup,
}

struct Pending {
    tick: u64,
    entities: Vec<Entity>,
    missing: Vec<Entity>,
    staging: wgpu::Buffer,
    mapped: Mapping,
    bounds_offset: Option<u64>,
    multibody_offset: Option<u64>,
    batch_offset: Option<u64>,
    #[cfg(feature = "mpm")]
    particle_copy: Option<(u64, Vec<u32>)>,
    #[cfg(feature = "mpm")]
    particle_measurements: Option<(u64, ParticleSampleLayout)>,
}

impl Audit {
    pub(super) fn new(
        device: &wgpu::Device,
        bodies: &RbdState,
        settings: &NexusPhysicsSettings,
    ) -> Result<Self, String> {
        let source = include_str!("../health.wgsl");
        let has_multibodies = !bodies.multibodies().is_empty();
        let state = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nexus fixed-tick health"),
            contents: bytemuck::bytes_of(&Health {
                pair_capacity: bodies.collision_pairs_capacity(),
                coloring_inert: u32::from(has_multibodies && bodies.rb_contacts_inert()),
                ..Health::zeroed()
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let step = compute(device, "Nexus RBD tick audit", source, "audit_tick");
        let step_bind = storage_group(
            device,
            &step,
            &[
                raw(bodies.collision_pairs_len_gpu().buffer())?,
                raw(bodies.coloring_converged_gpu().buffer())?,
                &state,
            ],
        );
        let pairs_only = compute(
            device,
            "Nexus inert RBD tick audit",
            source,
            "audit_pairs_only",
        );
        let pairs_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nexus inert tick audit buffers"),
            layout: &pairs_only.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: raw(bodies.collision_pairs_len_gpu().buffer())?.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state.as_entire_binding(),
                },
            ],
        });
        let empty = compute(device, "Nexus empty tick audit", source, "audit_empty_tick");
        let empty_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nexus empty tick audit buffer"),
            layout: &empty.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 2,
                resource: state.as_entire_binding(),
            }],
        });
        let multibody = if has_multibodies {
            let health = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Nexus multibody contact health"),
                contents: bytemuck::bytes_of(&MultibodyHealth {
                    capacity: bodies.mb_contact_constraints_capacity(),
                    ..MultibodyHealth::zeroed()
                }),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let pipeline = compute(
                device,
                "Nexus multibody tick audit",
                source,
                "audit_multibody_tick",
            );
            let binding = storage_group(
                device,
                &pipeline,
                &[
                    raw(bodies.collision_pairs_len_gpu().buffer())?,
                    raw(bodies.coloring_converged_gpu().buffer())?,
                    &state,
                    raw(bodies.multibodies().mb_cons_demand().buffer())?,
                    &health,
                ],
            );
            Some(ContactAudit {
                state: health,
                audit: (pipeline, binding),
            })
        } else {
            None
        };
        let batch = if bodies.num_batches() > 1 || settings.audit_unsolved_contacts {
            let environments = bodies.num_batches();
            let health = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Nexus batched contact health"),
                contents: bytemuck::bytes_of(&BatchHealth {
                    environments,
                    bucket_end: (bodies.max_colors() + 3) * environments - 1,
                    ..BatchHealth::zeroed()
                }),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let multibody_buffers = if let Some(multibody) = &multibody {
                Some((
                    raw(bodies.multibodies().mb_cons_demand().buffer())?,
                    &multibody.state,
                ))
            } else {
                None
            };
            Some(ContactAudit::batched(
                device,
                health,
                raw(bodies.collision_pairs_len_gpu().buffer())?,
                raw(bodies.coloring_converged_gpu().buffer())?,
                &state,
                raw(bodies.color_buckets_gpu().buffer())?,
                multibody_buffers,
            ))
        } else {
            None
        };
        let bounds = if settings.observe_body_bounds {
            let pipeline = compute(
                device,
                "Nexus body-origin bounds",
                include_str!("body_bounds.wgsl"),
                "measure",
            );
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nexus body-origin bounds"),
                size: BOUNDS_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let binding = storage_group(
                device,
                &pipeline,
                &[raw(bodies.body_poses().buffer())?, &buffer],
            );
            Some(Bounds {
                buffer,
                pipeline,
                binding,
            })
        } else {
            None
        };
        Ok(Self {
            state,
            step: (step, step_bind),
            pairs_only: (pairs_only, pairs_bind),
            empty: (empty, empty_bind),
            multibody,
            batch,
            pending: None,
            bounds,
            #[cfg(feature = "mpm")]
            observe_particles: settings
                .mpm
                .as_ref()
                .is_some_and(|mpm| mpm.observe_positions),
            #[cfg(feature = "mpm")]
            particle_measurements: settings
                .mpm
                .as_ref()
                .and_then(|options| options.particle_measurements.clone())
                .map(|config| ParticleSampler::new(device, config, PARTICLE_BYTES)),
        })
    }

    pub(super) fn record(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        empty: bool,
        inert: bool,
    ) {
        let (pipeline, binding) = if empty {
            &self.empty
        } else if let Some(batch) = self
            .batch
            .as_ref()
            .filter(|_| !inert || self.multibody.is_some())
        {
            &batch.audit
        } else if let Some(multibody) = &self.multibody {
            &multibody.audit
        } else if inert {
            &self.pairs_only
        } else {
            &self.step
        };
        submit_compute(
            device,
            queue,
            pipeline,
            binding,
            "Nexus tick audit",
            1,
            None,
        );
    }

    pub(super) fn busy(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn sample(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &nexus3d::prelude::NexusState,
        bodies: &BodySlots,
        tick: u64,
        selection: (&[Entity], bool),
    ) -> Result<(), String> {
        let mut entities = Vec::with_capacity(selection.0.len());
        let mut missing = Vec::new();
        let mut indices = Vec::with_capacity(selection.0.len());
        for &entity in selection.0 {
            if let Some(slot) = bodies.by_entity.get(&entity) {
                entities.push(entity);
                indices.push(slot.index);
            } else {
                missing.push(entity);
            }
        }
        let pose_end = HEALTH_BYTES + POSE_BYTES * entities.len() as u64;
        let bounds = self.bounds.as_ref().filter(|_| !bodies.in_slot.is_empty());
        let bounds_offset = bounds.map(|_| pose_end);
        let rigid_bytes = pose_end + if bounds.is_some() { BOUNDS_BYTES } else { 0 };
        #[cfg(feature = "mpm")]
        let particles = scene
            .mpm
            .as_ref()
            .filter(|mpm| self.observe_particles && !mpm.particles.is_empty());
        #[cfg(feature = "mpm")]
        let particle_slots = particles.map(|mpm| {
            let last = (mpm.particles.len() - 1) as u32;
            if last == 0 { vec![0] } else { vec![0, last] }
        });
        #[cfg(feature = "mpm")]
        let legacy_size = rigid_bytes
            + particle_slots
                .as_ref()
                .map_or(0, |indices| indices.len() as u64 * PARTICLE_BYTES);
        #[cfg(feature = "mpm")]
        let measurements = self
            .particle_measurements
            .as_ref()
            .filter(|_| selection.1)
            .zip(scene.mpm.as_ref())
            .filter(|(_, mpm)| !mpm.particles.is_empty())
            .map(|(sampler, mpm)| (sampler, mpm, sampler.layout(mpm.particles.len() as u32)));
        #[cfg(feature = "mpm")]
        let base_size = legacy_size
            + measurements
                .as_ref()
                .map_or(0, |(_, _, layout)| layout.bytes());
        #[cfg(not(feature = "mpm"))]
        let base_size = rigid_bytes;
        let multibody_offset = self.multibody.as_ref().map(|_| base_size);
        let mut size = base_size;
        if multibody_offset.is_some() {
            size += MULTIBODY_HEALTH_BYTES;
        }
        let batch_offset = self.batch.as_ref().map(|_| size);
        if batch_offset.is_some() {
            size += BATCH_HEALTH_BYTES;
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nexus selected entity poses"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Nexus bounded observation copy"),
        });
        encoder.copy_buffer_to_buffer(&self.state, 0, &staging, 0, HEALTH_BYTES);
        let poses = raw(scene
            .rbd
            .as_ref()
            .expect("Nexus rigid-body state")
            .body_poses()
            .buffer())?;
        for (target, source) in indices.into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                poses,
                u64::from(source) * POSE_BYTES,
                &staging,
                HEALTH_BYTES + target as u64 * POSE_BYTES,
                POSE_BYTES,
            );
        }
        if let Some(bounds) = bounds {
            let count = bodies.in_slot.len() as u32;
            queue.write_buffer(
                &bounds.buffer,
                0,
                bytemuck::cast_slice(&[u32::MAX, u32::MAX, u32::MAX, 0, 0, 0, 0, count]),
            );
            submit_compute(
                device,
                queue,
                &bounds.pipeline,
                &bounds.binding,
                "Nexus body-origin bounds",
                count.div_ceil(64),
                None,
            );
            encoder.copy_buffer_to_buffer(&bounds.buffer, 0, &staging, pose_end, BOUNDS_BYTES);
        }
        #[cfg(feature = "mpm")]
        if let Some((mpm, indices)) = particles.zip(particle_slots.as_ref()) {
            let positions = raw(mpm.particles.positions.buffer())?;
            for (dest, &source) in indices.iter().enumerate() {
                encoder.copy_buffer_to_buffer(
                    positions,
                    u64::from(source) * PARTICLE_BYTES,
                    &staging,
                    rigid_bytes + dest as u64 * PARTICLE_BYTES,
                    PARTICLE_BYTES,
                );
            }
        }
        #[cfg(feature = "mpm")]
        let particle_measurements = if let Some((sampler, mpm, layout)) = measurements {
            let positions = raw(mpm.particles.positions.buffer())?;
            sampler.encode(
                device,
                &mut encoder,
                &layout,
                positions,
                (&staging, legacy_size),
            );
            Some((legacy_size, layout))
        } else {
            None
        };
        if let Some((multibody, offset)) = self.multibody.as_ref().zip(multibody_offset) {
            encoder.copy_buffer_to_buffer(
                &multibody.state,
                0,
                &staging,
                offset,
                MULTIBODY_HEALTH_BYTES,
            );
        }
        if let Some((batch, offset)) = self.batch.as_ref().zip(batch_offset) {
            encoder.copy_buffer_to_buffer(&batch.state, 0, &staging, offset, BATCH_HEALTH_BYTES);
        }
        queue.submit([encoder.finish()]);
        let mapped = Arc::new(Mutex::new(None));
        let callback = mapped.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *callback.lock().expect("Nexus observation mapping lock") = Some(result);
            });
        self.pending = Some(Pending {
            tick,
            entities,
            missing,
            staging,
            mapped,
            bounds_offset,
            multibody_offset,
            batch_offset,
            #[cfg(feature = "mpm")]
            particle_copy: particle_slots.map(|indices| (rigid_bytes, indices)),
            #[cfg(feature = "mpm")]
            particle_measurements,
        });
        Ok(())
    }

    pub(super) fn poll(
        &mut self,
        bodies: &BodySlots,
    ) -> Result<Option<NexusPhysicsObservation>, String> {
        let Some(pending) = &self.pending else {
            return Ok(None);
        };
        let ready = pending
            .mapped
            .lock()
            .expect("Nexus observation mapping lock")
            .take();
        let Some(result) = ready else { return Ok(None) };
        let pending = self.pending.take().expect("completed observation exists");
        result.map_err(|error| format!("Nexus observation mapping: {error}"))?;
        let bytes = pending
            .staging
            .slice(..)
            .get_mapped_range()
            .map_err(|error| error.to_string())?;
        let health: Health = bytemuck::pod_read_unaligned(&bytes[..HEALTH_BYTES as usize]);
        let mut poses = Vec::with_capacity(pending.entities.len());
        let mut discarded = Vec::new();
        for (index, entity) in pending.entities.into_iter().enumerate() {
            let Some(body) = bodies
                .by_entity
                .get(&entity)
                .filter(|body| body.created_tick <= pending.tick)
            else {
                discarded.push(entity);
                continue;
            };
            let offset = (HEALTH_BYTES + index as u64 * POSE_BYTES) as usize;
            let pose: Pose =
                bytemuck::pod_read_unaligned(&bytes[offset..offset + POSE_BYTES as usize]);
            poses.push(NexusObservedPose {
                entity,
                environment: body.environment,
                translation: Vec3::from_array(pose.translation.to_array()),
                rotation: Quat::from_array(pose.rotation.to_array()),
            });
        }
        let readback_bytes = bytes.len() as u64;
        let bounds = pending.bounds_offset.map(|offset| {
            bytemuck::pod_read_unaligned::<[u32; 8]>(
                &bytes[offset as usize..(offset + BOUNDS_BYTES) as usize],
            )
        });
        let multibody_contacts = pending.multibody_offset.map(|offset| {
            let raw: MultibodyHealth = bytemuck::pod_read_unaligned(
                &bytes[offset as usize..(offset + MULTIBODY_HEALTH_BYTES) as usize],
            );
            NexusMultibodyContactAudit {
                capacity: raw.capacity,
                peak_demand: raw.peak_demand,
                first_overflow_tick: (raw.first_overflow_tick != 0)
                    .then_some(u64::from(raw.first_overflow_tick)),
            }
        });
        let batch_contacts = pending.batch_offset.map(|offset| {
            let raw: BatchHealth = bytemuck::pod_read_unaligned(
                &bytes[offset as usize..(offset + BATCH_HEALTH_BYTES) as usize],
            );
            NexusBatchContactAudit {
                peak_unsolved_constraints: raw.peak_unsolved,
                first_unsolved_tick: (raw.first_unsolved_tick != 0)
                    .then_some(u64::from(raw.first_unsolved_tick)),
            }
        });
        #[cfg(feature = "mpm")]
        let particle_positions: Vec<_> =
            pending
                .particle_copy
                .map_or_else(Vec::new, |(offset, indices)| {
                    indices
                        .into_iter()
                        .enumerate()
                        .map(|(i, slot)| {
                            let start = (offset + i as u64 * PARTICLE_BYTES) as usize;
                            let position: ParticlePosition = bytemuck::pod_read_unaligned(
                                &bytes[start..start + PARTICLE_BYTES as usize],
                            );
                            (slot, Vec3::from_array(position.pt.to_array()))
                        })
                        .collect()
                });
        #[cfg(not(feature = "mpm"))]
        let particle_positions: Vec<(u32, Vec3)> = Vec::new();
        #[cfg(feature = "mpm")]
        let measured = pending
            .particle_measurements
            .map(|(offset, layout)| layout.decode(&bytes[offset as usize..]))
            .transpose();
        drop(bytes);
        pending.staging.unmap();
        #[cfg(feature = "mpm")]
        let measured = measured?.unwrap_or_default();
        if u64::from(health.ticks) != pending.tick {
            return Err(format!(
                "Nexus audit reported tick {} for observation {}",
                health.ticks, pending.tick
            ));
        }
        if poses
            .iter()
            .any(|pose| !pose.translation.is_finite() || !pose.rotation.is_finite())
        {
            return Err(format!(
                "Nexus read a non-finite pose at tick {}",
                pending.tick
            ));
        }
        if let Some(bounds) = bounds
            && bounds[6] != 0
        {
            return Err(format!(
                "Nexus measured {} non-finite bodies at tick {}",
                bounds[6], pending.tick
            ));
        }
        if particle_positions
            .iter()
            .any(|(_, position)| !position.is_finite())
        {
            return Err(format!(
                "Nexus read a non-finite particle at tick {}",
                pending.tick
            ));
        }
        Ok(Some(NexusPhysicsObservation {
            tick: pending.tick,
            poses,
            missing: pending.missing,
            discarded,
            readback_bytes,
            last_collision_pairs: health.last_pairs,
            peak_collision_pairs: health.max_pairs,
            collision_pair_capacity: health.pair_capacity,
            first_invalid_tick: (health.first_invalid_tick != 0)
                .then_some(u64::from(health.first_invalid_tick)),
            invalid_reason: match health.invalid_code {
                0 => None,
                1 => Some("collision-pair capacity exhausted"),
                2 => Some("contact coloring failed to converge"),
                3 => Some("multibody contact-constraint capacity exceeded"),
                4 => Some("active contact constraints entered the unsolved bucket"),
                _ => Some("unknown GPU audit result"),
            },
            multibody_contacts,
            batch_contacts,
            body_bounds: bounds.map(|bounds| {
                let decode = |n: u32| {
                    f32::from_bits(
                        n ^ if n & 0x80000000 == 0 {
                            u32::MAX
                        } else {
                            0x80000000
                        },
                    )
                };
                (
                    Vec3::new(decode(bounds[0]), decode(bounds[1]), decode(bounds[2])),
                    Vec3::new(decode(bounds[3]), decode(bounds[4]), decode(bounds[5])),
                )
            }),
            particle_positions,
            #[cfg(feature = "mpm")]
            measured_particles: measured.positions,
            #[cfg(feature = "mpm")]
            particle_regions: measured.regions,
        }))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use bevy::render::{renderer::initialize_renderer, settings::RenderResources};

    fn compact_copy(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffers: &[(&wgpu::Buffer, u64)],
    ) -> Vec<u8> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Scripted contact audit result"),
            size: buffers.iter().map(|(_, bytes)| bytes).sum(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut offset = 0;
        for &(buffer, size) in buffers {
            encoder.copy_buffer_to_buffer(buffer, 0, &staging, offset, size);
            offset += size;
        }
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .unwrap();
        staging.slice(..).get_mapped_range().unwrap().to_vec()
    }

    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn combined_contact_audit_keeps_independent_latches_and_ignores_inert_buckets() {
        let RenderResources(device, queue, ..) = bevy::tasks::block_on(initialize_renderer(
            wgpu::Backends::PRIMARY,
            None,
            &crate::nexus_wgpu_settings(),
        ));
        let device = device.wgpu_device();
        let storage = |words: &[u32], extra| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Scripted single-world contact audit buffer"),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE | extra,
            })
        };
        let pairs = storage(&[3], wgpu::BufferUsages::empty());
        let converged = storage(&[1], wgpu::BufferUsages::empty());
        let demand = storage(&[0], wgpu::BufferUsages::COPY_DST);
        let buckets = storage(&[0; 5], wgpu::BufferUsages::COPY_DST);
        for inert in [0, 1] {
            let health = storage(&[64, inert, 0, 0, 0, 0, 0], wgpu::BufferUsages::COPY_SRC);
            let batch = storage(&[1, 4, 0, 0], wgpu::BufferUsages::COPY_SRC);
            let multibody = storage(&[4, 0, 0], wgpu::BufferUsages::COPY_SRC);
            let pass = ContactAudit::batched(
                device,
                batch,
                &pairs,
                &converged,
                &health,
                &buckets,
                Some((&demand, &multibody)),
            );

            for (requested, unsolved) in [(4_u32, 0_u32), (4, 2), (7, 1), (9, 10), (0, 0)] {
                queue.write_buffer(&demand, 0, bytemuck::bytes_of(&requested));
                queue.write_buffer(
                    &buckets,
                    0,
                    bytemuck::cast_slice(&[0, 3, 6, 9, 9 + unsolved]),
                );
                submit_compute(
                    device,
                    &queue,
                    &pass.audit.0,
                    &pass.audit.1,
                    "Scripted combined audit",
                    1,
                    None,
                );
            }

            let bytes = compact_copy(
                device,
                &queue,
                &[
                    (&health, HEALTH_BYTES),
                    (&pass.state, BATCH_HEALTH_BYTES),
                    (&multibody, MULTIBODY_HEALTH_BYTES),
                ],
            );
            let split = (HEALTH_BYTES + BATCH_HEALTH_BYTES) as usize;
            let main: Health = bytemuck::pod_read_unaligned(&bytes[..HEALTH_BYTES as usize]);
            let contacts: BatchHealth =
                bytemuck::pod_read_unaligned(&bytes[HEALTH_BYTES as usize..split]);
            let articulated: MultibodyHealth = bytemuck::pod_read_unaligned(&bytes[split..]);
            assert_eq!(main.ticks, 5);
            assert_eq!(
                (articulated.peak_demand, articulated.first_overflow_tick),
                (9, 3)
            );
            if inert == 0 {
                assert_eq!((main.first_invalid_tick, main.invalid_code), (2, 4));
                assert_eq!(
                    (contacts.peak_unsolved, contacts.first_unsolved_tick),
                    (10, 2)
                );
            } else {
                assert_eq!((main.first_invalid_tick, main.invalid_code), (3, 3));
                assert_eq!(
                    (contacts.peak_unsolved, contacts.first_unsolved_tick),
                    (0, 0)
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a native WebGPU device"]
    fn batched_audit_latches_unsolved_contacts_across_environments() {
        let RenderResources(device, queue, ..) = bevy::tasks::block_on(initialize_renderer(
            wgpu::Backends::PRIMARY,
            None,
            &crate::nexus_wgpu_settings(),
        ));
        let device = device.wgpu_device();
        let storage = |words: &[u32], extra| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Scripted batched audit buffer"),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE | extra,
            })
        };
        let pairs = storage(&[3], wgpu::BufferUsages::empty());
        let converged = storage(&[1], wgpu::BufferUsages::empty());
        let health = storage(&[64, 0, 0, 0, 0, 0, 0], wgpu::BufferUsages::COPY_SRC);
        let batch = storage(&[3, 5, 0, 0], wgpu::BufferUsages::COPY_SRC);
        let buckets = storage(&[0; 6], wgpu::BufferUsages::COPY_DST);
        let pass =
            ContactAudit::batched(device, batch, &pairs, &converged, &health, &buckets, None);

        // Only the final three entries describe unsolved slots. A later healthy
        // step must not clear the first failing tick or whole-batch peak.
        for ends in [
            [3, 7, 9, 9, 9, 9],
            [3, 7, 9, 11, 15, 17],
            [3, 7, 9, 13, 13, 20],
            [3, 7, 9, 9, 9, 9],
        ] {
            queue.write_buffer(&buckets, 0, bytemuck::cast_slice(&ends));
            submit_compute(
                device,
                &queue,
                &pass.audit.0,
                &pass.audit.1,
                "Scripted audit",
                1,
                None,
            );
        }
        let bytes = compact_copy(
            device,
            &queue,
            &[(&health, HEALTH_BYTES), (&pass.state, BATCH_HEALTH_BYTES)],
        );
        let health: Health = bytemuck::pod_read_unaligned(&bytes[..HEALTH_BYTES as usize]);
        let batch: BatchHealth = bytemuck::pod_read_unaligned(&bytes[HEALTH_BYTES as usize..]);
        assert_eq!(
            (health.ticks, health.first_invalid_tick, health.invalid_code),
            (4, 2, 4)
        );
        assert_eq!((batch.first_unsolved_tick, batch.peak_unsolved), (2, 11));
    }
}
