//! Queue-ordered GPU picking and a compact asynchronous result.

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use wgpu as gpu;

const LANES: u32 = 64;
const MAX_GROUPS: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Input {
    origin: [f32; 3],
    max_distance: f32,
    direction: [f32; 3],
    count: u32,
    groups: u32,
    index_start: u32,
    index_stride: u32,
    padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PickSample {
    pub local_point: [f32; 3],
    pub distance: f32,
    pub world_point: [f32; 3],
    pub slot: u32,
    pub padding: [u32; 4],
}

pub const PICK_BYTES: u64 = size_of::<PickSample>() as u64;

pub struct Ray {
    pub origin: [f32; 3],
    pub max_distance: f32,
    pub direction: [f32; 3],
}

pub struct PickGeometry<'a> {
    pub count: u32,
    pub poses: &'a gpu::Buffer,
    pub local_poses: &'a gpu::Buffer,
    pub shapes: &'a gpu::Buffer,
    pub parents: &'a gpu::Buffer,
    pub vertices: &'a gpu::Buffer,
    pub indices: &'a gpu::Buffer,
    pub mass: Option<&'a gpu::Buffer>,
}

pub struct PickPass {
    candidates: gpu::ComputePipeline,
    resolve: gpu::ComputePipeline,
    input: gpu::Buffer,
    partial_hits: gpu::Buffer,
    hit: gpu::Buffer,
    staging: gpu::Buffer,
}

pub struct PendingPick {
    staging: gpu::Buffer,
    mapping: Arc<Mutex<Option<Result<(), gpu::BufferAsyncError>>>>,
}

/// Reuses a group while the solver buffers retain their identity.
pub struct BufferBindCache<const N: usize> {
    current: Option<BoundBuffers<N>>,
}

struct BoundBuffers<const N: usize> {
    buffers: [gpu::Buffer; N],
    group: gpu::BindGroup,
}

impl<const N: usize> Default for BufferBindCache<N> {
    fn default() -> Self {
        Self { current: None }
    }
}

impl<const N: usize> BufferBindCache<N> {
    pub fn get(
        &mut self,
        device: &gpu::Device,
        pipeline: &gpu::ComputePipeline,
        buffers: [&gpu::Buffer; N],
    ) -> &gpu::BindGroup {
        if self.current.as_ref().is_none_or(|current| {
            current
                .buffers
                .iter()
                .zip(buffers)
                .any(|(old, new)| old != new)
        }) {
            self.current = Some(BoundBuffers {
                buffers: buffers.map(gpu::Buffer::clone),
                group: group(
                    device,
                    pipeline,
                    buffers
                        .into_iter()
                        .enumerate()
                        .map(|(index, buffer)| (index as u32, buffer)),
                ),
            });
        }
        &self
            .current
            .as_ref()
            .expect("Nexus cached buffer binding")
            .group
    }
}

impl PickPass {
    pub fn new(device: &gpu::Device, source: &str) -> Self {
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("Nexus collider pick"),
            source: gpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            candidates: pipeline("pick_candidates"),
            resolve: pipeline("resolve_hit"),
            input: buffer(
                "Nexus pick parameters",
                size_of::<Input>() as u64,
                gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            ),
            partial_hits: buffer(
                "Nexus workgroup hits",
                u64::from(MAX_GROUPS) * size_of::<[u32; 2]>() as u64,
                gpu::BufferUsages::STORAGE,
            ),
            hit: buffer(
                "Nexus compact hit",
                PICK_BYTES,
                gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
            ),
            staging: buffer(
                "Nexus pick staging",
                PICK_BYTES,
                gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
            ),
        }
    }

    /// Starts one query. Poll the returned mapping to completion before issuing another.
    pub fn submit(
        &self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        geometry: PickGeometry<'_>,
        ray: Ray,
    ) -> PendingPick {
        self.submit_indexed(device, queue, geometry, ray, (0, 1))
    }

    /// Pick from an interleaved collider buffer. `geometry.count` is the
    /// number of visited colliders and `indices` supplies the start and stride.
    /// The shader must read both uniform fields and return global slots.
    pub fn submit_indexed(
        &self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        geometry: PickGeometry<'_>,
        ray: Ray,
        indices: (u32, u32),
    ) -> PendingPick {
        let groups = geometry.count.div_ceil(LANES).clamp(1, MAX_GROUPS);
        queue.write_buffer(
            &self.input,
            0,
            bytemuck::bytes_of(&Input {
                origin: ray.origin,
                max_distance: ray.max_distance,
                direction: ray.direction,
                count: geometry.count,
                groups,
                index_start: indices.0,
                index_stride: indices.1,
                padding: 0,
            }),
        );
        let input = [
            (0, geometry.poses),
            (1, geometry.local_poses),
            (2, geometry.shapes),
            (3, geometry.parents),
            (4, &self.input),
            (6, geometry.vertices),
            (7, geometry.indices),
            (8, &self.partial_hits),
        ];
        let entries = input.into_iter().chain(geometry.mass.map(|mass| (9, mass)));
        let candidates = group(device, &self.candidates, entries);
        let resolve = group(
            device,
            &self.resolve,
            [
                (0, geometry.poses),
                (3, geometry.parents),
                (4, &self.input),
                (5, &self.hit),
                (8, &self.partial_hits),
            ],
        );
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("Nexus pick and bounded copy"),
        });
        for (pipeline, binding, count) in [
            (&self.candidates, &candidates, groups),
            (&self.resolve, &resolve, 1),
        ] {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, binding, &[]);
            pass.dispatch_workgroups(count, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.hit, 0, &self.staging, 0, PICK_BYTES);
        queue.submit([encoder.finish()]);

        let mapping = Arc::new(Mutex::new(None));
        let callback = mapping.clone();
        self.staging
            .slice(..)
            .map_async(gpu::MapMode::Read, move |result| {
                *callback.lock().expect("Nexus pick map lock") = Some(result);
            });
        PendingPick {
            staging: self.staging.clone(),
            mapping,
        }
    }
}

impl PendingPick {
    pub fn poll(&self) -> Option<Option<PickSample>> {
        let result = self.mapping.lock().expect("Nexus pick map lock").take()?;
        if result.is_err() {
            return Some(None);
        }
        let sample = self
            .staging
            .slice(..)
            .get_mapped_range()
            .ok()
            .map(|bytes| bytemuck::pod_read_unaligned(&bytes));
        self.staging.unmap();
        Some(sample)
    }
}

fn group<'a>(
    device: &gpu::Device,
    pipeline: &gpu::ComputePipeline,
    buffers: impl IntoIterator<Item = (u32, &'a gpu::Buffer)>,
) -> gpu::BindGroup {
    let entries: Vec<_> = buffers
        .into_iter()
        .map(|(binding, buffer)| gpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("Nexus pick buffers"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}
