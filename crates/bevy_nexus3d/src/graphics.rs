use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Mutex},
};

use bevy::{
    camera::Viewport,
    core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT,
    prelude::{Quat, Vec3},
    render::{
        camera::ExtractedCamera,
        renderer::RenderContext,
        view::{ViewDepthStencilTexture, ViewTarget, ViewUniformOffset, ViewUniforms},
    },
};
use bytemuck::{Pod, Zeroable};
use khal::backend::{DeviceValue, GpuBuffer};
use nexus_rbd3d::math::Pose;
use web_time::Instant;
use wgpu::{self as gpu, util::DeviceExt};

use crate::{
    control::{Observation, ObservedBody},
    timing::PassTimer,
    world::{BodyId, SceneState},
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Descriptor {
    slot: [u32; 4],
    offset: [f32; 4],
    rotation: [f32; 4],
    size: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Health {
    pub pair_capacity: u32,
    pub coloring_inert: u32,
    pub ticks: u32,
    pub last_pairs: u32,
    pub max_pairs: u32,
    pub first_invalid_tick: u32,
    pub invalid_code: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    position: [f32; 4],
    rotation: [f32; 4],
    size: [f32; 4],
    color: [f32; 4],
}

const POSE_SIZE: u64 = size_of::<Pose>() as u64;
const HEALTH_SIZE: u64 = size_of::<Health>() as u64;
const _: () = assert!(POSE_SIZE == 32);
const _: () = assert!(std::mem::offset_of!(Pose, rotation) == 0);
const _: () = assert!(std::mem::offset_of!(Pose, translation) == 16);
const INSTANCE_SIZE: u64 = size_of::<Instance>() as u64;
const SAMPLE_SIZE: u64 = POSE_SIZE + INSTANCE_SIZE;

pub(crate) fn raw<T: DeviceValue>(buffer: &GpuBuffer<T>) -> Result<&gpu::Buffer, String> {
    match buffer {
        GpuBuffer::WebGpu(buffer) => Ok(buffer),
        _ => Err("Nexus supplied a non-WebGPU buffer".into()),
    }
}

pub(crate) struct SceneGraphics {
    pub health: gpu::Buffer,
    health_groups: gpu::BindGroup,
    descriptors: Option<gpu::Buffer>,
    instances: Option<gpu::Buffer>,
    convert_groups: Option<gpu::BindGroup>,
    capacity: u32,
    pub count: u32,
    pub allocations: u32,
}

impl SceneGraphics {
    pub fn new(
        device: &gpu::Device,
        pipelines: &Graphics,
        scene: &SceneState,
    ) -> Result<Self, String> {
        let health = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("Nexus tick audit"),
            contents: bytemuck::bytes_of(&Health {
                pair_capacity: scene.state.collision_pairs_capacity(),
                // Only the immutable jointed path starts inert. Nexus's
                // reserved constructor always enables contact coloring.
                coloring_inert: u32::from(scene.state.rb_contacts_inert()),
                ..Health::zeroed()
            }),
            usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        });
        let health_groups = storage_group(
            device,
            &pipelines.health,
            &[
                raw(scene.state.collision_pairs_len_gpu().buffer())?,
                raw(scene.state.coloring_converged_gpu().buffer())?,
                &health,
            ],
        );
        let mut this = Self {
            health,
            health_groups,
            descriptors: None,
            instances: None,
            convert_groups: None,
            capacity: 0,
            count: 0,
            allocations: 0,
        };
        this.reconcile(device, pipelines, scene)?;
        Ok(this)
    }

    /// Refresh topology descriptors. The instance stream is only allocated when capacity grows.
    pub fn reconcile(
        &mut self,
        device: &gpu::Device,
        pipelines: &Graphics,
        scene: &SceneState,
    ) -> Result<(), String> {
        self.count = scene.bodies.len() as u32;
        if self.count == 0 {
            self.convert_groups = None;
            self.descriptors = None;
            return Ok(());
        }
        if self.count > self.capacity {
            self.capacity = self.count.next_power_of_two();
            self.instances = Some(device.create_buffer(&gpu::BufferDescriptor {
                label: Some("Nexus compute-owned instance stream"),
                size: u64::from(self.capacity) * INSTANCE_SIZE,
                usage: gpu::BufferUsages::STORAGE
                    | gpu::BufferUsages::VERTEX
                    | gpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.allocations += 1;
        }
        let values: Vec<_> = scene
            .bodies
            .values()
            .map(|slot| {
                let body = &slot.source.body;
                Descriptor {
                    slot: [slot.index, 0, 0, 0],
                    offset: body.visual_offset.extend(0.0).to_array(),
                    rotation: body.visual_rotation.to_array(),
                    size: body.size.extend(0.0).to_array(),
                    color: body.color,
                }
            })
            .collect();
        let descriptors = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("Nexus body-to-instance descriptors"),
            usage: gpu::BufferUsages::STORAGE,
            contents: bytemuck::cast_slice(&values),
        });
        self.convert_groups = Some(storage_group(
            device,
            &pipelines.convert,
            &[
                raw(scene.state.body_poses().buffer())?,
                &descriptors,
                self.instances.as_ref().unwrap(),
            ],
        ));
        self.descriptors = Some(descriptors);
        Ok(())
    }

    pub fn audit(&self, device: &gpu::Device, queue: &gpu::Queue, pipelines: &Graphics) {
        submit_compute(
            device,
            queue,
            &pipelines.health,
            &self.health_groups,
            "Nexus tick audit",
            1,
            None,
        );
    }

    pub fn convert(
        &self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        pipelines: &Graphics,
        tick: u32,
        timer: Option<&mut PassTimer>,
    ) {
        if let Some(groups) = &self.convert_groups {
            submit_compute(
                device,
                queue,
                &pipelines.convert,
                groups,
                "Nexus poses to Bevy instances",
                self.count.div_ceil(64),
                timer.and_then(|timer| timer.begin(tick).then_some(&*timer)),
            );
        }
    }
}

pub(crate) fn submit_compute(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pipeline: &gpu::ComputePipeline,
    groups: &gpu::BindGroup,
    label: &str,
    workgroups: u32,
    timer: Option<&PassTimer>,
) {
    let mut encoder =
        device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: Some(label) });
    {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: timer.map(PassTimer::compute_writes),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, groups, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    if let Some(timer) = timer {
        timer.resolve(&mut encoder);
    }
    queue.submit([encoder.finish()]);
}

pub(crate) fn storage_group(
    device: &gpu::Device,
    pipeline: &gpu::ComputePipeline,
    resources: &[&gpu::Buffer],
) -> gpu::BindGroup {
    let entries: Vec<_> = resources
        .iter()
        .enumerate()
        .map(|(i, b)| gpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("Nexus storage buffers"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

pub(crate) fn compute(
    device: &gpu::Device,
    label: &str,
    source: &'static str,
    entry: &str,
) -> gpu::ComputePipeline {
    let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some(label),
        source: gpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(crate) struct Graphics {
    pub convert: gpu::ComputePipeline,
    pub health: gpu::ComputePipeline,
    draw: InstancedDraw,
}

pub(crate) struct InstancedDraw {
    label: &'static str,
    draw_shader: gpu::ShaderModule,
    view_layout: gpu::BindGroupLayout,
    draw_layout: gpu::PipelineLayout,
    draw_pipelines: HashMap<(gpu::TextureFormat, u32), gpu::RenderPipeline>,
    draw_bind_group: Option<(gpu::Buffer, gpu::BindGroup)>,
}

pub(crate) struct DrawInstances<'a> {
    pub layouts: &'a [Option<gpu::VertexBufferLayout<'a>>],
    pub buffers: &'a [&'a gpu::Buffer],
    pub vertices: u32,
    pub count: u32,
}

pub(crate) struct DrawView<'a> {
    pub uniforms: &'a ViewUniforms,
    pub camera: &'a ExtractedCamera,
    pub target: &'a ViewTarget,
    pub depth: &'a ViewDepthStencilTexture,
    pub offset: &'a ViewUniformOffset,
    pub samples: u32,
}

impl Graphics {
    pub fn new(device: &gpu::Device) -> Self {
        Self {
            convert: compute(
                device,
                "Nexus pose conversion",
                include_str!("convert.wgsl"),
                "convert",
            ),
            health: compute(
                device,
                "Nexus tick health",
                include_str!("health.wgsl"),
                "audit_tick",
            ),
            draw: InstancedDraw::new(device, "Nexus cuboids", include_str!("draw.wgsl")),
        }
    }

    pub fn draw(
        &mut self,
        device: &gpu::Device,
        scene: &SceneGraphics,
        view: DrawView<'_>,
        ctx: &mut RenderContext,
        tick: u32,
        timer: Option<&mut PassTimer>,
    ) -> bool {
        let Some(instances) = scene.instances.as_ref() else {
            return false;
        };
        let attributes =
            gpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4];
        self.draw.draw(
            device,
            view,
            ctx,
            DrawInstances {
                layouts: &[Some(gpu::VertexBufferLayout {
                    array_stride: INSTANCE_SIZE,
                    step_mode: gpu::VertexStepMode::Instance,
                    attributes: &attributes,
                })],
                buffers: &[instances],
                vertices: 36,
                count: scene.count,
            },
            tick,
            timer,
        )
    }
}

impl InstancedDraw {
    pub(crate) fn new(device: &gpu::Device, label: &'static str, source: &'static str) -> Self {
        let view_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("Nexus Bevy view uniform"),
            entries: &[gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::VERTEX,
                count: None,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: gpu::BufferSize::new(64),
                },
            }],
        });
        let draw_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("Nexus draw layout"),
            bind_group_layouts: &[Some(&view_layout)],
            immediate_size: 0,
        });
        Self {
            label,
            draw_shader: device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some(label),
                source: gpu::ShaderSource::Wgsl(source.into()),
            }),
            view_layout,
            draw_layout,
            draw_pipelines: HashMap::new(),
            draw_bind_group: None,
        }
    }

    pub(crate) fn draw(
        &mut self,
        device: &gpu::Device,
        view: DrawView<'_>,
        ctx: &mut RenderContext,
        instances: DrawInstances<'_>,
        tick: u32,
        timer: Option<&mut PassTimer>,
    ) -> bool {
        if instances.count == 0 {
            return false;
        }
        let DrawView {
            uniforms,
            camera,
            target,
            depth,
            offset,
            samples,
        } = view;
        let Some(view_buffer) = uniforms.uniforms.buffer() else {
            return false;
        };
        if self
            .draw_bind_group
            .as_ref()
            .is_none_or(|(buffer, _)| buffer != &**view_buffer)
        {
            self.draw_bind_group = Some((
                (**view_buffer).clone(),
                device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("Nexus Bevy draw view"),
                    layout: &self.view_layout,
                    entries: &[gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                            buffer: view_buffer,
                            offset: 0,
                            size: gpu::BufferSize::new(64),
                        }),
                    }],
                }),
            ));
        }
        let pipeline = self
            .draw_pipelines
            .entry((target.main_texture_format(), samples))
            .or_insert_with(|| {
                device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
                    label: Some(self.label),
                    layout: Some(&self.draw_layout),
                    vertex: gpu::VertexState {
                        module: &self.draw_shader,
                        entry_point: Some("vertex"),
                        compilation_options: Default::default(),
                        buffers: instances.layouts,
                    },
                    primitive: gpu::PrimitiveState {
                        cull_mode: Some(gpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(gpu::DepthStencilState {
                        format: CORE_3D_DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(gpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: gpu::MultisampleState {
                        count: samples,
                        ..Default::default()
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &self.draw_shader,
                        entry_point: Some("fragment"),
                        compilation_options: Default::default(),
                        targets: &[Some(gpu::ColorTargetState {
                            format: target.main_texture_format(),
                            blend: None,
                            write_mask: gpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            });
        let mut attachment = target.get_color_attachment();
        attachment.ops.load = gpu::LoadOp::Load;
        let colors = [Some(attachment)];
        let mut depth_stencil = depth.get_attachment(gpu::StoreOp::Store);
        if let Some(ops) = &mut depth_stencil.depth_ops {
            ops.load = gpu::LoadOp::Load;
        }
        let timer = timer.and_then(|timer| timer.begin(tick).then_some(&*timer));
        let encoder = ctx.command_encoder();
        let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
            label: Some(self.label),
            color_attachments: &colors,
            depth_stencil_attachment: Some(depth_stencil),
            timestamp_writes: timer.map(PassTimer::draw_writes),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(Viewport {
            physical_position,
            physical_size,
            depth,
        }) = &camera.viewport
        {
            pass.set_viewport(
                physical_position.x as f32,
                physical_position.y as f32,
                physical_size.x as f32,
                physical_size.y as f32,
                depth.start,
                depth.end,
            );
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(
            0,
            &self.draw_bind_group.as_ref().unwrap().1,
            &[offset.offset],
        );
        for (slot, buffer) in instances.buffers.iter().enumerate() {
            pass.set_vertex_buffer(slot as u32, buffer.slice(..));
        }
        pass.draw(0..instances.vertices, 0..instances.count);
        drop(pass);
        if let Some(timer) = timer {
            timer.resolve(encoder);
        }
        true
    }
}

pub(crate) struct PendingObservation {
    generation: u64,
    tick: u32,
    bodies: Vec<(BodyId, bevy::prelude::Entity)>,
    missing: Vec<BodyId>,
    started: Instant,
    buffer: gpu::Buffer,
    mapped: Arc<Mutex<Option<Result<(), gpu::BufferAsyncError>>>>,
}

impl PendingObservation {
    pub fn submit(
        device: &gpu::Device,
        queue: &gpu::Queue,
        scene: &SceneState,
        graphics: &SceneGraphics,
        generation: u64,
        tick: u32,
        selection: &[BodyId],
    ) -> Result<Self, String> {
        let started = Instant::now();
        let missing = selection
            .iter()
            .copied()
            .filter(|id| !scene.bodies.contains_key(id))
            .collect();
        let selected: Vec<_> = selection
            .iter()
            .filter_map(|id| scene.bodies.get(id).map(|slot| (*id, slot)))
            .collect();
        let buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("Nexus selected pose and tick audit staging"),
            size: HEALTH_SIZE + selected.len() as u64 * SAMPLE_SIZE,
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("Nexus selected observation copy"),
        });
        encoder.copy_buffer_to_buffer(&graphics.health, 0, &buffer, 0, HEALTH_SIZE);
        let poses = raw(scene.state.body_poses().buffer())?;
        let render_indices: HashMap<_, _> = scene
            .bodies
            .keys()
            .enumerate()
            .map(|(index, &id)| (id, index as u64))
            .collect();
        for (entry, (id, slot)) in selected.iter().enumerate() {
            let offset = HEALTH_SIZE + entry as u64 * SAMPLE_SIZE;
            encoder.copy_buffer_to_buffer(
                poses,
                u64::from(slot.index) * POSE_SIZE,
                &buffer,
                offset,
                POSE_SIZE,
            );
            encoder.copy_buffer_to_buffer(
                graphics.instances.as_ref().unwrap(),
                render_indices[id] * INSTANCE_SIZE,
                &buffer,
                offset + POSE_SIZE,
                INSTANCE_SIZE,
            );
        }
        queue.submit([encoder.finish()]);
        let mapped = Arc::new(Mutex::new(None));
        let callback = mapped.clone();
        buffer
            .slice(..)
            .map_async(gpu::MapMode::Read, move |result| {
                *callback.lock().unwrap() = Some(result)
            });
        Ok(Self {
            generation,
            tick,
            bodies: selected
                .iter()
                .map(|(id, slot)| (*id, slot.source.entity))
                .collect(),
            missing,
            started,
            buffer,
            mapped,
        })
    }

    pub fn poll(&self, scene: &SceneState) -> Option<Result<Observation, String>> {
        let done = self.mapped.lock().unwrap().take()?;
        if let Err(error) = done {
            return Some(Err(format!("GPU observation mapping failed: {error}")));
        }
        let bytes = match self.buffer.slice(..).get_mapped_range() {
            Ok(bytes) => bytes,
            Err(error) => {
                self.buffer.unmap();
                return Some(Err(format!("observation mapped range failed: {error}")));
            }
        };
        let health: Health = bytemuck::pod_read_unaligned(&bytes[..HEALTH_SIZE as usize]);
        let mut discarded_body_ids = Vec::new();
        let bodies = self
            .bodies
            .iter()
            .enumerate()
            .filter_map(|(entry, &(id, entity))| {
                // A pending sample of a removed entity must never become a sample of a replacement.
                let Some(current) = scene
                    .bodies
                    .get(&id)
                    .filter(|body| body.source.entity == entity)
                else {
                    discarded_body_ids.push(id);
                    return None;
                };
                let start = HEALTH_SIZE as usize + entry * SAMPLE_SIZE as usize;
                let instance_start = start + POSE_SIZE as usize;
                let pose: Pose = bytemuck::pod_read_unaligned(&bytes[start..instance_start]);
                let instance: Instance = bytemuck::pod_read_unaligned(
                    &bytes[instance_start..start + SAMPLE_SIZE as usize],
                );
                let local = &current.source.body;
                let position = Vec3::from_array(pose.translation.to_array());
                let rotation = Quat::from_array(pose.rotation.to_array());
                let render_position = Vec3::new(
                    instance.position[0],
                    instance.position[1],
                    instance.position[2],
                );
                let render_rotation = Quat::from_array(instance.rotation);
                let expected_position = position + rotation * local.visual_offset;
                let expected_rotation = rotation * local.visual_rotation;
                Some(ObservedBody {
                    id,
                    entity_instance: entity.to_bits().to_string(),
                    translation: pose.translation.to_array(),
                    rotation_xyzw: pose.rotation.to_array(),
                    render_translation: render_position.to_array(),
                    render_rotation_xyzw: instance.rotation,
                    render_position_error_m: render_position.distance(expected_position),
                    render_rotation_error: (render_rotation
                        .to_array()
                        .into_iter()
                        .zip(expected_rotation.to_array())
                        .map(|(actual, expected)| (actual - expected).powi(2))
                        .sum::<f32>())
                    .sqrt(),
                })
            })
            .collect::<Vec<_>>();
        drop(bytes);
        self.buffer.unmap();
        if health.ticks != self.tick {
            return Some(Err(format!(
                "GPU audit tick {} differs from submitted tick {}",
                health.ticks, self.tick
            )));
        }
        if bodies
            .iter()
            .flat_map(|b| b.translation.iter().chain(&b.rotation_xyzw))
            .any(|v| !v.is_finite())
        {
            return Some(Err(format!("non-finite pose at tick {}", self.tick)));
        }
        if bodies.iter().any(|b| {
            !b.render_position_error_m.is_finite()
                || !b.render_rotation_error.is_finite()
                || b.render_position_error_m > 1e-4
                || b.render_rotation_error > 1e-4
        }) {
            return Some(Err(format!(
                "GPU render instance differs from the sampled body pose at tick {}",
                self.tick
            )));
        }
        Some(Ok(Observation {
            generation: self.generation,
            tick: self.tick,
            bodies,
            missing_body_ids: self.missing.clone(),
            discarded_body_ids,
            collision_pairs: health.last_pairs,
            peak_collision_pairs: health.max_pairs,
            pair_capacity: health.pair_capacity,
            first_invalid_tick: (health.first_invalid_tick != 0)
                .then_some(health.first_invalid_tick),
            invalid_reason: match health.invalid_code {
                1 => Some("broad_pair_capacity"),
                2 => Some("coloring_unconverged"),
                _ => None,
            },
            bytes: self.buffer.size(),
            latency_ms: self.started.elapsed().as_secs_f64() * 1_000.0,
        }))
    }
}
