use std::collections::HashMap;

use bevy::{
    asset::embedded_asset,
    camera::{Viewport, visibility::NoFrustumCulling},
    core_pipeline::{Core2d, Core2dSystems, core_2d::CORE_2D_DEPTH_FORMAT},
    ecs::{entity::EntityHashMap, system::SystemParam},
    mesh::MeshTag,
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        camera::ExtractedCamera,
        render_resource::{AsBindGroup, Buffer},
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::{ViewDepthStencilTexture, ViewTarget, ViewUniformOffset, ViewUniforms},
    },
    shader::ShaderRef,
    sprite_render::{ColorMaterial, Material2d, Material2dPlugin},
};
use khal::{
    Shader,
    backend::{Backend, GpuBackend, GpuBufferSliceMut},
};
use nexus2d::mpm::{
    pipeline::MpmState,
    solver::prep_readback::{GpuReadbackData, WgPrepReadback},
};

use super::{NexusMpmSettings, NexusPhysicsSettings, NexusPhysicsStatus, Runtime};

/// Color of an entity's usual Mesh2d, rendered with the GPU-simulated pose.
#[derive(Clone, Copy, Component)]
#[component(immutable)]
#[require(NoFrustumCulling)]
pub struct NexusVisual(pub LinearRgba);

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct PoseMaterial {
    #[uniform(0)]
    color: LinearRgba,
    #[storage(1, read_only, buffer)]
    poses: Buffer,
}

impl Material2d for PoseMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://bevy_nexus2d/pose2d.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        Self::vertex_shader()
    }
}

pub(super) struct Binding {
    pub slots: EntityHashMap<u32>,
    pub poses: Option<wgpu::Buffer>,
}

#[derive(Default)]
struct BodyMaterials {
    binding: Option<Binding>,
    materials: HashMap<[u32; 4], Handle<PoseMaterial>>,
}

#[derive(Component)]
struct OwnedPoseTag(u32);

type PendingVisuals<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static NexusVisual,
        Option<&'static MeshTag>,
        Option<&'static OwnedPoseTag>,
        Has<MeshMaterial2d<ColorMaterial>>,
        Option<&'static MeshMaterial2d<PoseMaterial>>,
    ),
    (
        With<Mesh2d>,
        Or<(
            Changed<NexusVisual>,
            Changed<MeshTag>,
            Changed<MeshMaterial2d<ColorMaterial>>,
            Without<MeshMaterial2d<PoseMaterial>>,
            Without<MeshTag>,
        )>,
    ),
>;

type AttachedVisuals<'w, 's> = Query<
    'w,
    's,
    (
        &'static OwnedPoseTag,
        Option<&'static MeshTag>,
        Has<NexusVisual>,
        Has<Mesh2d>,
    ),
>;

#[derive(SystemParam)]
struct VisualChanges<'w, 's> {
    pending: PendingVisuals<'w, 's>,
    attached: AttachedVisuals<'w, 's>,
    removed_visuals: RemovedComponents<'w, 's, NexusVisual>,
    removed_meshes: RemovedComponents<'w, 's, Mesh2d>,
}

fn owns_tag(owned: &OwnedPoseTag, tag: Option<&MeshTag>) -> bool {
    tag == Some(&MeshTag::with_type::<PoseMaterial>(owned.0))
}

fn assign_body_visuals(
    mut commands: Commands,
    status: Res<NexusPhysicsStatus>,
    mut assets: ResMut<Assets<PoseMaterial>>,
    mut state: Local<BodyMaterials>,
    mut changes: VisualChanges,
) {
    for entity in changes
        .removed_visuals
        .read()
        .chain(changes.removed_meshes.read())
    {
        if let Ok((owned, tag, visual, mesh)) = changes.attached.get(entity)
            && !(visual && mesh)
        {
            let mut entity = commands.entity(entity);
            entity.remove::<(OwnedPoseTag, MeshMaterial2d<PoseMaterial>)>();
            if owns_tag(owned, tag) {
                entity.remove::<MeshTag>();
            }
        }
    }
    let state = &mut *state;
    if state.binding.is_none() {
        state.binding = status
            .0
            .lock()
            .expect("Nexus planar bridge")
            .presentation
            .take();
    }
    let Some(binding) = &state.binding else {
        return;
    };
    let Some(poses) = &binding.poses else { return };
    for (entity, visual, tag, owned, color_material, bound) in &changes.pending {
        let Some(&slot) = binding.slots.get(&entity) else {
            continue;
        };
        if color_material || tag.is_some() && !owned.is_some_and(|owned| owns_tag(owned, tag)) {
            if let Some(owned) = owned {
                let mut entity = commands.entity(entity);
                entity.remove::<(OwnedPoseTag, MeshMaterial2d<PoseMaterial>)>();
                if owns_tag(owned, tag) {
                    entity.remove::<MeshTag>();
                }
            }
            status.fail(format!(
                "Nexus visual {entity} requires its own Mesh2d material and tag"
            ));
            continue;
        }
        let color = visual.0;
        let key = [color.red, color.green, color.blue, color.alpha].map(f32::to_bits);
        let material = state.materials.entry(key).or_insert_with(|| {
            assets.add(PoseMaterial {
                color,
                poses: poses.clone().into(),
            })
        });
        if tag.is_none() {
            commands
                .entity(entity)
                .insert((MeshTag::with_type::<PoseMaterial>(slot), OwnedPoseTag(slot)));
        }
        if bound.is_none_or(|bound| &bound.0 != material) {
            commands
                .entity(entity)
                .insert(MeshMaterial2d(material.clone()));
        }
    }
}

pub(super) fn install(app: &mut App) {
    embedded_asset!(app, "pose2d.wesl");
    app.add_plugins(Material2dPlugin::<PoseMaterial>::default())
        .add_systems(Update, assign_body_visuals);
    app.sub_app_mut(RenderApp)
        .add_systems(
            Render,
            prepare_particles
                .after(RenderSystems::PrepareResourcesFlush)
                .before(RenderSystems::Render),
        )
        .add_systems(
            Core2d,
            draw_particles
                .after(Core2dSystems::MainPass)
                .before(Core2dSystems::PostProcess),
        );
}

pub(super) struct Particles {
    prep: WgPrepReadback,
    palette: GpuReadbackData,
    positions: wgpu::Buffer,
    deformations: wgpu::Buffer,
    colors: wgpu::Buffer,
    shader: wgpu::ShaderModule,
    binding_layout: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    pipelines: HashMap<(wgpu::TextureFormat, u32), wgpu::RenderPipeline>,
    view_binding: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    tick: u64,
    count: u32,
}

impl Particles {
    fn new(
        device: &wgpu::Device,
        backend: &GpuBackend,
        settings: &NexusMpmSettings,
    ) -> Result<Self, String> {
        let buffer = |label, words| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(settings.particle_capacity) * words * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            })
        };
        let colors: Vec<_> = settings
            .colors
            .iter()
            .map(|color| {
                let c = color.to_linear();
                Vec4::new(c.red, c.green, c.blue, c.alpha)
            })
            .collect();
        let binding_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nexus planar particle view"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(64),
                },
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Nexus planar particle pipeline"),
            bind_group_layouts: &[Some(&binding_layout)],
            immediate_size: 0,
        });
        Ok(Self {
            prep: WgPrepReadback::from_backend(backend).map_err(|error| error.to_string())?,
            palette: GpuReadbackData::new(backend, 1, 0, 0, &colors)
                .map_err(|error| error.to_string())?,
            positions: buffer("Nexus planar particle positions", 2),
            deformations: buffer("Nexus planar particle deformations", 4),
            colors: buffer("Nexus planar particle colors", 4),
            shader: device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Nexus planar particle renderer"),
                source: wgpu::ShaderSource::Wgsl(include_str!("particles.wgsl").into()),
            }),
            binding_layout,
            layout,
            pipelines: HashMap::new(),
            view_binding: None,
            tick: 0,
            count: 0,
        })
    }

    fn prepare(&mut self, backend: &GpuBackend, mpm: &MpmState, tick: u64) -> Result<(), String> {
        if self.tick == tick {
            return Ok(());
        }
        let mut encoder = backend.begin_encoding();
        self.prep
            .launch_render(
                &mut encoder,
                &mut GpuBufferSliceMut::<f32>::from_wgpu(&self.positions),
                &mut GpuBufferSliceMut::<f32>::from_wgpu(&self.deformations),
                &mut GpuBufferSliceMut::<f32>::from_wgpu(&self.colors),
                &self.palette,
                &mpm.sim_params,
                &mpm.grid,
                &mpm.particles,
            )
            .map_err(|error| error.to_string())?;
        backend.submit(encoder).map_err(|error| error.to_string())?;
        self.tick = tick;
        self.count = mpm.particles.len() as u32;
        Ok(())
    }

    fn pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        samples: u32,
    ) -> &wgpu::RenderPipeline {
        self.pipelines.entry((format, samples)).or_insert_with(|| {
            let xy = wgpu::vertex_attr_array![0 => Float32x2];
            let deformation = wgpu::vertex_attr_array![1 => Float32x4];
            let rgba = wgpu::vertex_attr_array![2 => Float32x4];
            let layout = |stride, attributes| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: stride,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes,
                })
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Nexus planar particle renderer"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vertex"),
                    compilation_options: Default::default(),
                    buffers: &[layout(8, &xy), layout(16, &deformation), layout(16, &rgba)],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: CORE_2D_DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fragment"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

fn prepare_particles(
    runtime: Option<ResMut<Runtime>>,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
    device: Res<RenderDevice>,
) {
    let Some(runtime) = runtime else { return };
    let runtime = runtime.into_inner();
    let Some(mpm) = runtime.state.mpm.as_ref() else {
        return;
    };
    let device = device.wgpu_device();
    if runtime.presentation.is_none() {
        let settings = settings.mpm.as_ref().expect("active MPM settings");
        match Particles::new(device, &runtime.backend, settings) {
            Ok(particles) => runtime.presentation = Some(particles),
            Err(error) => {
                status.fail(error);
                return;
            }
        }
    }
    if let Some(particles) = &mut runtime.presentation
        && let Err(error) = particles.prepare(&runtime.backend, mpm, runtime.tick)
    {
        status.fail(error);
    }
}

fn draw_particles(
    runtime: Option<ResMut<Runtime>>,
    device: Res<RenderDevice>,
    uniforms: Res<ViewUniforms>,
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewTarget,
        &ViewDepthStencilTexture,
        &ViewUniformOffset,
        &Msaa,
    )>,
    mut context: RenderContext,
) {
    let Some(mut runtime) = runtime else { return };
    let Some(particles) = &mut runtime.presentation else {
        return;
    };
    if particles.count == 0 {
        return;
    }
    let Some(uniform) = uniforms.uniforms.buffer() else {
        return;
    };
    let (camera, target, depth, offset, samples) = view.into_inner();
    let device = device.wgpu_device();
    if particles
        .view_binding
        .as_ref()
        .is_none_or(|(old, _)| old != &**uniform)
    {
        particles.view_binding = Some((
            (**uniform).clone(),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Nexus planar particle view"),
                layout: &particles.binding_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: uniform,
                        offset: 0,
                        size: wgpu::BufferSize::new(64),
                    }),
                }],
            }),
        ));
    }
    let pipeline = particles
        .pipeline(device, target.main_texture_format(), samples.samples())
        .clone();
    let mut color = target.get_color_attachment();
    color.ops.load = wgpu::LoadOp::Load;
    let colors = [Some(color)];
    let mut depth = depth.get_attachment(wgpu::StoreOp::Store);
    if let Some(ops) = &mut depth.depth_ops {
        ops.load = wgpu::LoadOp::Load
    }
    let mut pass = context
        .command_encoder()
        .begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Nexus planar particles in Bevy Core2d"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(depth),
            timestamp_writes: None,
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
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(
        0,
        &particles
            .view_binding
            .as_ref()
            .expect("prepared view binding")
            .1,
        &[offset.offset],
    );
    pass.set_vertex_buffer(0, particles.positions.slice(..));
    pass.set_vertex_buffer(1, particles.deformations.slice(..));
    pass.set_vertex_buffer(2, particles.colors.slice(..));
    pass.draw(0..6, 0..particles.count);
}
