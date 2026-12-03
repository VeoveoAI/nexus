use std::{collections::HashMap, sync::Mutex};

use bevy::{
    asset::embedded_asset,
    camera::{Viewport, visibility::NoFrustumCulling},
    core_pipeline::{Core2d, Core2dSystems, core_2d::CORE_2D_DEPTH_FORMAT},
    ecs::{
        entity::{EntityHashMap, EntityHashSet},
        system::SystemParam,
    },
    mesh::MeshTag,
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        camera::ExtractedCamera,
        render_resource::{AsBindGroup, Buffer},
        renderer::{RenderContext, RenderDevice, ViewQuery},
        sync_world::MainEntity,
        view::{ViewDepthStencilTexture, ViewTarget, ViewUniformOffset, ViewUniforms},
    },
    shader::ShaderRef,
    sprite_render::{ColorMaterial, Material2d, Material2dPlugin, RenderMesh2dInstances},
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
    pub poses: wgpu::Buffer,
}

#[derive(Default)]
struct BodyMaterials {
    binding: Option<Binding>,
    materials: HashMap<[u32; 4], Handle<PoseMaterial>>,
}

#[derive(Component)]
struct OwnedPoseTag(u32);

type VisualComponents = (
    Entity,
    &'static NexusVisual,
    Option<&'static MeshTag>,
    Option<&'static OwnedPoseTag>,
    Has<MeshMaterial2d<ColorMaterial>>,
    Option<&'static MeshMaterial2d<PoseMaterial>>,
);
#[derive(Default, Resource)]
struct PendingVisuals(EntityHashSet);

#[derive(Default, Resource)]
struct OwnedTagChanges(Mutex<EntityHashSet>);

#[derive(SystemParam)]
struct Visuals<'w, 's> {
    complete: Query<'w, 's, VisualComponents, With<Mesh2d>>,
    owned: Query<'w, 's, (&'static OwnedPoseTag, Option<&'static MeshTag>)>,
}

fn owns_tag(owned: &OwnedPoseTag, tag: Option<&MeshTag>) -> bool {
    tag == Some(&MeshTag::with_type::<PoseMaterial>(owned.0))
}

fn assign_body_visuals(
    mut commands: Commands,
    status: Res<NexusPhysicsStatus>,
    mut assets: ResMut<Assets<PoseMaterial>>,
    mut state: Local<BodyMaterials>,
    mut changes: ResMut<PendingVisuals>,
    visuals: Visuals,
) {
    let (initial, deltas) = {
        let mut bridge = status.0.lock().expect("Nexus planar bridge");
        (
            bridge.presentation.take(),
            std::mem::take(&mut bridge.visual_slots),
        )
    };
    let state = &mut *state;
    if let Some(initial) = initial {
        changes.0.extend(initial.slots.keys().copied());
        state.binding = Some(initial);
    }
    let Some(binding) = &mut state.binding else {
        return;
    };
    for (entity, slot) in deltas {
        changes.0.insert(entity);
        if let Some(slot) = slot {
            binding.slots.insert(entity, slot);
        } else {
            binding.slots.remove(&entity);
        }
    }
    for entity in changes.0.drain() {
        let complete = binding
            .slots
            .get(&entity)
            .zip(visuals.complete.get(entity).ok());
        let Some((&slot, (_, visual, tag, owned, color_material, bound))) = complete else {
            if let Ok((owned, tag)) = visuals.owned.get(entity) {
                let mut entity = commands.entity(entity);
                entity.remove::<(OwnedPoseTag, MeshMaterial2d<PoseMaterial>)>();
                if owns_tag(owned, tag) {
                    entity.remove::<MeshTag>();
                }
            }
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
                poses: binding.poses.clone().into(),
            })
        });
        if tag.is_none() || owned.is_some_and(|owned| owned.0 != slot) {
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

#[derive(Default, Resource)]
struct ExtractedOwnedTags {
    values: EntityHashMap<u32>,
    changed: Vec<Entity>,
}

fn extract_owned_tags(
    changes: Extract<Res<OwnedTagChanges>>,
    owner: Extract<Query<&OwnedPoseTag>>,
    mut extracted: ResMut<ExtractedOwnedTags>,
) {
    for entity in changes.0.lock().expect("Nexus planar tag edits").drain() {
        if let Ok(tag) = owner.get(entity) {
            extracted.values.insert(entity, tag.0);
            extracted.changed.push(entity);
        } else {
            extracted.values.remove(&entity);
        }
    }
}

fn patch_render_tags(
    runtime: Option<ResMut<Runtime>>,
    mut extracted: ResMut<ExtractedOwnedTags>,
    mut meshes: ResMut<RenderMesh2dInstances>,
) {
    let Some(mut runtime) = runtime else { return };
    let Runtime {
        slots,
        render_tag_edits,
        ..
    } = &mut *runtime;
    render_tag_edits.extend(extracted.changed.drain(..));
    render_tag_edits.retain(|entity| {
        let Some(&extracted_tag) = extracted.values.get(entity) else {
            return false;
        };
        let desired = slots
            .positions
            .get(entity)
            .map_or(u32::MAX, |slot| slot.index);
        if let Some(mesh) = meshes.get_mut(&MainEntity::from(*entity)) {
            mesh.tag = desired;
        }
        // An Update can run before the prior render-world step has published
        // its slot changes. Keep patching stale extraction until it catches up.
        extracted_tag != desired
    });
}

fn visual_inserted<C: Component>(
    event: On<Insert<C>>,
    mut changes: ResMut<PendingVisuals>,
    visuals: Query<(), With<NexusVisual>>,
) {
    if visuals.contains(event.entity) {
        changes.0.insert(event.entity);
    }
}

type ManagedVisuals<'w, 's> = Query<'w, 's, (), Or<(With<NexusVisual>, With<OwnedPoseTag>)>>;

fn visual_removed<C: Component>(
    event: On<Remove<C>>,
    mut changes: ResMut<PendingVisuals>,
    visuals: ManagedVisuals,
) {
    if visuals.contains(event.entity) {
        changes.0.insert(event.entity);
    }
}

pub(super) fn install(app: &mut App) {
    embedded_asset!(app, "pose2d.wesl");
    app.add_plugins(Material2dPlugin::<PoseMaterial>::default())
        .init_resource::<PendingVisuals>()
        .init_resource::<OwnedTagChanges>()
        .add_observer(visual_inserted::<NexusVisual>)
        .add_observer(visual_removed::<NexusVisual>)
        .add_observer(visual_inserted::<Mesh2d>)
        .add_observer(visual_removed::<Mesh2d>)
        .add_observer(visual_inserted::<MeshTag>)
        .add_observer(visual_removed::<MeshTag>)
        .add_observer(visual_inserted::<MeshMaterial2d<ColorMaterial>>)
        .add_observer(visual_removed::<MeshMaterial2d<ColorMaterial>>)
        .add_observer(
            |event: On<Insert<OwnedPoseTag>>, changes: Res<OwnedTagChanges>| {
                changes
                    .0
                    .lock()
                    .expect("Nexus planar tag edits")
                    .insert(event.entity);
            },
        )
        .add_observer(
            |event: On<Remove<OwnedPoseTag>>, changes: Res<OwnedTagChanges>| {
                changes
                    .0
                    .lock()
                    .expect("Nexus planar tag edits")
                    .insert(event.entity);
            },
        )
        .add_systems(Update, assign_body_visuals);
    app.sub_app_mut(RenderApp)
        .init_resource::<ExtractedOwnedTags>()
        .add_systems(ExtractSchedule, extract_owned_tags)
        .add_systems(
            Render,
            patch_render_tags
                .after(super::advance)
                .before(RenderSystems::PrepareResourcesBatchPhases),
        );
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
