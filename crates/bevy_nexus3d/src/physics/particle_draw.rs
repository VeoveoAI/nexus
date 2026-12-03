use bevy::{
    core_pipeline::{Core3d, Core3dSystems},
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        camera::ExtractedCamera,
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::{ViewDepthStencilTexture, ViewTarget, ViewUniformOffset, ViewUniforms},
    },
};
use khal::{
    Shader,
    backend::{Backend, GpuBackend, GpuBufferSliceMut},
};
use nexus3d::mpm::{
    pipeline::MpmState,
    solver::prep_readback::{GpuReadbackData, WgPrepReadback},
};

use super::{NexusMpmSettings, NexusPhysicsSettings, NexusPhysicsStatus, Runtime};
use crate::graphics::{DrawInstances, DrawView, InstancedDraw};

pub(super) struct ParticleDraw {
    prep: WgPrepReadback,
    palette: GpuReadbackData,
    positions: wgpu::Buffer,
    deformation: wgpu::Buffer,
    colors: wgpu::Buffer,
    draw: InstancedDraw,
    tick: u64,
    count: u32,
}

pub(super) fn install(app: &mut App) {
    app.sub_app_mut(RenderApp)
        .add_systems(
            Render,
            prepare
                .after(RenderSystems::PrepareResourcesFlush)
                .before(RenderSystems::Render),
        )
        .add_systems(
            Core3d,
            draw.after(Core3dSystems::MainPass)
                .before(Core3dSystems::EarlyPostProcess),
        );
}

impl ParticleDraw {
    fn new(
        device: &wgpu::Device,
        backend: &GpuBackend,
        settings: &NexusMpmSettings,
    ) -> Result<Self, String> {
        let make = |label, words| {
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
                // Both the Nexus kernel and the GPU draw receive linear RGBA.
                let color = color.to_linear();
                Vec4::new(color.red, color.green, color.blue, color.alpha)
            })
            .collect();
        let prep = WgPrepReadback::from_backend(backend).map_err(|error| error.to_string())?;
        // launch_render uses only mode and palette. One unused element satisfies
        // the ordinary readback buffer constructor without a population copy.
        let palette =
            GpuReadbackData::new(backend, 1, 0, 0, &colors).map_err(|error| error.to_string())?;
        Ok(Self {
            prep,
            palette,
            positions: make("Nexus particle positions", 3),
            deformation: make("Nexus particle deformation", 9),
            colors: make("Nexus particle colors", 4),
            draw: InstancedDraw::new(
                device,
                "Nexus MPM particles",
                include_str!("particle_draw.wgsl"),
            ),
            tick: 0,
            count: 0,
        })
    }

    fn update(&mut self, backend: &GpuBackend, state: &MpmState, tick: u64) -> Result<(), String> {
        if self.tick == tick {
            return Ok(());
        }
        let mut positions = GpuBufferSliceMut::<f32>::from_wgpu(&self.positions);
        let mut deformations = GpuBufferSliceMut::<f32>::from_wgpu(&self.deformation);
        let mut colors = GpuBufferSliceMut::<f32>::from_wgpu(&self.colors);
        let mut encoder = backend.begin_encoding();
        self.prep
            .launch_render(
                &mut encoder,
                &mut positions,
                &mut deformations,
                &mut colors,
                &self.palette,
                &state.sim_params,
                &state.grid,
                &state.particles,
            )
            .map_err(|error| error.to_string())?;
        backend.submit(encoder).map_err(|error| error.to_string())?;
        self.tick = tick;
        self.count = state.particles.len() as u32;
        Ok(())
    }
}

fn prepare(
    runtime: Option<ResMut<Runtime>>,
    settings: Res<NexusPhysicsSettings>,
    status: Res<NexusPhysicsStatus>,
    device: Res<RenderDevice>,
) {
    let Some(runtime) = runtime else { return };
    if status.failed() {
        return;
    }
    let runtime = runtime.into_inner();
    let Some(state) = runtime.scene.mpm.as_ref() else {
        return;
    };
    if runtime.particle_draw.is_none() {
        let settings = settings.mpm.as_ref().expect("active MPM settings");
        match ParticleDraw::new(device.wgpu_device(), &runtime.backend, settings) {
            Ok(draw) => runtime.particle_draw = Some(draw),
            Err(error) => {
                status.fail(error);
                return;
            }
        }
    }
    if let Some(draw) = &mut runtime.particle_draw
        && let Err(error) = draw.update(&runtime.backend, state, runtime.next_tick - 1)
    {
        status.fail(error);
    }
}

fn draw(
    runtime: Option<ResMut<Runtime>>,
    status: Res<NexusPhysicsStatus>,
    device: Res<RenderDevice>,
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewTarget,
        &ViewDepthStencilTexture,
        &ViewUniformOffset,
        &Msaa,
    )>,
    uniforms: Res<ViewUniforms>,
    mut context: RenderContext,
) {
    let Some(mut runtime) = runtime else { return };
    let Some(render) = &mut runtime.particle_draw else {
        return;
    };
    if status.failed() {
        return;
    }
    let (camera, target, depth, offset, samples) = view.into_inner();
    let positions = wgpu::vertex_attr_array![0 => Float32x3];
    let deformation = wgpu::vertex_attr_array![1 => Float32x3, 2 => Float32x3, 3 => Float32x3];
    let colors = wgpu::vertex_attr_array![4 => Float32x4];
    let layout = |stride, attributes| {
        Some(wgpu::VertexBufferLayout {
            array_stride: stride,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes,
        })
    };
    render.draw.draw(
        device.wgpu_device(),
        DrawView {
            uniforms: &uniforms,
            camera,
            target,
            depth,
            offset,
            samples: samples.samples(),
        },
        &mut context,
        DrawInstances {
            layouts: &[
                layout(12, &positions),
                layout(36, &deformation),
                layout(16, &colors),
            ],
            buffers: &[&render.positions, &render.deformation, &render.colors],
            vertices: 24,
            count: render.count,
        },
        0,
        None,
    );
}
