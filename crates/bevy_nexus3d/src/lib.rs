//! Nexus rigid bodies, articulated joints and optional MPM particles for Bevy 0.20.1.
//! Add [`NexusPhysicsPlugin`] to a rendered app, configure [`NexusPhysicsSettings`],
//! and author entities with [`NexusRigidBody`] and [`NexusCollider`].

mod collision_geometry;
mod control;
mod fixed_input;
mod graphics;
mod interaction;
#[cfg(feature = "mpm")]
mod particles;
mod physics;
#[cfg(feature = "robots")]
pub mod robots;
mod timing;
mod world;

use bevy::{
    core_pipeline::{Core3d, Core3dSystems},
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        camera::ExtractedCamera,
        error_handler::{RenderErrorHandler, RenderErrorPolicy},
        renderer::{
            RenderAdapter, RenderContext, RenderDevice, RenderInstance, RenderQueue, ViewQuery,
        },
        settings::{WgpuSettings, WgpuSettingsPriority},
        view::{Msaa, ViewDepthStencilTexture, ViewTarget, ViewUniformOffset, ViewUniforms},
    },
};
use khal::backend::{GpuBackend, webgpu::WebGpu};
use nexus_rbd3d::pipeline::RbdPipeline;
use web_time::Instant;

pub use collision_geometry::NexusCollisionGeometry;
pub use control::{
    GpuInfo, Metrics, NexusController, Observation, ObservedBody, PassClock, Phase, Status,
};
pub use fixed_input::{
    NexusCollider, NexusColliderShape, NexusEnvironment, NexusFixedInput, NexusInitialVelocity,
    NexusJoint, NexusJointKind, NexusRigidBody, NexusVisual,
};
pub use interaction::{
    NexusInteractionPlugin, NexusInteractionStatus, NexusInteractions, NexusPick, NexusPickHit,
    NexusPickOutcome, NexusPointSpring, NexusSpringStatus,
};
#[cfg(feature = "mpm")]
pub use interaction::{NexusParticleTool, NexusParticleToolStatus};
pub use nexus_rbd3d::rapier::prelude::{
    FixedJointBuilder, GenericJoint, JointAxis, MotorModel, PrismaticJointBuilder,
    RevoluteJointBuilder, SphericalJointBuilder,
};
pub use nexus_rbd3d::{
    dynamics::FrictionModel,
    rapier::{
        dynamics::CoefficientCombineRule,
        geometry::{Group, InteractionGroups, InteractionTestMode},
    },
};
pub use nexus_rbd3d::{parry::shape::TriMeshFlags, pipeline::CollisionGeometryStats};
#[cfg(feature = "mpm")]
pub use particles::{
    NexusMpmBoundary, NexusMpmSettings, NexusParticleBatch, NexusParticleEmitter,
    NexusParticleMeasurements, NexusParticlePlane, NexusParticlePosition, NexusParticleProbe,
    NexusParticleRegion, NexusParticleRegionSample, NexusParticleSlot, Particle, ParticleModel,
};
pub use physics::{
    NexusBatchContactAudit, NexusGpuStepTiming, NexusMultibodyContactAudit, NexusObservedPose,
    NexusPhysicsObservation, NexusPhysicsPlugin, NexusPhysicsProgress, NexusPhysicsSettings,
    NexusPhysicsStatus,
};
pub use world::{BodyId, MAX_BODIES, NexusBox, NexusHinge, NexusScene, Topology};

use control::{MAX_IN_FLIGHT_TICKS, SAMPLE_INTERVAL};
use graphics::{DrawView, Graphics, PendingObservation, SceneGraphics};
use timing::{PassTimer, Timers};
use world::{AuthoredBody, AuthoredScene, SceneState};

/// The largest workgroup allocation in Nexus's WebGPU kernels.
pub const WORKGROUP_STORAGE_BYTES: u32 = 19_904;

/// Use with Bevy's automatic renderer creation to request its selected adapter's
/// supported limits and features. The adapter checks the resulting device too.
pub fn nexus_wgpu_settings() -> WgpuSettings {
    let mut settings = WgpuSettings {
        priority: WgpuSettingsPriority::Functionality,
        ..Default::default()
    };
    settings.limits.max_compute_workgroup_storage_size = WORKGROUP_STORAGE_BYTES;
    settings
}

/// Adds one Nexus scene to a Bevy application with the 3D rendering plugin.
/// Add [`NexusScene`] and author a set of [`NexusBox`] entities before the first
/// frame. Read diagnostics and control playback through [`NexusController`].
pub struct NexusPlugin;

impl Plugin for NexusPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NexusController>()
            .insert_resource(Time::<Fixed>::from_hz(60.0))
            .insert_resource(RenderErrorHandler(|error, world, _| {
                world
                    .resource::<NexusController>()
                    .lock()
                    .fail(format!("wgpu {:?}: {}", error.ty, error.description));
                RenderErrorPolicy::StopRendering
            }))
            .add_systems(Last, capture_scene)
            .add_systems(FixedUpdate, fixed_request);
        let controller = app.world().resource::<NexusController>().clone();
        app.sub_app_mut(RenderApp)
            .insert_resource(controller)
            .add_systems(RenderStartup, initialize)
            .add_systems(Render, advance.in_set(RenderSystems::PrepareResources))
            .add_systems(Render, map_render_timestamps.in_set(RenderSystems::Cleanup))
            .add_systems(
                Core3d,
                draw.after(Core3dSystems::MainPass)
                    .before(Core3dSystems::EarlyPostProcess),
            );
    }
}

fn capture_scene(
    scene: Option<Res<NexusScene>>,
    bodies: Query<(Entity, Ref<NexusBox>)>,
    mut removed: RemovedComponents<NexusBox>,
    controller: Res<NexusController>,
) {
    let Some(config) = scene else {
        return;
    };
    let has_removals = removed.read().count() != 0;
    let changed = config.is_changed() || has_removals || bodies.iter().any(|(_, b)| b.is_changed());
    let generation = {
        let shared = controller.lock();
        if !changed && !shared.needs_authored_snapshot() {
            return;
        }
        shared.generation()
    };
    let mut bodies: Vec<_> = bodies
        .iter()
        .map(|(entity, body)| AuthoredBody {
            entity,
            body: (*body).clone(),
        })
        .collect();
    bodies.sort_unstable_by_key(|entry| (entry.body.id, entry.entity));
    controller.lock().update_authored(
        generation,
        AuthoredScene {
            config: (*config).clone(),
            bodies,
        },
    );
}

fn fixed_request(controller: Res<NexusController>) {
    controller.fixed_update();
}

#[derive(Resource)]
struct Driver {
    backend: GpuBackend,
    pipeline: RbdPipeline,
    graphics: Graphics,
    gpu: GpuInfo,
    init_time_ms: f64,
    scene: Option<ActiveScene>,
}

struct ActiveScene {
    generation: u64,
    authored_revision: u64,
    tick: u32,
    world: SceneState,
    graphics: SceneGraphics,
    pending: Option<PendingObservation>,
    needs_snapshot: bool,
    timers: Timers,
}

fn initialize(
    mut commands: Commands,
    instance: Res<RenderInstance>,
    adapter: Res<RenderAdapter>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    controller: Res<NexusController>,
) {
    let raw_device = device.wgpu_device();
    let limits = raw_device.limits();
    let info = adapter.get_info();
    let backend = WebGpu::from_device(
        (**instance).clone(),
        (**adapter).clone(),
        raw_device.clone(),
        (**queue).clone(),
    );
    let timestamps = raw_device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    let gpu = GpuInfo {
        adapter: info.name,
        wgpu_backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        max_buffer_size: limits.max_buffer_size,
        max_storage_binding_size: limits.max_storage_buffer_binding_size,
        max_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
        storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
        timestamp_query_supported: timestamps,
        timestamp_query_unavailable_reason: (!timestamps).then_some(
            if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                "timestamp queries were not enabled on the shared device"
            } else {
                "selected adapter does not support timestamp queries"
            },
        ),
        same_device_handle: backend.device() == raw_device,
        same_queue_handle: backend.queue() == &**queue,
    };
    controller.lock().status.gpu = Some(gpu.clone());
    if !gpu.same_device_handle || !gpu.same_queue_handle {
        controller
            .lock()
            .fail("Nexus and Bevy must use identical wgpu device and queue handles");
        return;
    }
    if info.device_type == wgpu::DeviceType::Cpu
        || limits.max_compute_workgroup_storage_size < WORKGROUP_STORAGE_BYTES
        || limits.max_storage_buffers_per_shader_stage < 8
    {
        controller.lock().fail(format!("Nexus requires a GPU with {WORKGROUP_STORAGE_BYTES} bytes of workgroup storage and at least 8 storage bindings per stage; selected device: {gpu:?}"));
        return;
    }
    let backend = GpuBackend::WebGpu(backend);
    let started = Instant::now();
    let pipeline = match RbdPipeline::new(&backend) {
        Ok(pipeline) => pipeline,
        Err(error) => {
            controller
                .lock()
                .fail(format!("Nexus pipeline creation failed: {error}"));
            return;
        }
    };
    let graphics = Graphics::new(raw_device);
    commands.insert_resource(Driver {
        backend,
        pipeline,
        graphics,
        gpu,
        init_time_ms: ms(started),
        scene: None,
    });
}

fn advance(
    driver: Option<ResMut<Driver>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    controller: Res<NexusController>,
) {
    let Some(mut driver) = driver else {
        return;
    };
    let generation = controller.lock().generation();
    if let Err(error) = device.poll(wgpu::PollType::Poll) {
        controller
            .lock()
            .fail_generation(generation, format!("shared GPU polling failed: {error}"));
        return;
    }
    if let Err(error) = driver.advance(device.wgpu_device(), &queue, &controller, generation) {
        controller.lock().fail_generation(generation, error);
    }
}

impl Driver {
    fn advance(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        controller: &NexusController,
        expected_generation: u64,
    ) -> Result<(), String> {
        let Some((generation, authored_revision, authored)) = controller.lock().authored() else {
            return Ok(());
        };
        if generation != expected_generation || controller.lock().status.phase == Phase::Error {
            return Ok(());
        }
        if self
            .scene
            .as_ref()
            .is_none_or(|scene| scene.generation != generation)
        {
            let started = Instant::now();
            let world = SceneState::new(&self.backend, &authored)?;
            let graphics = SceneGraphics::new(device, &self.graphics, &world)?;
            let scene = ActiveScene {
                generation,
                authored_revision,
                tick: 0,
                world,
                graphics,
                pending: None,
                needs_snapshot: true,
                timers: Timers::new(device, &self.backend),
            };
            let mut shared = controller.lock();
            if shared.generation() != generation {
                return Ok(());
            }
            shared.status = Status {
                generation,
                scenario: scene.world.config.name.clone(),
                topology: Some(scene.world.config.topology.clone()),
                phase: Phase::Paused,
                tick_limit: scene.world.config.tick_limit,
                active_instances: scene.graphics.count,
                active_hinges: scene.world.state.joints().num_active_joints(),
                gpu: Some(self.gpu.clone()),
                metrics: Metrics {
                    pipeline_init_cpu_ms: Some(self.init_time_ms),
                    scene_init_cpu_ms: Some(ms(started)),
                    adapter_instances_allocations: scene.graphics.allocations,
                    ..Default::default()
                },
                ..Default::default()
            };
            self.scene = Some(scene);
        }

        let scene = self.scene.as_mut().unwrap();
        read_timestamps(scene, &self.backend, queue, controller)?;
        let mut convert = scene.needs_snapshot && scene.tick == 0;
        if scene.authored_revision != authored_revision {
            let change = scene.world.reconcile(&self.backend, &authored)?;
            scene.authored_revision = authored_revision;
            if change.additions != 0 || change.removals != 0 {
                scene
                    .graphics
                    .reconcile(device, &self.graphics, &scene.world)?;
                let mut shared = controller.lock();
                if shared.generation() != generation {
                    return Ok(());
                }
                shared.status.active_instances = scene.graphics.count;
                shared.status.metrics.adapter_instances_allocations = scene.graphics.allocations;
                shared.status.added_bodies += change.additions;
                shared.status.removed_bodies += change.removals;
                shared.status.moved_body_slots += change.moved;
                convert = true;
                scene.needs_snapshot = true;
            }
        }

        if let Some(result) = scene
            .pending
            .as_ref()
            .and_then(|pending| pending.poll(&scene.world))
        {
            scene.pending = None;
            let observation = result?;
            let invalid = observation
                .first_invalid_tick
                .zip(observation.invalid_reason);
            let mut shared = controller.lock();
            if shared.generation() != generation {
                return Ok(());
            }
            shared.status.observed_tick = Some(observation.tick);
            shared.status.metrics.mapped_readback_bytes += observation.bytes;
            if shared.status.observations.len() >= 128 {
                shared.status.observations.remove(0);
            }
            shared.status.observations.push(observation);
            if let Some((tick, error)) = invalid {
                let message = format!("invalid physical interval: {error} at tick {tick}");
                shared.fail(message);
                return Ok(());
            }
            if scene.tick == scene.world.config.tick_limit {
                shared.complete();
            }
        }

        // Stop exactly at each observation boundary until its copy is mapped.
        if scene.pending.is_none() && !scene.needs_snapshot {
            let limit = scene.world.config.tick_limit;
            let next = ((scene.tick / SAMPLE_INTERVAL) + 1)
                .saturating_mul(SAMPLE_INTERVAL)
                .min(limit);
            let available = next.saturating_sub(scene.tick).min(MAX_IN_FLIGHT_TICKS);
            let batch = controller.lock().request(generation, available);
            if batch.count != 0 && batch.first != scene.tick + 1 {
                return Err(format!(
                    "tick request {} does not follow tick {}",
                    batch.first, scene.tick
                ));
            }
            let mut physics_ms = 0.0;
            let mut audit_ms = 0.0;
            for offset in 0..batch.count {
                let tick = batch.first + offset;
                let started = Instant::now();
                let timestamps = scene.timers.physics.begin(tick);
                self.pipeline
                    .step(&self.backend, &mut scene.world.state, timestamps)
                    .map_err(|error| format!("Nexus step {tick}: {error}"))?;
                self.pipeline
                    .auto_resize_buffers(&self.backend, &mut scene.world.state)
                    .map_err(|error| error.to_string())?;
                scene.timers.physics.submitted(&self.backend, tick);
                physics_ms += ms(started);
                let started = Instant::now();
                scene.graphics.audit(device, queue, &self.graphics);
                audit_ms += ms(started);
                scene.tick = tick;
            }
            if batch.count > 0 {
                let mut shared = controller.lock();
                if shared.generation() != generation {
                    return Ok(());
                }
                shared.status.submitted_tick = scene.tick;
                shared.status.metrics.physics_encode_submit_cpu_ms += physics_ms;
                shared.status.metrics.audit_encode_submit_cpu_ms += audit_ms;
                scene.needs_snapshot = scene.tick == next || shared.status.phase == Phase::Paused;
                convert = true;
            }
        }

        if convert {
            let started = Instant::now();
            scene.graphics.convert(
                device,
                queue,
                &self.graphics,
                scene.tick,
                scene.timers.conversion.as_mut(),
            );
            let mut shared = controller.lock();
            if shared.generation() == generation {
                shared.status.metrics.conversion_encode_submit_cpu_ms += ms(started);
            }
        }

        if scene.pending.is_none() {
            let mut shared = controller.lock();
            if shared.generation() != generation {
                return Ok(());
            }
            let inspect = shared.take_inspection();
            let selected = shared.selection().to_vec();
            drop(shared);
            if inspect || scene.needs_snapshot {
                scene.pending = Some(PendingObservation::submit(
                    device,
                    queue,
                    &scene.world,
                    &scene.graphics,
                    generation,
                    scene.tick,
                    &selected,
                )?);
                scene.needs_snapshot = false;
            }
        }
        Ok(())
    }
}

fn draw(
    driver: Option<ResMut<Driver>>,
    device: Res<RenderDevice>,
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewTarget,
        &ViewDepthStencilTexture,
        &ViewUniformOffset,
        &Msaa,
    )>,
    uniforms: Res<ViewUniforms>,
    controller: Res<NexusController>,
    mut ctx: RenderContext,
) {
    let Some(mut driver) = driver else {
        return;
    };
    let Driver {
        graphics,
        scene: Some(scene),
        ..
    } = &mut *driver
    else {
        return;
    };
    {
        let shared = controller.lock();
        if shared.generation() != scene.generation || shared.status.phase == Phase::Error {
            return;
        }
    }
    let (camera, target, depth, offset, samples) = view.into_inner();
    let started = Instant::now();
    if graphics.draw(
        device.wgpu_device(),
        &scene.graphics,
        DrawView {
            uniforms: &uniforms,
            camera,
            target,
            depth,
            offset,
            samples: samples.samples(),
        },
        &mut ctx,
        scene.tick,
        scene.timers.draw.as_mut(),
    ) {
        let mut shared = controller.lock();
        if shared.generation() == scene.generation {
            shared.status.last_draw_tick = Some(scene.tick);
            shared.status.metrics.draw_calls += 1;
            shared.status.metrics.draw_encode_cpu_ms += ms(started);
        }
    }
}

fn map_render_timestamps(driver: Option<ResMut<Driver>>) {
    if let Some(mut driver) = driver
        && let Some(scene) = &mut driver.scene
    {
        for timer in [&mut scene.timers.conversion, &mut scene.timers.draw]
            .into_iter()
            .flatten()
        {
            timer.submitted();
        }
    }
}

fn read_timestamps(
    scene: &mut ActiveScene,
    backend: &GpuBackend,
    queue: &wgpu::Queue,
    controller: &NexusController,
) -> Result<(), String> {
    let physics = scene.timers.physics.poll(backend)?;
    let conversion = scene
        .timers
        .conversion
        .as_mut()
        .map(|timer: &mut PassTimer| timer.poll(queue))
        .transpose()?
        .flatten();
    let draw = scene
        .timers
        .draw
        .as_mut()
        .map(|timer: &mut PassTimer| timer.poll(queue))
        .transpose()?
        .flatten();
    let mut shared = controller.lock();
    if shared.generation() != scene.generation {
        return Ok(());
    }
    let metrics = &mut shared.status.metrics;
    if let Some(sample) = physics {
        metrics.gpu_physics_ms = sample.ms;
        metrics.gpu_physics_tick = Some(sample.tick);
        metrics.gpu_timestamp_readback_bytes += sample.bytes;
    }
    if let Some(sample) = conversion {
        metrics.gpu_conversion_ms = sample.ms;
        metrics.gpu_conversion_tick = Some(sample.tick);
        metrics.gpu_conversion_clock = sample.raw;
        metrics.gpu_timestamp_readback_bytes += sample.bytes;
    }
    if let Some(sample) = draw {
        metrics.gpu_draw_ms = sample.ms;
        metrics.gpu_draw_tick = Some(sample.tick);
        metrics.gpu_draw_clock = sample.raw;
        metrics.gpu_timestamp_readback_bytes += sample.bytes;
    }
    Ok(())
}

fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_waits_for_a_current_authored_snapshot() {
        let mut app = App::new();
        app.init_resource::<NexusController>()
            .insert_resource(NexusScene {
                name: "reset fixture".into(),
                topology: Topology::Reserved { slots: 2 },
                hinges: vec![],
                tick_limit: 60,
            })
            .add_systems(Last, capture_scene);
        let initial_entity = app
            .world_mut()
            .spawn(NexusBox::new(1, false, Vec3::Y, Vec3::ONE, [1.0; 4]))
            .id();
        let controller = app.world().resource::<NexusController>().clone();
        app.update();
        let (generation, first_revision, old_scene) = controller.lock().authored().unwrap();

        controller.reset();
        assert_eq!(controller.status().generation, generation + 1);
        assert_eq!(controller.status().phase, Phase::Loading);
        assert!(controller.lock().authored().is_none());
        controller
            .lock()
            .update_authored(generation, (*old_scene).clone());
        assert!(controller.lock().authored().is_none());

        app.update();
        let (generation, next_revision, restored) = controller.lock().authored().unwrap();
        assert_eq!(generation, 1);
        assert!(next_revision > first_revision);
        assert_eq!(restored, old_scene);

        // Deferred authoring in PostUpdate is part of the next reset snapshot.
        controller.reset();
        app.add_systems(PostUpdate, move |mut commands: Commands| {
            commands.entity(initial_entity).despawn();
            commands.spawn(NexusBox::new(1, false, Vec3::X, Vec3::ONE, [1.0; 4]));
        });
        app.update();
        let (generation, _, replaced) = controller.lock().authored().unwrap();
        assert_eq!(generation, 2);
        assert_eq!(replaced.bodies.len(), 1);
        assert_ne!(replaced.bodies[0].entity, initial_entity);
        assert_eq!(replaced.bodies[0].body.translation, Vec3::X);
    }
}
