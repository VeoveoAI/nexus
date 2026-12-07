use std::time::Duration;

use bevy::{
    camera::ScalingMode,
    ecs::system::SystemParam,
    prelude::*,
    render::{
        RenderPlugin,
        error_handler::{RenderErrorHandler, RenderErrorPolicy},
        settings::RenderCreation,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    time::TimeUpdateStrategy,
};
use bevy_nexus_shared::{
    gallery::{
        ColoringStats, GalleryDiagnostics, GalleryDiagnosticsPlugin, GrabStats, ObservationStats,
        PhysicsStats,
    },
    navigation::{
        GalleryGrabGesture, GalleryGrabProbe, GalleryNavigationPlugin, GalleryPlayback,
        planar_camera,
    },
};
use bevy_nexus2d::{
    NexusFixedInput, NexusInteractionPlugin, NexusInteractions, NexusPhysicsPlugin,
    NexusPhysicsSettings, NexusPhysicsStatus, nexus_wgpu_settings,
};
use serde_json::{Value, json};
use web_time::Instant;

mod grab;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
thread_local! {
    static STATUS: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn status_json() -> String {
    STATUS.with_borrow(Clone::clone)
}

#[derive(Default, Resource)]
pub struct Inspect(pub Vec<(&'static str, Entity)>);

#[derive(Resource)]
struct Run {
    name: &'static str,
    targets: Vec<u64>,
    receipts: Vec<Value>,
    authored: u64,
    awaiting: Option<(u64, Instant)>,
    capture: Option<Result<Value, String>>,
    capture_started: Option<Instant>,
    error: Option<String>,
    started: Instant,
    done: bool,
}

pub fn option(name: &str) -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    return std::env::args()
        .skip_while(|arg| arg.strip_prefix("--") != Some(name))
        .nth(1);
    #[cfg(target_arch = "wasm32")]
    web_sys::UrlSearchParams::new_with_str(&web_sys::window()?.location().search().ok()?)
        .ok()?
        .get(name)
}

pub fn app(name: &'static str, mut settings: NexusPhysicsSettings) -> App {
    if let Some(mode) = option("deterministic") {
        settings.deterministic = mode.parse().expect("deterministic expects true or false");
    }
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: format!("Nexus · {name}"),
                    resolution: (1200, 780).into(),
                    #[cfg(target_arch = "wasm32")]
                    canvas: Some("#nexus-canvas".into()),
                    #[cfg(target_arch = "wasm32")]
                    fit_canvas_to_parent: true,
                    ..default()
                }),
                ..default()
            })
            .set(RenderPlugin {
                render_creation: RenderCreation::Automatic(Box::new(nexus_wgpu_settings())),
                ..default()
            }),
    )
    .insert_resource(ClearColor(Color::srgb(0.05, 0.082, 0.12)))
    .insert_resource(Time::<Fixed>::from_hz(60.0))
    .insert_resource(settings)
    .insert_resource(RenderErrorHandler(|error, world, _| {
        world
            .resource::<NexusPhysicsStatus>()
            .report_render_error(error);
        RenderErrorPolicy::StopRendering
    }))
    .init_resource::<Inspect>()
    .add_plugins((
        NexusPhysicsPlugin,
        NexusInteractionPlugin,
        GalleryDiagnosticsPlugin,
        GalleryNavigationPlugin,
    ))
    .insert_resource(GalleryGrabProbe(
        option("inspect-grab").as_deref() == Some("true"),
    ))
    .add_systems(PreUpdate, grab::grab.in_set(GalleryGrabGesture))
    .add_systems(FixedUpdate, checkpoint.after(NexusFixedInput))
    .add_systems(Update, report);

    let positive = |s: &str| {
        s.parse::<u64>()
            .ok()
            .filter(|&n| n != 0)
            .expect("expected a positive integer")
    };
    let targets = option("probe-ticks").map_or_else(Vec::new, |ticks| {
        let ticks: Vec<_> = ticks.split(',').map(positive).collect();
        assert!(
            ticks.is_sorted_by(|a, b| a < b),
            "checkpoint ticks must increase"
        );
        ticks
    });
    if let Some(count) = option("fixed-per-frame") {
        let count = positive(&count);
        assert!(count <= 16, "use at most 16 fixed steps per frame");
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            count as f64 * Time::<Fixed>::from_hz(60.0).timestep().as_secs_f64(),
        )));
    }
    app.insert_resource(GalleryPlayback {
        interactive: targets.is_empty(),
    });
    app.insert_resource(Run {
        name,
        targets,
        receipts: Vec::new(),
        authored: 0,
        awaiting: None,
        capture: None,
        capture_started: None,
        error: None,
        started: Instant::now(),
        done: false,
    });
    app
}

pub fn camera(commands: &mut Commands, center: Vec2, height: f32) {
    commands.spawn((
        Camera2d,
        planar_camera(),
        Projection::from(OrthographicProjection {
            scaling_mode: ScalingMode::FixedVertical {
                viewport_height: height,
            },
            ..OrthographicProjection::default_2d()
        }),
        Transform::from_xyz(center.x, center.y, 0.0),
        Msaa::Off,
    ));
}

fn checkpoint(
    mut run: ResMut<Run>,
    mut time: ResMut<Time<Virtual>>,
    mut fixed: ResMut<Time<Fixed>>,
    inspect: Res<Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    run.authored += 1;
    if run.targets.get(run.receipts.len()) != Some(&run.authored) {
        return;
    }
    let overstep = fixed.overstep();
    fixed.discard_overstep(overstep);
    time.pause();
    let selected: Vec<_> = inspect.0.iter().map(|(_, entity)| *entity).collect();
    match status.observe_at(run.authored, &selected) {
        Ok(()) => run.awaiting = Some((run.authored, Instant::now())),
        Err(error) => run.error = Some(error.into()),
    }
}

#[derive(SystemParam)]
struct Ui<'w, 's> {
    diagnostics: ResMut<'w, GalleryDiagnostics>,
    interactions: Option<Res<'w, NexusInteractions>>,
    settings: Res<'w, NexusPhysicsSettings>,
    fixed: Res<'w, Time<Fixed>>,
    exit: MessageWriter<'w, AppExit>,
    error_logged: Local<'s, bool>,
}

fn report(
    mut commands: Commands,
    mut run: ResMut<Run>,
    mut time: ResMut<Time<Virtual>>,
    status: Res<NexusPhysicsStatus>,
    inspect: Res<Inspect>,
    frame: Res<Time<Real>>,
    mut ui: Ui,
) {
    let progress = status.progress();
    let collision_geometry = || {
        serde_json::json!({
            "packed_shapes": progress.collision_geometry.packed_shapes,
            "collider_references": progress.collision_geometry.collider_references,
            "vertex_elements": progress.collision_geometry.vertex_elements,
            "index_elements": progress.collision_geometry.index_elements,
        })
    };
    if run.done {
        return;
    }
    let wall_frame_delta_ms = ui.diagnostics.latest_wall_ms();
    let clock_frame_delta_ms = frame.delta_secs_f64() * 1_000.0;
    let mut error = progress.error.or_else(|| run.error.clone());
    let fixed_hz = 1.0 / ui.fixed.timestep().as_secs_f64();
    let observation_stats = progress
        .latest_observation
        .as_ref()
        .map(|sample| ObservationStats {
            tick: sample.tick,
            peak_pairs: sample.peak_pairs,
            effective_pair_capacity: Some(sample.contact_health.collision_pair_capacity),
            first_invalid_tick: sample.first_invalid_tick.map(u64::from),
            readback_bytes: sample.readback_bytes,
            multibody_contacts: None,
        });
    let interaction = ui.interactions.as_ref().map(|data| data.status());
    let particle_tool = ui
        .interactions
        .as_ref()
        .and_then(|data| data.particle_tool_status());
    ui.diagnostics.record(PhysicsStats {
        authored_tick: run.authored,
        submitted_tick: progress.submitted_tick,
        fixed_hz,
        paused: time.is_paused(),
        shared_device: progress.shared_device,
        error: error.clone(),
        bodies: progress.active_bodies,
        environments: None,
        colliders: progress.active_colliders,
        impulse_joints: progress.impulse_joints,
        articulated_joints: 0,
        particles: progress.particles,
        rigid_solver_substeps: ui.settings.substeps,
        mpm_solver_substeps: ui.settings.mpm.as_ref().map(|settings| settings.substeps),
        body_reservation: ui.settings.body_capacity,
        configured_pair_capacity: ui.settings.collision_pair_capacity,
        coloring: progress
            .coloring_round_budget
            .map(|scheduled_round_budget| ColoringStats {
                color_reservation: ui.settings.solver_colors,
                round_floor: ui.settings.solver_coloring_round_floor,
                scheduled_round_budget,
            }),
        particle_reservation: ui
            .settings
            .mpm
            .as_ref()
            .map(|settings| settings.particle_capacity),
        last_cpu_step_ms: progress.last_cpu_step_ms,
        encode_submit_cpu_total_ms: (progress.submitted_tick > 0)
            .then_some(progress.encode_submit_cpu_ms),
        gpu_solver_sample: progress.gpu_step,
        mapped_readback_bytes: progress.mapped_readback_bytes,
        observation: observation_stats,
        grab: interaction.map(|status| GrabStats {
            requests: status.pick_requests,
            completed: status.pick_completions,
            readback_bytes: status.pick_readback_bytes,
            outcome: status.pick.map(|pick| pick.outcome),
            holding_body: status
                .spring
                .is_some_and(|spring| spring.released_tick.is_none()),
            particle_tool_available: ui.settings.mpm.is_some(),
            pushing_particles: particle_tool.is_some_and(|tool| tool.released_tick.is_none()),
        }),
    });
    let observation = progress.latest_observation.as_ref().map(|sample| json!({
        "tick": sample.tick, "readback_bytes": sample.readback_bytes, "peak_pairs": sample.peak_pairs,
        "first_invalid_tick": sample.first_invalid_tick,
        "contact_health": sample.contact_health,
        "poses": sample.poses.iter().map(|body| json!({
            "name": inspect.0.iter().find(|(_, entity)| *entity == body.entity).map(|(name, _)| name),
            "entity": body.entity.to_bits().to_string(),
            "created_tick": body.created_tick,
            "translation": body.translation.to_array(), "angle": body.angle,
        })).collect::<Vec<_>>(),
        "particle_positions": sample.measured_particles.iter().map(|particle| json!({
            "slot": particle.slot, "name": particle.name, "translation": &particle.translation[..2],
        })).collect::<Vec<_>>(),
        "particle_regions": sample.particle_regions.iter().map(|region| json!({
            "name": region.name, "start": region.start, "end": region.end, "count": region.count,
            "finite_count": region.finite_count, "min": region.min.map(|p| [p[0], p[1]]),
            "max": region.max.map(|p| [p[0], p[1]]), "below_plane": region.below_plane,
        })).collect::<Vec<_>>(),
        "missing": sample.missing.iter().map(|e| e.to_bits().to_string()).collect::<Vec<_>>(),
        "surge": sample.surge.as_ref().map(|surge| json!({
            "particles": surge.particles, "minimum_x": surge.minimum_x, "maximum_x": surge.maximum_x,
            "p99_bin": surge.p99_bin, "bin_width": surge.bin_width,
        })),
    }));
    if let Some((tick, started)) = run.awaiting {
        if progress.submitted_tick > tick {
            error.get_or_insert_with(|| format!("advanced past exact checkpoint {tick}"));
        } else if progress
            .latest_observation
            .as_ref()
            .is_some_and(|sample| sample.tick == tick && sample.first_invalid_tick.is_none())
        {
            run.receipts.push(json!({
                "tick": tick, "active_bodies": progress.active_bodies, "active_colliders": progress.active_colliders, "impulse_joints": progress.impulse_joints,
                "gpu_rigid_impulse_joints": progress.gpu_rigid_impulse_joints,
                "additions": progress.additions, "removals": progress.removals, "moved_slots": progress.moved_slots,
                "particles": progress.particles, "observation": observation,
                "collision_geometry": collision_geometry(),
                "gpu_step_timing": progress.gpu_step,
                "diagnostics": ui.diagnostics.snapshot(),
                "wall_frame_delta_ms": wall_frame_delta_ms,
                "clock_frame_delta_ms": clock_frame_delta_ms,
            }));
            run.awaiting = None;
            if run.receipts.len() < run.targets.len() {
                time.unpause()
            }
        } else if started.elapsed() > Duration::from_secs(60) {
            error.get_or_insert_with(|| format!("exact checkpoint {tick} timed out"));
        }
    }
    let probing = !run.targets.is_empty();
    let terminal = probing && run.receipts.len() == run.targets.len();
    if terminal
        && error.is_none()
        && run.capture_started.is_none()
        && ui.diagnostics.prepare_capture()
    {
        run.capture_started = Some(Instant::now());
        commands
            .spawn(Screenshot::primary_window())
            .observe(captured);
    }
    if let Some(Err(capture_error)) = &run.capture {
        error.get_or_insert_with(|| capture_error.clone());
    }
    if run
        .capture_started
        .is_some_and(|start| start.elapsed() > Duration::from_secs(30))
        && run.capture.is_none()
    {
        error.get_or_insert_with(|| "Bevy final framebuffer capture timed out".into());
    }
    if probing && run.started.elapsed() > Duration::from_secs(600) {
        error.get_or_insert_with(|| "Nexus planar run timed out".into());
    }
    if let Some(error) = &error
        && !*ui.error_logged
    {
        error!("{error}");
        *ui.error_logged = true;
    }
    let complete = terminal && matches!(run.capture, Some(Ok(_)));
    let failed = error.is_some();
    ui.diagnostics
        .update_phase(time.is_paused(), error.as_deref());
    if complete || failed {
        ui.diagnostics.restore_after_capture();
    }
    if !cfg!(target_arch = "wasm32") && !(probing && (complete || failed)) {
        return;
    }
    let report = json!({
        "example": run.name, "target_tick": run.targets.last(), "authored_tick": run.authored,
        "submitted_tick": progress.submitted_tick, "active_bodies": progress.active_bodies, "active_colliders": progress.active_colliders,
        "impulse_joints": progress.impulse_joints, "particles": progress.particles,
        "gpu_rigid_impulse_joints": progress.gpu_rigid_impulse_joints,
        "additions": progress.additions, "removals": progress.removals, "moved_slots": progress.moved_slots,
        "shared_device": progress.shared_device, "deterministic": progress.deterministic,
        "mapped_readback_bytes": progress.mapped_readback_bytes, "encode_submit_cpu_ms": progress.encode_submit_cpu_ms,
        "wall_frame_delta_ms": wall_frame_delta_ms,
        "clock_frame_delta_ms": clock_frame_delta_ms,
        "gpu_step_timing": progress.gpu_step,
        "diagnostics": ui.diagnostics.snapshot(),
        "interaction": interaction,
        "particle_tool_available": ui.settings.mpm.is_some(),
        "particle_tool": particle_tool,
        "observation": observation,
        "collision_geometry": collision_geometry(), "checkpoints": run.receipts, "complete": complete, "error": error,
        "capture": run.capture.as_ref().and_then(|result| result.as_ref().ok()),
    });
    #[cfg(target_arch = "wasm32")]
    STATUS.with_borrow_mut(|output| *output = report.to_string());
    if probing && (complete || failed) {
        run.done = true;
        #[cfg(not(target_arch = "wasm32"))]
        {
            println!("NEXUS_GALLERY_REPORT {report}");
            ui.exit.write(if failed {
                AppExit::error()
            } else {
                AppExit::Success
            });
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = &mut ui.exit;
}

fn captured(event: On<ScreenshotCaptured>, mut run: ResMut<Run>) {
    run.capture = Some((|| {
        let image = &event.image;
        let bytes = image.data.as_ref().ok_or("empty Bevy capture")?;
        let (pixels, remainder) = bytes.as_chunks::<4>();
        if pixels.len() < 2
            || !remainder.is_empty()
            || pixels[1..].iter().all(|pixel| pixel == &pixels[0])
        {
            return Err("invalid or single-color Bevy framebuffer capture".into());
        }
        #[cfg(not(target_arch = "wasm32"))]
        let png_bytes = option("screenshot")
            .map(|path| -> Result<u64, String> {
                image
                    .clone()
                    .try_into_dynamic()
                    .map_err(|error| error.to_string())?
                    .to_rgb8()
                    .save_with_format(&path, image::ImageFormat::Png)
                    .map_err(|error| error.to_string())?;
                std::fs::metadata(path)
                    .map(|info| info.len())
                    .map_err(|error| error.to_string())
            })
            .transpose()?;
        #[cfg(target_arch = "wasm32")]
        let png_bytes: Option<u64> = None;
        Ok(json!({
            "width": image.width(), "height": image.height(), "rgba_bytes": bytes.len(),
            "tick": run.targets.last(), "png_bytes": png_bytes, "hud_excluded": true,
        }))
    })());
}
