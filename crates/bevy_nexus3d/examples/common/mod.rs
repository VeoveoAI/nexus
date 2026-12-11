use std::time::Duration;

use bevy::{
    asset::AssetPlugin,
    ecs::entity::EntityHashMap,
    ecs::system::SystemParam,
    prelude::*,
    render::{
        RenderPlugin,
        error_handler::{RenderErrorHandler, RenderErrorPolicy},
        settings::RenderCreation,
        view::{
            DebandDither, Msaa, Tonemapping,
            screenshot::{Screenshot, ScreenshotCaptured},
        },
    },
};
use bevy_nexus_shared::{
    gallery::{
        ColoringStats, EnvironmentStats, GalleryDiagnostics, GalleryDiagnosticsPlugin, GrabStats,
        MultibodyContactStats, ObservationStats, PhysicsStats,
    },
    navigation::{
        GalleryGrabGesture, GalleryGrabProbe, GalleryNavigationPlugin, configure_gallery_clock,
        orbit_camera,
    },
};
use bevy_nexus3d::{
    FrictionModel, NexusEnvironment, NexusFixedInput, NexusInteractionPlugin, NexusInteractions,
    NexusPhysicsPlugin, NexusPhysicsSettings, NexusPhysicsStatus, nexus_wgpu_settings,
};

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

#[derive(Resource)]
pub(super) struct Example {
    name: &'static str,
    checkpoints: Vec<u64>,
    receipts: Vec<serde_json::Value>,
    authored_tick: u64,
    wait: Option<(u64, web_time::Instant)>,
    started: web_time::Instant,
    capture: Option<Result<serde_json::Value, String>>,
    capture_started: Option<web_time::Instant>,
    pub(super) error: Option<String>,
    finished: bool,
    pub(super) asset_loading: bool,
}

#[derive(Default, Resource)]
pub struct Inspect(pub Vec<Entity>, EntityHashMap<&'static str>);

impl Inspect {
    #[allow(dead_code)] // Some standalone examples do not name sampled bodies.
    pub fn name(&mut self, entity: Entity, name: &'static str) {
        self.0.push(entity);
        self.1.insert(entity, name);
    }
}

#[derive(Clone, Copy, Resource)]
pub(super) struct BatchSelection {
    pub count: u32,
    pub selected: NexusEnvironment,
    pub scoped_pick: bool,
}

impl BatchSelection {
    #[allow(dead_code)] // Only the batched scenes read these startup options.
    pub fn from_options(maximum: u32) -> Self {
        let count = option("environments").map_or(maximum, |value| {
            value
                .parse()
                .expect("environments expects a positive integer")
        });
        assert!(
            (1..=maximum).contains(&count),
            "use 1..={maximum} environments"
        );
        let selected = option("environment");
        let scoped_pick = selected.is_some();
        let selected = selected.map_or(0, |value| {
            value
                .parse()
                .expect("environment expects a zero-based index")
        });
        assert!(
            selected < count,
            "environment {selected} is outside the {count} environments"
        );
        Self {
            count,
            selected: NexusEnvironment(selected),
            scoped_pick,
        }
    }
}

#[allow(dead_code)] // Only the batched scene recipes attach environment membership.
pub(super) fn spawn_in(
    commands: &mut Commands,
    bundle: impl Bundle,
    environment: Option<NexusEnvironment>,
) -> Entity {
    match environment {
        Some(environment) => commands.spawn((bundle, environment)).id(),
        None => commands.spawn(bundle).id(),
    }
}

#[allow(dead_code)] // Robot-only binaries configure their asset source explicitly.
pub fn app(name: &'static str, settings: NexusPhysicsSettings) -> App {
    app_with_assets(name, settings, AssetPlugin::default())
}

pub(super) fn app_with_assets(
    name: &'static str,
    mut settings: NexusPhysicsSettings,
    assets: AssetPlugin,
) -> App {
    if let Some(mode) = option("deterministic") {
        settings.deterministic = mode.parse().expect("deterministic expects true or false");
    }
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(assets)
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

    let checkpoints = option("probe-ticks").map_or_else(Vec::new, |input| {
        let ticks: Vec<_> = input.split(',').map(positive).collect();
        assert!(
            ticks.is_sorted_by(|a, b| a < b),
            "checkpoint ticks must increase"
        );
        ticks
    });
    configure_gallery_clock(
        &mut app,
        checkpoints.is_empty(),
        option("fixed-per-frame").map(|value| positive(&value)),
    );
    app.insert_resource(Example {
        name,
        checkpoints,
        receipts: Vec::new(),
        authored_tick: 0,
        wait: None,
        started: web_time::Instant::now(),
        capture: None,
        capture_started: None,
        error: None,
        finished: false,
        asset_loading: false,
    });
    app
}

#[allow(dead_code)] // Only the spatial stress examples use this launch sequence.
pub fn apply_stress_viewer_friction(
    mut tick: Local<u64>,
    mut settings: ResMut<NexusPhysicsSettings>,
) {
    *tick += 1;
    if *tick == 2 {
        // The running direct stress viewer synchronizes this setting after its first step.
        settings.friction_model = FrictionModel::Simplified;
    }
}

pub fn option(name: &str) -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    return std::env::args()
        .skip_while(|argument| argument.strip_prefix("--") != Some(name))
        .nth(1);
    #[cfg(target_arch = "wasm32")]
    web_sys::UrlSearchParams::new_with_str(&web_sys::window()?.location().search().ok()?)
        .ok()?
        .get(name)
}

fn positive(value: &str) -> u64 {
    value
        .parse()
        .ok()
        .filter(|&number| number != 0)
        .expect("expected a positive integer")
}

pub fn camera(commands: &mut Commands, position: Vec3, target: Vec3, up: Vec3) {
    commands.spawn((
        Camera3d::default(),
        orbit_camera(position, target, up),
        Transform::from_translation(position).looking_at(target, up),
        Tonemapping::None,
        DebandDither::Disabled,
        Msaa::Off,
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 5_500.0,
            ..default()
        },
        Transform::from_translation(position).looking_at(Vec3::ZERO, up),
    ));
}

fn checkpoint(
    status: Res<NexusPhysicsStatus>,
    inspect: Res<Inspect>,
    mut example: ResMut<Example>,
    mut fixed: ResMut<Time<Fixed>>,
    mut time: ResMut<Time<Virtual>>,
) {
    example.authored_tick += 1;
    if example.checkpoints.get(example.receipts.len()) == Some(&example.authored_tick) {
        time.pause();
        let overstep = fixed.overstep();
        fixed.discard_overstep(overstep);
        match status.observe_at(example.authored_tick, &inspect.0) {
            Ok(()) => example.wait = Some((example.authored_tick, web_time::Instant::now())),
            Err(error) => example.error = Some(error.into()),
        }
    }
}

#[derive(SystemParam)]
struct ReportUi<'w, 's> {
    diagnostics: ResMut<'w, GalleryDiagnostics>,
    interactions: Option<Res<'w, NexusInteractions>>,
    settings: Res<'w, NexusPhysicsSettings>,
    fixed: Res<'w, Time<Fixed>>,
    batch: Option<Res<'w, BatchSelection>>,
    exit: MessageWriter<'w, AppExit>,
    last_error: Local<'s, Option<String>>,
}

fn report(
    mut commands: Commands,
    status: Res<NexusPhysicsStatus>,
    mut example: ResMut<Example>,
    mut time: ResMut<Time<Virtual>>,
    frame_time: Res<Time<Real>>,
    inspect: Res<Inspect>,
    mut ui: ReportUi,
) {
    let progress = status.progress();
    let selected_environment = ui.batch.as_ref().map(|batch| batch.selected.0);
    let collision_geometry = || {
        serde_json::json!({
            "packed_shapes": progress.collision_geometry.packed_shapes,
            "collider_references": progress.collision_geometry.collider_references,
            "vertex_elements": progress.collision_geometry.vertex_elements,
            "index_elements": progress.collision_geometry.index_elements,
        })
    };
    if let Some(error) = progress
        .error
        .as_ref()
        .filter(|error| Some(*error) != ui.last_error.as_ref())
    {
        error!("{error}");
        *ui.last_error = Some(error.clone());
    }
    if example.finished {
        return;
    }
    let now = web_time::Instant::now();
    let wall_frame_delta_ms = ui.diagnostics.latest_wall_ms();
    let clock_frame_delta_ms = frame_time.delta_secs_f64() * 1_000.0;
    let gpu_step = progress.gpu_step.map(|sample| serde_json::json!({
        "tick": sample.tick, "pass_count": sample.pass_count, "pass_capacity": sample.pass_capacity,
        "pass_sum_ms": sample.pass_sum_ms, "unavailable": sample.unavailable,
    }));
    let friction_model = progress.friction_model.map(|model| {
        if model == FrictionModel::Simplified {
            "simplified"
        } else {
            "coulomb"
        }
    });
    let observation = progress.latest_observation.as_ref().map(|sample| serde_json::json!({
        "tick": sample.tick,
        "poses": sample.poses.iter().map(|p| serde_json::json!({
            "entity": p.entity.to_bits().to_string(),
            "name": inspect.1.get(&p.entity), "environment": p.environment.0,
            "translation": p.translation.to_array(), "rotation": p.rotation.to_array(),
        })).collect::<Vec<_>>(),
        "missing": sample.missing.iter().map(|e| e.to_bits().to_string()).collect::<Vec<_>>(),
        "discarded": sample.discarded.iter().map(|e| e.to_bits().to_string()).collect::<Vec<_>>(),
        "readback_bytes": sample.readback_bytes,
        "collision_pairs": sample.last_collision_pairs,
        "peak_collision_pairs": sample.peak_collision_pairs,
        "collision_pair_capacity": sample.collision_pair_capacity,
        "first_invalid_tick": sample.first_invalid_tick,
        "invalid_reason": sample.invalid_reason,
        "multibody_contacts": sample.multibody_contacts,
        "batch_contacts": sample.batch_contacts,
        "body_origin_bounds": sample.body_bounds.map(|(min, max)| [min.to_array(), max.to_array()]),
        "particle_positions": if sample.measured_particles.is_empty() {
            sample.particle_positions.iter().map(|(slot, position)|
                serde_json::json!({"slot": slot, "translation": position.to_array()})).collect::<Vec<_>>()
        } else {
            sample.measured_particles.iter().map(|particle| serde_json::json!(particle)).collect()
        },
        "particle_regions": sample.particle_regions,
    }));
    let mut failure = progress.error.or_else(|| example.error.clone());
    let fixed_hz = 1.0 / ui.fixed.timestep().as_secs_f64();
    let observation_stats = progress
        .latest_observation
        .as_ref()
        .map(|sample| ObservationStats {
            tick: sample.tick,
            peak_pairs: sample.peak_collision_pairs,
            effective_pair_capacity: Some(sample.collision_pair_capacity),
            first_invalid_tick: sample.first_invalid_tick,
            readback_bytes: sample.readback_bytes,
            multibody_contacts: sample
                .multibody_contacts
                .map(|audit| MultibodyContactStats {
                    requested_capacity: ui.settings.multibody_contact_capacity,
                    effective_capacity: audit.capacity,
                    peak_demand: audit.peak_demand,
                    first_overflow_tick: audit.first_overflow_tick,
                }),
        });
    let interaction = ui.interactions.as_ref().map(|data| data.status());
    let particle_tool = ui
        .interactions
        .as_ref()
        .and_then(|data| data.particle_tool_status());
    ui.diagnostics.record(PhysicsStats {
        authored_tick: example.authored_tick,
        submitted_tick: progress.submitted_tick,
        fixed_hz,
        paused: time.is_paused(),
        shared_device: progress.shared_device && !example.asset_loading,
        error: failure.clone(),
        bodies: progress.active_bodies,
        environments: ui.batch.as_ref().map(|batch| EnvironmentStats {
            configured: batch.count,
            active: progress.environment_count,
            selected: batch.selected.0,
            scoped_pick: batch.scoped_pick,
            last_hit: interaction.and_then(|status| status.pick?.hit.map(|hit| hit.environment.0)),
            holding: interaction.and_then(|status| {
                let spring = status.spring?;
                spring
                    .released_tick
                    .is_none()
                    .then_some(spring.environment.0)
            }),
        }),
        colliders: progress.active_colliders,
        impulse_joints: progress.impulse_joints,
        articulated_joints: progress.multibody_joints,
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
    if let Some((tick, started)) = example.wait {
        if progress.submitted_tick > tick {
            failure.get_or_insert_with(|| format!("passed exact checkpoint tick {tick}"));
        } else if progress
            .latest_observation
            .as_ref()
            .is_some_and(|sample| sample.tick == tick && sample.invalid_reason.is_none())
            && example.receipts.len() < example.checkpoints.len()
        {
            example.receipts.push(serde_json::json!({
                "tick": tick, "active_bodies": progress.active_bodies, "active_colliders": progress.active_colliders,
                "additions": progress.additions, "removals": progress.removals,
                "environment_count": progress.environment_count, "selected_environment": selected_environment,
                "impulse_joints": progress.impulse_joints, "multibody_joints": progress.multibody_joints,
                "multibodies": progress.multibodies, "multibody_dofs": progress.multibody_dofs,
                "gpu_rigid_impulse_joints": progress.gpu_rigid_impulse_joints,
                "gpu_multibody_dof_slots_per_batch": progress.gpu_multibody_dof_slots_per_batch,
                "particles": progress.particles, "friction_model": friction_model,
                "wall_frame_delta_ms": wall_frame_delta_ms,
                "clock_frame_delta_ms": clock_frame_delta_ms,
                "gpu_step_timing": gpu_step,
                "diagnostics": ui.diagnostics.snapshot(),
                "observation": observation,
                "collision_geometry": collision_geometry(),
            }));
            example.wait = None;
            if example.receipts.len() < example.checkpoints.len() {
                time.unpause();
            }
        } else if started.elapsed() > Duration::from_secs(30) {
            failure.get_or_insert_with(|| format!("checkpoint tick {tick} observation timed out"));
        }
    }
    let probing = !example.checkpoints.is_empty();
    if probing && example.started.elapsed() > Duration::from_secs(600) {
        failure.get_or_insert_with(|| "gallery run timed out".into());
    }
    let terminal = probing && example.receipts.len() == example.checkpoints.len();
    if terminal
        && failure.is_none()
        && example.capture_started.is_none()
        && ui.diagnostics.prepare_capture()
    {
        example.capture_started = Some(now);
        commands
            .spawn(Screenshot::primary_window())
            .observe(screenshot_captured);
    }
    if let Some(Err(error)) = &example.capture {
        failure.get_or_insert_with(|| error.clone());
    }
    if example
        .capture_started
        .is_some_and(|start| start.elapsed() > Duration::from_secs(30))
        && example.capture.is_none()
    {
        failure.get_or_insert_with(|| "Bevy final framebuffer capture timed out".into());
    }
    let complete = terminal && matches!(example.capture, Some(Ok(_)));
    let failed = failure.is_some();
    ui.diagnostics
        .update_phase(time.is_paused(), failure.as_deref());
    if complete || failed {
        ui.diagnostics.restore_after_capture();
    }
    if !cfg!(target_arch = "wasm32") && !(probing && (complete || failed)) {
        return;
    }
    #[cfg(feature = "robots")]
    let robot_motors = Some([progress.robot_motor_targets, progress.robot_motor_uploads]);
    #[cfg(not(feature = "robots"))]
    let robot_motors = None::<[u64; 2]>;
    let report = serde_json::json!({
        "example": example.name, "target_tick": example.checkpoints.last(), "submitted_tick": progress.submitted_tick,
        "complete": complete, "authored_tick": example.authored_tick,
        "checkpoints": example.receipts, "capture": example.capture.as_ref().and_then(|c| c.as_ref().ok()),
        "active_bodies": progress.active_bodies, "active_colliders": progress.active_colliders, "additions": progress.additions,
        "environment_count": progress.environment_count, "selected_environment": selected_environment,
                "impulse_joints": progress.impulse_joints, "multibody_joints": progress.multibody_joints,
        "multibodies": progress.multibodies, "multibody_dofs": progress.multibody_dofs,
        "gpu_rigid_impulse_joints": progress.gpu_rigid_impulse_joints,
        "gpu_multibody_dof_slots_per_batch": progress.gpu_multibody_dof_slots_per_batch,
        "robot_motor_targets": robot_motors.map(|[targets, _]| targets),
        "robot_motor_uploads": robot_motors.map(|[_, uploads]| uploads),
        "particles": progress.particles,
        "removals": progress.removals, "moved_slots": progress.moved_slots,
        "shared_device": progress.shared_device, "ready": progress.ready && !example.asset_loading,
        "asset_loading": example.asset_loading, "error": failure,
        "deterministic": progress.deterministic, "friction_model": friction_model,
        "mapped_readback_bytes": progress.mapped_readback_bytes,
        "encode_submit_cpu_ms": progress.encode_submit_cpu_ms,
        "gpu_step_timing": gpu_step,
        "diagnostics": ui.diagnostics.snapshot(),
        "wall_frame_delta_ms": wall_frame_delta_ms,
        "clock_frame_delta_ms": clock_frame_delta_ms,
        "observation": observation,
        "collision_geometry": collision_geometry(),
        "interaction": interaction,
        "particle_tool_available": ui.settings.mpm.is_some(),
        "particle_tool": particle_tool,
    });
    #[cfg(target_arch = "wasm32")]
    STATUS.with_borrow_mut(|status| *status = report.to_string());
    if probing && (complete || failed) {
        example.finished = true;
        #[cfg(not(target_arch = "wasm32"))]
        println!("NEXUS_GALLERY_REPORT {report}");
        #[cfg(not(target_arch = "wasm32"))]
        ui.exit.write(if failed {
            AppExit::error()
        } else {
            AppExit::Success
        });
    }
    #[cfg(target_arch = "wasm32")]
    let _ = &mut ui.exit;
}

fn screenshot_captured(event: On<ScreenshotCaptured>, mut example: ResMut<Example>) {
    example.capture = Some((|| {
        let image = &event.image;
        let bytes = image
            .data
            .as_ref()
            .filter(|bytes| bytes.len() >= 8)
            .ok_or("empty Bevy framebuffer capture")?;
        let (pixels, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err("Bevy framebuffer capture is not 32-bit RGBA".into());
        }
        let multiple_colors = pixels[1..].iter().any(|pixel| pixel != &pixels[0]);
        if !multiple_colors {
            return Err("Bevy framebuffer capture has only one color".into());
        }
        #[cfg(not(target_arch = "wasm32"))]
        let png_bytes = option("screenshot")
            .map(|path| -> Result<u64, String> {
                image
                    .clone()
                    .try_into_dynamic()
                    .map_err(|err| err.to_string())?
                    .to_rgb8()
                    .save_with_format(&path, image::ImageFormat::Png)
                    .map_err(|err| err.to_string())?;
                std::fs::metadata(path)
                    .map(|info| info.len())
                    .map_err(|err| err.to_string())
            })
            .transpose()?;
        #[cfg(target_arch = "wasm32")]
        let png_bytes: Option<u64> = None;
        Ok(serde_json::json!({
            "tick": example.checkpoints.last(),
            "width": image.width(), "height": image.height(), "rgba_bytes": bytes.len(),
            "png_bytes": png_bytes, "hud_excluded": true,
        }))
    })());
}
