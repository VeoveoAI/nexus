//! Shared diagnostics for the finite and interactive gallery apps.

use std::{
    collections::VecDeque,
    fmt::Write,
    sync::{Arc, Mutex},
};

use bevy::{
    app::MainScheduleOrder,
    diagnostic::{DiagnosticsStore, EntityCountDiagnosticsPlugin},
    ecs::schedule::ScheduleLabel,
    picking::Pickable,
    prelude::*,
    render::{Render, RenderApp, RenderSystems, renderer::RenderAdapterInfo},
    ui::UiSystems,
};
use serde::Serialize;
use web_time::Instant;

use crate::{interaction::PickOutcome, timing::NexusGpuStepTiming};

#[derive(Default, Serialize)]
pub struct PhysicsStats {
    pub authored_tick: u64,
    pub submitted_tick: u64,
    pub fixed_hz: f64,
    pub paused: bool,
    pub shared_device: bool,
    pub error: Option<String>,
    pub bodies: usize,
    pub colliders: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environments: Option<EnvironmentStats>,
    pub impulse_joints: usize,
    pub articulated_joints: usize,
    pub particles: usize,
    pub rigid_solver_substeps: u32,
    pub mpm_solver_substeps: Option<u32>,
    pub body_reservation: u32,
    pub configured_pair_capacity: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coloring: Option<ColoringStats>,
    pub particle_reservation: Option<u32>,
    pub last_cpu_step_ms: Option<f64>,
    pub encode_submit_cpu_total_ms: Option<f64>,
    pub gpu_solver_sample: Option<NexusGpuStepTiming>,
    pub mapped_readback_bytes: u64,
    pub observation: Option<ObservationStats>,
    pub grab: Option<GrabStats>,
}

#[derive(Serialize)]
pub struct EnvironmentStats {
    pub configured: u32,
    pub active: u32,
    pub selected: u32,
    pub scoped_pick: bool,
    pub last_hit: Option<u32>,
    pub holding: Option<u32>,
}

#[derive(Serialize)]
pub struct GrabStats {
    pub requests: u64,
    pub completed: u64,
    pub readback_bytes: u64,
    pub outcome: Option<PickOutcome>,
    pub holding_body: bool,
    pub particle_tool_available: bool,
    pub pushing_particles: bool,
}

#[derive(Serialize)]
pub struct ColoringStats {
    pub color_reservation: u32,
    pub round_floor: Option<u32>,
    pub scheduled_round_budget: u32,
}

#[derive(Serialize)]
pub struct ObservationStats {
    pub tick: u64,
    pub peak_pairs: u32,
    pub effective_pair_capacity: Option<u32>,
    pub first_invalid_tick: Option<u64>,
    pub readback_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub multibody_contacts: Option<MultibodyContactStats>,
}

#[derive(Serialize)]
pub struct MultibodyContactStats {
    pub requested_capacity: u32,
    pub effective_capacity: u32,
    pub peak_demand: u32,
    pub first_overflow_tick: Option<u64>,
}

#[derive(Serialize)]
struct DeviceStats {
    adapter: Option<String>,
    wgpu_backend: String,
    device_type: String,
}

#[derive(Default, Serialize)]
struct FrameStats {
    main_frames: u64,
    latest_wall_ms: Option<f64>,
    mean_wall_ms: Option<f64>,
    wall_fps: Option<f64>,
    fixed_update_iterations: u32,
    entity_count: Option<f64>,
    previous_update_wall_ms: Option<f64>,
    render: RenderStats,
}

#[derive(Clone, Copy, Default, Serialize)]
struct RenderStats {
    completed_frames: u64,
    extract_commands_to_post_cleanup_wall_ms: Option<f64>,
}

#[derive(Default, Serialize)]
pub struct Snapshot {
    bevy: FrameStats,
    device: Option<DeviceStats>,
    physics: PhysicsStats,
    fixed_input_backlog_ticks: u64,
    observation_age_ticks: Option<u64>,
    hud_text: String,
}

impl Snapshot {
    fn text(&self, detail: bool) -> String {
        let frame = &self.bevy;
        let physics = &self.physics;
        let rate = match (frame.wall_fps, frame.mean_wall_ms) {
            (Some(fps), Some(ms)) => format!("{fps:.1} FPS | {ms:.2} ms/frame"),
            _ => "Wall frame timing warming up".into(),
        };
        let execution = if physics.error.is_some() {
            "Physics failed"
        } else if physics.shared_device && physics.observation.is_some() {
            "Shared GPU"
        } else if physics.shared_device && physics.submitted_tick > 0 {
            "Shared GPU | awaiting observation"
        } else if physics.shared_device {
            "Shared device ready"
        } else {
            "Initializing physics"
        };
        let device = self.device.as_ref().map_or_else(
            || "Adapter pending".into(),
            |device| match &device.adapter {
                Some(name) => format!("{} | {name} ({})", device.wgpu_backend, device.device_type),
                None => format!(
                    "{} | {} | name unavailable",
                    device.wgpu_backend, device.device_type
                ),
            },
        );
        let cpu = ms(physics.last_cpu_step_ms);
        let gpu = match physics.gpu_solver_sample {
            Some(sample) => match (sample.pass_sum_ms, sample.tick) {
                (Some(sum), Some(tick)) => format!("{sum:.2} ms @ tick {tick}"),
                _ => sample.unavailable.unwrap_or("unavailable").into(),
            },
            None if physics.error.is_some() => "unavailable after failure".into(),
            None => "awaiting sampled tick".into(),
        };
        let paused = if physics.paused { " | paused" } else { "" };
        let joint_count = physics.impulse_joints + physics.articulated_joints;
        let update = ms(frame.previous_update_wall_ms);
        let render = ms(frame.render.extract_commands_to_post_cleanup_wall_ms);
        let tick = physics.submitted_tick;
        let mut text = format!(
            "{rate}\n{execution} | {device}\nTick {tick} | {:.0} Hz fixed{paused}\nBodies {} | colliders {}\nJoints {joint_count} | particles {}\nNexus CPU step {cpu} | GPU {gpu}\nBevy Update {update} | Render {render}\nH HUD | D details | Space pause | N step",
            physics.fixed_hz, physics.bodies, physics.colliders, physics.particles,
        );
        if let Some(environments) = &physics.environments {
            let picking = if environments.scoped_pick {
                "selected only"
            } else {
                "all"
            };
            let _ = write!(
                text,
                "\nEnvs {}/{} | inspect #{} | grab {picking}",
                environments.active, environments.configured, environments.selected
            );
            if let Some(index) = environments.holding {
                let _ = write!(text, "\nHolding body in env #{index}");
            } else if let Some(index) = environments.last_hit {
                let _ = write!(text, "\nLast hit env #{index}");
            }
        }
        if let Some(grab) = &physics.grab {
            let action = if grab.requests > grab.completed {
                "picking"
            } else if grab.holding_body {
                "holding body"
            } else if grab.pushing_particles {
                "pushing particles"
            } else if grab.particle_tool_available {
                "particle tool"
            } else {
                "grab body"
            };
            let _ = write!(text, "\nShift+left drag | {action}");
            if detail && grab.requests > 0 {
                let _ = write!(
                    text,
                    " | picks {} | mapped {} B",
                    grab.completed, grab.readback_bytes
                );
            }
        }
        if detail {
            let entities = frame
                .entity_count
                .map_or_else(|| "pending".into(), |count| format!("{count:.0}"));
            let age = self
                .observation_age_ticks
                .map_or_else(|| "pending".into(), |ticks| ticks.to_string());
            let _ = write!(
                text,
                "\nBevy frames {} | render frames {} | entities {entities}\nFixedUpdate {} | FixedPostUpdate backlog {} ticks\nObservation age {age} ticks | mapped {} B",
                frame.main_frames,
                frame.render.completed_frames,
                frame.fixed_update_iterations,
                self.fixed_input_backlog_ticks,
                physics.mapped_readback_bytes,
            );
            let _ = write!(
                text,
                "\nNexus CPU step total {}",
                ms(physics.encode_submit_cpu_total_ms)
            );
            let _ = write!(
                text,
                "\nReserved {} bodies | configured {} pairs",
                physics.body_reservation, physics.configured_pair_capacity
            );
            if let Some(particles) = physics.particle_reservation {
                let _ = write!(text, " | {particles} particles");
            }
            let _ = write!(
                text,
                "\nRigid solver substeps {}",
                physics.rigid_solver_substeps
            );
            if let Some(substeps) = physics.mpm_solver_substeps {
                let _ = write!(text, " | MPM substeps {substeps}");
            }
            if let Some(coloring) = &physics.coloring {
                let _ = write!(
                    text,
                    "\nContact colors reserved {} | round budget {}",
                    coloring.color_reservation, coloring.scheduled_round_budget
                );
            }
            if let Some(observation) = &physics.observation {
                let capacity = observation
                    .effective_pair_capacity
                    .map_or_else(|| String::from(""), |capacity| format!("/{capacity}"));
                let health = observation
                    .first_invalid_tick
                    .map_or_else(|| "healthy".into(), |tick| format!("invalid at {tick}"));
                let _ = write!(
                    text,
                    "\nSample {} | peak pairs {}{capacity} | {health}",
                    observation.tick, observation.peak_pairs
                );
                if let Some(slots) = &observation.multibody_contacts {
                    let _ = write!(
                        text,
                        "\nMultibody slots | peak {}/{} | requested {}",
                        slots.peak_demand, slots.effective_capacity, slots.requested_capacity
                    );
                    if let Some(tick) = slots.first_overflow_tick {
                        let _ = write!(text, "\nFirst multibody overflow at tick {tick}");
                    }
                }
            }
            if let Some(timing) = physics
                .gpu_solver_sample
                .filter(|sample| sample.tick.is_some())
            {
                let _ = write!(
                    text,
                    "\nTimed solver passes {} / {}",
                    timing.pass_count, timing.pass_capacity
                );
            }
            if let Some(error) = &physics.error {
                let _ = write!(text, "\n{error}");
            }
        }
        text
    }
}

fn ms(value: Option<f64>) -> String {
    value.map_or_else(|| "pending".into(), |value| format!("{value:.2} ms"))
}

#[derive(Default)]
struct WallWindow {
    intervals: VecDeque<f64>,
    sum_ms: f64,
}

impl WallWindow {
    fn add(&mut self, milliseconds: f64) -> Option<f64> {
        if milliseconds > 0.0 && milliseconds.is_finite() {
            self.intervals.push_back(milliseconds);
            self.sum_ms += milliseconds;
            // Keep up to one actual second and cap storage at high update rates.
            while self.intervals.len() > 120 || (self.sum_ms > 1000.0 && self.intervals.len() > 2) {
                self.sum_ms -= self.intervals.pop_front().expect("nonempty frame window");
            }
        }
        (self.intervals.len() >= 2).then(|| self.sum_ms / self.intervals.len() as f64)
    }
}

#[derive(Default, Resource)]
pub struct GalleryDiagnostics {
    snapshot: Snapshot,
    intervals: WallWindow,
    last_wall_frame: Option<Instant>,
    update_started: Option<Instant>,
    previous_update_ms: Option<f64>,
    last_text_update: Option<Instant>,
    text: String,
    hidden: bool,
    detail: bool,
    hidden_for_capture: bool,
}

impl GalleryDiagnostics {
    pub fn record(&mut self, physics: PhysicsStats) {
        self.snapshot.fixed_input_backlog_ticks =
            physics.authored_tick.saturating_sub(physics.submitted_tick);
        self.snapshot.observation_age_ticks = physics
            .observation
            .as_ref()
            .map(|observation| physics.submitted_tick.saturating_sub(observation.tick));
        let changed = self.snapshot.physics.error != physics.error
            || self.snapshot.physics.paused != physics.paused;
        self.snapshot.physics = physics;
        if changed {
            self.last_text_update = None;
        }
        self.refresh_text();
    }

    pub fn update_phase(&mut self, paused: bool, error: Option<&str>) {
        if self.snapshot.physics.paused != paused || self.snapshot.physics.error.as_deref() != error
        {
            self.snapshot.physics.paused = paused;
            self.snapshot.physics.error = error.map(str::to_owned);
            self.last_text_update = None;
            self.refresh_text();
        }
    }

    fn refresh_text(&mut self) {
        let now = Instant::now();
        if self
            .last_text_update
            .is_none_or(|last| now.duration_since(last).as_millis() >= 250)
        {
            self.last_text_update = Some(now);
            self.snapshot.hud_text = self.snapshot.text(true);
            self.text = if self.detail {
                self.snapshot.hud_text.clone()
            } else {
                self.snapshot.text(false)
            };
        }
    }

    pub fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    pub fn latest_wall_ms(&self) -> Option<f64> {
        self.snapshot.bevy.latest_wall_ms
    }

    /// Let one complete main/render frame omit the HUD before capture.
    pub fn prepare_capture(&mut self) -> bool {
        std::mem::replace(&mut self.hidden_for_capture, true)
    }

    pub fn restore_after_capture(&mut self) {
        self.hidden_for_capture = false;
    }
}

#[derive(Clone, Default, Resource)]
struct RenderClock {
    started: Option<Instant>,
    latest: Arc<Mutex<RenderStats>>,
}

fn begin_render(mut clock: ResMut<RenderClock>) {
    clock.started = Some(Instant::now());
}

fn end_render(mut clock: ResMut<RenderClock>) {
    if let Some(start) = clock.started.take() {
        let mut metrics = clock.latest.lock().expect("gallery render diagnostics");
        metrics.completed_frames += 1;
        metrics.extract_commands_to_post_cleanup_wall_ms = Some(elapsed_ms(start));
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, ScheduleLabel)]
struct BeginUpdate;
#[derive(Clone, Debug, Eq, Hash, PartialEq, ScheduleLabel)]
struct EndUpdate;

fn begin_update(mut diagnostics: ResMut<GalleryDiagnostics>) {
    diagnostics.update_started = Some(Instant::now());
}

fn end_update(mut diagnostics: ResMut<GalleryDiagnostics>) {
    diagnostics.previous_update_ms = diagnostics.update_started.take().map(elapsed_ms);
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

pub struct GalleryDiagnosticsPlugin;

impl Plugin for GalleryDiagnosticsPlugin {
    fn build(&self, app: &mut App) {
        let render_clock = RenderClock::default();
        app.init_resource::<GalleryDiagnostics>()
            .insert_resource(render_clock.clone())
            .add_plugins(EntityCountDiagnosticsPlugin::new(1))
            .add_systems(Startup, spawn_hud)
            .add_systems(PreUpdate, measure_frame)
            .add_systems(FixedUpdate, count_fixed_update)
            .add_systems(BeginUpdate, begin_update)
            .add_systems(Update, toggle)
            .add_systems(EndUpdate, end_update)
            .add_systems(PostUpdate, paint.before(UiSystems::Prepare));
        let mut order = app.world_mut().resource_mut::<MainScheduleOrder>();
        order.insert_before(Update, BeginUpdate);
        order.insert_after(Update, EndUpdate);
        app.sub_app_mut(RenderApp)
            .insert_resource(render_clock)
            .add_systems(
                Render,
                (
                    begin_render.before(RenderSystems::ExtractCommands),
                    end_render.after(RenderSystems::PostCleanup),
                ),
            );
    }
}

fn measure_frame(
    mut diagnostics: ResMut<GalleryDiagnostics>,
    clock: Res<RenderClock>,
    entities: Res<DiagnosticsStore>,
    adapter: Option<Res<RenderAdapterInfo>>,
) {
    let diagnostics = &mut *diagnostics;
    let now = Instant::now();
    let frame = &mut diagnostics.snapshot.bevy;
    frame.latest_wall_ms = diagnostics
        .last_wall_frame
        .replace(now)
        .map(|previous| now.duration_since(previous).as_secs_f64() * 1_000.0);
    if let Some(latest) = frame.latest_wall_ms {
        frame.mean_wall_ms = diagnostics.intervals.add(latest);
        frame.wall_fps = frame.mean_wall_ms.map(|mean| 1_000.0 / mean);
    }
    frame.main_frames += 1;
    frame.fixed_update_iterations = 0;
    frame.previous_update_wall_ms = diagnostics.previous_update_ms;
    frame.render = *clock.latest.lock().expect("gallery render diagnostics");
    frame.entity_count = entities
        .get(&EntityCountDiagnosticsPlugin::ENTITY_COUNT)
        .and_then(|diagnostic| diagnostic.value());
    if let Some(adapter) =
        adapter.filter(|adapter| adapter.is_changed() || diagnostics.snapshot.device.is_none())
    {
        diagnostics.snapshot.device = Some(DeviceStats {
            adapter: (!adapter.name.is_empty()).then(|| adapter.name.clone()),
            wgpu_backend: format!("{:?}", adapter.backend),
            device_type: format!("{:?}", adapter.device_type),
        });
    }
}

fn count_fixed_update(mut diagnostics: ResMut<GalleryDiagnostics>) {
    diagnostics.snapshot.bevy.fixed_update_iterations += 1;
}

fn toggle(keys: Res<ButtonInput<KeyCode>>, mut diagnostics: ResMut<GalleryDiagnostics>) {
    if keys.just_pressed(KeyCode::KeyH) {
        diagnostics.hidden = !diagnostics.hidden;
    }
    if keys.just_pressed(KeyCode::KeyD) {
        diagnostics.detail = !diagnostics.detail;
        diagnostics.last_text_update = None;
    }
}

#[derive(Component)]
struct Hud;

#[derive(Component)]
struct HudText;

fn spawn_hud(mut commands: Commands) {
    commands
        .spawn((
            Hud,
            Node {
                position_type: PositionType::Absolute,
                top: px(10),
                left: px(10),
                width: px(460),
                max_width: percent(94),
                max_height: percent(96),
                padding: UiRect::axes(px(12), px(8)),
                overflow: Overflow::clip(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.025, 0.055, 0.09, 0.90)),
            GlobalZIndex(10),
            Pickable::IGNORE,
        ))
        .with_child((
            HudText,
            Pickable::IGNORE,
            Text::new("Initializing diagnostics"),
            TextFont {
                font_size: FontSize::Px(13.0),
                ..default()
            },
            TextColor(Color::srgb(0.88, 0.95, 1.0)),
        ));
}

fn paint(
    mut diagnostics: ResMut<GalleryDiagnostics>,
    mut widget: Single<&mut Node, With<Hud>>,
    mut text: Single<&mut Text, With<HudText>>,
) {
    let display = if diagnostics.hidden || diagnostics.hidden_for_capture {
        Display::None
    } else {
        Display::Flex
    };
    if widget.display != display {
        widget.display = display;
    }
    diagnostics.refresh_text();
    if widget.display != Display::None && text.0 != diagnostics.text {
        text.0.clone_from(&diagnostics.text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_average_warms_up_and_drops_old_intervals() {
        let mut window = WallWindow::default();
        assert_eq!(window.add(0.0), None);
        assert_eq!(window.add(20.0), None);
        assert_eq!(window.add(30.0), Some(25.0));
        assert_eq!(window.add(990.0), Some(510.0));
    }

    #[test]
    fn capture_keeps_the_manual_visibility_preference() {
        let mut diagnostics = GalleryDiagnostics {
            hidden: true,
            ..default()
        };
        assert!(!diagnostics.prepare_capture());
        assert!(diagnostics.prepare_capture());
        diagnostics.restore_after_capture();
        assert!(diagnostics.hidden);
        assert!(!diagnostics.hidden_for_capture);
    }
}
