use std::{cell::RefCell, collections::VecDeque};

use bevy::{
    core_pipeline::tonemapping::Tonemapping,
    prelude::*,
    render::{RenderPlugin, settings::RenderCreation, view::Msaa},
    window::{PrimaryWindow, WindowPlugin},
};
use bevy_nexus3d::{
    NexusBox, NexusController, NexusHinge, NexusPlugin, NexusScene, Phase, Status, Topology,
    nexus_wgpu_settings,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
#[path = "reference/capture.rs"]
mod capture;
#[cfg(not(target_arch = "wasm32"))]
#[path = "reference/probe.rs"]
mod probe;

const JOINTED: &str = "jointed-stack";
const JOINTED_SELECTION: &[u32] = &[1, 64, 66];
const RESERVED: &str = "reserved-slots";
const INSERTED: u32 = 100;

thread_local! {
    static COMMANDS: RefCell<VecDeque<String>> = const { RefCell::new(VecDeque::new()) };
    static STATUS: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Queues a reference application command for the next Bevy update.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn command(action: &str) -> bool {
    if !matches!(
        action,
        "play"
            | "pause"
            | "step"
            | "reset"
            | "jointed-stack"
            | "reserved-slots"
            | "append"
            | "remove"
            | "replace"
            | "unsupported-insert"
    ) && !action.starts_with("observe:")
    {
        return false;
    }
    COMMANDS.with_borrow_mut(|commands| {
        if commands.len() >= 8 {
            return false;
        }
        commands.push_back(action.into());
        true
    })
}

/// JSON snapshot of measurements produced by the live application.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn status_json() -> String {
    STATUS.with_borrow(Clone::clone)
}

#[derive(Resource)]
struct Reference {
    scenario: &'static str,
    probe: bool,
    stage: u8,
    notice: String,
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    let args: Vec<_> = std::env::args().collect();
    #[cfg(target_arch = "wasm32")]
    let args: Vec<String> = Vec::new();
    let scenario = if args.iter().any(|arg| arg == RESERVED) {
        RESERVED
    } else {
        JOINTED
    };
    let probe = args.iter().any(|arg| arg == "--probe");
    let mut app = App::new();
    app.insert_resource(Reference {
        scenario,
        probe,
        stage: 0,
        notice: String::new(),
    })
    .insert_resource(ClearColor(Color::srgb(0.023, 0.039, 0.066)))
    .add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Nexus / Bevy   ·   Space Play/Pause   N Step   R Reset".into(),
                    resolution: (1120, 700).into(),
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
    .add_plugins(NexusPlugin)
    .add_systems(Startup, setup)
    .add_systems(Update, (controls, report).chain());
    #[cfg(not(target_arch = "wasm32"))]
    if probe {
        app.init_resource::<probe::Probe>();
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(index) = args.iter().position(|arg| arg == "--screenshot") {
        let Some(path) = args
            .get(index + 1)
            .filter(|path| probe && !path.starts_with('-'))
        else {
            eprintln!("--screenshot requires --probe and a PNG output path");
            std::process::exit(2);
        };
        app.insert_resource(capture::Capture::new(path.into()))
            .add_systems(Update, capture::request.after(controls).before(report));
    }
    let exit = app.run();
    #[cfg(not(target_arch = "wasm32"))]
    if !matches!(exit, AppExit::Success) {
        std::process::exit(1);
    }
    #[cfg(target_arch = "wasm32")]
    let _ = exit;
}

fn setup(mut commands: Commands, reference: Res<Reference>, controller: Res<NexusController>) {
    commands.spawn((
        Camera3d::default(),
        Msaa::Off,
        Tonemapping::None,
        Transform::from_xyz(9.1, 7.2, 12.2).looking_at(Vec3::new(0.0, 1.3, -0.1), Vec3::Y),
    ));
    author(reference.scenario, &mut commands, &controller);
}

fn author(scenario: &str, commands: &mut Commands, controller: &NexusController) {
    commands.spawn(NexusBox::new(
        0,
        true,
        Vec3::new(0.0, -0.18, 0.0),
        Vec3::new(18.0, 0.36, 14.0),
        [0.042, 0.077, 0.11, 1.0],
    ));
    let (topology, hinges, selection): (_, _, &[u32]) = if scenario == JOINTED {
        for y in 0..4u32 {
            for z in 0..4u32 {
                for x in 0..4u32 {
                    let id = y * 16 + z * 4 + x + 1;
                    let color = [
                        [0.052, 0.39, 0.58, 1.0],
                        [0.095, 0.55, 0.57, 1.0],
                        [0.15, 0.36, 0.68, 1.0],
                        [0.33, 0.24, 0.66, 1.0],
                    ][y as usize];
                    commands.spawn(NexusBox::new(
                        id,
                        false,
                        Vec3::new(
                            -3.4 + x as f32 * 0.81,
                            1.05 + y as f32 * 0.70,
                            -1.6 + z as f32 * 0.81,
                        ),
                        Vec3::splat(0.64),
                        color,
                    ));
                }
            }
        }
        commands.spawn(NexusBox::new(
            65,
            true,
            Vec3::new(3.05, 2.30, -0.55),
            Vec3::new(0.40, 0.40, 0.55),
            [0.44, 0.36, 0.24, 1.0],
        ));
        let mut arm = NexusBox::new(
            66,
            false,
            Vec3::new(3.85, 2.30, 0.0),
            Vec3::new(1.60, 0.26, 0.31),
            [0.95, 0.49, 0.075, 1.0],
        );
        arm.visual_offset = Vec3::new(0.11, 0.08, 0.16);
        arm.visual_rotation = Quat::from_rotation_y(0.22);
        commands.spawn(arm);
        let hinge = NexusHinge {
            body_a: 65,
            body_b: 66,
            axis: Vec3::Z,
            anchor_a: Vec3::new(0.0, 0.0, 0.55),
            anchor_b: Vec3::new(-0.80, 0.0, 0.0),
            target_velocity: 2.8,
            damping: 18.0,
            max_force: 100.0,
        };
        (Topology::Jointed, vec![hinge], JOINTED_SELECTION)
    } else {
        for index in 0..7u32 {
            commands.spawn(NexusBox::new(
                index + 1,
                false,
                Vec3::new(
                    -3.0 + (index % 4) as f32 * 1.12,
                    1.8 + (index / 4) as f32 * 0.90,
                    if index == 6 { 1.25 } else { 0.0 },
                ),
                Vec3::splat(0.74),
                [0.09, 0.56, 0.45, 1.0],
            ));
        }
        (Topology::Reserved { slots: 12 }, Vec::new(), &[2, 7])
    };
    commands.insert_resource(NexusScene {
        name: scenario.into(),
        topology,
        hinges,
        tick_limit: 600,
    });
    controller
        .observe(selection)
        .expect("valid reference selection");
}

fn controls(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    controller: Res<NexusController>,
    mut reference: ResMut<Reference>,
    bodies: Query<(Entity, &NexusBox)>,
    #[cfg(not(target_arch = "wasm32"))] native_probe: Option<ResMut<probe::Probe>>,
) {
    let status = controller.status();
    #[cfg(not(target_arch = "wasm32"))]
    if reference.scenario == JOINTED
        && let Some(mut probe) = native_probe
    {
        probe.inspect_hinge(&status, &controller);
    }
    let mut actions = COMMANDS.with_borrow_mut(std::mem::take);
    for (key, action) in [
        (
            KeyCode::Space,
            if status.phase == Phase::Running {
                "pause"
            } else {
                "play"
            },
        ),
        (KeyCode::KeyN, "step"),
        (KeyCode::KeyR, "reset"),
        (KeyCode::Digit1, JOINTED),
        (KeyCode::Digit2, RESERVED),
        (KeyCode::KeyI, "append"),
        (KeyCode::KeyD, "remove"),
        (KeyCode::KeyU, "replace"),
    ] {
        if keys.just_pressed(key) {
            actions.push_back(action.into());
        }
    }
    if reference.probe {
        match (reference.stage, status.observed_tick) {
            (0, Some(0)) => {
                actions.push_back("step".into());
                reference.stage = 1;
            }
            (1, Some(1)) if reference.scenario == RESERVED => {
                actions.push_back("append".into());
                reference.stage = 2;
            }
            (1, Some(1)) => {
                actions.push_back("play".into());
                reference.stage = 5;
            }
            (2, _) if status.added_bodies == 1 => {
                controller
                    .observe(&[2, 7, INSERTED])
                    .expect("reserved probe selection");
                actions.push_back("remove".into());
                reference.stage = 3;
            }
            (3, _) if status.removed_bodies == 1 => {
                actions.push_back("replace".into());
                reference.stage = 4;
            }
            (4, _) if status.removed_bodies == 2 && status.added_bodies == 2 => {
                actions.push_back("play".into());
                reference.stage = 5;
            }
            _ => {}
        }
    }
    for action in actions {
        reference.notice.clear();
        match action.as_str() {
            "play" => {
                controller.play();
            }
            "pause" => controller.pause(),
            "step" => {
                controller.step();
            }
            "reset" | JOINTED | RESERVED => {
                reference.scenario = match action.as_str() {
                    JOINTED => JOINTED,
                    RESERVED => RESERVED,
                    _ => reference.scenario,
                };
                for (entity, _) in &bodies {
                    commands.entity(entity).despawn();
                }
                controller.reset();
                author(reference.scenario, &mut commands, &controller);
            }
            "append" | "unsupported-insert" => {
                if !bodies.iter().any(|(_, body)| body.id == INSERTED) {
                    commands.spawn(NexusBox::new(
                        INSERTED,
                        false,
                        Vec3::new(1.5, 3.0, 1.25),
                        Vec3::splat(0.8),
                        [0.96, 0.48, 0.09, 1.0],
                    ));
                }
            }
            "remove" => {
                if let Some((entity, _)) = bodies.iter().find(|(_, body)| body.id == 1) {
                    commands.entity(entity).despawn();
                }
            }
            "replace" => {
                if let Some((entity, body)) = bodies.iter().find(|(_, body)| body.id == INSERTED) {
                    let mut replacement = body.clone();
                    replacement.translation += Vec3::new(0.25, 1.0, 0.0);
                    replacement.color = [0.90, 0.24, 0.12, 1.0];
                    commands.entity(entity).despawn();
                    commands.spawn(replacement);
                }
            }
            action => {
                let id = action
                    .strip_prefix("observe:")
                    .and_then(|text| text.parse::<u32>().ok());
                if let Some(id) = id.filter(|id| bodies.iter().any(|(_, body)| body.id == *id)) {
                    controller.observe(&[id]).expect("one valid body selection");
                } else {
                    reference.notice = "Choose an existing body ID.".into();
                }
            }
        }
    }
}

#[derive(serde::Serialize)]
struct CaptureEvidence {
    generation: u64,
    tick: u32,
    path: String,
    width: u32,
    height: u32,
    bytes: u64,
}

#[derive(serde::Serialize)]
struct Report<'a> {
    nexus: &'static str,
    bevy: &'static str,
    tick_seconds: f64,
    shared_device: bool,
    notice: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    screenshot: Option<&'a CaptureEvidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    screenshot_error: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    probe_error: Option<&'a str>,
    #[serde(flatten)]
    status: &'a Status,
}

fn report(
    controller: Res<NexusController>,
    reference: Res<Reference>,
    mut window: Query<&mut Window, With<PrimaryWindow>>,
    mut exit: MessageWriter<AppExit>,
    #[cfg(not(target_arch = "wasm32"))] capture: Option<Res<capture::Capture>>,
    #[cfg(not(target_arch = "wasm32"))] native_probe: Option<ResMut<probe::Probe>>,
) {
    let status = controller.status();
    #[cfg(not(target_arch = "wasm32"))]
    let capture_result = capture.as_ref().and_then(|capture| capture.result());
    #[cfg(target_arch = "wasm32")]
    let capture_result: Option<&Result<CaptureEvidence, String>> = None;
    #[cfg(not(target_arch = "wasm32"))]
    let probe_outcome = native_probe.and_then(|mut probe| {
        probe.record_progress(&status, capture.as_ref().map(|capture| capture.progress()));
        probe.finish(
            &status,
            capture.is_some() && capture_result.is_none(),
            web_time::Instant::now(),
        )
    });
    #[cfg(target_arch = "wasm32")]
    let probe_outcome: Option<Result<(), String>> = None;
    let screenshot_error =
        capture_result.and_then(|result| result.as_ref().err().map(String::as_str));
    let probe_error = probe_outcome
        .as_ref()
        .and_then(|result| result.as_ref().err().map(String::as_str));
    let report = Report {
        nexus: env!("CARGO_PKG_VERSION"),
        bevy: "0.20.1",
        tick_seconds: 1.0 / 60.0,
        shared_device: status
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.same_device_handle && gpu.same_queue_handle),
        notice: &reference.notice,
        screenshot: capture_result.and_then(|result| result.as_ref().ok()),
        screenshot_error,
        probe_error,
        status: &status,
    };
    let json = serde_json::to_string(&report).expect("serializable diagnostics");
    STATUS.with_borrow_mut(|slot| *slot = json.clone());
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(mut window) = window.single_mut() {
        window.title = format!(
            "Nexus / Bevy  ·  {}  ·  {:?} {} / 600  ·  Space Play/Pause   N Step   R Reset   [1/2] Scene{}",
            reference.scenario,
            status.phase,
            status.submitted_tick,
            if reference.scenario == RESERVED {
                "   I Add   D Remove   U Replace"
            } else {
                ""
            }
        );
    }
    #[cfg(target_arch = "wasm32")]
    let _ = &mut window;
    if let Some(outcome) = probe_outcome {
        println!("NEXUS_BEVY_REPORT {json}");
        exit.write(
            if status.phase == Phase::Error || screenshot_error.is_some() || outcome.is_err() {
                AppExit::error()
            } else {
                AppExit::Success
            },
        );
    }
}
