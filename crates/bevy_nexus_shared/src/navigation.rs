use std::time::Duration;

use bevy::{
    ecs::system::SystemParam, input::InputSystems, prelude::*, time::TimeUpdateStrategy,
    window::PrimaryWindow,
};

#[cfg(feature = "pan-input")]
use bevy::{
    camera_controller::pan_camera::{PanCamera, PanCameraPlugin},
    picking::PickingSystems,
};
#[cfg(feature = "orbit-input")]
use bevy::{
    camera_controller::pan_orbit_camera::prelude::{
        MinimalPanOrbitCameraPlugin, OrbitConstraint, PanOrbitCamera,
    },
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollPixelsPerLine},
};

/// Finite qualification runs own their clock and ignore playback input.
#[derive(Resource)]
pub struct GalleryPlayback {
    pub interactive: bool,
}

/// Configure the common gallery clock after installing Bevy's time plugin.
pub fn configure_gallery_clock(app: &mut App, interactive: bool, fixed_per_frame: Option<u64>) {
    configure_gallery_clock_for_target(
        app,
        interactive,
        fixed_per_frame,
        cfg!(target_arch = "wasm32"),
    );
}

fn configure_gallery_clock_for_target(
    app: &mut App,
    interactive: bool,
    fixed_per_frame: Option<u64>,
    browser: bool,
) {
    let fixed = Time::<Fixed>::from_hz(60.0);
    let timestep = fixed.timestep();
    app.insert_resource(fixed)
        .insert_resource(GalleryPlayback { interactive });
    if let Some(count) = fixed_per_frame {
        assert!(
            (1..=16).contains(&count),
            "use 1 to 16 fixed steps per frame"
        );
        app.insert_resource(TimeUpdateStrategy::ManualDuration(timestep * count as u32));
    } else if browser && interactive {
        app.world_mut()
            .resource_mut::<Time<Virtual>>()
            .set_max_delta(timestep);
    }
}

pub struct GalleryNavigationPlugin;

/// An optional gallery gesture can own the left mouse button before camera navigation.
#[derive(Default, PartialEq, Resource)]
pub struct GalleryPointerCapture(pub bool);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, SystemSet)]
pub struct GalleryCameraInput;

/// Shared ordering for a scene's grab gesture before camera navigation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, SystemSet)]
pub struct GalleryGrabGesture;

#[derive(SystemParam)]
pub struct GalleryGrabPointer<'w, 's> {
    keys: Res<'w, ButtonInput<KeyCode>>,
    buttons: Res<'w, ButtonInput<MouseButton>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    playback: Res<'w, GalleryPlayback>,
    capture: ResMut<'w, GalleryPointerCapture>,
}

impl GalleryGrabPointer<'_, '_> {
    pub fn sample(&mut self) -> Option<(Vec2, bool)> {
        let capture = self.playback.interactive
            && self
                .keys
                .any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight])
            && self.buttons.pressed(MouseButton::Left);
        self.capture.set_if_neq(GalleryPointerCapture(capture));
        if !capture || self.keys.just_pressed(KeyCode::Escape) {
            return None;
        }
        let window = self.windows.single().ok().filter(|window| window.focused)?;
        Some((
            window.cursor_position()?,
            self.buttons.just_pressed(MouseButton::Left),
        ))
    }
}

/// Holds one asynchronous pick or one authored drag across input frames.
#[derive(Default)]
pub enum GalleryGrab<P, A> {
    #[default]
    Idle,
    Pending {
        id: u64,
        projection: P,
    },
    Held {
        action: A,
    },
}

/// Enables extra selected-pose receipts for an explicit grab probe.
#[derive(Resource)]
pub struct GalleryGrabProbe(pub bool);

impl Plugin for GalleryNavigationPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<GalleryPointerCapture>()
            .configure_sets(
                PreUpdate,
                GalleryGrabGesture
                    .after(InputSystems)
                    .before(GalleryCameraInput),
            )
            .add_systems(
                RunFixedMainLoop,
                playback.in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
            );
        #[cfg(feature = "pan-input")]
        app.add_plugins(PanCameraPlugin).add_systems(
            PreUpdate,
            gate_planar_pan
                .in_set(GalleryCameraInput)
                .before(PickingSystems::Hover),
        );
        #[cfg(feature = "orbit-input")]
        app.add_plugins(MinimalPanOrbitCameraPlugin).add_systems(
            PreUpdate,
            orbit_input
                .after(InputSystems)
                .in_set(GalleryCameraInput)
                .before(PanOrbitCamera::update_camera_positions),
        );
    }
}

#[cfg(feature = "pan-input")]
fn gate_planar_pan(
    capture: Res<GalleryPointerCapture>,
    mut cameras: Query<(Entity, &mut PanCamera)>,
    mut overridden: Local<Option<(Entity, bool)>>,
) {
    if capture.0 {
        if overridden.is_none()
            && let Ok((entity, mut camera)) = cameras.single_mut()
        {
            *overridden = Some((entity, camera.mouse_pan_settings.enabled));
            camera.mouse_pan_settings.enabled = false;
        }
    } else if let Some((entity, enabled)) = overridden.take()
        && let Ok((_, mut camera)) = cameras.get_mut(entity)
    {
        camera.mouse_pan_settings.enabled = enabled;
    }
}

fn playback(
    configuration: Res<GalleryPlayback>,
    keys: Res<ButtonInput<KeyCode>>,
    mut clock: ResMut<Time<Virtual>>,
    mut fixed: ResMut<Time<Fixed>>,
) {
    if !configuration.interactive {
        return;
    }
    if keys.just_pressed(KeyCode::Space) {
        if clock.is_paused() {
            clock.unpause();
        } else {
            clock.pause();
            // TimePlugin sampled this frame before input was processed.
            clock.advance_by(Duration::ZERO);
        }
    } else if keys.just_pressed(KeyCode::KeyN) && clock.is_paused() {
        let overstep = fixed.overstep();
        fixed.discard_overstep(overstep);
        clock.advance_by(fixed.timestep());
    }
}

#[cfg(feature = "pan-input")]
pub fn planar_camera() -> PanCamera {
    // Keep the stock pointer controls without taking the gallery's HUD keys.
    PanCamera {
        key_left: None,
        key_right: None,
        key_up: None,
        key_down: None,
        key_zoom_in: None,
        key_zoom_out: None,
        key_rotate_ccw: None,
        key_rotate_cw: None,
        ..default()
    }
}

#[cfg(feature = "orbit-input")]
pub fn orbit_camera(position: Vec3, target: Vec3, up: Vec3) -> PanOrbitCamera {
    let mut camera =
        PanOrbitCamera::default().with_initial_anchor_depth(f64::from(position.distance(target)));
    camera.orbit_constraint = OrbitConstraint::Fixed {
        up: up.as_dvec3(),
        can_pass_tdc: false,
    };
    camera
}

#[cfg(feature = "orbit-input")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Drag {
    Pan,
    Orbit,
}

#[cfg(feature = "orbit-input")]
#[derive(SystemParam)]
struct PointerMotion<'w> {
    buttons: Res<'w, ButtonInput<MouseButton>>,
    motion: Res<'w, AccumulatedMouseMotion>,
    scroll: Res<'w, AccumulatedMouseScroll>,
    conversion: Res<'w, MouseScrollPixelsPerLine>,
    capture: Option<Res<'w, GalleryPointerCapture>>,
}

#[cfg(feature = "orbit-input")]
fn orbit_input(
    window: Single<&Window, With<PrimaryWindow>>,
    input: PointerMotion,
    mut views: Query<&mut PanOrbitCamera>,
    mut drag: Local<Option<Drag>>,
) {
    let Ok(mut camera) = views.single_mut() else {
        return;
    };
    if !window.focused || window.cursor_position().is_none() {
        if camera.motion_inputs().is_some() {
            camera.end_move();
        }
        *drag = None;
        return;
    }
    let desired = if input.buttons.pressed(MouseButton::Right) {
        Some(Drag::Orbit)
    } else if input.buttons.pressed(MouseButton::Left)
        && !input.capture.is_some_and(|capture| capture.0)
    {
        Some(Drag::Pan)
    } else {
        None
    };
    if desired != *drag {
        camera.end_move();
        match desired {
            // Passing no hit uses the authored depth at the center of the
            // view. Solver poses exist on the GPU and are not CPU pick hits.
            Some(Drag::Pan) => camera.start_pan(None),
            Some(Drag::Orbit) => camera.start_orbit(None),
            None => {}
        }
        *drag = desired;
    }
    let zoom = input.scroll.to_lines(&input.conversion).delta.y * 120.0;
    if desired.is_some() {
        camera.send_screenspace_input(input.motion.delta);
        camera.send_zoom_input(zoom);
    } else if zoom != 0.0 {
        if !camera.current_motion.is_zooming_only() {
            camera.start_zoom(None);
        }
        camera.send_zoom_input(zoom);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::time::TimePlugin;

    #[derive(Default, Resource)]
    struct Ticks(u32);

    #[test]
    fn browser_catch_up_cap_applies_only_to_ordinary_interactive_playback() {
        for (browser, interactive, manual, expected) in [
            (true, true, None, 1),
            (false, true, None, 9),
            (true, false, None, 9),
            (true, true, Some(4), 4),
            (true, false, Some(4), 4),
        ] {
            let mut app = App::new();
            app.add_plugins(TimePlugin)
                .init_resource::<Ticks>()
                .add_systems(FixedUpdate, |mut ticks: ResMut<Ticks>| ticks.0 += 1);
            configure_gallery_clock_for_target(&mut app, interactive, manual, browser);

            let timestep = app.world().resource::<Time<Fixed>>().timestep();
            let cap = if browser && interactive && manual.is_none() {
                timestep
            } else {
                Time::<Virtual>::default().max_delta()
            };
            assert_eq!(app.world().resource::<Time<Virtual>>().max_delta(), cap);
            if manual.is_none() {
                // Inject a slow OS/browser frame into Bevy's real time and fixed schedules.
                app.insert_resource(TimeUpdateStrategy::ManualDuration(timestep * 9));
            }
            app.update();
            for _ in 0..3 {
                let before = app.world().resource::<Ticks>().0;
                app.update();
                assert_eq!(app.world().resource::<Ticks>().0 - before, expected);
            }
        }
    }

    #[test]
    fn paused_single_step_uses_exact_fixed_loop_even_after_a_slow_frame() {
        let mut app = App::new();
        app.add_plugins(TimePlugin)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Ticks>()
            .add_systems(
                RunFixedMainLoop,
                playback.in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
            )
            .add_systems(FixedUpdate, |mut ticks: ResMut<Ticks>| ticks.0 += 1);
        configure_gallery_clock_for_target(&mut app, true, None, true);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            230,
        )));
        app.world_mut().resource_mut::<Time<Virtual>>().pause();
        app.update();
        assert_eq!(app.world().resource::<Ticks>().0, 0);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyN);
        app.update();
        assert_eq!(app.world().resource::<Ticks>().0, 1);
        assert!(app.world().resource::<Time<Virtual>>().is_paused());
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        app.update();
        assert_eq!(app.world().resource::<Ticks>().0, 1);
        app.world_mut()
            .resource_mut::<GalleryPlayback>()
            .interactive = false;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset(KeyCode::KeyN);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyN);
        app.update();
        assert_eq!(app.world().resource::<Ticks>().0, 1);
    }
}
