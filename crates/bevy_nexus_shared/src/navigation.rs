use std::time::Duration;

use bevy::prelude::*;

#[cfg(feature = "pan-input")]
use bevy::camera_controller::pan_camera::{PanCamera, PanCameraPlugin};
#[cfg(feature = "orbit-input")]
use bevy::{
    camera_controller::pan_orbit_camera::prelude::{
        MinimalPanOrbitCameraPlugin, OrbitConstraint, PanOrbitCamera,
    },
    ecs::system::SystemParam,
    input::{
        InputSystems,
        mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollPixelsPerLine},
    },
    window::PrimaryWindow,
};

/// Finite qualification runs own their clock and ignore playback input.
#[derive(Resource)]
pub struct GalleryPlayback {
    pub interactive: bool,
}

pub struct GalleryNavigationPlugin;

/// An optional gallery gesture can own the left mouse button before camera navigation.
#[derive(Default, Resource)]
pub struct GalleryPointerCapture(pub bool);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, SystemSet)]
pub struct GalleryCameraInput;

impl Plugin for GalleryNavigationPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            RunFixedMainLoop,
            playback.in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
        );
        #[cfg(feature = "pan-input")]
        app.add_plugins(PanCameraPlugin);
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
    use bevy::time::{TimePlugin, TimeUpdateStrategy};

    #[derive(Default, Resource)]
    struct Ticks(u32);

    #[test]
    fn paused_single_step_uses_exact_fixed_loop_even_after_a_slow_frame() {
        let mut app = App::new();
        app.add_plugins(TimePlugin)
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Ticks>()
            .insert_resource(GalleryPlayback { interactive: true })
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                230,
            )))
            .add_systems(
                RunFixedMainLoop,
                playback.in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
            )
            .add_systems(FixedUpdate, |mut ticks: ResMut<Ticks>| ticks.0 += 1);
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
