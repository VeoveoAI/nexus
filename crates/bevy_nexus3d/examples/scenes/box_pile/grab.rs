use bevy::{ecs::system::SystemParam, input::InputSystems, prelude::*, window::PrimaryWindow};
use bevy_nexus_shared::navigation::{GalleryCameraInput, GalleryPlayback, GalleryPointerCapture};
use bevy_nexus3d::{
    NexusInteractionPlugin, NexusInteractions, NexusPhysicsStatus, NexusPickOutcome,
    NexusPointSpring,
};

pub fn install(app: &mut App) {
    app.add_plugins(NexusInteractionPlugin)
        .init_resource::<GalleryPointerCapture>()
        .add_systems(
            PreUpdate,
            grab.after(InputSystems).before(GalleryCameraInput),
        );
}

#[derive(Clone, Copy, Default)]
enum Grab {
    #[default]
    Idle,
    Pending {
        id: u64,
        plane_normal: Dir3,
    },
    Held {
        spring: Entity,
        body: Entity,
        origin: Vec3,
        plane_normal: Dir3,
        last_sample_request: u64,
    },
}

#[derive(SystemParam)]
struct Pointer<'w, 's> {
    keys: Res<'w, ButtonInput<KeyCode>>,
    buttons: Res<'w, ButtonInput<MouseButton>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    cameras: Query<'w, 's, (&'static Camera, &'static GlobalTransform), With<Camera3d>>,
    springs: Query<'w, 's, &'static mut NexusPointSpring>,
}

fn grab(
    mut commands: Commands,
    playback: Res<GalleryPlayback>,
    interactions: Res<NexusInteractions>,
    physics: Res<NexusPhysicsStatus>,
    mut capture: ResMut<GalleryPointerCapture>,
    mut pointer: Pointer,
    mut grab: Local<Grab>,
) {
    let shift = pointer
        .keys
        .any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let left = pointer.buttons.pressed(MouseButton::Left);
    capture.0 = playback.interactive && shift && left;
    let held = capture.0 && !pointer.keys.just_pressed(KeyCode::Escape);
    let ray = if held {
        pointer
            .windows
            .single()
            .ok()
            .filter(|window| window.focused)
            .and_then(Window::cursor_position)
            .and_then(|position| {
                let (camera, transform) = pointer.cameras.single().ok()?;
                let ray = camera.viewport_to_world(transform, position).ok()?;
                Some((ray, transform.forward()))
            })
    } else {
        None
    };
    let Some((ray, forward)) = ray else {
        match std::mem::take(&mut *grab) {
            Grab::Idle => {}
            Grab::Pending { id, .. } => interactions.cancel_pick(id),
            Grab::Held { spring, body, .. } => {
                commands.entity(spring).despawn();
                let _ = physics.observe(&[body]);
            }
        }
        return;
    };

    match &mut *grab {
        Grab::Idle => {
            if pointer.buttons.just_pressed(MouseButton::Left)
                && let Ok(id) = interactions.request_pick(ray, 1_000.0)
            {
                *grab = Grab::Pending {
                    id,
                    plane_normal: forward,
                };
            }
        }
        Grab::Pending { id, plane_normal } => {
            let Some(pick) = interactions
                .status()
                .pick
                .filter(|pick| pick.request_id == *id)
            else {
                return;
            };
            let normal = *plane_normal;
            *grab = Grab::Idle;
            if pick.outcome == NexusPickOutcome::Hit
                && let Some(hit) = pick.hit
            {
                let goal = ray
                    .plane_intersection_point(hit.world_point, InfinitePlane3d::new(normal))
                    .unwrap_or(hit.world_point);
                let spring = commands.spawn(NexusPointSpring::from_hit(hit, goal)).id();
                let _ = physics.observe(&[hit.entity]);
                *grab = Grab::Held {
                    spring,
                    body: hit.entity,
                    origin: hit.world_point,
                    plane_normal: normal,
                    last_sample_request: pick.sampled_tick.unwrap_or_default(),
                };
            }
        }
        Grab::Held {
            spring,
            body,
            origin,
            plane_normal,
            last_sample_request,
        } => {
            if let Ok(mut spring) = pointer.springs.get_mut(*spring)
                && let Some(goal) =
                    ray.plane_intersection_point(*origin, InfinitePlane3d::new(*plane_normal))
            {
                spring.target = goal;
            }
            let tick = physics.submitted_tick();
            if tick.saturating_sub(*last_sample_request) >= 6 {
                let _ = physics.observe(&[*body]);
                *last_sample_request = tick;
            }
        }
    }
}
