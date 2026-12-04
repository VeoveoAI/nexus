use bevy::{ecs::system::SystemParam, prelude::*};
use bevy_nexus_shared::navigation::{GalleryGrab, GalleryGrabPointer, GalleryGrabProbe};
use bevy_nexus3d::{
    NexusInteractions, NexusPhysicsStatus, NexusPickOutcome, NexusPointSpring, NexusRigidBody,
};

type Drag = GalleryGrab<Dir3, Held>;

pub(super) struct Held {
    spring: Entity,
    body: Entity,
    point: Vec3,
    normal: Dir3,
    sampled: u64,
}

#[derive(SystemParam)]
pub(super) struct Scene<'w, 's> {
    camera: Single<
        'w,
        's,
        (
            &'static Camera,
            &'static GlobalTransform,
            &'static Projection,
        ),
        With<Camera3d>,
    >,
    springs: Query<'w, 's, &'static mut NexusPointSpring>,
    bodies: Query<'w, 's, (), With<NexusRigidBody>>,
}

pub(super) fn grab(
    mut commands: Commands,
    interactions: Res<NexusInteractions>,
    physics: Res<NexusPhysicsStatus>,
    probe: Res<GalleryGrabProbe>,
    mut pointer: GalleryGrabPointer,
    mut scene: Scene,
    mut drag: Local<Drag>,
) {
    let (camera, transform, projection) = *scene.camera;
    let ray = pointer.sample().and_then(|(screen, pressed)| {
        Some((camera.viewport_to_world(transform, screen).ok()?, pressed))
    });
    let live = match &*drag {
        GalleryGrab::Held { action } => scene.bodies.contains(action.body),
        _ => true,
    };
    let Some((ray, pressed)) = ray.filter(|_| live) else {
        match std::mem::take(&mut *drag) {
            GalleryGrab::Idle => {}
            GalleryGrab::Pending { id, .. } => interactions.cancel_pick(id),
            GalleryGrab::Held { action } => {
                commands.entity(action.spring).despawn();
                if live && probe.0 {
                    let _ = physics.observe(&[action.body]);
                }
            }
        }
        return;
    };

    match &mut *drag {
        GalleryGrab::Idle if pressed => {
            if let Ok(id) = interactions.request_pick(ray, projection.far()) {
                *drag = GalleryGrab::Pending {
                    id,
                    projection: transform.forward(),
                };
            }
        }
        GalleryGrab::Pending { id, projection } => {
            let Some(pick) = interactions
                .status()
                .pick
                .filter(|pick| pick.request_id == *id)
            else {
                return;
            };
            let normal = *projection;
            *drag = GalleryGrab::Idle;
            if pick.outcome == NexusPickOutcome::Hit
                && let Some(hit) = pick.hit.filter(|hit| scene.bodies.contains(hit.entity))
            {
                let goal = ray
                    .plane_intersection_point(hit.world_point, InfinitePlane3d::new(normal))
                    .unwrap_or(hit.world_point);
                let spring = commands.spawn(NexusPointSpring::from_hit(hit, goal)).id();
                if probe.0 {
                    let _ = physics.observe(&[hit.entity]);
                }
                *drag = GalleryGrab::Held {
                    action: Held {
                        spring,
                        body: hit.entity,
                        point: hit.world_point,
                        normal,
                        sampled: pick.sampled_tick.unwrap_or_default(),
                    },
                };
            }
        }
        GalleryGrab::Held { action } => {
            if let Ok(mut spring) = scene.springs.get_mut(action.spring)
                && let Some(goal) =
                    ray.plane_intersection_point(action.point, InfinitePlane3d::new(action.normal))
            {
                spring.target = goal;
            }
            if probe.0 {
                let tick = physics.submitted_tick();
                if tick.saturating_sub(action.sampled) >= 6 {
                    let _ = physics.observe(&[action.body]);
                    action.sampled = tick;
                }
            }
        }
        _ => {}
    }
}
