use super::BatchSelection;
use bevy::{
    camera_controller::pan_orbit_camera::prelude::PanOrbitCamera, ecs::system::SystemParam,
    prelude::*,
};
use bevy_nexus_shared::navigation::{GalleryGrab, GalleryGrabPointer, GalleryGrabProbe};
use bevy_nexus3d::{
    NexusInteractions, NexusParticleTool, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusPickOutcome, NexusPointSpring, NexusRigidBody,
};

type Drag = GalleryGrab<Dir3, Held>;

pub(super) enum Held {
    Body {
        spring: Entity,
        body: Entity,
        point: Vec3,
        normal: Dir3,
        sampled: u64,
    },
    Tool {
        entity: Entity,
        point: Vec3,
        normal: Dir3,
        sampled: u64,
    },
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
            &'static PanOrbitCamera,
        ),
        With<Camera3d>,
    >,
    springs: Query<'w, 's, &'static mut NexusPointSpring>,
    bodies: Query<'w, 's, (), With<NexusRigidBody>>,
    tool: ToolView<'w, 's>,
    batch: Option<Res<'w, BatchSelection>>,
}

#[derive(SystemParam)]
struct ToolView<'w, 's> {
    settings: Res<'w, NexusPhysicsSettings>,
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    marker: Local<'s, Option<(Handle<Mesh>, Handle<StandardMaterial>)>>,
    active: Query<'w, 's, (&'static mut NexusParticleTool, &'static mut Transform)>,
}

impl ToolView<'_, '_> {
    fn spawn(&mut self, commands: &mut Commands, point: Vec3, radius: f32) -> Entity {
        let (mesh, material) = self.marker.get_or_insert_with(|| {
            (
                self.meshes.add(Sphere::new(1.0)),
                self.materials.add(StandardMaterial {
                    base_color: Color::srgba(0.30, 1.0, 0.86, 0.62),
                    unlit: true,
                    alpha_mode: AlphaMode::Blend,
                    ..default()
                }),
            )
        });
        commands
            .spawn((
                NexusParticleTool {
                    target: point,
                    radius,
                },
                Mesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                Transform::from_translation(point).with_scale(Vec3::splat(radius)),
            ))
            .id()
    }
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
    let (camera, transform, projection, orbit) = *scene.camera;
    let ray = pointer.sample().and_then(|(screen, pressed)| {
        Some((camera.viewport_to_world(transform, screen).ok()?, pressed))
    });
    let live = match &*drag {
        GalleryGrab::Held {
            action: Held::Body { body, .. },
        } => scene.bodies.contains(*body),
        _ => true,
    };
    let Some((ray, pressed)) = ray.filter(|_| live) else {
        match std::mem::take(&mut *drag) {
            GalleryGrab::Idle => {}
            GalleryGrab::Pending { id, .. } => interactions.cancel_pick(id),
            GalleryGrab::Held {
                action: Held::Body { spring, body, .. },
            } => {
                commands.entity(spring).despawn();
                if live && probe.0 {
                    let _ = physics.observe(&[body]);
                }
            }
            GalleryGrab::Held {
                action: Held::Tool { entity, .. },
            } => {
                commands.entity(entity).despawn();
                if probe.0 {
                    let _ = physics.observe(&[]);
                }
            }
        }
        return;
    };

    match &mut *drag {
        GalleryGrab::Idle if pressed => {
            let id = match scene.batch.as_ref().filter(|batch| batch.scoped_pick) {
                Some(batch) => interactions.request_pick_in(batch.selected, ray, projection.far()),
                None => interactions.request_pick(ray, projection.far()),
            };
            if let Ok(id) = id {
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
                    action: Held::Body {
                        spring,
                        body: hit.entity,
                        point: hit.world_point,
                        normal,
                        sampled: pick.sampled_tick.unwrap_or_default(),
                    },
                };
            } else if matches!(
                pick.outcome,
                NexusPickOutcome::Miss | NexusPickOutcome::Fixed
            ) && let Some(mpm) = scene.tool.settings.mpm.as_ref()
            {
                let radius = (mpm.cell_width * 2.0).max(
                    orbit.length_per_pixel_at_anchor(camera).unwrap_or_default() as f32 * 14.0,
                );
                if let Some(point) = particle_tool_point(
                    ray,
                    transform.translation(),
                    normal,
                    orbit.last_anchor_depth(),
                ) {
                    let entity = scene.tool.spawn(&mut commands, point, radius);
                    if probe.0 {
                        let _ = physics.observe(&[]);
                    }
                    *drag = GalleryGrab::Held {
                        action: Held::Tool {
                            entity,
                            point,
                            normal,
                            sampled: pick.sampled_tick.unwrap_or_default(),
                        },
                    };
                }
            }
        }
        GalleryGrab::Held {
            action:
                Held::Body {
                    spring,
                    body,
                    point,
                    normal,
                    sampled,
                },
        } => {
            if let Ok(mut spring) = scene.springs.get_mut(*spring)
                && let Some(goal) =
                    ray.plane_intersection_point(*point, InfinitePlane3d::new(*normal))
            {
                spring.target = goal;
            }
            if probe.0 {
                let tick = physics.submitted_tick();
                if tick.saturating_sub(*sampled) >= 6 {
                    let _ = physics.observe(&[*body]);
                    *sampled = tick;
                }
            }
        }
        GalleryGrab::Held {
            action:
                Held::Tool {
                    entity,
                    point,
                    normal,
                    sampled,
                },
        } => {
            if let Ok((mut tool, mut marker)) = scene.tool.active.get_mut(*entity)
                && let Some(goal) =
                    ray.plane_intersection_point(*point, InfinitePlane3d::new(*normal))
            {
                tool.target = goal;
                if let Some(applied) = interactions
                    .particle_tool_status()
                    .filter(|status| status.entity == *entity)
                {
                    marker.translation = applied.center;
                }
            }
            if probe.0 {
                let tick = physics.submitted_tick();
                if tick.saturating_sub(*sampled) >= 6 {
                    let _ = physics.observe(&[]);
                    *sampled = tick;
                }
            }
        }
        _ => {}
    }
}

fn particle_tool_point(
    ray: Ray3d,
    camera: Vec3,
    forward: Dir3,
    anchor_view_z: f64,
) -> Option<Vec3> {
    // An enclosure surface can block a rigid pick. The particle tool instead
    // lives at the scene's authored orbit anchor, even behind a transparent wall.
    let center = camera - forward.as_vec3() * anchor_view_z as f32;
    ray.plane_intersection_point(center, InfinitePlane3d::new(forward))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_tool_uses_the_material_plane_behind_a_foreground_wall() {
        let camera = Vec3::new(0., 0., 6.);
        let ray = Ray3d::new(Vec3::new(1., 1., 5.9), Dir3::NEG_Z);
        let wall = ray.plane_intersection_point(Vec3::Z * 3., InfinitePlane3d::new(Dir3::Z));
        assert!(wall.is_some_and(|point| (point.z - 3.).abs() < 1.0e-5));
        let orbit = PanOrbitCamera::default().with_initial_anchor_depth(6.);
        let chosen =
            particle_tool_point(ray, camera, Dir3::NEG_Z, orbit.last_anchor_depth()).unwrap();
        assert!(chosen.abs_diff_eq(Vec3::new(1., 1., 0.), 1.0e-5));
    }
}
