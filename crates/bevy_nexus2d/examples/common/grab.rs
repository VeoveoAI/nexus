use bevy::{ecs::system::SystemParam, prelude::*};
use bevy_nexus_shared::navigation::{GalleryGrab, GalleryGrabPointer, GalleryGrabProbe};
use bevy_nexus2d::{
    NexusInteractions, NexusParticleTool, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusPickOutcome, NexusPointSpring, NexusRigidBody,
};

type Drag = GalleryGrab<(), Held>;

pub(super) enum Held {
    Body {
        spring: Entity,
        body: Entity,
        sampled: u64,
    },
    Tool {
        entity: Entity,
        sampled: u64,
    },
}

#[derive(SystemParam)]
pub(super) struct Scene<'w, 's> {
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<Camera2d>>,
    springs: Query<'w, 's, &'static mut NexusPointSpring>,
    bodies: Query<'w, 's, (), With<NexusRigidBody>>,
    tool: ToolView<'w, 's>,
}

#[derive(SystemParam)]
struct ToolView<'w, 's> {
    settings: Res<'w, NexusPhysicsSettings>,
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<ColorMaterial>>,
    marker: Local<'s, Option<(Handle<Mesh>, Handle<ColorMaterial>)>>,
    active: Query<'w, 's, (&'static mut NexusParticleTool, &'static mut Transform)>,
}

impl ToolView<'_, '_> {
    fn spawn(&mut self, commands: &mut Commands, point: Vec2, radius: f32) -> Entity {
        let (mesh, material) = self.marker.get_or_insert_with(|| {
            (
                self.meshes.add(Circle::new(1.0)),
                self.materials.add(Color::srgba(0.30, 1.0, 0.86, 0.65)),
            )
        });
        commands
            .spawn((
                NexusParticleTool {
                    target: point,
                    radius,
                },
                Mesh2d(mesh.clone()),
                MeshMaterial2d(material.clone()),
                Transform::from_translation(point.extend(4.0)).with_scale(Vec3::splat(radius)),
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
    let (camera, transform) = *scene.camera;
    let point = pointer.sample().and_then(|(screen, pressed)| {
        Some((
            camera.viewport_to_world_2d(transform, screen).ok()?,
            screen,
            pressed,
        ))
    });
    let live = match &*drag {
        GalleryGrab::Held {
            action: Held::Body { body, .. },
        } => scene.bodies.contains(*body),
        _ => true,
    };
    let Some((point, screen, pressed)) = point.filter(|_| live) else {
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
            if let Ok(id) = interactions.request_pick(point) {
                *drag = GalleryGrab::Pending { id, projection: () };
            }
        }
        GalleryGrab::Pending { id, .. } => {
            let Some(pick) = interactions
                .status()
                .pick
                .filter(|pick| pick.request_id == *id)
            else {
                return;
            };
            *drag = GalleryGrab::Idle;
            if pick.outcome == NexusPickOutcome::Hit
                && let Some(hit) = pick.hit.filter(|hit| scene.bodies.contains(hit.entity))
            {
                let spring = commands.spawn(NexusPointSpring::from_hit(hit, point)).id();
                if probe.0 {
                    let _ = physics.observe(&[hit.entity]);
                }
                *drag = GalleryGrab::Held {
                    action: Held::Body {
                        spring,
                        body: hit.entity,
                        sampled: pick.sampled_tick.unwrap_or_default(),
                    },
                };
            } else if matches!(
                pick.outcome,
                NexusPickOutcome::Miss | NexusPickOutcome::Fixed
            ) && let Some(mpm) = scene.tool.settings.mpm.as_ref()
            {
                let pixels = camera
                    .viewport_to_world_2d(transform, screen + Vec2::X * 14.0)
                    .ok();
                let radius =
                    (mpm.cell_width * 2.0).max(pixels.map_or(0.0, |edge| (edge - point).length()));
                let entity = scene.tool.spawn(&mut commands, point, radius);
                if probe.0 {
                    let _ = physics.observe(&[]);
                }
                *drag = GalleryGrab::Held {
                    action: Held::Tool {
                        entity,
                        sampled: pick.sampled_tick.unwrap_or_default(),
                    },
                };
            }
        }
        GalleryGrab::Held {
            action:
                Held::Body {
                    spring,
                    body,
                    sampled,
                },
        } => {
            if let Ok(mut spring) = scene.springs.get_mut(*spring) {
                spring.target = point;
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
            action: Held::Tool { entity, sampled },
        } => {
            if let Ok((mut tool, mut marker)) = scene.tool.active.get_mut(*entity) {
                tool.target = point;
                if let Some(applied) = interactions
                    .particle_tool_status()
                    .filter(|status| status.entity == *entity)
                {
                    marker.translation = applied.center.extend(marker.translation.z);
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
