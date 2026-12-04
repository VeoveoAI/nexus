//! The upstream planar stress scene, with ordinary Bevy body authoring.

use crate::common;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual,
};

const SPAWN_PERIOD: u32 = 2;
const BODIES_PER_SPAWN: usize = 50;
const MAX_DYNAMIC_BODIES: usize = 20_000;
const ROW: usize = 50;

#[derive(Resource)]
struct Shapes {
    ball: Handle<Mesh>,
    rectangle: Handle<Mesh>,
    inspect_emitted: bool,
}

pub(crate) fn run() -> AppExit {
    common::app(
        "2D Dynamic insertion (20,000)",
        NexusPhysicsSettings {
            body_capacity: (MAX_DYNAMIC_BODIES + 16) as u32,
            collision_pair_capacity: 160_000,
            solver_colors: 63,
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .add_systems(FixedUpdate, insert_batch.in_set(NexusFixedInput))
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut inspect: ResMut<common::Inspect>,
) {
    let inspect_walls = common::option("sample").as_deref() == Some("walls");
    for (name, center, half_extents) in [
        ("floor", Vec2::new(0.0, -1.5), Vec2::new(60.0, 1.5)),
        ("right-wall", Vec2::new(60.0, 60.0), Vec2::new(1.5, 60.0)),
        ("left-wall", Vec2::new(-60.0, 60.0), Vec2::new(1.5, 60.0)),
    ] {
        let size = half_extents * 2.0;
        let mesh = Mesh::from(Rectangle::new(size.x, size.y)).translated_by(center.extend(0.0));
        let entity = commands
            .spawn((
                NexusRigidBody::Fixed,
                NexusCollider {
                    local_translation: center,
                    ..NexusCollider::rectangle(half_extents)
                },
                NexusVisual(LinearRgba::new(0.23, 0.30, 0.37, 1.0)),
                Mesh2d(meshes.add(mesh)),
            ))
            .id();
        if inspect_walls {
            inspect.0.push((name, entity));
        }
    }
    commands.insert_resource(Shapes {
        ball: meshes.add(Circle::new(0.5)),
        rectangle: meshes.add(Rectangle::new(0.8, 0.8)),
        inspect_emitted: !inspect_walls,
    });
    common::camera(&mut commands, Vec2::new(0.0, 40.0), 100.0);
}

fn insert_batch(
    mut commands: Commands,
    meshes: Res<Shapes>,
    mut frame: Local<u32>,
    mut added: Local<usize>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let should_add = frame.is_multiple_of(SPAWN_PERIOD) && *added < MAX_DYNAMIC_BODIES;
    *frame += 1;
    if !should_add {
        return;
    }
    let end = (*added + BODIES_PER_SPAWN).min(MAX_DYNAMIC_BODIES);
    for index in *added..end {
        let cell = index % ROW;
        let x = (cell as f32 - (ROW as f32 - 1.0) * 0.5) * 1.4;
        let y = 40.0 + (index / ROW) as f32 * 1.3;
        let (collider, mesh, color) = if index.is_multiple_of(3) {
            (
                NexusCollider::ball(0.5),
                meshes.ball.clone(),
                LinearRgba::new(0.19, 0.57, 0.78, 1.0),
            )
        } else {
            (
                NexusCollider::rectangle(Vec2::splat(0.4)),
                meshes.rectangle.clone(),
                LinearRgba::new(0.19, 0.66, 0.50, 1.0),
            )
        };
        let entity = commands
            .spawn((
                NexusRigidBody::Dynamic,
                collider,
                NexusVisual(color),
                Mesh2d(mesh),
                Transform::from_xyz(x, y, 0.0),
            ))
            .id();
        if !meshes.inspect_emitted {
            continue;
        }
        let name = match index {
            0 => "emitted-0",
            1 => "emitted-1",
            25 => "emitted-25",
            49 => "emitted-49",
            _ => continue,
        };
        inspect.0.push((name, entity));
    }
    if *added == 0 {
        let selection: Vec<_> = inspect.0.iter().map(|(_, entity)| *entity).collect();
        status.observe(&selection).expect("four emitted bodies");
    }
    *added = end;
}
