//! The upstream 50-layer pyramid, drawn with one shared Bevy cube mesh.

use crate::common;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual,
};

const LAYERS: usize = 50;
const HALF_EXTENT: f32 = 1.0;
const GROUND_HALF_HEIGHT: f32 = 0.1;

pub(crate) fn run() -> AppExit {
    common::app(
        "Pyramid (42,925 cubes)",
        NexusPhysicsSettings {
            body_capacity: 42_926,
            collision_pair_capacity: 170_000,
            solver_coloring_round_floor: Some(128),
            observe_body_bounds: true,
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .add_systems(
        FixedUpdate,
        common::match_upstream_friction.in_set(NexusFixedInput),
    )
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let floor = Vec3::new(200.0, GROUND_HALF_HEIGHT, 200.0);
    let cube = meshes.add(Cuboid::new(2.0, 2.0, 2.0));
    commands.spawn((
        NexusRigidBody::Fixed,
        NexusCollider::cuboid(floor),
        NexusVisual::default(),
        Transform::from_xyz(0.0, -GROUND_HALF_HEIGHT, 0.0).with_scale(floor),
        Mesh3d(cube.clone()),
        MeshMaterial3d(materials.add(Color::srgb(0.16, 0.21, 0.27))),
    ));
    let colors = [
        Color::srgb(0.32, 0.62, 0.74),
        Color::srgb(0.32, 0.73, 0.64),
        Color::srgb(0.87, 0.64, 0.36),
        Color::srgb(0.74, 0.47, 0.32),
    ]
    .map(|color| materials.add(color));
    let shift = HALF_EXTENT * 2.5;
    let offset = LAYERS as f32 * HALF_EXTENT;
    for layer in 0..LAYERS {
        let inset = layer as f32 * shift / 2.0;
        let y = layer as f32 * shift + HALF_EXTENT;
        for row in layer..LAYERS {
            let z = inset + (row - layer) as f32 * shift - offset;
            for column in layer..LAYERS {
                let x = inset + (column - layer) as f32 * shift - offset;
                let entity = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        NexusCollider::cuboid(Vec3::splat(HALF_EXTENT)),
                        NexusVisual::default(),
                        Transform::from_xyz(x, y, z),
                        Mesh3d(cube.clone()),
                        MeshMaterial3d(colors[(layer / 3) % colors.len()].clone()),
                    ))
                    .id();
                let name = match (layer, row, column) {
                    (0, 25, 25) => "cube-base",
                    (1, 25, 25) => "cube-above",
                    (25, 37, 37) => "cube-middle",
                    (49, 49, 49) => "cube-apex",
                    _ => continue,
                };
                inspect.name(entity, name);
            }
        }
    }
    status
        .observe(&inspect.0)
        .expect("four pyramid sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(160.0, 112.0, 171.0),
        Vec3::new(10.0, 37.0, 10.0),
        Vec3::Y,
    );
}
