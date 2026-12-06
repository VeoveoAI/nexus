//! Five alternating plank tiers with slab caps, from `rbd_keva3.rs`.

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual,
};

use crate::common;

const BODIES: u32 = 34_009;
const HEIGHTS: [usize; 6] = [0, 9, 13, 17, 21, 41];

pub(crate) fn run() -> AppExit {
    common::app(
        "Keva Tower",
        NexusPhysicsSettings {
            body_capacity: BODIES,
            collision_pair_capacity: 350_000,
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
    let ground = Vec3::new(70.0, 2.0, 70.0);
    commands.spawn((
        NexusRigidBody::Fixed,
        NexusCollider::cuboid(ground),
        Transform::from_xyz(0.0, -ground.y, 0.0),
        NexusVisual::default(),
        Mesh3d(meshes.add(Cuboid::from_size(ground * 2.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.29, 0.38, 0.46))),
    ));
    let half = Vec3::new(0.02, 0.1, 0.4) / 2.0 * 10.0;
    let dimensions = [
        half,
        Vec3::new(half.z, half.y, half.x),
        Vec3::new(half.z, half.x, half.y),
    ];
    let colliders = dimensions.map(NexusCollider::cuboid);
    let meshes = dimensions.map(|half| meshes.add(Cuboid::from_size(half * 2.0)));
    let materials = [
        Color::srgb(0.62, 0.46, 0.41),
        Color::srgb(0.82, 0.65, 0.47),
        Color::srgb(0.92, 0.77, 0.57),
    ]
    .map(|color| materials.add(color));

    let mut spawn = |shape: usize, center| {
        commands
            .spawn((
                NexusRigidBody::Dynamic,
                colliders[shape].clone(),
                Transform::from_translation(center),
                NexusVisual::default(),
                Mesh3d(meshes[shape].clone()),
                MeshMaterial3d(materials[shape].clone()),
            ))
            .id()
    };
    let mut block_height = 0.0;
    let mut selected = [Entity::PLACEHOLDER; 4];
    for tier in (1..=5).rev() {
        let mut num_x = (tier as f32 * 2.5).ceil() as usize;
        let num_y = HEIGHTS[tier];
        let mut num_z = num_x * 3 + 1;
        let width = num_x as f32 * half.z * 2.0;
        let height = 2.0 * half.y * num_y as f32;
        let offset = Vec3::new(-width / 2.0, block_height, -width / 2.0);
        let spacing = (half.z * num_x as f32 - half.x) / (num_z as f32 - 1.0);

        for layer in 0..num_y {
            std::mem::swap(&mut num_x, &mut num_z);
            let dimension = dimensions[layer % 2];
            let y = dimension.y * layer as f32 * 2.0;
            for column in 0..num_x {
                let x = if layer % 2 == 0 {
                    spacing * column as f32 * 2.0
                } else {
                    dimension.x * column as f32 * 2.0
                };
                for depth in 0..num_z {
                    let z = if layer % 2 == 0 {
                        dimension.z * depth as f32 * 2.0
                    } else {
                        spacing * depth as f32 * 2.0
                    };
                    let center = Vec3::new(
                        x + dimension.x + offset.x,
                        y + dimension.y + offset.y,
                        z + dimension.z + offset.z,
                    );
                    let body = spawn(layer % 2, center);
                    match (tier, layer, column, depth) {
                        (5, 0, 0, 0) => selected[0] = body,
                        (5, 1, 0, 0) => selected[1] = body,
                        _ => {}
                    }
                }
            }
        }

        let cap = dimensions[2];
        for column in 0..(width / (cap.x * 2.0)) as usize {
            for depth in 0..(width / (cap.z * 2.0)) as usize {
                let center = Vec3::new(
                    column as f32 * cap.x * 2.0 + cap.x + offset.x,
                    cap.y + offset.y + height,
                    depth as f32 * cap.z * 2.0 + cap.z + offset.z,
                );
                let body = spawn(2, center);
                match (tier, column, depth) {
                    (5, 0, 0) => selected[2] = body,
                    (1, 0, 0) => selected[3] = body,
                    _ => {}
                }
            }
        }
        block_height += num_y as f32 * half.y * 2.0 + half.x * 2.0;
    }
    for (entity, name) in selected.into_iter().zip([
        "tower-first-plank",
        "tower-cross-plank",
        "tower-base-cap",
        "tower-top-cap",
    ]) {
        inspect.name(entity, name);
    }
    status.observe(&selected).expect("Keva tower samples");
    common::camera(
        &mut commands,
        Vec3::new(103.0, 78.0, 112.0),
        Vec3::new(0.0, 43.0, 0.0),
        Vec3::Y,
    );
}
