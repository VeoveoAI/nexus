//! The upstream 10,000 compound-body scene. Collider children use local transforms.

mod common;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual,
};

const WALLS: [(Vec3, Vec3); 5] = [
    (Vec3::new(0.0, -0.5, 0.0), Vec3::new(50.0, 0.5, 50.0)),
    (Vec3::new(50.0, 7.0, 0.0), Vec3::new(0.5, 7.0, 50.0)),
    (Vec3::new(-50.0, 7.0, 0.0), Vec3::new(0.5, 7.0, 50.0)),
    (Vec3::new(0.0, 7.0, 50.0), Vec3::new(50.0, 7.0, 0.5)),
    (Vec3::new(0.0, 7.0, -50.0), Vec3::new(50.0, 7.0, 0.5)),
];

const U_PARTS: [(Vec3, Vec3); 3] = [
    (Vec3::ZERO, Vec3::new(2.0, 0.2, 0.2)),
    (Vec3::new(2.0, 2.0, 0.0), Vec3::new(0.2, 2.0, 0.2)),
    (Vec3::new(-2.0, 2.0, 0.0), Vec3::new(0.2, 2.0, 0.2)),
];

fn main() -> AppExit {
    common::app(
        "Compound colliders (10,000)",
        NexusPhysicsSettings {
            body_capacity: 10_005,
            collider_capacity: Some(30_005),
            collision_pair_capacity: 280_000,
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
    let sample_walls = common::option("sample").as_deref() == Some("walls");
    let unit_box = meshes.add(Cuboid::new(1.0, 1.0, 1.0));
    let wall = materials.add(StandardMaterial {
        base_color: Color::linear_rgba(0.6, 0.8, 1.0, 0.3),
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    for ((local, half_extents), name) in WALLS.into_iter().zip([
        Some("floor"),
        Some("east-wall"),
        Some("west-wall"),
        Some("north-wall"),
        None,
    ]) {
        let entity = commands
            .spawn((
                NexusRigidBody::Fixed,
                NexusCollider {
                    local_translation: local,
                    ..NexusCollider::cuboid(half_extents)
                },
                NexusVisual(Transform::from_translation(local).with_scale(half_extents * 2.0)),
                Mesh3d(unit_box.clone()),
                MeshMaterial3d(wall.clone()),
            ))
            .id();
        if sample_walls && let Some(name) = name {
            inspect.name(entity, name);
        }
    }

    let mut pieces = U_PARTS.map(|(offset, half_extents)| {
        let size = half_extents * 2.0;
        Mesh::from(Cuboid::new(size.x, size.y, size.z)).translated_by(offset)
    });
    let [ref mut base, ref left, ref right] = pieces;
    base.merge(left).expect("matching cuboid mesh attributes");
    base.merge(right).expect("matching cuboid mesh attributes");
    let [combined, ..] = pieces;
    let u_mesh = meshes.add(combined);
    let colors = [
        Color::srgb(0.23, 0.58, 0.81),
        Color::srgb(0.23, 0.63, 0.55),
        Color::srgb(0.38, 0.47, 0.74),
    ]
    .map(|color| materials.add(color));

    for j in 0..100 {
        for i in 0..10 {
            for k in 0..10 {
                let origin = Vec3::new(
                    i as f32 * 5.0 - 25.0,
                    j as f32 * 5.0 + 5.0,
                    k as f32 * 5.0 - 25.0,
                );
                let entity = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        NexusVisual::default(),
                        Transform::from_translation(origin),
                        Mesh3d(u_mesh.clone()),
                        MeshMaterial3d(colors[(i + j + k) % colors.len()].clone()),
                    ))
                    .with_children(|children| {
                        for (offset, half_extents) in U_PARTS {
                            children.spawn((
                                NexusCollider::cuboid(half_extents),
                                Transform::from_translation(offset),
                            ));
                        }
                    })
                    .id();
                if !sample_walls && i == 5 && k == 5 {
                    let name = match j {
                        0 => "U-bottom",
                        1 => "U-above",
                        50 => "U-middle",
                        99 => "U-top",
                        _ => continue,
                    };
                    inspect.name(entity, name);
                }
            }
        }
    }
    status
        .observe(&inspect.0)
        .expect("four compound sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(56.0, 36.0, 56.0),
        Vec3::new(0.0, 14.0, 0.0),
        Vec3::Y,
    );
}
