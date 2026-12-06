//! Upstream folded polyline terrain with 30,000 seeded rigid bodies.

use crate::{common, rigid_shape::seeded_hulls};

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusCollisionGeometry, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusRigidBody, NexusVisual,
};

pub(crate) fn run() -> AppExit {
    common::app(
        "Polyline (30,000)",
        NexusPhysicsSettings {
            body_capacity: 30_001,
            collision_pair_capacity: 200_000,
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    const SUBDIVISIONS: usize = 40;
    const GROUND_SIZE: f32 = 200.0;
    let spacing = GROUND_SIZE / SUBDIVISIONS as f32;
    let mut points = vec![Vec2::new(-GROUND_SIZE / 2.0, 240.0)];
    for i in 1..SUBDIVISIONS - 1 {
        let x = -GROUND_SIZE / 2.0 + i as f32 * spacing;
        let y = (i as f32 / SUBDIVISIONS as f32 * 10.0).cos() * 20.0;
        points.push(Vec2::new(x, y));
    }
    points.push(Vec2::new(GROUND_SIZE / 2.0, 240.0));
    let terrain_mesh = meshes.add(terrain_mesh(&points));
    let terrain = NexusCollisionGeometry::polyline(points, None).expect("prepared terrain");
    commands.spawn((
        NexusRigidBody::Fixed,
        NexusCollider::shared(terrain),
        NexusVisual(Color::srgb(0.45, 0.70, 0.78).to_linear()),
        Mesh2d(terrain_mesh),
    ));

    let hulls = seeded_hulls(&mut meshes);
    let square = (
        NexusCollider::rectangle(Vec2::splat(0.5)),
        meshes.add(Rectangle::new(1.0, 1.0)),
    );
    let capsule = (
        NexusCollider::capsule_y(0.5, 0.5),
        meshes.add(Capsule2d::new(0.5, 1.0)),
    );
    let ball = (NexusCollider::ball(0.5), meshes.add(Circle::new(0.5)));
    let colors = [
        Color::srgb(0.30, 0.73, 0.90),
        Color::srgb(0.96, 0.60, 0.33),
        Color::srgb(0.47, 0.78, 0.45),
        Color::srgb(0.75, 0.53, 0.88),
    ]
    .map(|color| NexusVisual(color.to_linear()));

    let shift = 0.5 * 2.0 + 0.4;
    let centerx = shift * 100.0 / 2.0;
    let centery = shift / 2.0;
    let mut selected = [Entity::PLACEHOLDER; 4];
    for i in 0..100 {
        for j in 0..300 {
            let kind = j % 4;
            let (collider, mesh) = match kind {
                0 => &square,
                1 => &capsule,
                2 => &hulls[(i + j) % hulls.len()],
                _ => &ball,
            };
            let entity = commands
                .spawn((
                    NexusRigidBody::Dynamic,
                    collider.clone(),
                    colors[kind],
                    Transform::from_xyz(
                        i as f32 * shift - centerx + (j % 2) as f32 * 0.2,
                        j as f32 * shift + centery + 20.0,
                        0.0,
                    ),
                    Mesh2d(mesh.clone()),
                ))
                .id();
            match (i, j) {
                (50, 0) => selected[0] = entity,
                (51, 1) => selected[1] = entity,
                (49, 2) => selected[2] = entity,
                (52, 3) => selected[3] = entity,
                _ => (),
            }
        }
    }
    for (entity, name) in selected.into_iter().zip([
        "terrain-box",
        "terrain-capsule",
        "terrain-hull",
        "terrain-ball",
    ]) {
        inspect.0.push((name, entity));
    }
    status.observe(&selected).expect("terrain sample selection");
    // Fit the terrain trough at y = -20 and the highest spawned row near y = 440.
    common::camera(&mut commands, Vec2::new(0.0, 210.0), 484.0);
}

fn terrain_mesh(points: &[Vec2]) -> Mesh {
    // Same rounded segment radius as the Nexus polyline collision surface.
    let mut segments = points.windows(2).map(|line| {
        let direction = line[1] - line[0];
        let center = (line[0] + line[1]) * 0.5;
        Mesh::from(Capsule2d::new(0.4, direction.length())).transformed_by(
            Transform::from_translation(center.extend(0.0))
                .with_rotation(Quat::from_rotation_z(Vec2::Y.angle_to(direction))),
        )
    });
    let mut mesh = segments.next().expect("terrain segments");
    for segment in segments {
        mesh.merge(&segment)
            .expect("matching terrain mesh attributes");
    }
    mesh
}
