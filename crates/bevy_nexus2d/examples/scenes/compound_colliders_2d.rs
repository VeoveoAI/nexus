//! Upstream planar U bodies with a base collider and two local collider children.

use crate::common;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody, NexusVisual,
};

const RADIUS: f32 = 0.4;
const REACH: f32 = RADIUS * 10.0;
const COLUMNS: usize = 20;
const ROWS: usize = 200;
const GROUND_HALF_WIDTH: f32 = 200.0;
const WALL_HALF_HEIGHT: f32 = GROUND_HALF_WIDTH * 2.1;
const PARTS: [(Vec2, Vec2); 3] = [
    (Vec2::ZERO, Vec2::new(REACH, RADIUS)),
    (Vec2::new(REACH, REACH), Vec2::new(RADIUS, REACH)),
    (Vec2::new(-REACH, REACH), Vec2::new(RADIUS, REACH)),
];

pub(crate) fn run() -> AppExit {
    common::app(
        "2D Compound colliders (4,000)",
        NexusPhysicsSettings {
            body_capacity: 4_003,
            collider_capacity: Some(12_003),
            collision_pair_capacity: 40_000,
            solver_colors: 63,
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
    let wall = NexusVisual(LinearRgba::new(0.26, 0.38, 0.48, 1.0));
    let floor = meshes.add(Rectangle::new(GROUND_HALF_WIDTH * 2.0, 3.0));
    let sides = meshes.add(Rectangle::new(WALL_HALF_HEIGHT * 2.0, 3.0));
    commands.spawn((
        NexusRigidBody::Fixed,
        NexusCollider::rectangle(Vec2::new(GROUND_HALF_WIDTH, 1.5)),
        Mesh2d(floor),
        wall,
    ));
    for x in [GROUND_HALF_WIDTH, -GROUND_HALF_WIDTH] {
        commands.spawn((
            NexusRigidBody::Fixed,
            NexusCollider::rectangle(Vec2::new(WALL_HALF_HEIGHT, 1.5)),
            Transform::from_xyz(x, WALL_HALF_HEIGHT, 0.0)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
            Mesh2d(sides.clone()),
            wall,
        ));
    }

    let [mut base, positive, negative] = PARTS.map(|(offset, half_extents)| {
        let size = half_extents * 2.0;
        Mesh::from(Rectangle::new(size.x, size.y)).translated_by(offset.extend(0.0))
    });
    base.merge(&positive)
        .expect("matching rectangle attributes");
    base.merge(&negative)
        .expect("matching rectangle attributes");
    let mesh = meshes.add(base);
    let colors = [
        LinearRgba::new(0.25, 0.64, 0.72, 1.0),
        LinearRgba::new(0.27, 0.68, 0.53, 1.0),
        LinearRgba::new(0.72, 0.55, 0.33, 1.0),
    ];
    let shift = REACH * 2.0 + 1.0;
    let center_x = shift * COLUMNS as f32 / 2.0;
    for row in 0..ROWS {
        for column in 0..COLUMNS {
            let x = column as f32 * shift - center_x + (row % 2) as f32 * 0.3;
            let y = row as f32 * shift + 6.0;
            let entity = commands
                .spawn((
                    NexusRigidBody::Dynamic,
                    NexusCollider::rectangle(PARTS[0].1),
                    Transform::from_xyz(x, y, 0.0),
                    Mesh2d(mesh.clone()),
                    NexusVisual(colors[(row / 2) % colors.len()]),
                ))
                .with_children(|children| {
                    for &(offset, half_extents) in &PARTS[1..] {
                        children.spawn((
                            NexusCollider::rectangle(half_extents),
                            Transform::from_translation(offset.extend(0.0)),
                        ));
                    }
                })
                .id();
            let name = match (column, row) {
                (10, 0) => "U-bottom",
                (10, 1) => "U-above",
                (10, 100) => "U-middle",
                (10, 199) => "U-top",
                _ => continue,
            };
            inspect.0.push((name, entity));
        }
    }
    let selected: Vec<_> = inspect.0.iter().map(|&(_, entity)| entity).collect();
    status
        .observe(&selected)
        .expect("four compound sample bodies");
    common::camera(&mut commands, Vec2::new(-4.5, 112.0), 270.0);
}
