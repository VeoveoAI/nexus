//! The full 8 × 8 array of welded 50 × 50 grids in `rbd_joint_fixed2.rs`.

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusJoint, NexusJointKind, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusRigidBody, NexusVisual,
};

use crate::common;

const COPIES: usize = 8;
const SIDE: usize = 50;
const BODIES: usize = COPIES * COPIES * SIDE * SIDE;
const JOINTS: usize = COPIES * COPIES * 2 * SIDE * (SIDE - 1);

pub(crate) fn run() -> AppExit {
    common::app(
        "Fixed Joints (2D)",
        NexusPhysicsSettings {
            body_capacity: BODIES as u32,
            joint_capacity: JOINTS as u32,
            collision_pair_capacity: 320_000,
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
    let ball = meshes.add(Circle::new(0.4));
    let collider = NexusCollider::ball(0.4);
    let fixed = NexusVisual(Color::srgb(0.88, 0.76, 0.50).to_linear());
    let free = [
        NexusVisual(Color::srgb(0.24, 0.72, 0.77).to_linear()),
        NexusVisual(Color::srgb(0.52, 0.58, 0.87).to_linear()),
    ];
    let mut bodies = Vec::with_capacity(SIDE * SIDE);
    for grid_x in 0..COPIES {
        let x = grid_x as f32 * (SIDE as f32 + 2.0);
        for grid_y in 0..COPIES {
            let y = grid_y as f32 * (SIDE as f32 + 4.0);
            bodies.clear();
            for column in 0..SIDE {
                for row in 0..SIDE {
                    let (kind, color) = if column == 0 {
                        (NexusRigidBody::Fixed, fixed)
                    } else {
                        (
                            NexusRigidBody::Dynamic,
                            free[(grid_x + grid_y) % free.len()],
                        )
                    };
                    let child = commands
                        .spawn((
                            kind,
                            collider.clone(),
                            color,
                            Mesh2d(ball.clone()),
                            Transform::from_xyz(x + column as f32, y - row as f32, 0.0),
                        ))
                        .id();
                    let mut connect = |parent, anchor_child| {
                        commands.spawn(NexusJoint {
                            parent,
                            child,
                            anchor_parent: Vec2::ZERO,
                            anchor_child,
                            kind: NexusJointKind::Fixed,
                        });
                    };
                    if row > 0 {
                        connect(bodies[bodies.len() - 1], Vec2::Y);
                    }
                    if column > 0 {
                        connect(bodies[bodies.len() - SIDE], Vec2::NEG_X);
                    }
                    bodies.push(child);
                    let name = match (grid_x, grid_y, column, row) {
                        (0, 0, 0, 0) => "weld-pin",
                        (0, 0, 24, 25) => "weld-parent",
                        (0, 0, 25, 25) => "weld-child",
                        (0, 0, 25, 26) => "weld-lower",
                        _ => continue,
                    };
                    inspect.0.push((name, child));
                }
            }
        }
    }
    let selected: Vec<_> = inspect.0.iter().map(|&(_, entity)| entity).collect();
    status
        .observe(&selected)
        .expect("fixed joint sample bodies");
    common::camera(&mut commands, Vec2::new(49.5, -2.5), 110.0);
}
