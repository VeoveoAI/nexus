//! A 350 × 350 sheet of balls held by planar revolute joints (upstream `rbd_joint_ball2.rs`).

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusJoint, NexusJointKind, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusRigidBody, NexusVisual,
};

use crate::common;

const SIDE: usize = 350;
const BODIES: usize = SIDE * SIDE;
const JOINTS: usize = 2 * SIDE * (SIDE - 1);

pub(crate) fn run() -> AppExit {
    common::app(
        "Spherical Joints (2D)",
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
    let pinned = NexusVisual(Color::srgb(0.88, 0.75, 0.49).to_linear());
    let free = [
        NexusVisual(Color::srgb(0.32, 0.69, 0.86).to_linear()),
        NexusVisual(Color::srgb(0.39, 0.54, 0.84).to_linear()),
    ];

    let mut bodies = Vec::with_capacity(BODIES);
    for column in 0..SIDE {
        for row in 0..SIDE {
            let (kind, color) = if row == 0 && !(SIDE / 5..4 * SIDE / 5).contains(&column) {
                (NexusRigidBody::Fixed, pinned)
            } else {
                (
                    NexusRigidBody::Dynamic,
                    free[(column / 7 + row / 7) % free.len()],
                )
            };
            let child = commands
                .spawn((
                    kind,
                    collider.clone(),
                    color,
                    Mesh2d(ball.clone()),
                    Transform::from_xyz(column as f32, -(row as f32), 0.0),
                ))
                .id();
            let mut connect = |parent, anchor_child| {
                commands.spawn(NexusJoint {
                    parent,
                    child,
                    anchor_parent: Vec2::ZERO,
                    anchor_child,
                    kind: NexusJointKind::Revolute { limits: None },
                });
            };
            if row > 0 {
                connect(bodies[bodies.len() - 1], Vec2::Y);
            }
            if column > 0 {
                connect(bodies[bodies.len() - SIDE], Vec2::NEG_X);
            }
            bodies.push(child);

            let name = match (column, row) {
                (0, 0) => "sheet-pin",
                (175, 174) => "sheet-parent",
                (175, 175) => "sheet-child",
                (176, 175) => "sheet-neighbor",
                _ => continue,
            };
            inspect.0.push((name, child));
        }
    }
    let selected: Vec<_> = inspect.0.iter().map(|&(_, entity)| entity).collect();
    status.observe(&selected).expect("spherical sample bodies");
    common::camera(&mut commands, Vec2::new(174.5, -174.5), 380.0);
}
