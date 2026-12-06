//! 11,400 ten-link chains constrained by alternating planar sliders from `rbd_joint_prismatic2.rs`.

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusJoint, NexusJointKind, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusRigidBody, NexusVisual,
};

use crate::common;

const ROWS: usize = 38;
const COLUMNS: usize = 300;
const LINKS: usize = 10;
const BODIES: usize = ROWS * COLUMNS * (LINKS + 1);
const JOINTS: usize = ROWS * COLUMNS * LINKS;

pub(crate) fn run() -> AppExit {
    common::app(
        "Prismatic Joints (2D)",
        NexusPhysicsSettings {
            body_capacity: BODIES as u32,
            joint_capacity: JOINTS as u32,
            collision_pair_capacity: 220_000,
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
    let cube = meshes.add(Rectangle::new(0.8, 0.8));
    let collider = NexusCollider::rectangle(Vec2::splat(0.4));
    let fixed = NexusVisual(Color::srgb(0.78, 0.81, 0.86).to_linear());
    let links = [
        NexusVisual(Color::srgb(0.29, 0.70, 0.85).to_linear()),
        NexusVisual(Color::srgb(0.83, 0.67, 0.39).to_linear()),
    ];
    let axes = [Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0)]
        .map(|v| Dir2::new(v).expect("diagonal slide axis"));
    let mut selected = [Entity::PLACEHOLDER; 4];
    for row in 0..ROWS {
        let y = row as f32 * (LINKS as f32 + 2.0) * 2.0;
        for column in 0..COLUMNS {
            let x = column as f32 * 4.0;
            let sample = (row, column) == (0, 0);
            let mut parent = commands
                .spawn((
                    NexusRigidBody::Fixed,
                    collider.clone(),
                    fixed,
                    Mesh2d(cube.clone()),
                    Transform::from_xyz(x, y, 0.0),
                ))
                .id();
            if sample {
                selected[0] = parent;
            }
            for index in 0..LINKS {
                let child = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        collider.clone(),
                        links[index % 2],
                        Mesh2d(cube.clone()),
                        Transform::from_xyz(x, y - (index + 1) as f32, 0.0),
                    ))
                    .id();
                commands.spawn(NexusJoint {
                    parent,
                    child,
                    anchor_parent: Vec2::ZERO,
                    anchor_child: Vec2::Y,
                    kind: NexusJointKind::Prismatic {
                        axis: axes[index % 2],
                        limits: Some([-1.5, 1.5]),
                    },
                });
                if sample && let Some(slot) = selected.get_mut(index + 1) {
                    *slot = child;
                }
                parent = child;
            }
        }
    }
    inspect.0.extend(
        [
            "slider-anchor",
            "slider-link-1",
            "slider-link-2",
            "slider-link-3",
        ]
        .into_iter()
        .zip(selected),
    );
    status.observe(&selected).expect("prismatic sample bodies");
    common::camera(&mut commands, Vec2::new(35.0, 30.0), 95.0);
}
