//! The upstream grid of 1,000 welded 10 × 10 sheets from `rbd_joint_fixed3.rs`.

use bevy::prelude::*;
use bevy_nexus3d::{
    FixedJointBuilder, NexusCollider, NexusFixedInput, NexusJoint, NexusJointKind,
    NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody, NexusVisual,
};

use crate::common;

const SIDE: usize = 10;
const COPIES: usize = 10;
const BODIES: usize = COPIES * COPIES * COPIES * SIDE * SIDE;

pub(crate) fn run() -> AppExit {
    common::app(
        "Fixed Joints",
        NexusPhysicsSettings {
            body_capacity: BODIES as u32,
            collision_pair_capacity: 240_000,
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
    let mesh = meshes.add(Sphere::new(0.4).mesh().ico(1).expect("sphere mesh"));
    let collider = NexusCollider::ball(0.4);
    let fixed = materials.add(Color::srgb(0.91, 0.75, 0.51));
    let sheets = [
        Color::srgb(0.29, 0.66, 0.85),
        Color::srgb(0.44, 0.57, 0.85),
        Color::srgb(0.36, 0.74, 0.70),
    ]
    .map(|color| materials.add(color));
    let mut bodies = Vec::with_capacity(SIDE * SIDE);
    for depth in 0..COPIES {
        let z = depth as f32 * (SIDE as f32 + 2.0);
        for level in 0..COPIES {
            let y = level as f32 * 3.0;
            for tile in 0..COPIES {
                let x = tile as f32 * SIDE as f32 * 2.0;
                bodies.clear();
                for column in 0..SIDE {
                    for row in 0..SIDE {
                        let (kind, material) = if row == 0
                            && (column % 4 == 0 && column != SIDE - 2 || column == SIDE - 1)
                        {
                            (NexusRigidBody::Fixed, &fixed)
                        } else {
                            (
                                NexusRigidBody::Dynamic,
                                &sheets[(level + depth + tile) % sheets.len()],
                            )
                        };
                        let child = commands
                            .spawn((
                                kind,
                                collider.clone(),
                                Transform::from_xyz(x + column as f32, y, z + row as f32),
                                NexusVisual::default(),
                                Mesh3d(mesh.clone()),
                                MeshMaterial3d(material.clone()),
                            ))
                            .id();
                        let mut connect = |parent, anchor| {
                            commands.spawn(NexusJoint {
                                parent,
                                child,
                                kind: NexusJointKind::Impulse,
                                data: FixedJointBuilder::new().local_anchor2(anchor).into(),
                            });
                        };
                        if row > 0 {
                            connect(bodies[bodies.len() - 1], Vec3::NEG_Z);
                        }
                        if column > 0 {
                            connect(bodies[bodies.len() - SIDE], Vec3::NEG_X);
                        }
                        bodies.push(child);
                        let name = match (depth, level, tile, column, row) {
                            (0, 0, 0, 0, 0) => "weld-pin",
                            (0, 0, 0, 4, 5) => "weld-parent",
                            (0, 0, 0, 5, 5) => "weld-child",
                            (0, 0, 0, 5, 6) => "weld-neighbor",
                            _ => continue,
                        };
                        inspect.name(child, name);
                    }
                }
            }
        }
    }
    status.observe(&inspect.0).expect("fixed sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(-35.0, 48.0, -44.0),
        Vec3::new(18.0, 9.0, 16.0),
        Vec3::Y,
    );
}
