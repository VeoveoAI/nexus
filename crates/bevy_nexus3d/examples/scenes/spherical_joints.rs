//! A pinned 301 × 200 ball lattice under falling boxes, from `rbd_joint_ball3.rs`.

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusJoint, NexusJointKind, NexusPhysicsSettings,
    NexusPhysicsStatus, NexusRigidBody, NexusVisual, SphericalJointBuilder,
};

use crate::common;

const WIDTH: usize = 301;
const DEPTH: usize = 200;
const LOAD_ROWS: usize = 10;
const BODIES: usize = WIDTH * DEPTH + (WIDTH / 3) * (DEPTH / 6) * LOAD_ROWS;

pub(crate) fn run() -> AppExit {
    common::app(
        "Spherical Joints",
        NexusPhysicsSettings {
            body_capacity: BODIES as u32,
            collision_pair_capacity: 350_000,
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
    let center = Vec3::new(WIDTH as f32 / 2.0, 0.0, DEPTH as f32 / 2.0);
    let pin_collider = NexusCollider::cuboid(Vec3::splat(0.4));
    let mut node_collider = NexusCollider::ball(0.4);
    node_collider.density = 40.0;
    let pin_mesh = meshes.add(Cuboid::new(0.8, 0.8, 0.8));
    let ball_mesh = meshes.add(Sphere::new(0.4).mesh().ico(1).expect("sphere mesh"));
    let pin_material = materials.add(Color::srgb(0.95, 0.74, 0.44));
    let sheet = [Color::srgb(0.31, 0.69, 0.86), Color::srgb(0.39, 0.56, 0.82)]
        .map(|color| materials.add(color));
    let mut bodies = Vec::with_capacity(WIDTH * DEPTH);
    for column in 0..WIDTH {
        for row in 0..DEPTH {
            // Keep the source's width/depth constants in both edge tests.
            let fixed = ((row == 0 || row == DEPTH - 1)
                && (column % 4 == 0 || column == DEPTH - 1))
                || ((column == 0 || column == WIDTH - 1) && (row % 4 == 0 || row == WIDTH - 1));
            let (kind, collider, mesh, material) = if fixed {
                (
                    NexusRigidBody::Fixed,
                    &pin_collider,
                    &pin_mesh,
                    &pin_material,
                )
            } else {
                (
                    NexusRigidBody::Dynamic,
                    &node_collider,
                    &ball_mesh,
                    &sheet[(column / 8 + row / 8) % 2],
                )
            };
            let child = commands
                .spawn((
                    kind,
                    collider.clone(),
                    Transform::from_translation(Vec3::new(column as f32, 0.0, row as f32) - center),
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
                    data: SphericalJointBuilder::new().local_anchor2(anchor).into(),
                });
            };
            if row > 0 {
                connect(bodies[bodies.len() - 1], Vec3::NEG_Z);
            }
            if column > 0 {
                connect(bodies[bodies.len() - DEPTH], Vec3::NEG_X);
            }
            bodies.push(child);
            let name = match (column, row) {
                (0, 0) => "sheet-pin",
                (150, 99) => "sheet-parent",
                (150, 100) => "sheet-child",
                _ => continue,
            };
            inspect.name(child, name);
        }
    }

    let size = 0.4 * 2.5;
    let load_collider = NexusCollider::cuboid(Vec3::splat(size));
    let load_mesh = meshes.add(Cuboid::from_size(Vec3::splat(size * 2.0)));
    let load = materials.add(Color::srgb(0.88, 0.58, 0.36));
    let load_width = WIDTH / 3;
    let load_depth = DEPTH / 6;
    for column in 0..load_width {
        for row in 0..load_depth {
            for layer in 0..LOAD_ROWS {
                let body = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        load_collider.clone(),
                        Transform::from_xyz(
                            (column as f32 - load_width as f32 / 2.0) * size * 2.1,
                            layer as f32 * size * 2.1 + 2.0,
                            (row as f32 - load_depth as f32 / 2.0) * size * 2.1,
                        ),
                        NexusVisual::default(),
                        Mesh3d(load_mesh.clone()),
                        MeshMaterial3d(load.clone()),
                    ))
                    .id();
                if (column, row, layer) == (50, 16, 0) {
                    inspect.name(body, "sheet-load");
                }
            }
        }
    }
    status.observe(&inspect.0).expect("spherical sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(131.0, 145.0, 144.0),
        Vec3::new(0.0, 5.0, 0.0),
        Vec3::Y,
    );
}
