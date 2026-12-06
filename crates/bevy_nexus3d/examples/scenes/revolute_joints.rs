//! The upstream 2,000 anchored forty-hinge chains from `rbd_joint_revolute3.rs`.

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusJoint, NexusJointKind, NexusPhysicsSettings,
    NexusPhysicsStatus, NexusRigidBody, NexusVisual, RevoluteJointBuilder,
};

use crate::common;

const DEPTH: usize = 10;
const LEVELS: usize = 4;
const COLUMNS: usize = 50;
const BLOCKS: usize = 10;
const SHIFT: f32 = 2.0;
const BODIES: usize = DEPTH * LEVELS * COLUMNS * (1 + 4 * BLOCKS);

pub(crate) fn run() -> AppExit {
    common::app(
        "Revolute Joints",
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
    let mesh = meshes.add(Cuboid::new(0.8, 0.8, 0.8));
    let collider = NexusCollider::cuboid(Vec3::splat(0.4));
    let fixed = materials.add(Color::srgb(0.77, 0.79, 0.85));
    let links = [
        Color::srgb(0.29, 0.68, 0.85),
        Color::srgb(0.53, 0.49, 0.87),
        Color::srgb(0.88, 0.56, 0.44),
        Color::srgb(0.37, 0.73, 0.64),
    ]
    .map(|color| materials.add(color));
    let joint = [
        RevoluteJointBuilder::new(Vec3::Z).local_anchor2(Vec3::new(0.0, 0.0, -SHIFT)),
        RevoluteJointBuilder::new(Vec3::X).local_anchor2(Vec3::new(-SHIFT, 0.0, 0.0)),
        RevoluteJointBuilder::new(Vec3::Z).local_anchor2(Vec3::new(0.0, 0.0, -SHIFT)),
        RevoluteJointBuilder::new(Vec3::X).local_anchor2(Vec3::new(SHIFT, 0.0, 0.0)),
    ];
    let mut selected = [Entity::PLACEHOLDER; 4];
    for depth in 0..DEPTH {
        for level in 0..LEVELS {
            let y = level as f32 * SHIFT * BLOCKS as f32 * 3.0;
            for column in 0..COLUMNS {
                let x = (column as f32 - COLUMNS as f32 / 2.0) * SHIFT * 4.0;
                let z = (depth as f32 - DEPTH as f32 / 2.0) * BLOCKS as f32 * SHIFT * 2.1;
                let sample = (depth, level, column) == (0, 0, 0);
                let mut parent = commands
                    .spawn((
                        NexusRigidBody::Fixed,
                        collider.clone(),
                        Transform::from_xyz(x, y, z),
                        NexusVisual::default(),
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(fixed.clone()),
                    ))
                    .id();
                if sample {
                    selected[0] = parent;
                }
                for block in 0..BLOCKS {
                    let z = z + block as f32 * SHIFT * 2.0 + SHIFT;
                    let positions = [
                        Vec3::new(x, y, z),
                        Vec3::new(x + SHIFT, y, z),
                        Vec3::new(x + SHIFT, y, z + SHIFT),
                        Vec3::new(x, y, z + SHIFT),
                    ];
                    let bodies = positions.map(|position| {
                        let material = &links[(depth + level + column + block) % links.len()];
                        commands
                            .spawn((
                                NexusRigidBody::Dynamic,
                                collider.clone(),
                                Transform::from_translation(position),
                                NexusVisual::default(),
                                Mesh3d(mesh.clone()),
                                MeshMaterial3d(material.clone()),
                            ))
                            .id()
                    });
                    for (index, child) in bodies.into_iter().enumerate() {
                        commands.spawn(NexusJoint {
                            parent,
                            child,
                            kind: NexusJointKind::Impulse,
                            data: joint[index].into(),
                        });
                        parent = child;
                    }
                    if sample && block == 0 {
                        selected[1..].copy_from_slice(&bodies[..3]);
                    }
                }
            }
        }
    }
    for (body, name) in selected.into_iter().zip([
        "hinge-anchor",
        "hinge-link-1",
        "hinge-link-2",
        "hinge-link-3",
    ]) {
        inspect.name(body, name);
    }
    status.observe(&selected).expect("revolute sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(-240.0, 28.0, -240.0),
        Vec3::new(-169.0, -8.0, -176.0),
        Vec3::Y,
    );
}
