//! The upstream grid of chains with alternating, limited impulse sliders.

use crate::common;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusJoint, NexusJointKind, NexusPhysicsSettings,
    NexusPhysicsStatus, NexusRigidBody, NexusVisual, PrismaticJointBuilder,
};

const DEPTH: usize = 20;
const ROWS: usize = 20;
const COLUMNS: usize = 30;
const LINKS: usize = 10;
const SHIFT: f32 = 1.0;
const HALF_WIDTH: f32 = 0.4;
const BODIES: usize = DEPTH * ROWS * COLUMNS * (LINKS + 1);

pub(crate) fn run() -> AppExit {
    common::app(
        "Prismatic Joints (120,000 sliders)",
        NexusPhysicsSettings {
            body_capacity: BODIES as u32,
            collision_pair_capacity: 36_000,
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
    let (sample_chain, names) = if common::option("inspect").as_deref() == Some("tail") {
        (
            (DEPTH - 1, ROWS - 1, COLUMNS - 1),
            [
                "prismatic-tail-anchor",
                "prismatic-tail-link-1",
                "prismatic-tail-link-2",
                "prismatic-tail-link-3",
            ],
        )
    } else {
        (
            (0, 0, 0),
            [
                "prismatic-anchor",
                "prismatic-link-1",
                "prismatic-link-2",
                "prismatic-link-3",
            ],
        )
    };
    let size = HALF_WIDTH * 2.0;
    let cube = meshes.add(Cuboid::new(size, size, size));
    let fixed = materials.add(Color::srgb(0.74, 0.79, 0.85));
    let sliders = [
        Color::srgb(0.26, 0.61, 0.76),
        Color::srgb(0.38, 0.70, 0.57),
        Color::srgb(0.87, 0.57, 0.34),
    ]
    .map(|color| materials.add(color));
    let collider = NexusCollider::cuboid(Vec3::splat(HALF_WIDTH));
    let child_anchor = Vec3::new(0.0, 0.0, -SHIFT);
    let axes = [Vec3::new(1.0, 1.0, 0.0), Vec3::new(-1.0, 1.0, 0.0)].map(Vec3::normalize);
    for depth in 0..DEPTH {
        let z = depth as f32 * SHIFT * (LINKS as f32 + 2.0);
        for row in 0..ROWS {
            let y = row as f32 * SHIFT * LINKS as f32 * 2.0;
            for column in 0..COLUMNS {
                let x = column as f32 * SHIFT * 4.0;
                let sample_this_chain = (depth, row, column) == sample_chain;
                let slider = &sliders[(depth + row + column) % sliders.len()];
                let mut parent = commands
                    .spawn((
                        NexusRigidBody::Fixed,
                        collider.clone(),
                        Transform::from_xyz(x, y, z),
                        NexusVisual::default(),
                        Mesh3d(cube.clone()),
                        MeshMaterial3d(fixed.clone()),
                    ))
                    .id();
                if sample_this_chain {
                    inspect.name(parent, names[0]);
                }
                for index in 0..LINKS {
                    let child = commands
                        .spawn((
                            NexusRigidBody::Dynamic,
                            collider.clone(),
                            Transform::from_xyz(x, y, z + (index + 1) as f32 * SHIFT),
                            NexusVisual::default(),
                            Mesh3d(cube.clone()),
                            MeshMaterial3d(slider.clone()),
                        ))
                        .id();
                    commands.spawn(NexusJoint {
                        parent,
                        child,
                        kind: NexusJointKind::Impulse,
                        data: PrismaticJointBuilder::new(axes[index % 2])
                            .local_anchor2(child_anchor)
                            .limits([-2.0, 0.0])
                            .into(),
                    });
                    parent = child;
                    if sample_this_chain && let Some(&name) = names.get(index + 1) {
                        inspect.name(child, name);
                    }
                }
            }
        }
    }
    status.observe(&inspect.0).expect("prismatic sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(-34.0, 30.0, -37.0),
        Vec3::new(13.0, 17.0, 17.0),
        Vec3::Y,
    );
}
