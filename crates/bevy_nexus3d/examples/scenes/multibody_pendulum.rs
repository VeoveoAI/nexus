//! The upstream twenty-link reduced-coordinate pendulum.

use crate::common;

use bevy::prelude::*;
use bevy_nexus3d::{
    InteractionGroups, NexusCollider, NexusFixedInput, NexusJoint, NexusJointKind,
    NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody, NexusVisual, RevoluteJointBuilder,
};

const LINKS: usize = 20;
const LINK_LENGTH: f32 = 2.0;
const HALF_WIDTH: f32 = 0.4;
const ANCHOR_OFFSET: Vec3 = Vec3::new(LINK_LENGTH * 0.8, 0.0, 0.0);

pub(crate) fn run() -> AppExit {
    common::app(
        "Multibody Pendulum (20 links)",
        NexusPhysicsSettings {
            body_capacity: (LINKS + 1) as u32,
            collision_pair_capacity: 4_096,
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
    let inspect_tail = common::option("inspect").as_deref() == Some("tail");
    let root_size = HALF_WIDTH * 2.0;
    let root = commands
        .spawn((
            NexusRigidBody::Fixed,
            NexusCollider::cuboid(Vec3::splat(HALF_WIDTH)),
            NexusVisual::default(),
            Mesh3d(meshes.add(Cuboid::new(root_size, root_size, root_size))),
            MeshMaterial3d(materials.add(Color::srgb(0.76, 0.81, 0.87))),
        ))
        .id();
    if !inspect_tail {
        inspect.name(root, "pendulum-root");
    }
    let link_mesh = meshes.add(Cuboid::new(LINK_LENGTH, root_size, root_size));
    let link = materials.add(Color::srgb(0.24, 0.66, 0.77));
    let tip = materials.add(Color::srgb(0.94, 0.58, 0.27));
    let collider = NexusCollider {
        collision_groups: InteractionGroups::none(),
        ..NexusCollider::cuboid(Vec3::new(LINK_LENGTH * 0.5, HALF_WIDTH, HALF_WIDTH))
    };
    let mut parent = root;
    for index in 1..=LINKS {
        let material = if index == LINKS { &tip } else { &link };
        let child = commands
            .spawn((
                NexusRigidBody::Dynamic,
                collider.clone(),
                Transform::from_xyz(index as f32 * LINK_LENGTH, 0.0, 0.0),
                NexusVisual::default(),
                Mesh3d(link_mesh.clone()),
                MeshMaterial3d(material.clone()),
            ))
            .id();
        let parent_anchor = if index == 1 {
            Vec3::ZERO
        } else {
            ANCHOR_OFFSET
        };
        commands.spawn(NexusJoint {
            parent,
            child,
            kind: NexusJointKind::Multibody,
            data: RevoluteJointBuilder::new(Vec3::Z)
                .local_anchor1(parent_anchor)
                .local_anchor2(-ANCHOR_OFFSET)
                .into(),
        });
        parent = child;
        let name = match (inspect_tail, index) {
            (false, 1) => "pendulum-link-1",
            (false, 2) => "pendulum-link-2",
            (true, 17) => "pendulum-link-17",
            (true, 18) => "pendulum-link-18",
            (true, 19) => "pendulum-link-19",
            (_, LINKS) => "pendulum-tip",
            _ => continue,
        };
        inspect.name(child, name);
    }
    status.observe(&inspect.0).expect("pendulum sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(25.0, 9.0, 94.0),
        Vec3::new(16.0, -24.0, 0.0),
        Vec3::Y,
    );
}
