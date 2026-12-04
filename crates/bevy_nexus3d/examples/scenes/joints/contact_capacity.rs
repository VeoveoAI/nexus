use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusJoint, NexusJointKind, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusRigidBody, NexusVisual, PrismaticJointBuilder,
};

use crate::common;

pub fn run(capacity: u32) -> AppExit {
    common::app(
        "Multibody contact capacity",
        NexusPhysicsSettings {
            body_capacity: 10,
            collision_pair_capacity: 128,
            multibody_contact_capacity: capacity,
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let cube = meshes.add(Cuboid::new(1.0, 1.0, 1.0));
    let fixed = materials.add(Color::srgb(0.33, 0.42, 0.48));
    let plate = materials.add(Color::srgb(0.88, 0.52, 0.26));
    let mut body = |kind, position, half_extents: Vec3, material: &Handle<StandardMaterial>| {
        commands
            .spawn((
                kind,
                NexusCollider::cuboid(half_extents),
                NexusVisual::default(),
                Transform::from_translation(position).with_scale(half_extents * 2.0),
                Mesh3d(cube.clone()),
                MeshMaterial3d(material.clone()),
            ))
            .id()
    };
    for x in [-3.0, -1.0, 1.0, 3.0] {
        for z in [-0.75, 0.75] {
            body(
                NexusRigidBody::Fixed,
                Vec3::new(x, -0.2, z),
                Vec3::new(0.42, 0.2, 0.33),
                &fixed,
            );
        }
    }
    let anchor = Vec3::new(0.0, 4.0, 0.0);
    let plate_start = Vec3::new(0.0, 0.7, 0.0);
    let parent = body(NexusRigidBody::Fixed, anchor, Vec3::splat(0.15), &fixed);
    let child = body(
        NexusRigidBody::Dynamic,
        plate_start,
        Vec3::new(4.0, 0.5, 1.4),
        &plate,
    );
    commands.spawn(NexusJoint {
        parent,
        child,
        kind: NexusJointKind::Multibody,
        data: PrismaticJointBuilder::new(Vec3::Y)
            .local_anchor2(anchor - plate_start)
            .into(),
    });
    inspect.name(parent, "prismatic anchor");
    inspect.name(child, "contact plate");
    status
        .observe(&inspect.0)
        .expect("contact audit sample bodies");
    common::camera(
        &mut commands,
        Vec3::new(8.0, 5.0, 7.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::Y,
    );
}
