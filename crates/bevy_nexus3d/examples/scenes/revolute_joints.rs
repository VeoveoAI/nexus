//! Shared authoring for the upstream single and batched revolute chains.

use bevy::prelude::*;
use bevy_nexus3d::{
    FrictionModel, NexusCollider, NexusEnvironment, NexusJoint, NexusJointKind,
    NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody, NexusVisual, RevoluteJointBuilder,
};

use crate::common;

const DEPTH: usize = 10;
const LEVELS: usize = 4;
const COLUMNS: usize = 50;
const BLOCKS: usize = 10;
const SHIFT: f32 = 2.0;
const CHAINS: usize = DEPTH * LEVELS * COLUMNS;

pub(crate) fn run(batched: bool) -> AppExit {
    let batch = batched.then(|| common::BatchSelection::from_options(CHAINS as u32));
    let chains = batch.map_or(CHAINS, |batch| batch.count as usize);
    let mut app = common::app(
        if batched {
            "Revolute Joints (Batched)"
        } else {
            "Revolute Joints"
        },
        NexusPhysicsSettings {
            environment_count: batch.map_or(1, |batch| batch.count),
            body_capacity: (chains * (1 + 4 * BLOCKS)) as u32,
            friction_model: FrictionModel::Simplified,
            collision_pair_capacity: if batched { 32 } else { 240_000 },
            ..default()
        },
    );
    if let Some(batch) = batch {
        app.insert_resource(batch);
    }
    app.add_systems(Startup, setup).run()
}

fn chain_grid(index: usize) -> (usize, usize, usize) {
    (
        index / (COLUMNS * LEVELS),
        index / COLUMNS % LEVELS,
        index % COLUMNS,
    )
}

fn anchor(index: usize) -> Vec3 {
    let (depth, level, column) = chain_grid(index);
    Vec3::new(
        (column as f32 - COLUMNS as f32 / 2.0) * SHIFT * 4.0,
        level as f32 * SHIFT * BLOCKS as f32 * 3.0,
        (depth as f32 - DEPTH as f32 / 2.0) * BLOCKS as f32 * SHIFT * 2.1,
    )
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
    batch: Option<Res<common::BatchSelection>>,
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
    let count = batch.as_ref().map_or(CHAINS, |batch| batch.count as usize);
    let inspected = batch.as_ref().map_or(0, |batch| batch.selected.0 as usize);
    for index in 0..count {
        let (depth, level, column) = chain_grid(index);
        let [x, y, z] = anchor(index).to_array();
        let sample = index == inspected;
        let environment = batch.as_ref().map(|_| NexusEnvironment(index as u32));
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
        if let Some(environment) = environment {
            commands.entity(parent).insert(environment);
        }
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
                let entity = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        collider.clone(),
                        Transform::from_translation(position),
                        NexusVisual::default(),
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(material.clone()),
                    ))
                    .id();
                if let Some(environment) = environment {
                    commands.entity(entity).insert(environment);
                }
                entity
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
    for (body, name) in selected.into_iter().zip([
        "hinge-anchor",
        "hinge-link-1",
        "hinge-link-2",
        "hinge-link-3",
    ]) {
        inspect.name(body, name);
    }
    status.observe(&selected).expect("revolute sample bodies");
    let view_offset = anchor(inspected) - anchor(0);
    common::camera(
        &mut commands,
        Vec3::new(-240.0, 28.0, -240.0) + view_offset,
        Vec3::new(-169.0, -8.0, -176.0) + view_offset,
        Vec3::Y,
    );
}
