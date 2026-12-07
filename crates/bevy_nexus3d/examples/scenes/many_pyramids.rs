//! Shared authoring for the single-world and batched two-bank pyramid scenes.

use bevy::prelude::*;
use bevy_nexus3d::{
    FrictionModel, NexusCollider, NexusEnvironment, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusRigidBody, NexusVisual,
};

use crate::common;

const PILES_PER_BANK: usize = 40;
const LAYERS: usize = 60;
const BODIES_PER_PAIR: usize = LAYERS * (LAYERS + 1);

pub(crate) fn run(batched: bool) -> AppExit {
    let batch = batched.then(|| common::BatchSelection::from_options(PILES_PER_BANK as u32));
    let piles = batch.map_or(PILES_PER_BANK, |batch| batch.count as usize);
    let floors = if batched { piles } else { 1 };
    let mut app = common::app(
        if batched {
            "Many Pyramids (Batched)"
        } else {
            "Many Pyramids"
        },
        NexusPhysicsSettings {
            environment_count: batch.map_or(1, |batch| batch.count),
            body_capacity: (floors + piles * BODIES_PER_PAIR) as u32,
            friction_model: FrictionModel::Simplified,
            collision_pair_capacity: if batched { 11_000 } else { 600_000 },
            solver_coloring_round_floor: Some(128),
            observe_body_bounds: true,
            ..default()
        },
    );
    if let Some(batch) = batch {
        app.insert_resource(batch);
    }
    app.add_systems(Startup, setup).run()
}

fn row_z(row: usize, piles: usize) -> f32 {
    (row as f32 - piles as f32 / 2.0) * 4.0
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
    batch: Option<Res<common::BatchSelection>>,
) {
    let piles = batch
        .as_ref()
        .map_or(PILES_PER_BANK, |batch| batch.count as usize);
    let floor = Vec3::new(100.0, 0.1, piles as f32 * 4.0 / 2.0 + 100.0);
    let floor_mesh = meshes.add(Cuboid::from_size(floor * 2.0));
    let floor_material = materials.add(Color::srgb(0.30, 0.39, 0.51));
    let front = batch.as_ref().map_or(0, |batch| batch.selected.0 as usize);
    let back = if batch.is_some() { front } else { piles - 1 };

    let cube = meshes.add(Cuboid::default());
    let collider = NexusCollider::cuboid(Vec3::splat(0.5));
    let colors = [
        Color::srgb(0.31, 0.72, 0.83),
        Color::srgb(0.48, 0.62, 0.91),
        Color::srgb(0.86, 0.59, 0.42),
        Color::srgb(0.72, 0.51, 0.77),
    ]
    .map(|color| materials.add(color));
    let inspect_floor = batch.is_some() && common::option("inspect").as_deref() == Some("floor");
    let mut selected = [Entity::PLACEHOLDER; 4];
    for pile in 0..piles {
        let environment = batch.as_ref().map(|_| NexusEnvironment(pile as u32));
        if pile == 0 || environment.is_some() {
            let entity = common::spawn_in(
                &mut commands,
                (
                    NexusRigidBody::Fixed,
                    NexusCollider::cuboid(floor),
                    Transform::from_xyz(0.0, -0.1, 0.0),
                ),
                environment,
            );
            if inspect_floor && pile == front {
                selected[3] = entity;
            }
            // All isolated floors coincide visually. Render the one with geometry
            // and pose shared by every world, without redundant depth draws.
            if pile == 0 {
                commands.entity(entity).insert((
                    NexusVisual::default(),
                    Mesh3d(floor_mesh.clone()),
                    MeshMaterial3d(floor_material.clone()),
                ));
            }
        }
        let z = row_z(pile, piles);
        for (bank, x) in [0.0, -75.0].into_iter().enumerate() {
            for layer in 0..LAYERS {
                for column in layer..LAYERS {
                    let (i, j) = (layer as f32, column as f32);
                    let position = Vec3::new(i / 2.0 + (j - i), i, 0.0) + Vec3::new(x, 0.5, z);
                    let entity = common::spawn_in(
                        &mut commands,
                        (
                            NexusRigidBody::Dynamic,
                            collider.clone(),
                            Transform::from_translation(position),
                            NexusVisual::default(),
                            Mesh3d(cube.clone()),
                            MeshMaterial3d(colors[(2 * bank + pile % 2) % colors.len()].clone()),
                        ),
                        environment,
                    );
                    match (bank, layer, column) {
                        (0, 0, 30) if pile == front => selected[0] = entity,
                        (0, 59, 59) if pile == front => selected[1] = entity,
                        (1, 0, 30) if pile == back => selected[2] = entity,
                        (1, 59, 59) if pile == back && !inspect_floor => selected[3] = entity,
                        _ => {}
                    }
                }
            }
        }
    }
    for (entity, name) in selected.into_iter().zip([
        "pyramid-front-base",
        "pyramid-front-apex",
        "pyramid-back-base",
        if inspect_floor {
            "floor"
        } else {
            "pyramid-back-apex"
        },
    ]) {
        inspect.name(entity, name);
    }
    status.observe(&selected).expect("many pyramids samples");
    let view_offset = batch
        .as_ref()
        .map_or(Vec3::ZERO, |_| Vec3::Z * row_z(front, piles));
    common::camera(
        &mut commands,
        Vec3::new(207.0, 152.0, 248.0) + view_offset,
        Vec3::new(-10.0, 22.0, 0.0) + view_offset,
        Vec3::Y,
    );
}
