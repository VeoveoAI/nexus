//! Two banks of forty 60-layer pyramids in the single world of `rbd_many_pyramids3.rs`.

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual,
};

use crate::common;

const PILES_PER_BANK: usize = 40;
const LAYERS: usize = 60;
const BODIES: usize = 1 + 2 * PILES_PER_BANK * LAYERS * (LAYERS + 1) / 2;

pub(crate) fn run() -> AppExit {
    common::app(
        "Many Pyramids",
        NexusPhysicsSettings {
            body_capacity: BODIES as u32,
            collision_pair_capacity: 600_000,
            solver_coloring_round_floor: Some(128),
            observe_body_bounds: true,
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
    let floor = Vec3::new(100.0, 0.1, PILES_PER_BANK as f32 * 4.0 / 2.0 + 100.0);
    commands.spawn((
        NexusRigidBody::Fixed,
        NexusCollider::cuboid(floor),
        Transform::from_xyz(0.0, -0.1, 0.0),
        NexusVisual::default(),
        Mesh3d(meshes.add(Cuboid::from_size(floor * 2.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.30, 0.39, 0.51))),
    ));

    let cube = meshes.add(Cuboid::default());
    let collider = NexusCollider::cuboid(Vec3::splat(0.5));
    let colors = [
        Color::srgb(0.31, 0.72, 0.83),
        Color::srgb(0.48, 0.62, 0.91),
        Color::srgb(0.86, 0.59, 0.42),
        Color::srgb(0.72, 0.51, 0.77),
    ]
    .map(|color| materials.add(color));
    let mut selected = [Entity::PLACEHOLDER; 4];
    for pile in 0..PILES_PER_BANK {
        let z = (pile as f32 - PILES_PER_BANK as f32 / 2.0) * 4.0;
        for (bank, x) in [0.0, -75.0].into_iter().enumerate() {
            for layer in 0..LAYERS {
                for column in layer..LAYERS {
                    let (i, j) = (layer as f32, column as f32);
                    let position = Vec3::new(i / 2.0 + (j - i), i, 0.0) + Vec3::new(x, 0.5, z);
                    let entity = commands
                        .spawn((
                            NexusRigidBody::Dynamic,
                            collider.clone(),
                            Transform::from_translation(position),
                            NexusVisual::default(),
                            Mesh3d(cube.clone()),
                            MeshMaterial3d(colors[(2 * bank + pile % 2) % colors.len()].clone()),
                        ))
                        .id();
                    match (pile, bank, layer, column) {
                        (0, 0, 0, 30) => selected[0] = entity,
                        (0, 0, 59, 59) => selected[1] = entity,
                        (39, 1, 0, 30) => selected[2] = entity,
                        (39, 1, 59, 59) => selected[3] = entity,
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
        "pyramid-back-apex",
    ]) {
        inspect.name(entity, name);
    }
    status.observe(&selected).expect("many pyramids samples");
    common::camera(
        &mut commands,
        Vec3::new(207.0, 152.0, 248.0),
        Vec3::new(-10.0, 22.0, 0.0),
        Vec3::Y,
    );
}
