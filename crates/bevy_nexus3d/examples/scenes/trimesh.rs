//! The upstream seeded convex bodies over a fixed triangulated heightfield.

use crate::{
    common,
    rigid_shape::{primitive_shapes, seeded_hulls, surface_mesh},
};

use bevy::prelude::*;
use bevy_nexus3d::{
    FrictionModel, NexusCollider, NexusCollisionGeometry, NexusFixedInput, NexusPhysicsSettings,
    NexusPhysicsStatus, NexusRigidBody, NexusVisual,
};
use nexus_rbd3d::{
    math::Vector,
    parry::{
        shape::{HeightField, SharedShape, TriMeshFlags},
        utils::Array2,
    },
};

pub(crate) fn run() -> AppExit {
    common::app(
        "Trimesh (14,200)",
        NexusPhysicsSettings {
            body_capacity: 14_201,
            collision_pair_capacity: 200_000,
            friction_model: FrictionModel::Coulomb,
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
    let hulls = seeded_hulls(&mut meshes);
    let primitives = primitive_shapes(&mut meshes);
    let colors = [
        Color::srgb(0.20, 0.62, 0.81),
        Color::srgb(0.96, 0.58, 0.20),
        Color::srgb(0.21, 0.75, 0.58),
        Color::srgb(0.66, 0.48, 0.90),
        Color::srgb(0.87, 0.38, 0.32),
        Color::srgb(0.81, 0.70, 0.32),
    ]
    .map(|color| materials.add(color));

    for j in 0..40 {
        for i in -10..10 {
            for k in -10..10 {
                let shape = j % 6;
                let (collider, mesh) = if let Some(primitive) = primitives.get(shape) {
                    primitive
                } else {
                    if i % 2 == 0 || k % 2 == 0 {
                        continue;
                    }
                    &hulls[((i + 10) as usize + (k + 10) as usize) % hulls.len()]
                };
                let entity = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        collider.clone(),
                        NexusVisual::default(),
                        Transform::from_xyz(
                            i as f32 * 1.1 + j as f32 * 0.01,
                            j as f32 * 1.6 + 2.0,
                            k as f32 * 1.1 + j as f32 * 0.01,
                        ),
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(colors[shape].clone()),
                    ))
                    .id();
                let name = match (j, i, k) {
                    (0, 0, 0) => "terrain-cylinder",
                    (1, 0, 0) => "terrain-box",
                    (4, 0, 0) => "terrain-ball",
                    (5, 1, 1) => "terrain-hull",
                    _ => continue,
                };
                inspect.name(entity, name);
            }
        }
    }

    const SUBDIVISIONS: usize = 20;
    let size = Vector::new(100.0, 1.0, 100.0);
    let heights = Array2::from_fn(SUBDIVISIONS + 1, SUBDIVISIONS + 1, |i, j| {
        if i == 0 || j == 0 || i == SUBDIVISIONS || j == SUBDIVISIONS {
            10.0
        } else {
            let x = i as f32 * size.x / SUBDIVISIONS as f32;
            let z = j as f32 * size.z / SUBDIVISIONS as f32;
            x.sin() + z.cos()
        }
    });
    let (vertices, indices) = HeightField::new(heights, size).to_trimesh();
    let terrain =
        SharedShape::trimesh_with_flags(vertices, indices, TriMeshFlags::MERGE_DUPLICATE_VERTICES)
            .expect("authored triangulated heightfield");
    let geometry = terrain.as_trimesh().expect("heightfield triangle mesh");
    let mesh = meshes.add(surface_mesh(
        geometry.vertices(),
        geometry.indices().iter().flatten().copied().collect(),
    ));
    commands.spawn((
        NexusRigidBody::Fixed,
        NexusCollider::shared(NexusCollisionGeometry::try_from(terrain).expect("prepared terrain")),
        NexusVisual::default(),
        Mesh3d(mesh),
        MeshMaterial3d(materials.add(Color::srgb(0.30, 0.36, 0.40))),
    ));
    status
        .observe(&inspect.0)
        .expect("terrain sample selection");
    common::camera(
        &mut commands,
        Vec3::new(34., 38., 38.),
        Vec3::new(0., 11., 0.),
        Vec3::Y,
    );
}
