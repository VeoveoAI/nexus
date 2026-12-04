//! The upstream seeded convex bodies over a fixed triangulated heightfield.

use crate::common;

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_nexus3d::{
    FrictionModel, NexusCollider, NexusCollisionGeometry, NexusFixedInput, NexusPhysicsSettings,
    NexusPhysicsStatus, NexusRigidBody, NexusVisual,
};
use nexus_rbd3d::{
    math::Vector,
    parry::{
        shape::{ConvexPolyhedron, HeightField, SharedShape, TriMeshFlags},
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
    let mut random = oorandom::Rand32::new(42);
    let hulls: Vec<_> = (0..5)
        .map(|_| {
            let mut points: Vec<_> = (0..10)
                .map(|_| {
                    Vector::new(
                        random.rand_float() - 0.5,
                        random.rand_float() - 0.5,
                        random.rand_float() - 0.5,
                    ) * 2.0
                })
                .collect();
            let hull = SharedShape::convex_hull(&points).expect("seeded hull");
            let center = hull.mass_properties(1.0).local_com;
            points.iter_mut().for_each(|point| *point -= center);
            let hull = SharedShape::convex_hull(&points).expect("centered seeded hull");
            let poly = hull
                .as_convex_polyhedron()
                .expect("seeded convex polyhedron");
            let visual = meshes.add(hull_mesh(poly));
            let geometry = NexusCollisionGeometry::try_from(hull).expect("prepared seeded hull");
            (NexusCollider::shared(geometry), visual)
        })
        .collect();
    let primitives = [
        (
            shared_primitive(SharedShape::cylinder(0.5, 0.5)),
            meshes.add(Cylinder::new(0.5, 1.0)),
        ),
        (
            NexusCollider::cuboid(Vec3::splat(0.5)),
            meshes.add(Cuboid::default()),
        ),
        (
            shared_primitive(SharedShape::cone(0.5, 0.5)),
            meshes.add(Cone {
                radius: 0.5,
                height: 1.0,
            }),
        ),
        (
            NexusCollider::capsule_y(0.4, 0.4),
            meshes.add(Capsule3d::new(0.4, 0.8)),
        ),
        (NexusCollider::ball(0.5), meshes.add(Sphere::new(0.5))),
    ];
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

fn shared_primitive(shape: SharedShape) -> NexusCollider {
    NexusCollider::shared(NexusCollisionGeometry::try_from(shape).expect("terrain primitive"))
}

fn hull_mesh(poly: &ConvexPolyhedron) -> Mesh {
    let mut triangles = Vec::new();
    let indices = poly.vertices_adj_to_face();
    for face in poly.faces() {
        let start = face.first_vertex_or_edge as usize;
        let vertices = &indices[start..start + face.num_vertices_or_edges as usize];
        for edge in vertices[1..].windows(2) {
            triangles.extend([vertices[0], edge[0], edge[1]]);
        }
    }
    surface_mesh(poly.points(), triangles)
}

fn surface_mesh(vertices: &[Vector], indices: Vec<u32>) -> Mesh {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vertices.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
    )
    .with_inserted_indices(Indices::U32(indices));
    mesh.compute_smooth_normals();
    mesh
}
