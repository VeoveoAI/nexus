//! Shared procedural 3D collider and mesh assets.

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_nexus3d::{NexusCollider, NexusCollisionGeometry};
use nexus_rbd3d::{
    math::Vector,
    parry::shape::{ConvexPolyhedron, SharedShape},
};

pub(crate) fn seeded_hulls(meshes: &mut Assets<Mesh>) -> Vec<(NexusCollider, Handle<Mesh>)> {
    let mut random = oorandom::Rand32::new(42);
    (0..5)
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
        .collect()
}

pub(crate) fn primitive_shapes(meshes: &mut Assets<Mesh>) -> [(NexusCollider, Handle<Mesh>); 5] {
    [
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
    ]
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

pub(crate) fn surface_mesh(vertices: &[Vector], indices: Vec<u32>) -> Mesh {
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
