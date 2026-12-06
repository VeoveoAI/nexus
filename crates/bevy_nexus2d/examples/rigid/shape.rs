//! Shared procedural 2D collider and mesh assets.

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_nexus2d::{NexusCollider, NexusCollisionGeometry};
use nexus2d::rapier::parry::shape::SharedShape;

pub(crate) fn seeded_hulls(meshes: &mut Assets<Mesh>) -> Vec<(NexusCollider, Handle<Mesh>)> {
    let mut random = oorandom::Rand32::new(42);
    (0..5)
        .map(|_| {
            let mut points: Vec<_> = (0..10)
                .map(|_| Vec2::new(random.rand_float() - 0.5, random.rand_float() - 0.5) * 2.0)
                .collect();
            let hull = SharedShape::convex_hull(&points).expect("seeded polygon");
            let center = hull.mass_properties(1.0).local_com;
            points.iter_mut().for_each(|point| *point -= center);
            let hull = SharedShape::convex_hull(&points).expect("centered seeded polygon");
            let poly = hull.as_convex_polygon().expect("seeded convex polygon");
            let mesh = meshes.add(hull_mesh(poly.points()));
            let geometry = NexusCollisionGeometry::try_from(hull).expect("prepared seeded polygon");
            (NexusCollider::shared(geometry), mesh)
        })
        .collect()
}

fn hull_mesh(points: &[Vec2]) -> Mesh {
    let indices = (1..points.len() as u32 - 1)
        .flat_map(|i| [0, i, i + 1])
        .collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        points.iter().map(|p| [p.x, p.y, 0.0]).collect::<Vec<_>>(),
    )
    .with_inserted_indices(Indices::U32(indices))
}
