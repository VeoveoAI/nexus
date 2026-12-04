use std::sync::Arc;

use bevy::prelude::*;
use nexus_rbd3d::{
    math::Vector,
    parry::shape::{SharedShape, TriMeshFlags, TypedShape},
};

/// Validated, immutable local collision geometry. Clone to use the same
/// geometry on several colliders while retaining independent poses and materials.
#[derive(Clone, Debug)]
pub struct NexusCollisionGeometry(SharedShape);

impl PartialEq for NexusCollisionGeometry {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0.0, &other.0.0)
    }
}

impl NexusCollisionGeometry {
    /// Build a convex hull from finite local coordinates.
    pub fn convex_hull(points: &[Vec3]) -> Result<Self, &'static str> {
        if points.iter().any(|point| !point.is_finite()) {
            return Err("Nexus hull vertices must be finite");
        }
        let points: Vec<_> = points
            .iter()
            .map(|point| Vector::from_array(point.to_array()))
            .collect();
        SharedShape::convex_hull(&points)
            .ok_or("Nexus hull needs a nondegenerate volume")?
            .try_into()
    }

    /// Build fixed triangle-mesh geometry. Use flags that produce pseudo-normals,
    /// such as `TriMeshFlags::MERGE_DUPLICATE_VERTICES`.
    pub fn trimesh(
        vertices: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
        flags: TriMeshFlags,
    ) -> Result<Self, &'static str> {
        if triangles.is_empty() || vertices.iter().any(|point| !point.is_finite()) {
            return Err("Nexus trimesh requires finite vertices and at least one triangle");
        }
        if triangles
            .iter()
            .flatten()
            .any(|&index| index as usize >= vertices.len())
        {
            return Err("Nexus trimesh index is out of bounds");
        }
        let vertices = vertices
            .into_iter()
            .map(|point| Vector::from_array(point.to_array()))
            .collect();
        SharedShape::trimesh_with_flags(vertices, triangles, flags)
            .map_err(|_| "invalid Nexus trimesh")?
            .try_into()
    }

    pub(crate) fn shape(&self) -> &SharedShape {
        &self.0
    }

    pub(crate) fn requires_fixed_body(&self) -> bool {
        matches!(self.0.as_typed_shape(), TypedShape::TriMesh(_))
    }
}

impl TryFrom<SharedShape> for NexusCollisionGeometry {
    type Error = &'static str;

    fn try_from(shape: SharedShape) -> Result<Self, Self::Error> {
        match shape.as_typed_shape() {
            TypedShape::ConvexPolyhedron(poly)
                if poly.points().iter().all(|point| point.is_finite()) =>
            {
                Ok(Self(shape))
            }
            TypedShape::Cone(cone) if valid_round_shape(cone.half_height, cone.radius) => {
                Ok(Self(shape))
            }
            TypedShape::Cylinder(cylinder)
                if valid_round_shape(cylinder.half_height, cylinder.radius) =>
            {
                Ok(Self(shape))
            }
            TypedShape::TriMesh(mesh) => {
                if mesh.pseudo_normals().is_none() {
                    return Err("Nexus trimesh requires pseudo-normals");
                }
                if mesh.indices().is_empty()
                    || mesh.vertices().iter().any(|point| !point.is_finite())
                    || mesh.triangles().any(|triangle| {
                        let area = (triangle.b - triangle.a)
                            .cross(triangle.c - triangle.a)
                            .length_squared();
                        !area.is_finite() || area <= 0.0
                    })
                {
                    return Err("Nexus trimesh requires finite, nondegenerate triangles");
                }
                Ok(Self(shape))
            }
            _ => Err("unsupported or invalid Nexus shared spatial geometry"),
        }
    }
}

fn valid_round_shape(half_height: f32, radius: f32) -> bool {
    half_height.is_finite() && half_height > 0.0 && radius.is_finite() && radius > 0.0
}
