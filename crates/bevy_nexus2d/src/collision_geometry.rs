use std::sync::Arc;

use bevy::prelude::*;
use nexus2d::rapier::parry::shape::{SharedShape, TypedShape};
use nexus2d::rbd::math::Vector;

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
    /// Build a convex polygon from finite local coordinates.
    pub fn convex_hull(points: &[Vec2]) -> Result<Self, &'static str> {
        if points.iter().any(|point| !point.is_finite()) {
            return Err("Nexus hull vertices must be finite");
        }
        let points: Vec<_> = points
            .iter()
            .map(|point| Vector::from_array(point.to_array()))
            .collect();
        SharedShape::convex_hull(&points)
            .ok_or("Nexus hull needs a nondegenerate area")?
            .try_into()
    }

    /// Build a fixed polyline. Omit indices for a sequential open line.
    pub fn polyline(
        vertices: Vec<Vec2>,
        indices: Option<Vec<[u32; 2]>>,
    ) -> Result<Self, &'static str> {
        if vertices.len() < 2 || vertices.iter().any(|point| !point.is_finite()) {
            return Err("Nexus polyline requires at least two finite vertices");
        }
        if indices.as_ref().is_some_and(|indices| {
            indices.is_empty()
                || indices
                    .iter()
                    .flatten()
                    .any(|&index| index as usize >= vertices.len())
        }) {
            return Err("Nexus polyline needs valid segment indices");
        }
        let vertices = vertices
            .into_iter()
            .map(|point| Vector::from_array(point.to_array()))
            .collect();
        SharedShape::polyline(vertices, indices).try_into()
    }

    pub(crate) fn shape(&self) -> &SharedShape {
        &self.0
    }

    pub(crate) fn requires_fixed_body(&self) -> bool {
        matches!(self.0.as_typed_shape(), TypedShape::Polyline(_))
    }
}

impl TryFrom<SharedShape> for NexusCollisionGeometry {
    type Error = &'static str;

    fn try_from(shape: SharedShape) -> Result<Self, Self::Error> {
        match shape.as_typed_shape() {
            TypedShape::ConvexPolygon(poly)
                if poly.points().iter().all(|point| point.is_finite()) =>
            {
                Ok(Self(shape))
            }
            TypedShape::Polyline(line) => {
                if line.indices().is_empty()
                    || line.vertices().iter().any(|point| !point.is_finite())
                    || line.segments().any(|segment| {
                        let length = (segment.b - segment.a).length_squared();
                        !length.is_finite() || length <= 0.0
                    })
                {
                    return Err("Nexus polyline requires finite segments of positive length");
                }
                Ok(Self(shape))
            }
            _ => Err("unsupported or invalid Nexus shared planar geometry"),
        }
    }
}
