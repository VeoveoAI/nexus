//! Unilateral, one-way contact with a moving sphere or planar disk.

use crate::grid::grid::*;
use crate::solver::params::SimulationParams;
use crate::{Vector, sqrt};
use glamx::*;
use khal_std::index::MaybeIndexUnchecked;
use khal_std::macros::{spirv, spirv_bindgen};

#[derive(Clone, Copy, Default)]
#[cfg_attr(not(target_arch_is_gpu), derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C)]
pub struct GridSphere {
    /// World center in `xyz` (XY for planar MPM) and contact radius in `w`.
    pub center_radius: Vec4,
    /// World linear velocity in `xyz` (XY for planar MPM).
    pub velocity: Vec4,
}

/// Applies the tool after the ordinary grid update and before G2P.
#[spirv_bindgen]
#[cfg_attr(feature = "dim2", spirv(compute(threads(8, 8))))]
#[cfg_attr(feature = "dim3", spirv(compute(threads(4, 4, 4))))]
pub fn gpu_grid_sphere(
    #[spirv(workgroup_id)] block_id: khal_std::glamx::UVec3,
    #[spirv(local_invocation_id)] tid: khal_std::glamx::UVec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] params: &SimulationParams,
    #[spirv(uniform, descriptor_set = 0, binding = 1)] grid: &Grid,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] active_blocks: &[ActiveBlockHeader],
    #[spirv(uniform, descriptor_set = 0, binding = 3)] sphere: &GridSphere,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] nodes: &mut [Node],
) {
    let block = BlockHeaderId { id: block_id.x }.physical_id();
    let origin = active_blocks.at(block_id.x as usize).virtual_id.id;
    #[cfg(feature = "dim2")]
    let t = UVec2::new(tid.x, tid.y);
    #[cfg(feature = "dim3")]
    let t = UVec3::new(tid.x, tid.y, tid.z);
    #[cfg(feature = "dim2")]
    let position = (origin * 8 + t.as_ivec2()).as_vec2() * grid.cell_width;
    #[cfg(feature = "dim3")]
    let position = (origin * 4 + t.as_ivec3()).as_vec3() * grid.cell_width;
    #[cfg(feature = "dim2")]
    let (center, surface_velocity) = (sphere.center_radius.xy(), sphere.velocity.xy());
    #[cfg(feature = "dim3")]
    let (center, surface_velocity) = (sphere.center_radius.xyz(), sphere.velocity.xyz());

    let delta = position - center;
    let radius = sphere.center_radius.w;
    let reach = radius + grid.cell_width;
    let distance_sq = delta.length_squared();
    if distance_sq >= reach * reach || distance_sq <= 1.0e-20 {
        return;
    }
    let distance = sqrt(distance_sq);
    let normal = delta / distance;
    let separation = (distance - radius).max(0.0);
    let limit = Vector::splat(grid.cell_width / params.dt);
    let node = nodes.at_mut(block.node_id(t).id as usize);
    if node.mass > 0.0 {
        node.momentum_velocity = project(
            node.momentum_velocity,
            surface_velocity,
            normal,
            separation,
            params.dt,
            limit,
        );
    }
    if node.mass_incompatible > 0.0 {
        node.momentum_velocity_incompatible = project(
            node.momentum_velocity_incompatible,
            surface_velocity,
            normal,
            separation,
            params.dt,
            limit,
        );
    }
}

#[inline]
fn project(
    velocity: Vector,
    surface_velocity: Vector,
    normal: Vector,
    separation: f32,
    dt: f32,
    limit: Vector,
) -> Vector {
    let relative_normal = (velocity - surface_velocity).dot(normal);
    let correction = (-relative_normal - separation / dt).max(0.0);
    (velocity + normal * correction).clamp(-limit, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_pushes_without_attracting_or_transferring_tangential_velocity() {
        let clamp = Vector::splat(10.0);
        let moving = Vector::X * 3.0 + Vector::Y;
        assert_eq!(
            project(Vector::ZERO, moving, Vector::X, 0.0, 0.1, clamp),
            Vector::X * 3.0
        );
        assert_eq!(
            project(Vector::ZERO, moving, -Vector::X, 0.0, 0.1, clamp),
            Vector::ZERO
        );
        assert_eq!(
            project(Vector::ZERO, moving, Vector::X, 0.5, 0.1, clamp),
            Vector::ZERO
        );
    }
}
