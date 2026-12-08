//! Particle sorting kernels for spatial acceleration.
//!
//! These kernels handle spatial hashing and sorting to group particles by grid block
//! for efficient neighbor queries during P2G/G2P.

use crate::grid::grid::{GpuGrid, block_bookkeeping_dispatch, indirect_dispatch_tensor};
use crate::mpm_shaders::grid::sort::{
    GpuCopyParticlesLenToScanValue, GpuCopyRigidParticlesLenToScanValue,
    GpuCopyScanValuesToFirstParticles, GpuCopyScanValuesToFirstRigidParticles,
    GpuFinalizeParticlesSort, GpuFinalizeRigidParticlesSort, GpuMarkRigidParticlesNeedingBlock,
    GpuStabilizeParticlesSort, GpuStabilizeRigidParticlesSort, GpuTouchNeighborBlocks,
    GpuTouchParticleBlocks, GpuTouchPrimaryBlocks, GpuTouchRigidParticleBlocks,
    GpuUpdateBlockParticleCount, GpuUpdateBlockRigidParticleCount, GpuUpdateNbhBlockIds,
};
use crate::solver::GpuRigidParticles;
use khal::Shader;
use khal::backend::{GpuBackend, GpuBackendError, GpuPass};
use nexus_rbd::utils::{GpuPrefixSum, PrefixSumWorkspace};

/// GPU compute kernels for sorting particles into grid cells.
///
/// Implements spatial hashing and sorting to group particles by grid block
/// for efficient neighbor queries during P2G/G2P.
#[derive(Shader)]
pub struct WgSort {
    /// Legacy single-pass block activation, kept for the `launch_touch_for_test`
    /// correctness check against the two-pass `touch_primary_blocks`/`touch_neighbor_blocks`.
    pub(crate) touch_particle_blocks: GpuTouchParticleBlocks,
    pub(crate) touch_primary_blocks: GpuTouchPrimaryBlocks,
    pub(crate) touch_neighbor_blocks: GpuTouchNeighborBlocks,
    pub(crate) touch_rigid_particle_blocks: GpuTouchRigidParticleBlocks,
    pub(crate) mark_rigid_particles_needing_block: GpuMarkRigidParticlesNeedingBlock,
    pub(crate) update_block_particle_count: GpuUpdateBlockParticleCount,
    pub(crate) update_nbh_block_ids: GpuUpdateNbhBlockIds,
    pub(crate) copy_particles_len_to_scan_value: GpuCopyParticlesLenToScanValue,
    pub(crate) copy_scan_values_to_first_particles: GpuCopyScanValuesToFirstParticles,
    pub(crate) finalize_particles_sort: GpuFinalizeParticlesSort,
    pub(crate) stabilize_particles_sort: GpuStabilizeParticlesSort,
    pub(crate) update_block_rigid_particle_count: GpuUpdateBlockRigidParticleCount,
    pub(crate) copy_rigid_particles_len_to_scan_value: GpuCopyRigidParticlesLenToScanValue,
    pub(crate) copy_scan_values_to_first_rigid_particles: GpuCopyScanValuesToFirstRigidParticles,
    pub(crate) finalize_rigid_particles_sort: GpuFinalizeRigidParticlesSort,
    pub(crate) stabilize_rigid_particles_sort: GpuStabilizeRigidParticlesSort,
}

impl WgSort {
    /// Sorts rigid body particles by grid block.
    ///
    /// Runs the same count / prefix-sum / finalize sequence as the regular particle
    /// sort, reusing `grid.scan_values` (which the regular sort no longer needs once
    /// `launch_sort` returned). The result feeds the scatter-style P2G-CDF kernel.
    pub fn launch_sort_rigid_particles(
        &self,
        backend: &GpuBackend,
        pass: &mut GpuPass,
        rigid_particles: &mut GpuRigidParticles,
        grid: &mut GpuGrid,
        prefix_sum: &mut PrefixSumWorkspace,
        prefix_sum_module: &GpuPrefixSum,
        deterministic: bool,
    ) -> Result<(), GpuBackendError> {
        if rigid_particles.is_empty() {
            return Ok(());
        }

        let rigid_particles_len = rigid_particles.len() as u32;
        let capacity = grid.active_blocks.len();
        let bookkeeping =
            || block_bookkeeping_dispatch(backend, &grid.indirect_n_blocks_groups, capacity);

        self.update_block_rigid_particle_count.call(
            pass,
            rigid_particles_len,
            &grid.meta,
            &grid.hmap_entries,
            &rigid_particles.sample_points,
            &mut grid.active_blocks,
        )?;

        self.copy_rigid_particles_len_to_scan_value.call(
            pass,
            bookkeeping(),
            &grid.meta,
            &grid.active_blocks,
            &mut grid.scan_values,
        )?;
        prefix_sum_module.launch(backend, pass, prefix_sum, &mut grid.scan_values, 1)?;

        self.copy_scan_values_to_first_rigid_particles.call(
            pass,
            bookkeeping(),
            &grid.meta,
            &grid.scan_values,
            &mut grid.active_blocks,
        )?;

        self.finalize_rigid_particles_sort.call(
            pass,
            rigid_particles_len,
            &grid.meta,
            &grid.hmap_entries,
            &rigid_particles.sample_points,
            &mut grid.active_blocks,
            &mut rigid_particles.sorted_ids,
        )?;

        if deterministic {
            rigid_particles.ensure_stable_ids(backend)?;
            self.stabilize_rigid_particles_sort.call(
                pass,
                indirect_dispatch_tensor(&grid.indirect_n_g2p_p2g_groups),
                &grid.active_blocks,
                &rigid_particles.sorted_ids,
                &mut rigid_particles.stable_ids,
            )?;
            std::mem::swap(
                &mut rigid_particles.sorted_ids,
                &mut rigid_particles.stable_ids,
            );
        }

        Ok(())
    }
}

#[cfg(all(test, feature = "webgpu", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::mpm_shaders::grid::grid::{
        ActiveBlockHeader, BlockHeaderId, Grid, GridHashMapEntry, NONE,
    };
    use khal::BufferUsages;
    use khal::backend::{Backend, DispatchGrid, Encoder, WebGpu};
    use vortx::tensor::Tensor;

    #[futures_test::test]
    #[serial_test::serial]
    #[ignore = "requires a native WebGPU device"]
    async fn block_bookkeeping_strides_without_touching_inactive_headers() {
        const CAPACITY: u32 = 256;
        const SENTINEL: u32 = 1024;
        let backend = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
        let sort = WgSort::from_backend(&backend).unwrap();
        let entries = Tensor::vector(
            &backend,
            vec![
                GridHashMapEntry {
                    state: NONE,
                    ..Default::default()
                };
                CAPACITY as usize
            ],
            BufferUsages::STORAGE,
        )
        .unwrap();
        let initial_headers: Vec<_> = (0..CAPACITY)
            .map(|id| {
                let mut header = ActiveBlockHeader {
                    first_particle: SENTINEL,
                    first_rigid_particle: SENTINEL,
                    num_rigid_particles_with_extras: 2 * id + 3,
                    nbh_block_ids: [BlockHeaderId { id: SENTINEL }; _],
                    ..Default::default()
                };
                header.sort_bucket_cursors[0] = id + 1;
                header
            })
            .collect();

        for count in [0, 63, 64, 129] {
            let grid = Tensor::scalar(
                &backend,
                Grid {
                    num_active_blocks: count,
                    cell_width: 0.25,
                    hmap_capacity: CAPACITY,
                    capacity: CAPACITY,
                },
                BufferUsages::UNIFORM,
            )
            .unwrap();
            let mut headers = Tensor::vector(
                &backend,
                &initial_headers,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            )
            .unwrap();
            let mut scan_values = Tensor::vector(
                &backend,
                vec![SENTINEL; CAPACITY as usize],
                BufferUsages::STORAGE,
            )
            .unwrap();
            let grid_size = || DispatchGrid::Grid([1, 1, 1]);
            let mut encoder = backend.begin_encoding();
            {
                let pass = &mut encoder.begin_pass("test grid bookkeeping", None);
                sort.update_nbh_block_ids
                    .call(pass, grid_size(), &grid, &entries, &mut headers)
                    .unwrap();
                sort.copy_particles_len_to_scan_value
                    .call(pass, grid_size(), &grid, &headers, &mut scan_values)
                    .unwrap();
                sort.copy_scan_values_to_first_particles
                    .call(pass, grid_size(), &grid, &scan_values, &mut headers)
                    .unwrap();
                sort.copy_rigid_particles_len_to_scan_value
                    .call(pass, grid_size(), &grid, &headers, &mut scan_values)
                    .unwrap();
                sort.copy_scan_values_to_first_rigid_particles
                    .call(pass, grid_size(), &grid, &scan_values, &mut headers)
                    .unwrap();
            }
            backend.submit(encoder).unwrap();
            let result: Vec<ActiveBlockHeader> =
                backend.slow_read_vec(headers.buffer()).await.unwrap();
            assert_eq!(result.len(), CAPACITY as usize);
            for (index, header) in (0..CAPACITY).zip(result) {
                if index < count {
                    assert!(
                        header
                            .nbh_block_ids
                            .iter()
                            .all(|neighbor| neighbor.id == NONE)
                    );
                    assert_eq!(header.first_particle, index + 1);
                    assert_eq!(header.first_rigid_particle, 2 * index + 3);
                    assert_eq!(header.num_rigid_particles_with_extras, 0);
                } else {
                    assert!(
                        header
                            .nbh_block_ids
                            .iter()
                            .all(|neighbor| neighbor.id == SENTINEL)
                    );
                    assert_eq!(header.first_particle, SENTINEL);
                    assert_eq!(header.first_rigid_particle, SENTINEL);
                    assert_eq!(header.num_rigid_particles_with_extras, 2 * index + 3);
                }
            }
        }
    }
}
