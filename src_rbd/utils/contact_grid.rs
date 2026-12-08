//! Browser dispatch widths for work that is already bounded by live GPU counts.

use khal::backend::{DispatchGrid, GpuBackend};
use vortx::tensor::Tensor;

#[derive(Clone, Copy, Default)]
pub(crate) struct ContactGrid(Option<u32>);

impl ContactGrid {
    #[cfg(any(target_arch = "wasm32", test))]
    fn from_hint(hint: Option<u32>) -> Self {
        // Headroom for ordinary growth keeps the bucket histogram fast path
        // usable without tying launch size to the reserved contact capacity.
        let count = hint.unwrap_or(0);
        Self(Some(
            count.saturating_add(count / 4).div_ceil(64).clamp(8, 8192),
        ))
    }

    pub(crate) fn resolve(self, indirect: &Tensor<[u32; 3]>) -> DispatchGrid<'_, GpuBackend> {
        match self.0 {
            Some(workgroups) => DispatchGrid::Grid([workgroups, 1, 1]),
            None => indirect.into(),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ContactGrids {
    pub(crate) broad_pairs: ContactGrid,
    pub(crate) deferred_pairs: ContactGrid,
    pub(crate) flat_contacts: ContactGrid,
    preserve_append_order: bool,
}

impl ContactGrids {
    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn browser(
        broad_pairs: Option<u32>,
        deferred_pairs: Option<u32>,
        deterministic: bool,
    ) -> Self {
        let flat_contacts = broad_pairs
            .zip(deferred_pairs)
            .map(|(broad, deferred)| broad.saturating_add(deferred));
        Self {
            broad_pairs: ContactGrid::from_hint(broad_pairs),
            deferred_pairs: ContactGrid::from_hint(deferred_pairs),
            flat_contacts: ContactGrid::from_hint(flat_contacts),
            preserve_append_order: deterministic,
        }
    }

    /// The compact outputs of these kernels use atomic append order.
    pub(crate) fn append(self, grid: ContactGrid) -> ContactGrid {
        if self.preserve_append_order {
            ContactGrid::default()
        } else {
            grid
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_grids_size_distinct_lists_and_preserve_ordered_launches() {
        let grids = ContactGrids::browser(Some(65_536), Some(1024), false);
        assert_eq!(grids.broad_pairs.0, Some(1280));
        assert_eq!(grids.deferred_pairs.0, Some(20));
        assert_eq!(grids.flat_contacts.0, Some(1300));
        assert_eq!(grids.append(grids.broad_pairs).0, Some(1280));

        let deterministic = ContactGrids::browser(Some(u32::MAX), Some(1), true);
        assert_eq!(deterministic.flat_contacts.0, Some(8192));
        assert_eq!(deterministic.append(deterministic.flat_contacts).0, None);

        let initial = ContactGrids::browser(None, None, false);
        assert_eq!(initial.flat_contacts.0, Some(8));
        assert_eq!(ContactGrids::default().flat_contacts.0, None);
    }
}
