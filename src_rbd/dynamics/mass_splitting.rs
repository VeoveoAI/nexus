//! Mass splitting of bodies with many contacts ("hubs").
//!
//! See the `mass_splitting` shader module: a hub body is split into one sub-body per contact,
//! each with its own solver velocity slot, so its contacts don't all need different colors.

use super::contact_kernels::ContactTiles;
#[cfg(not(target_arch = "wasm32"))]
use super::contact_kernels::GpuHubWarmstartConstraints;
#[cfg(target_arch = "wasm32")]
use super::contact_kernels::GpuHubWarmstartConstraintsGuarded;
use crate::shaders::dynamics::{
    ContactLink, GpuHubAssign, GpuHubSplitConstraints, HUB_MIN_CONSTRAINTS, HubCounts, NOT_A_HUB,
    Velocity, WorldMassProperties,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::shaders::dynamics::{GpuHubAverage, GpuHubDispatch, GpuHubScatter};
#[cfg(target_arch = "wasm32")]
use crate::shaders::dynamics::{
    GpuHubAverageGuarded, GpuHubPlan, GpuHubScatterGuarded, hub_direct_workgroups,
};
use crate::shaders::utils::BatchIndices;
use khal::backend::{DispatchGrid, GpuBackend, GpuBackendError, GpuPass};
use khal::{BufferUsages, Shader};
use vortx::tensor::Tensor;

/// Buffers splitting bodies with many contacts into one sub-body per contact.
pub struct HubState {
    /// Per body: its first sub-body slot, or `NOT_A_HUB`.
    pub(crate) first_slot: Tensor<u32>,
    /// The split bodies of the current step.
    list: Tensor<u32>,
    /// Per sub-body slot: the split body.
    slot_body: Tensor<u32>,
    /// Per sub-body slot: the constraint acting on it.
    slot_constraint: Tensor<u32>,
    /// The hub counters of the current step.
    pub(crate) counts: Tensor<HubCounts>,
    /// Dispatch grid over the allocated sub-body slots.
    #[cfg(not(target_arch = "wasm32"))]
    slots_indirect: Tensor<[u32; 3]>,
    /// Dispatch grid of the averaging kernel (one workgroup per hub).
    #[cfg(not(target_arch = "wasm32"))]
    average_indirect: Tensor<[u32; 3]>,
    /// Stable GPU snapshot of accepted hub and slot ranges for direct kernels.
    #[cfg(target_arch = "wasm32")]
    plan: Tensor<HubCounts>,
}

impl HubState {
    /// Number of sub-body slots for a scene with `num_body_slots` body slots.
    fn pool(num_body_slots: usize) -> usize {
        num_body_slots.max(1024)
    }

    pub(crate) fn new(backend: &GpuBackend, num_body_slots: usize) -> Self {
        let storage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        #[cfg(not(target_arch = "wasm32"))]
        let indirect = BufferUsages::STORAGE | BufferUsages::INDIRECT;
        let pool = Self::pool(num_body_slots);
        let max_hubs = pool / HUB_MIN_CONSTRAINTS as usize + 1;
        Self {
            first_slot: Tensor::vector(backend, vec![NOT_A_HUB; num_body_slots], storage).unwrap(),
            list: Tensor::vector(backend, vec![0u32; max_hubs], storage).unwrap(),
            slot_body: Tensor::vector(backend, vec![0u32; pool], storage).unwrap(),
            slot_constraint: Tensor::vector(backend, vec![0u32; pool], storage).unwrap(),
            counts: Tensor::scalar(
                backend,
                HubCounts {
                    hubs: 0,
                    slots: 0,
                    base: num_body_slots as u32,
                    pool: pool as u32,
                },
                storage,
            )
            .unwrap(),
            #[cfg(not(target_arch = "wasm32"))]
            slots_indirect: Tensor::scalar(backend, [0u32, 1, 1], indirect).unwrap(),
            #[cfg(not(target_arch = "wasm32"))]
            average_indirect: Tensor::scalar(backend, [0u32, 1, 1], indirect).unwrap(),
            #[cfg(target_arch = "wasm32")]
            plan: Tensor::scalar(
                backend,
                HubCounts::default(),
                BufferUsages::STORAGE | BufferUsages::UNIFORM,
            )
            .unwrap(),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn direct_grid(&self) -> DispatchGrid<'_, GpuBackend> {
        DispatchGrid::Grid([hub_direct_workgroups(self.slot_body.len() as u32), 1, 1])
    }

    fn slot_dispatch(&self) -> (DispatchGrid<'_, GpuBackend>, &Tensor<HubCounts>) {
        #[cfg(not(target_arch = "wasm32"))]
        return ((&self.slots_indirect).into(), &self.counts);
        #[cfg(target_arch = "wasm32")]
        return (self.direct_grid(), &self.plan);
    }

    fn average_dispatch(&self) -> (DispatchGrid<'_, GpuBackend>, &Tensor<HubCounts>) {
        #[cfg(not(target_arch = "wasm32"))]
        return ((&self.average_indirect).into(), &self.counts);
        #[cfg(target_arch = "wasm32")]
        return (self.direct_grid(), &self.plan);
    }

    /// The solver velocity buffer: `vels` followed by the sub-body slots.
    pub(crate) fn solver_vels(
        backend: &GpuBackend,
        vels: &[Velocity],
        usage: BufferUsages,
    ) -> Tensor<Velocity> {
        let mut all = vels.to_vec();
        all.resize(vels.len() + Self::pool(vels.len()), Velocity::default());
        Tensor::vector(backend, &all, usage).unwrap()
    }
}

/// Kernels of the mass splitting.
#[derive(Shader)]
pub struct GpuMassSplitting {
    assign: GpuHubAssign,
    #[cfg(not(target_arch = "wasm32"))]
    dispatch: GpuHubDispatch,
    #[cfg(target_arch = "wasm32")]
    plan: GpuHubPlan,
    split_constraints: GpuHubSplitConstraints,
    #[cfg(not(target_arch = "wasm32"))]
    scatter: GpuHubScatter,
    #[cfg(target_arch = "wasm32")]
    scatter_guarded: GpuHubScatterGuarded,
    #[cfg(not(target_arch = "wasm32"))]
    warmstart: GpuHubWarmstartConstraints,
    #[cfg(target_arch = "wasm32")]
    warmstart_guarded: GpuHubWarmstartConstraintsGuarded,
    #[cfg(not(target_arch = "wasm32"))]
    average: GpuHubAverage,
    #[cfg(target_arch = "wasm32")]
    average_guarded: GpuHubAverageGuarded,
}

/// Inputs of [`GpuMassSplitting::split`].
pub struct SplitArgs<'a> {
    /// Number of body slots (all batches).
    pub num_body_slots: u32,
    /// Cumulative per-body constraint counts (each body's list end).
    pub body_constraint_counts: &'a Tensor<u32>,
    /// Per-body constraint lists.
    pub body_constraint_ids: &'a Tensor<u32>,
    /// The contact links of the step.
    pub links: &'a mut Tensor<ContactLink>,
    /// World-space mass properties.
    pub mprops: &'a Tensor<WorldMassProperties>,
    /// Per-body graph-coloring group (multibody links are never split).
    pub body_group: &'a Tensor<u32>,
    /// Shared per-batch indices.
    pub batch_indices: &'a Tensor<BatchIndices>,
}

impl GpuMassSplitting {
    /// Picks the hubs and points their constraint links at the sub-bodies. Runs once per step,
    /// after the per-body constraint lists are built and before the coloring.
    pub fn split(
        &self,
        pass: &mut GpuPass,
        hubs: &mut HubState,
        args: SplitArgs<'_>,
    ) -> Result<(), GpuBackendError> {
        self.assign.call(
            pass,
            args.num_body_slots,
            args.body_constraint_counts,
            args.mprops,
            args.body_group,
            &mut hubs.first_slot,
            &mut hubs.list,
            &mut hubs.counts,
            args.batch_indices,
        )?;
        #[cfg(not(target_arch = "wasm32"))]
        self.dispatch.call(
            pass,
            1u32,
            &hubs.counts,
            &mut hubs.slots_indirect,
            &mut hubs.average_indirect,
        )?;
        #[cfg(target_arch = "wasm32")]
        self.plan.call(
            pass,
            1u32,
            &hubs.counts,
            &hubs.list,
            &hubs.first_slot,
            args.body_constraint_counts,
            &mut hubs.plan,
        )?;
        #[cfg(not(target_arch = "wasm32"))]
        let grid = DispatchGrid::Indirect(hubs.average_indirect.buffer());
        #[cfg(target_arch = "wasm32")]
        let grid = DispatchGrid::Grid([hub_direct_workgroups(hubs.slot_body.len() as u32), 1, 1]);
        self.split_constraints.call(
            pass,
            grid,
            args.body_constraint_counts,
            args.body_constraint_ids,
            &hubs.first_slot,
            &mut *args.links,
            &mut hubs.slot_body,
            &mut hubs.slot_constraint,
            &hubs.counts,
            &hubs.list,
        )?;
        Ok(())
    }

    /// Copies each hub's velocity into its sub-bodies, before a contact iteration.
    pub fn scatter(
        &self,
        pass: &mut GpuPass,
        hubs: &HubState,
        solver_vels: &mut Tensor<Velocity>,
    ) -> Result<(), GpuBackendError> {
        let (grid, counts) = hubs.slot_dispatch();
        #[cfg(not(target_arch = "wasm32"))]
        let kernel = &self.scatter;
        #[cfg(target_arch = "wasm32")]
        let kernel = &self.scatter_guarded;
        kernel.call(pass, grid, solver_vels, &hubs.slot_body, counts)
    }

    /// Applies each hub constraint's warmstart impulse to its sub-body.
    pub fn warmstart(
        &self,
        pass: &mut GpuPass,
        hubs: &HubState,
        solver_vels: &mut Tensor<Velocity>,
        tiles: &ContactTiles,
        constraint_indices: &Tensor<u32>,
    ) -> Result<(), GpuBackendError> {
        let (grid, counts) = hubs.slot_dispatch();
        #[cfg(not(target_arch = "wasm32"))]
        let kernel = &self.warmstart;
        #[cfg(target_arch = "wasm32")]
        let kernel = &self.warmstart_guarded;
        kernel.call(
            pass,
            grid,
            solver_vels,
            tiles,
            &hubs.slot_constraint,
            counts,
            constraint_indices,
        )
    }

    /// Averages the sub-body velocities back into their hub, after a contact iteration.
    pub fn average(
        &self,
        pass: &mut GpuPass,
        hubs: &HubState,
        solver_vels: &mut Tensor<Velocity>,
        body_constraint_counts: &Tensor<u32>,
    ) -> Result<(), GpuBackendError> {
        let (grid, counts) = hubs.average_dispatch();
        #[cfg(not(target_arch = "wasm32"))]
        let kernel = &self.average;
        #[cfg(target_arch = "wasm32")]
        let kernel = &self.average_guarded;
        kernel.call(
            pass,
            grid,
            solver_vels,
            &hubs.list,
            &hubs.first_slot,
            body_constraint_counts,
            counts,
        )
    }
}
