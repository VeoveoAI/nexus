//! High-level MPM simulation pipeline orchestration.
//!
//! This module provides the main entry point for running MPM simulations. The pipeline
//! coordinates the execution of all MPM algorithm stages on the GPU.

use crate::grid::grid::{GpuGrid, WgGrid, indirect_dispatch_tensor};
use crate::grid::sort::WgSort;
use crate::mpm_shaders::solver::grid_sphere::{GpuGridSphere, GridSphere};
use crate::solver::{
    BoundaryCondition, GpuImpulses, GpuMaterials, GpuParticles, GpuRigidParticles,
    GpuSimulationParams, GpuTimestepBounds, Particle, SimulationParams, WgG2P, WgG2PCdf,
    WgGridUpdate, WgGridUpdateCdf, WgIntegrateBodies, WgP2G, WgP2GCdf, WgParticleUpdate,
    WgRigidParticleUpdate, WgTimestepBounds,
};
use glamx::Vec4;
use khal::backend::{Backend, Encoder, GpuBackend, GpuBackendError, GpuTimestamps};
use khal::{BufferUsages, Shader};
use nexus_rbd::dynamics::GpuBodySet;
use nexus_rbd::math::{Pose, Vector};
use nexus_rbd::utils::{ComputeGraphCache, GpuPrefixSum, PrefixSumWorkspace};
use vortx::tensor::Tensor;

use nexus_rbd::dynamics::body::{BodyCoupling, RapierBodyCouplingEntry};

/// Initial capacities of an MPM scene's GPU-resident buffers.
///
/// `NexusState` holds one of these and forwards it on the first particle
/// insertion, when the sub-state is created.
#[derive(Copy, Clone, Debug)]
pub struct MpmCapacities {
    /// Number of grid cells reserved for the background grid.
    pub grid_size: u32,
    /// Number of particles to reserve buffer space for up front, so the initial
    /// particle upload (and early emitter growth) doesn't reallocate.
    pub particles_capacity: u32,
}

impl Default for MpmCapacities {
    fn default() -> Self {
        Self {
            grid_size: 32768,
            particles_capacity: 65536,
        }
    }
}

/// GPU compute pipeline for Material Point Method simulation.
pub struct MpmPipeline {
    grid: WgGrid,
    prefix_sum: GpuPrefixSum,
    sort: WgSort,
    p2g: WgP2G,
    p2g_cdf: WgP2GCdf,
    grid_update_cdf: WgGridUpdateCdf,
    grid_update: WgGridUpdate,
    particles_update: WgParticleUpdate,
    g2p: WgG2P,
    g2p_cdf: WgG2PCdf,
    rigid_particles_update: WgRigidParticleUpdate,
    /// Maximum timestep bound calculation.
    pub timestep_bounds: WgTimestepBounds,
    /// Rigid body impulse computation kernel (publicly accessible for external use).
    pub integrate_bodies: WgIntegrateBodies,
}

#[derive(Default)]
struct SubstepSwaps {
    grid: bool,
    particle_ids: bool,
    rigid_particle_ids: bool,
}

#[cfg(feature = "webgpu")]
impl SubstepSwaps {
    fn undo(self, data: &mut MpmState) {
        if self.grid {
            data.grid.swap_buffers();
        }
        if self.particle_ids {
            std::mem::swap(
                &mut data.particles.sorted_ids,
                &mut data.particles.stable_ids,
            );
        }
        if self.rigid_particle_ids {
            std::mem::swap(
                &mut data.rigid_particles.sorted_ids,
                &mut data.rigid_particles.stable_ids,
            );
        }
    }
}

/// Motion of one kinematic sphere (disk in 2D) over a complete visible MPM tick.
/// The tool transfers momentum to particles through the grid only.
#[derive(Clone, Copy, Debug)]
pub struct MpmPointToolMotion {
    /// World center before the first substep.
    pub start: Vector,
    /// World center reached at the end of the last substep.
    pub end: Vector,
    /// Positive sphere or disk radius, in world units.
    pub radius: f32,
}

impl MpmPointToolMotion {
    /// Bounds travel to half a radius or cell per substep, whichever is smaller.
    /// Large target changes stay within the grid contact's spatial resolution.
    pub fn toward(
        start: Vector,
        target: Vector,
        radius: f32,
        cell_width: f32,
        substeps: u32,
    ) -> Self {
        let limit = 0.5 * radius.min(cell_width) * substeps.max(1) as f32;
        let delta = target - start;
        let end = if delta.is_finite() {
            start + delta.clamp_length_max(limit)
        } else {
            start
        };
        Self { start, end, radius }
    }

    fn sample(self, index: u32, count: u32, dt: f32) -> GridSphere {
        let center = self.start.lerp(self.end, (index + 1) as f32 / count as f32);
        let velocity = (self.end - self.start) / dt;
        #[cfg(feature = "dim2")]
        let (center, velocity) = (center.extend(0.0), velocity.extend(0.0));
        GridSphere {
            center_radius: Vec4::new(center.x, center.y, center.z, self.radius),
            velocity: Vec4::new(velocity.x, velocity.y, velocity.z, 0.0),
        }
    }
}

struct PointToolGpu {
    shader: WgGridSphere,
    params: Tensor<GridSphere>,
}

#[derive(Shader)]
struct WgGridSphere {
    sphere: GpuGridSphere,
}

/// GPU-resident simulation state for MPM.
pub struct MpmState {
    /// The simulation timestep.
    pub base_dt: f32,
    pub gravity: Vector,
    pub use_cpic: bool,
    /// Makes two runs of the same scene give identical results, with an extra sort pass.
    /// If coupled to rigid-bodies, they must be deterministic too.
    pub deterministic: bool,
    /// Global simulation parameters (gravity, timestep).
    pub sim_params: GpuSimulationParams,
    /// Spatial grid for momentum transfer.
    pub grid: GpuGrid,
    /// MPM particles (positions, velocities, masses, material properties).
    pub particles: GpuParticles,
    /// Particles sampled from rigid body collider surfaces for two-way coupling.
    pub rigid_particles: GpuRigidParticles,
    /// Rigid bodies coupled with the MPM simulation.
    pub bodies: GpuBodySet,
    /// MPM materials associated to each rigid-body.
    pub body_materials: GpuMaterials,
    /// Accumulated impulses to apply to rigid bodies from MPM interactions.
    pub impulses: GpuImpulses,
    /// Staging buffer for reading rigid body poses back to CPU.
    pub poses_staging: Tensor<Pose>,
    /// For each coupled body, the rigid-body pipeline slot it mirrors. Empty
    /// unless the coupling was built through the `NexusState` path, which is
    /// the only one that knows the rigid-body slot layout. Consumed by
    /// [`MpmPipeline::writeback_body_poses`].
    pub rbd_body_slots: Tensor<u32>,
    /// The timestep estimate computed from particles and their models.
    pub timestep_bounds: Tensor<GpuTimestepBounds>,
    /// Staging buffer for reading the timestep bound estimate.
    pub timestep_bounds_staging: Tensor<GpuTimestepBounds>,
    prefix_sum: PrefixSumWorkspace,
    coupling: Vec<RapierBodyCouplingEntry>,
    point_tool: Option<MpmPointToolMotion>,
    point_tool_gpu: Option<PointToolGpu>,
    /// Cached compute graphs of this state's substep loop, keyed by
    /// [`Self::graph_key`], one per grid double-buffer parity (see
    /// [`GpuGrid::parity`]): each substep swaps the grid's current/previous
    /// buffers on the host, so a recorded loop is only valid when the buffers
    /// are in the assignment they had at capture time. With an odd substep
    /// count the parity flips every frame and the two slots alternate. Driven
    /// by `NexusPipeline::simulate`.
    pub compute_graphs: [ComputeGraphCache<MpmGraphKey>; 2],
}

/// Everything that shapes the GPU work recorded by one substep loop
/// ([`MpmPipeline::step`] run `substeps` times): the live particle /
/// rigid-particle / body counts (they size the dispatches), the grid
/// capacity and the substep count. A cached compute graph of the loop is
/// valid exactly as long as this key is unchanged.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct MpmGraphKey {
    /// Number of substeps recorded per frame.
    pub substeps: u32,
    /// Whether CPIC rigid coupling is enabled.
    pub use_cpic: bool,
    /// Number of particles.
    pub num_particles: usize,
    /// Number of rigid particles sampled on the coupled colliders.
    pub num_rigid_particles: u64,
    /// Number of coupled rigid bodies.
    pub num_coupled_bodies: usize,
    /// Capacity of the grid's block hash map.
    pub hmap_capacity: u32,
    /// Length of the grid's hash-map entry buffer.
    pub num_hmap_entries: u64,
    /// Length of the coupled-body slot buffer.
    pub num_rbd_body_slots: u64,
    /// Whether the deterministic particle-ordering pass is dispatched.
    pub deterministic: bool,
}

impl MpmState {
    /// The [`MpmGraphKey`] of this state for `substeps` substeps per frame.
    pub fn graph_key(&self, substeps: u32) -> MpmGraphKey {
        MpmGraphKey {
            substeps,
            use_cpic: self.use_cpic,
            num_particles: self.particles.len(),
            num_rigid_particles: self.rigid_particles.len(),
            num_coupled_bodies: self.coupling.len(),
            hmap_capacity: self.grid.cpu_meta.hmap_capacity,
            num_hmap_entries: self.grid.hmap_entries.len(),
            num_rbd_body_slots: self.rbd_body_slots.len(),
            deterministic: self.deterministic,
        }
    }

    /// Creates an empty MPM state with no particles and no coupled bodies.
    ///
    /// The grid is preallocated to hold `grid_capacity` cells. Physical
    /// parameters (`gravity`, `base_dt`, the grid `cell_width`) are left at
    /// neutral defaults, so set them before stepping. Particles and coupled
    /// bodies are appended lazily through `NexusState`, growing the GPU buffers
    /// on demand.
    pub fn empty(
        backend: &GpuBackend,
        capacities: &MpmCapacities,
    ) -> Result<Self, GpuBackendError> {
        const DEFAULT_CELL_WIDTH: f32 = 1.0;
        let grid_capacity = capacities.grid_size;
        let params = SimulationParams {
            gravity: Vector::ZERO,
            #[cfg(feature = "dim2")]
            padding: 0.0,
            dt: 1.0 / 60.0,
        };
        let sim_params = GpuSimulationParams::new(backend, params)?;
        let mut particles = GpuParticles::from_particles(backend, &[])?;
        // Reserve room up front so the initial particle upload / early emitter
        // growth doesn't reallocate the per-particle buffers.
        particles.reserve(backend, capacities.particles_capacity as usize)?;
        let rigid_particles = GpuRigidParticles::new(backend)?;
        let bodies = GpuBodySet::empty(backend);
        let body_materials = GpuMaterials::new(backend, &[])?;
        let grid = GpuGrid::with_capacity(backend, grid_capacity, DEFAULT_CELL_WIDTH)?;
        let prefix_sum = PrefixSumWorkspace::with_capacity(backend, grid_capacity);
        let impulses = GpuImpulses::new(backend)?;
        let poses_staging = Tensor::vector_uninit(
            backend,
            bodies.len(),
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        )?;
        let bounds = GpuTimestepBounds::default();
        let timestep_bounds = Tensor::scalar(
            backend,
            bounds,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        )?;
        let timestep_bounds_staging = Tensor::scalar(
            backend,
            bounds,
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        )?;

        Ok(Self {
            base_dt: params.dt,
            gravity: params.gravity,
            use_cpic: false,
            deterministic: false,
            sim_params,
            grid,
            particles,
            rigid_particles,
            bodies,
            body_materials,
            impulses,
            poses_staging,
            rbd_body_slots: Tensor::vector(backend, [], BufferUsages::STORAGE)?,
            timestep_bounds,
            timestep_bounds_staging,
            compute_graphs: Default::default(),
            prefix_sum,
            coupling: Vec::new(),
            point_tool: None,
            point_tool_gpu: None,
        })
    }

    /// Installs or clears the tool for subsequent steps. Its transient contact
    /// does not change authored rigid coupling, particle data, or grid capacity.
    pub fn set_point_tool(
        &mut self,
        backend: &GpuBackend,
        motion: Option<MpmPointToolMotion>,
    ) -> Result<(), GpuBackendError> {
        if let Some(motion) = motion {
            if !motion.start.is_finite()
                || !motion.end.is_finite()
                || !(motion.radius.is_finite() && motion.radius > 0.0)
                || !((motion.end - motion.start) / self.base_dt).is_finite()
            {
                return Err(GpuBackendError::Unsupported(
                    "invalid MPM point tool motion",
                ));
            }
            if self.point_tool_gpu.is_none() {
                self.point_tool_gpu = Some(PointToolGpu {
                    shader: WgGridSphere::from_backend(backend)?,
                    params: Tensor::scalar(
                        backend,
                        GridSphere::default(),
                        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    )?,
                });
            }
        }
        self.point_tool = motion;
        Ok(())
    }

    /// Whether the next MPM step consumes a kinematic pointer tool.
    pub fn has_point_tool(&self) -> bool {
        self.point_tool.is_some()
    }

    /// Updates the global simulation parameters (gravity, timestep) and uploads
    /// them to the GPU.
    pub fn set_simulation_params(
        &mut self,
        backend: &GpuBackend,
        params: SimulationParams,
    ) -> Result<(), GpuBackendError> {
        self.gravity = params.gravity;
        self.base_dt = params.dt;
        self.sim_params = GpuSimulationParams::new(backend, params)?;
        Ok(())
    }

    /// Uploads the per-substep parameters: the visible timestep `base_dt` divided
    /// by `num_substeps`, keeping the current gravity. Cheap (one buffer write),
    /// called each frame by the `NexusState` substep loop.
    pub fn write_substep_params(
        &mut self,
        backend: &GpuBackend,
        num_substeps: u32,
    ) -> Result<(), GpuBackendError> {
        let params = SimulationParams {
            gravity: self.gravity,
            dt: self.base_dt / num_substeps.max(1) as f32,
            #[cfg(feature = "dim2")]
            padding: 0.0,
        };
        backend.write_buffer(self.sim_params.params.buffer_mut(), 0, &[params])?;
        Ok(())
    }

    /// Reallocates the background grid with a new cell width (and capacity). Must
    /// be called before particles are added, since it discards grid state.
    pub fn set_cell_width(
        &mut self,
        backend: &GpuBackend,
        cell_width: f32,
        grid_capacity: u32,
    ) -> Result<(), GpuBackendError> {
        self.grid = GpuGrid::with_capacity(backend, grid_capacity, cell_width)?;
        self.prefix_sum = PrefixSumWorkspace::with_capacity(backend, grid_capacity);
        Ok(())
    }

    /// (Re)builds the rigid-body coupling: uploads the coupled bodies, samples
    /// rigid particles from their collider surfaces, and stores the per-collider
    /// boundary materials.
    ///
    /// `rbd_body_slots[i]` is the rigid-body pipeline slot mirroring coupling
    /// entry `i`; it lets [`MpmPipeline::writeback_body_poses`] push the poses
    /// MPM integrates back to the buffer rendering reads.
    ///
    /// Leaves the MPM particles / grid / sim-params untouched.
    pub fn set_coupling(
        &mut self,
        backend: &GpuBackend,
        bodies: &rapier::dynamics::RigidBodySet,
        colliders: &rapier::geometry::ColliderSet,
        coupling: Vec<RapierBodyCouplingEntry>,
        materials: &[BoundaryCondition],
        rbd_body_slots: &[u32],
        cell_width: f32,
    ) -> Result<(), GpuBackendError> {
        assert_eq!(coupling.len(), materials.len());
        assert_eq!(coupling.len(), rbd_body_slots.len());
        let gpu_bodies = GpuBodySet::from_rapier(backend, bodies, colliders, &coupling);
        let rigid_particles =
            GpuRigidParticles::from_rapier(backend, colliders, &gpu_bodies, &coupling, cell_width)?;
        self.body_materials = GpuMaterials::new(backend, materials)?;
        self.poses_staging = Tensor::vector_uninit(
            backend,
            gpu_bodies.len(),
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        )?;
        self.rbd_body_slots = Tensor::vector(backend, rbd_body_slots, BufferUsages::STORAGE)?;
        self.use_cpic = !coupling.is_empty();
        self.bodies = gpu_bodies;
        self.rigid_particles = rigid_particles;
        self.coupling = coupling;
        Ok(())
    }
}

impl MpmState {
    /// Creates new MPM simulation data with default two-way coupling for all colliders.
    pub fn new(
        backend: &GpuBackend,
        params: SimulationParams,
        particles: &[Particle],
        bodies: &rapier::dynamics::RigidBodySet,
        colliders: &rapier::geometry::ColliderSet,
        materials: &[(rapier::geometry::ColliderHandle, BoundaryCondition)],
        cell_width: f32,
        grid_capacity: u32,
    ) -> Result<Self, GpuBackendError> {
        let coupling: Vec<_> = colliders
            .iter()
            .filter_map(|(co_handle, co)| {
                let rb_handle = co.parent()?;
                Some(RapierBodyCouplingEntry {
                    body: rb_handle,
                    collider: co_handle,
                    mode: BodyCoupling::OneWay,
                })
            })
            .collect();
        let materials: Vec<_> = coupling
            .iter()
            .map(|c| {
                materials
                    .iter()
                    .find(|e| e.0 == c.collider)
                    .map(|e| e.1)
                    .unwrap_or(BoundaryCondition::separate(1.0))
            })
            .collect();
        Self::with_select_coupling(
            backend,
            params,
            particles,
            bodies,
            colliders,
            coupling,
            &materials,
            cell_width,
            grid_capacity,
        )
    }

    /// Creates new MPM simulation data with custom rigid body coupling configuration.
    pub fn with_select_coupling(
        backend: &GpuBackend,
        params: SimulationParams,
        particles: &[Particle],
        bodies: &rapier::dynamics::RigidBodySet,
        colliders: &rapier::geometry::ColliderSet,
        coupling: Vec<RapierBodyCouplingEntry>,
        materials: &[BoundaryCondition],
        cell_width: f32,
        grid_capacity: u32,
    ) -> Result<Self, GpuBackendError> {
        assert_eq!(coupling.len(), materials.len());

        let sampling_step = cell_width;
        let bodies = GpuBodySet::from_rapier(backend, bodies, colliders, &coupling);
        let body_materials = GpuMaterials::new(backend, materials)?;
        let sim_params = GpuSimulationParams::new(backend, params)?;
        let particles = GpuParticles::from_particles(backend, particles)?;
        let rigid_particles =
            GpuRigidParticles::from_rapier(backend, colliders, &bodies, &coupling, sampling_step)?;
        let grid = GpuGrid::with_capacity(backend, grid_capacity, cell_width)?;
        let prefix_sum = PrefixSumWorkspace::with_capacity(backend, grid_capacity);
        let impulses = GpuImpulses::new(backend)?;
        let poses_staging = Tensor::vector_uninit(
            backend,
            bodies.len(),
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        )?;
        let bounds = GpuTimestepBounds::default();
        let timestep_bounds = Tensor::scalar(
            backend,
            bounds,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        )?;
        let timestep_bounds_staging = Tensor::scalar(
            backend,
            bounds,
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        )?;

        Ok(Self {
            sim_params,
            particles,
            gravity: params.gravity,
            use_cpic: true,
            deterministic: false,
            rigid_particles,
            bodies,
            body_materials,
            impulses,
            grid,
            prefix_sum,
            poses_staging,
            // Standalone MPM: no rigid-body pipeline to write poses back to.
            rbd_body_slots: Tensor::vector(backend, [], BufferUsages::STORAGE)?,
            coupling,
            compute_graphs: Default::default(),
            timestep_bounds,
            timestep_bounds_staging,
            base_dt: params.dt,
            point_tool: None,
            point_tool_gpu: None,
        })
    }

    /// Returns the list of rigid body coupling entries.
    pub fn coupling(&self) -> &[RapierBodyCouplingEntry] {
        &self.coupling
    }
}

impl MpmPipeline {
    /// Creates a new MPM compute pipeline by compiling all necessary shaders.
    pub fn new(backend: &GpuBackend) -> Result<Self, GpuBackendError> {
        Ok(Self {
            grid: WgGrid::from_backend(backend)?,
            prefix_sum: GpuPrefixSum::from_backend(backend)?,
            sort: WgSort::from_backend(backend)?,
            p2g: WgP2G::from_backend(backend)?,
            p2g_cdf: WgP2GCdf::from_backend(backend)?,
            grid_update: WgGridUpdate::from_backend(backend)?,
            grid_update_cdf: WgGridUpdateCdf::from_backend(backend)?,
            particles_update: WgParticleUpdate::from_backend(backend)?,
            rigid_particles_update: WgRigidParticleUpdate::from_backend(backend)?,
            g2p: WgG2P::from_backend(backend)?,
            g2p_cdf: WgG2PCdf::from_backend(backend)?,
            integrate_bodies: WgIntegrateBodies::from_backend(backend)?,
            timestep_bounds: WgTimestepBounds::from_backend(backend)?,
        })
    }

    /// Executes one complete MPM simulation timestep.
    pub fn step(
        &self,
        backend: &GpuBackend,
        data: &mut MpmState,
        timestamps: Option<&mut GpuTimestamps>,
    ) -> Result<(), GpuBackendError> {
        self.step_substep(backend, data, timestamps, 0, 1)
    }

    /// Submits `count` substeps of a tick using the current simulation parameters.
    /// Call [`MpmState::write_substep_params`] to set the substep duration first.
    /// Browser WebGPU uses one submission when timing and the point tool are inactive.
    pub fn step_substeps(
        &self,
        backend: &GpuBackend,
        data: &mut MpmState,
        mut timestamps: Option<&mut GpuTimestamps>,
        count: u32,
    ) -> Result<(), GpuBackendError> {
        #[cfg(feature = "webgpu")]
        if cfg!(target_arch = "wasm32")
            && matches!(backend, GpuBackend::WebGpu(_))
            && count > 1
            && timestamps.is_none()
            && !data.has_point_tool()
        {
            return self.step_batched(backend, data, count);
        }

        for index in 0..count {
            self.step_substep(backend, data, timestamps.as_deref_mut(), index, count)?;
        }
        Ok(())
    }

    #[cfg(feature = "webgpu")]
    fn step_batched(
        &self,
        backend: &GpuBackend,
        data: &mut MpmState,
        count: u32,
    ) -> Result<(), GpuBackendError> {
        // The only substep-specific queue upload belongs to the moving tool.
        // Indirect grid commands and scratch data are produced on the GPU,
        // and each dispatch observes preceding writes in the same encoder.
        debug_assert!(matches!(backend, GpuBackend::WebGpu(_)) && !data.has_point_tool());
        let mut encoder = backend.begin_encoding();
        let mut swaps = SubstepSwaps::default();
        for _ in 0..count {
            if let Err(error) = self.encode_substep(backend, data, &mut encoder, None, &mut swaps) {
                // The encoder is discarded, so the GPU never advances these buffers.
                swaps.undo(data);
                return Err(error);
            }
        }
        backend.submit(encoder).inspect_err(|_| swaps.undo(data))
    }

    /// Executes substep `index` of `count` within one visible tick. The index
    /// samples the configured tool's motion at the end of this substep.
    pub fn step_substep(
        &self,
        backend: &GpuBackend,
        data: &mut MpmState,
        mut timestamps: Option<&mut GpuTimestamps>,
        index: u32,
        count: u32,
    ) -> Result<(), GpuBackendError> {
        if index >= count {
            return Err(GpuBackendError::Unsupported(
                "MPM substep index is out of range",
            ));
        }
        if let Some(motion) = data.point_tool {
            let gpu = data
                .point_tool_gpu
                .as_mut()
                .expect("initialized MPM point tool");
            backend.write_buffer(
                gpu.params.buffer_mut(),
                0,
                &[motion.sample(index, count, data.base_dt)],
            )?;
        }
        let mut encoder = backend.begin_encoding();
        let mut swaps = SubstepSwaps::default();
        if let Err(error) = self.encode_substep(
            backend,
            data,
            &mut encoder,
            timestamps.as_deref_mut(),
            &mut swaps,
        ) {
            // WebGPU records commands without executing them until submit.
            #[cfg(feature = "webgpu")]
            if matches!(backend, GpuBackend::WebGpu(_)) {
                swaps.undo(data);
            }
            return Err(error);
        }
        if let Some(timestamps) = timestamps {
            timestamps.resolve(&mut encoder);
        }
        backend.submit(encoder)
    }

    fn encode_substep(
        &self,
        backend: &GpuBackend,
        data: &mut MpmState,
        encoder: &mut <GpuBackend as Backend>::Encoder,
        mut timestamps: Option<&mut GpuTimestamps>,
        swaps: &mut SubstepSwaps,
    ) -> Result<(), GpuBackendError> {
        {
            let mut pass = encoder.begin_pass("[MPM] Rigid update", timestamps.as_deref_mut());
            self.integrate_bodies.launch_update_world_mass_properties(
                &mut pass,
                &mut data.impulses,
                &mut data.bodies,
            )?;
            self.rigid_particles_update.launch(
                &mut pass,
                &mut data.bodies,
                &mut data.rigid_particles,
            )?;
        }

        {
            let mut pass = encoder.begin_pass("[MPM] Grid sort", timestamps.as_deref_mut());
            data.grid.swap_buffers();
            swaps.grid = !swaps.grid;
            self.grid.launch_sort(
                backend,
                &mut pass,
                &mut data.particles,
                data.use_cpic.then_some(&mut data.rigid_particles),
                &mut data.grid,
                &mut data.prefix_sum,
                &self.sort,
                &self.prefix_sum,
                data.deterministic,
            )?;
            swaps.particle_ids ^= data.deterministic;

            if data.use_cpic {
                self.sort.launch_sort_rigid_particles(
                    backend,
                    &mut pass,
                    &mut data.rigid_particles,
                    &mut data.grid,
                    &mut data.prefix_sum,
                    &self.prefix_sum,
                    data.deterministic,
                )?;
                swaps.rigid_particle_ids ^= data.deterministic && !data.rigid_particles.is_empty();
            }
        }

        if data.use_cpic {
            {
                let mut pass =
                    encoder.begin_pass("[MPM] CDF grid update", timestamps.as_deref_mut());
                self.grid_update_cdf
                    .launch(&mut pass, &mut data.grid, &data.bodies)?;
            }

            {
                let mut pass = encoder.begin_pass("[MPM] CDF P2G", timestamps.as_deref_mut());
                self.p2g_cdf.launch(
                    &mut pass,
                    &mut data.grid,
                    &data.rigid_particles,
                    &data.bodies,
                )?;
            }

            {
                let mut pass = encoder.begin_pass("[MPM] CDF G2P", timestamps.as_deref_mut());
                self.g2p_cdf.launch(
                    &mut pass,
                    &data.sim_params,
                    &data.grid,
                    &mut data.particles,
                )?;
            }
        }

        {
            let mut pass = encoder.begin_pass("[MPM] P2G", timestamps.as_deref_mut());
            self.p2g.launch(
                &mut pass,
                data.use_cpic,
                &mut data.grid,
                &data.particles,
                &mut data.impulses,
                &data.bodies,
                &data.body_materials,
            )?;
        }

        {
            let mut pass = encoder.begin_pass("[MPM] Grid update", timestamps.as_deref_mut());
            self.grid_update.launch(
                &mut pass,
                data.use_cpic,
                &data.sim_params,
                &mut data.grid,
                &data.bodies,
                &data.body_materials,
            )?;
            if data.point_tool.is_some() {
                let tool = data
                    .point_tool_gpu
                    .as_ref()
                    .expect("initialized MPM point tool");
                tool.shader.sphere.call(
                    &mut pass,
                    indirect_dispatch_tensor(&data.grid.indirect_n_g2p_p2g_groups),
                    &data.sim_params.params,
                    &data.grid.meta,
                    &data.grid.active_blocks,
                    &tool.params,
                    &mut data.grid.nodes,
                )?;
            }
        }

        {
            let mut pass = encoder.begin_pass("[MPM] G2P", timestamps.as_deref_mut());
            self.g2p.launch(
                &mut pass,
                data.use_cpic,
                &data.sim_params,
                &data.grid,
                &mut data.particles,
                &data.bodies,
                &data.body_materials,
            )?;
        }

        {
            let mut pass = encoder.begin_pass("[MPM] Particle update", timestamps.as_deref_mut());
            self.particles_update.launch(
                &mut pass,
                &data.sim_params,
                &data.grid,
                &mut data.particles,
            )?;
        }

        {
            let mut pass = encoder.begin_pass("[MPM] Integrate bodies", timestamps.as_deref_mut());
            self.integrate_bodies.launch(
                &mut pass,
                &data.grid,
                &data.sim_params,
                &mut data.impulses,
                &mut data.bodies,
            )?;
        }

        Ok(())
    }

    /// Pushes the coupled bodies' MPM-integrated poses into `rbd_poses`, the
    /// rigid-body pipeline's body-pose buffer.
    ///
    /// MPM integrates its own copy of every coupled body (see
    /// [`WgIntegrateBodies::launch`]) while the rigid-body pipeline treats them
    /// as static, so the two copies diverge as soon as a body moves. Call this
    /// once per visible frame, after the substep loop, so rendering and the next
    /// step's broad phase see where the body really is.
    pub fn writeback_body_poses(
        &self,
        backend: &GpuBackend,
        data: &MpmState,
        rbd_poses: &mut Tensor<Pose>,
    ) -> Result<(), GpuBackendError> {
        if data.bodies.is_empty() || data.rbd_body_slots.is_empty() {
            return Ok(());
        }

        let mut encoder = backend.begin_encoding();
        {
            let mut pass = encoder.begin_pass("[MPM] Body pose writeback", None);
            self.integrate_bodies.launch_writeback_body_poses(
                &mut pass,
                &data.bodies,
                &data.rbd_body_slots,
                rbd_poses,
            )?;
        }
        backend.submit(encoder)
    }
}

#[cfg(all(test, feature = "webgpu", not(target_arch = "wasm32")))]
mod submission_tests {
    use super::*;
    use crate::solver::{ParticleModel, ParticlePosition};
    use khal::backend::WebGpu;
    use rapier::prelude::{ColliderBuilder, ColliderSet, RigidBodyBuilder, RigidBodySet};

    #[futures_test::test]
    #[serial_test::serial]
    #[ignore = "requires a native WebGPU device"]
    async fn batched_substeps_match_separate_submissions_with_cpic() {
        let backend = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
        let pipeline = MpmPipeline::new(&backend).unwrap();
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let floor = bodies.insert(
            RigidBodyBuilder::kinematic_velocity_based()
                .translation(-0.2 * Vector::Y)
                .linvel(0.6 * Vector::Y),
        );
        // CPIC samples polyline and triangle surfaces. Analytic cuboids are
        // handled by grid contact but do not register rigid sample particles.
        #[cfg(feature = "dim2")]
        let floor_collider = ColliderBuilder::polyline(vec![Vector::X, -Vector::X], None);
        #[cfg(feature = "dim3")]
        let floor_collider = ColliderBuilder::trimesh_with_flags(
            vec![
                Vector::new(-1.0, 0.0, -1.0),
                Vector::new(-1.0, 0.0, 1.0),
                Vector::new(1.0, 0.0, 1.0),
                Vector::new(1.0, 0.0, -1.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
            rapier::prelude::TriMeshFlags::ORIENTED,
        )
        .unwrap();
        colliders.insert_with_parent(floor_collider, floor, &mut bodies);

        let model = ParticleModel::water_for_depth(1000.0, 9.81, 1.0, 0.01);
        let particles: Vec<_> = (0..9)
            .map(|i| 0.05 * (i as f32 - 4.0) * Vector::X + 0.1 * Vector::Y)
            .map(|point| Particle::new(point, 0.025, 1000.0, model))
            .collect();
        let params = SimulationParams {
            gravity: -9.81 * Vector::Y,
            dt: 1.0 / 60.0,
            #[cfg(feature = "dim2")]
            padding: 0.0,
        };
        let [mut separate, mut batched] = std::array::from_fn(|_| {
            let mut data = MpmState::new(
                &backend,
                params,
                &particles,
                &bodies,
                &colliders,
                &[],
                0.25,
                4096,
            )
            .unwrap();
            data.deterministic = true;
            assert!(data.use_cpic && !data.rigid_particles.is_empty());
            data
        });

        let mut expected_parity = separate.grid.parity();
        for (tick, count) in [3, 4, 3].into_iter().enumerate() {
            separate.write_substep_params(&backend, count).unwrap();
            batched.write_substep_params(&backend, count).unwrap();
            for index in 0..count {
                pipeline
                    .step_substep(&backend, &mut separate, None, index, count)
                    .unwrap();
            }
            pipeline
                .step_batched(&backend, &mut batched, count)
                .unwrap();

            expected_parity ^= count % 2 != 0;
            assert_eq!(separate.grid.parity(), expected_parity);
            assert_eq!(batched.grid.parity(), expected_parity);
            assert_eq!(batched.particles.len(), particles.len());
            let separate_positions: Vec<ParticlePosition> = backend
                .slow_read_vec(separate.particles.positions().buffer())
                .await
                .unwrap();
            let batched_positions: Vec<ParticlePosition> = backend
                .slow_read_vec(batched.particles.positions().buffer())
                .await
                .unwrap();
            assert!(separate_positions.len() >= particles.len());
            assert!(batched_positions.len() >= particles.len());
            for (a, b) in separate_positions
                .iter()
                .zip(&batched_positions)
                .take(particles.len())
            {
                assert!(a.pt.is_finite() && b.pt.is_finite());
                assert!(
                    a.pt.abs_diff_eq(b.pt, 1.0e-6),
                    "tick {}: {:?} vs {:?}",
                    tick + 1,
                    a.pt,
                    b.pt
                );
            }
            let separate_poses: Vec<Pose> = backend
                .slow_read_vec(separate.bodies.poses().buffer())
                .await
                .unwrap();
            let batched_poses: Vec<Pose> = backend
                .slow_read_vec(batched.bodies.poses().buffer())
                .await
                .unwrap();
            assert_eq!(separate_poses, batched_poses);
            let expected_y = -0.2 + (tick + 1) as f32 * params.dt * 0.6;
            assert!((batched_poses[0].translation.y - expected_y).abs() < 1.0e-6);
        }
    }
}

#[cfg(test)]
mod point_tool_tests {
    use super::*;

    #[test]
    fn tool_traverses_the_tick_at_consistent_velocity() {
        let tool = MpmPointToolMotion {
            start: Vector::ZERO,
            end: Vector::X * 8.0,
            radius: 0.5,
        };
        let first = tool.sample(0, 4, 0.5);
        let last = tool.sample(3, 4, 0.5);
        assert_eq!(first.center_radius, Vec4::new(2.0, 0.0, 0.0, 0.5));
        assert_eq!(last.center_radius, Vec4::new(8.0, 0.0, 0.0, 0.5));
        assert_eq!(first.velocity, Vec4::new(16.0, 0.0, 0.0, 0.0));
        assert_eq!(first.velocity, last.velocity);

        let bounded = MpmPointToolMotion::toward(Vector::ZERO, Vector::X * 50.0, 0.5, 0.25, 4);
        assert_eq!(bounded.end, Vector::X * 0.5);
        assert_eq!(bounded.sample(0, 4, 0.5).center_radius.x, 0.125);
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    #[futures_test::test]
    #[serial_test::serial]
    #[ignore = "requires a native WebGPU device"]
    async fn grid_tool_pushes_material_and_clears_without_rebuilding_coupling() {
        use crate::solver::{ParticleModel, ParticlePosition};
        use khal::backend::WebGpu;
        use rapier::prelude::{ColliderBuilder, ColliderSet, RigidBodyBuilder, RigidBodySet};

        let backend = GpuBackend::WebGpu(WebGpu::default().await.unwrap());
        let pipeline = MpmPipeline::new(&backend).unwrap();
        let mut boundaries = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let floor = boundaries.insert(RigidBodyBuilder::fixed().translation(-1.5 * Vector::Y));
        #[cfg(feature = "dim2")]
        let floor_collider = ColliderBuilder::cuboid(2.0, 0.1);
        #[cfg(feature = "dim3")]
        let floor_collider = ColliderBuilder::cuboid(2.0, 0.1, 2.0);
        colliders.insert_with_parent(floor_collider, floor, &mut boundaries);

        let model = ParticleModel::water_for_depth(1000.0, 9.81, 1.0, 0.01);
        let particles: Vec<_> = (0..5)
            .map(|i| 0.35 * Vector::X + (i as f32 - 2.0) * 0.11 * Vector::Y)
            .map(|point| Particle::new(point, 0.05, 1000.0, model))
            .collect();
        let params = SimulationParams {
            gravity: Vector::ZERO,
            dt: 1.0 / 60.0,
            #[cfg(feature = "dim2")]
            padding: 0.0,
        };
        const SUBSTEPS: u32 = 4;
        const CELL: f32 = 0.25;
        let mut samples = Vec::new();
        for use_tool in [false, true] {
            let mut state = MpmState::new(
                &backend,
                params,
                &particles,
                &boundaries,
                &colliders,
                &[],
                CELL,
                4096,
            )
            .unwrap();
            state.deterministic = true;
            let mut center = -0.8 * Vector::X;
            let authored_samples = state.rigid_particles.len();
            for tick in 1..=6 {
                let motion = (use_tool && tick <= 4).then(|| {
                    MpmPointToolMotion::toward(center, 1.2 * Vector::X, 0.6, CELL, SUBSTEPS)
                });
                if let Some(motion) = motion {
                    center = motion.end;
                }
                state.set_point_tool(&backend, motion).unwrap();
                assert_eq!(state.has_point_tool(), use_tool && tick <= 4);
                state.write_substep_params(&backend, SUBSTEPS).unwrap();
                for index in 0..SUBSTEPS {
                    pipeline
                        .step_substep(&backend, &mut state, None, index, SUBSTEPS)
                        .unwrap();
                }
                assert_eq!(state.particles.len(), particles.len());
                assert_eq!(state.coupling().len(), 1);
                assert_eq!(state.rigid_particles.len(), authored_samples);
                if tick == 4 || tick == 6 {
                    let positions: Vec<ParticlePosition> = backend
                        .slow_read_vec(state.particles.positions().buffer())
                        .await
                        .unwrap();
                    let active = &positions[..particles.len()];
                    assert!(active.iter().all(|position| position.pt.is_finite()));
                    samples.push(
                        active.iter().map(|position| position.pt.x).sum::<f32>()
                            / particles.len() as f32,
                    );
                }
            }
        }
        println!("MPM tool mean X at ticks 4 and 6, control then drag/release: {samples:?}");
        assert!(samples[2] - samples[0] > 0.1);
        assert!(samples[3] - samples[1] > 0.1);
    }
}
