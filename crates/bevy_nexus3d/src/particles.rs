use bevy::prelude::*;

pub use bevy_nexus_shared::particle_measurement::{
    NexusParticleMeasurements, NexusParticlePlane, NexusParticlePosition, NexusParticleProbe,
    NexusParticleRegion, NexusParticleRegionSample, NexusParticleSlot,
};

use nexus3d::mpm::solver::BoundaryCondition;
pub use nexus3d::mpm::solver::{Particle, ParticleModel};

/// MPM reservation and material-point substep configuration for one world.
#[derive(Clone, Debug)]
pub struct NexusMpmSettings {
    pub particle_capacity: u32,
    pub grid_capacity: u32,
    pub cell_width: f32,
    pub substeps: u32,
    pub gravity: Vec3,
    /// Include the first and last particle positions in bounded observations.
    pub observe_positions: bool,
    /// Named slots and region measurements on explicitly requested observations.
    pub particle_measurements: Option<NexusParticleMeasurements>,
    /// Palette indexed by each particle's render-only group ID.
    pub colors: Vec<Color>,
}

impl Default for NexusMpmSettings {
    fn default() -> Self {
        Self {
            particle_capacity: 65_536,
            grid_capacity: 32_768,
            cell_width: 1.0,
            substeps: 20,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            observe_positions: false,
            particle_measurements: None,
            colors: Vec::new(),
        }
    }
}

/// Turn a fixed or velocity-driven body into a one-way MPM boundary.
#[derive(Clone, Copy, Component, Debug, PartialEq)]
#[component(immutable)]
pub enum NexusMpmBoundary {
    Stick,
    Separate { friction: f32 },
}

impl NexusMpmBoundary {
    pub(crate) fn condition(self) -> Option<BoundaryCondition> {
        match self {
            Self::Stick => Some(BoundaryCondition::stick()),
            Self::Separate { friction } if friction.is_finite() && friction >= 0.0 => {
                Some(BoundaryCondition::separate(friction))
            }
            _ => None,
        }
    }
}

/// Identifies an application emitter whose particles occupy a GPU population.
#[derive(Component, Default)]
pub struct NexusParticleEmitter;

/// MPM particles to add before the next fixed step. Write in NexusFixedInput.
/// The emitter must still be alive when that tick is sealed.
#[derive(Debug, Message)]
pub struct NexusParticleBatch {
    pub emitter: Entity,
    pub particles: Vec<Particle>,
}
