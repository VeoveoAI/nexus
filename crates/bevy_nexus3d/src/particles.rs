use bevy::prelude::*;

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
            colors: Vec::new(),
        }
    }
}

/// A fixed rigid body's collider is also a one-way separating MPM boundary.
#[derive(Clone, Copy, Component, Debug, PartialEq)]
#[component(immutable)]
pub struct NexusMpmBoundary {
    pub friction: f32,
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
