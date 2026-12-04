//! The upstream sweeping planar sand emitter and its two fixed ramps.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusFixedInput, NexusMpmSettings, NexusParticleBatch, NexusParticleEmitter,
    NexusParticleProbe, Particle, ParticleModel,
};

const RADIUS: f32 = 0.2 / 4.0;
const BATCH: usize = 120 * 20;
const CAP: usize = 250_000;

#[derive(Component, Default)]
struct Sweep {
    tick: u64,
    seconds: f32,
    emitted: usize,
}

pub(crate) fn run() -> AppExit {
    mpm::app(
        "Sand emitter (2D)",
        5,
        mpm::GRAVITY,
        NexusMpmSettings {
            particle_capacity: (CAP.div_ceil(BATCH) * BATCH) as u32,
            cell_width: 0.2,
            substeps: 10,
            colors: vec![Color::linear_rgb(0.95, 0.75, 0.35)],
            particle_measurements: mpm::measurements(
                vec![
                    NexusParticleProbe::at("first", 0),
                    NexusParticleProbe::latest("latest"),
                ],
                vec![],
            ),
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .add_systems(FixedUpdate, emit.in_set(NexusFixedInput))
    .run()
}

fn setup(mut scene: mpm::Scene) {
    for (center, half, angle) in [
        (Vec2::new(40., -1.), Vec2::new(45., 1.), 0.),
        (Vec2::new(-4., 30.), Vec2::new(1., 32.), 0.),
        (Vec2::new(84., 30.), Vec2::new(1., 32.), 0.),
        (Vec2::new(25., 20.), Vec2::new(12., 0.8), -0.5),
        (Vec2::new(58., 12.), Vec2::new(12., 0.8), 0.5),
    ] {
        scene.rectangle(center, half, angle, mpm::SEPARATE);
    }
    scene
        .commands
        .spawn((NexusParticleEmitter, Sweep::default()));
    scene.camera(Vec2::new(40., 30.), 73.);
}

fn emit(
    time: Res<Time<Fixed>>,
    mut emitters: Query<(Entity, &mut Sweep)>,
    mut batches: MessageWriter<NexusParticleBatch>,
) {
    for (emitter, mut sweep) in &mut emitters {
        if sweep.tick.is_multiple_of(10) && sweep.emitted < CAP {
            let center = Vec2::new(40. + 30. * (sweep.seconds * 0.9).sin(), 55.);
            let model = ParticleModel::sand(1.0e7, 0.2);
            let mut particles = Vec::with_capacity(BATCH);
            for i in 0..120 {
                for j in 0..20 {
                    let offset = Vec2::new((i - 60) as f32, (j - 10) as f32) * (RADIUS * 2.0);
                    let mut particle = Particle::new(center + offset, RADIUS, 1000.0, model);
                    particle.dynamics.velocity = Vec2::new(0., -12.);
                    particles.push(particle);
                }
            }
            sweep.emitted += particles.len();
            batches.write(NexusParticleBatch { emitter, particles });
        }
        sweep.seconds += time.delta_secs();
        sweep.tick += 1;
    }
}
