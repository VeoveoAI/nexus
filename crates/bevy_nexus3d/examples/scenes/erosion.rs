//! The upstream cohesive sand mound and sweeping stream of water.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusFixedInput, NexusMpmBoundary, NexusMpmSettings, NexusParticleBatch, NexusParticleEmitter,
    NexusParticleMeasurements, NexusParticleProbe, NexusParticleRegion, Particle, ParticleModel,
};

const CELL: f32 = 0.6;
const RADIUS: f32 = CELL / 4.0;
const SPACING: f32 = RADIUS * 2.0;
const WATER_CAP: usize = 200_000;
const WATER_BATCH: usize = 11 * 2 * 11;

#[derive(Component, Default)]
struct Jet {
    step: u64,
    seconds: f32,
    water: usize,
}

pub(crate) fn run() -> AppExit {
    let sand = mound();
    let dry = sand.len() as u32;
    let particle_measurements = mpm::measurements_enabled().then(|| NexusParticleMeasurements {
        positions: vec![
            NexusParticleProbe::at("dry-jet", nearest(&sand, Vec3::new(0., 8.25, 4.))),
            NexusParticleProbe::at("dry-outer", nearest(&sand, Vec3::new(9., 1.05, -6.))),
            NexusParticleProbe::latest("latest"),
        ],
        regions: vec![
            NexusParticleRegion::range("dry", 0..dry),
            NexusParticleRegion::from("water", dry),
        ],
    });
    let mut app = mpm::app(
        "Erosion",
        5,
        NexusMpmSettings {
            particle_capacity: dry + (WATER_CAP.div_ceil(WATER_BATCH) * WATER_BATCH) as u32,
            cell_width: CELL,
            substeps: 20,
            colors: vec![
                Color::linear_rgb(0.85, 0.70, 0.45),
                Color::linear_rgb(0.72, 0.56, 0.34),
                Color::linear_rgb(0.25, 0.55, 0.95),
            ],
            particle_measurements,
            ..default()
        },
    );
    mpm::add_initial(&mut app, sand);
    app.add_systems(Startup, setup)
        .add_systems(
            FixedUpdate,
            emit_water.after(mpm::emit_initial).in_set(NexusFixedInput),
        )
        .run()
}

fn nearest(particles: &[Particle], point: Vec3) -> u32 {
    particles
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.position
                .distance_squared(point)
                .total_cmp(&b.position.distance_squared(point))
        })
        .expect("authored sand")
        .0 as u32
}

fn mound() -> Vec<Particle> {
    const BASE: f32 = 14.0;
    const HEIGHT: f32 = 12.0;
    let model = ParticleModel::cohesive_sand_with_strength(1.0e7, 0.2, 3.0e3);
    let n = (BASE / SPACING).ceil() as i32;
    let ny = (HEIGHT / SPACING).ceil() as i32;
    let mut particles = Vec::new();
    for i in -n..=n {
        for j in 0..ny {
            for k in -n..=n {
                let y = (j as f32 + 0.5) * SPACING;
                let max_radius = BASE * (1.0 - y / HEIGHT);
                let x = i as f32 * SPACING;
                let z = k as f32 * SPACING;
                if x * x + z * z > max_radius * max_radius {
                    continue;
                }
                let band = ((j / 6) % 2) as u32;
                particles.push(Particle::with_group(
                    Vec3::new(x, y, z),
                    RADIUS,
                    1800.,
                    model,
                    band,
                ));
            }
        }
    }
    particles
}

fn setup(mut scene: mpm::Scene) {
    scene.basin(
        &[
            (Vec3::new(0., -1., 0.), Vec3::new(20., 1., 20.)),
            (Vec3::new(0., 6., -20.), Vec3::new(20., 7., 1.)),
            (Vec3::new(0., 6., 20.), Vec3::new(20., 7., 1.)),
            (Vec3::new(-20., 6., 0.), Vec3::new(1., 7., 20.)),
            (Vec3::new(20., 6., 0.), Vec3::new(1., 7., 20.)),
        ],
        NexusMpmBoundary::Separate { friction: 0.8 },
    );
    scene.commands.spawn((NexusParticleEmitter, Jet::default()));
    scene.camera(Vec3::new(45., 36., 52.), Vec3::new(0., 9., 0.));
}

fn emit_water(
    time: Res<Time<Fixed>>,
    mut emitters: Query<(Entity, &mut Jet)>,
    mut batches: MessageWriter<NexusParticleBatch>,
) {
    for (emitter, mut jet) in &mut emitters {
        if jet.step.is_multiple_of(3) && jet.water < WATER_CAP {
            let center = Vec3::new((jet.seconds * 1.35).sin() * 8.0, 26., 4.);
            let model = ParticleModel::water_for_depth(1000.0, 9.81, 8.0, 0.01);
            let mut particles = Vec::with_capacity(WATER_BATCH);
            for i in -5..=5 {
                for j in 0..2 {
                    for k in -5..=5 {
                        let offset = Vec3::new(i as f32, j as f32, k as f32) * SPACING;
                        let mut particle =
                            Particle::with_group(center + offset, RADIUS, 1000., model, 2);
                        particle.dynamics.velocity = Vec3::new(0., -14., 0.);
                        particle.dynamics.set_boundary_friction(0.05);
                        particles.push(particle);
                    }
                }
            }
            jet.water += particles.len();
            batches.write(NexusParticleBatch { emitter, particles });
        }
        jet.seconds += time.delta_secs();
        jet.step += 1;
    }
}
