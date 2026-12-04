//! The upstream spatial neo-Hookean beam on a sticking clamp.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusMpmBoundary, NexusMpmSettings, NexusParticleProbe, Particle, ParticleModel,
};

pub(crate) fn run() -> AppExit {
    let spacing = 0.2_f32 / 2.0;
    let columns = (11.0 / spacing).ceil() as usize;
    let rows = (2.0 / spacing).ceil() as usize;
    let mut particles = Vec::with_capacity(columns * rows * rows);
    let model = ParticleModel::elastic_neo_hookean(1.0e7, 0.3);
    for i in 0..columns {
        for j in 0..rows {
            for k in 0..rows {
                let mut particle = Particle::new(
                    Vec3::new(i as f32, j as f32, k as f32) * spacing,
                    spacing * 0.5,
                    1000.0,
                    model,
                );
                particle.dynamics.set_damping(2.0);
                particles.push(particle);
            }
        }
    }
    let mut app = mpm::app(
        "Cantilever beam (3D)",
        1,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: 0.2,
            substeps: 20,
            colors: vec![Color::srgb(0.43, 0.73, 0.91)],
            particle_measurements: mpm::measurements(
                vec![
                    NexusParticleProbe::at("anchor", 2210),
                    NexusParticleProbe::at("tip", 43810),
                ],
                vec![],
            ),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn setup(mut scene: mpm::Scene) {
    scene.cuboid(
        Vec3::new(0., 1., 1.),
        Vec3::new(1., 2., 2.),
        NexusMpmBoundary::Stick,
    );
    scene.camera(Vec3::new(13., 8., 17.), Vec3::new(5., 0.5, 1.));
}
