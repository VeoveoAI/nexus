//! The upstream planar neo-Hookean beam on a sticking clamp.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusMpmBoundary, NexusMpmSettings, NexusParticleProbe, Particle, ParticleModel,
};

pub(crate) fn run() -> AppExit {
    let spacing = 0.2_f32 / 2.0;
    let columns = (11.0 / spacing).ceil() as usize;
    let rows = (2.0 / spacing).ceil() as usize;
    let mut particles = Vec::with_capacity(columns * rows);
    let model = ParticleModel::elastic_neo_hookean(1.0e8, 0.3);
    for i in 0..columns {
        for j in 0..rows {
            particles.push(Particle::new(
                Vec2::new(i as f32, j as f32) * spacing,
                spacing * 0.5,
                1000.0,
                model,
            ));
        }
    }
    let mut app = mpm::app(
        "Cantilever beam (2D)",
        1,
        mpm::GRAVITY,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: 0.2,
            substeps: 150,
            colors: vec![Color::srgb(0.47, 0.75, 0.93)],
            particle_measurements: mpm::measurements(
                vec![
                    NexusParticleProbe::at("anchor", 110),
                    NexusParticleProbe::at("tip", 2190),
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
    scene.rectangle(Vec2::Y, Vec2::new(1.0, 2.0), 0.0, NexusMpmBoundary::Stick);
    scene.camera(Vec2::new(5.0, 0.5), 7.0);
}
