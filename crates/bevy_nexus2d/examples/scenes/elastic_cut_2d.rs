//! The upstream planar elastic slab crossing a sinusoidal cutter and six bars.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusMpmSettings, NexusParticleProbe, NexusParticleRegion, Particle, ParticleModel,
};

pub(crate) fn run() -> AppExit {
    const CELL: f32 = 0.2;
    let model = ParticleModel::elastic(5.0e6, 0.2);
    let mut particles = Vec::with_capacity(490_000);
    for i in 0..700 {
        for j in 0..700 {
            let position = Vec2::new(i as f32 + 0.5, j as f32 + 0.5) * CELL / 2.0 + Vec2::Y * 46.0;
            particles.push(Particle::new(position, CELL / 4.0, 1000.0, model));
        }
    }
    let mut app = mpm::app(
        "Elastic cut (2D)",
        8,
        mpm::GRAVITY,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 15,
            colors: vec![Color::srgb(0.71, 0.48, 0.89)],
            particle_measurements: mpm::measurements(
                vec![
                    NexusParticleProbe::at("cut-left", 140_000),
                    NexusParticleProbe::at("cut-right", 350_000),
                ],
                vec![NexusParticleRegion::all("population")],
            ),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn setup(mut scene: mpm::Scene) {
    scene.rectangle(Vec2::new(35., 20.), Vec2::new(70., 1.), 0., mpm::SEPARATE);
    let points = (0..=100)
        .map(|i| {
            let dx = i as f32 * (84.0 / 100.0);
            Vec2::new(35.0 - 84.0 / 2.0, 70.0) + Vec2::new(dx, dx.sin())
        })
        .collect();
    scene.polyline(points, mpm::SEPARATE);
    for k in 0..6 {
        let x = k as f32 * 15.0;
        scene.polyline(
            vec![Vec2::new(x, 20.), Vec2::new(-10.0 + x, 45.)],
            mpm::SEPARATE,
        );
    }
    scene.camera(Vec2::new(35., 57.), 136.);
}
