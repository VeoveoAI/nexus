//! The upstream full-size planar elasticity example.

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
            let position = Vec2::new(i as f32 + 0.5 + (i / 50) as f32 * 2.0, j as f32 + 0.5) * CELL
                / 2.0
                + Vec2::Y * 10.0;
            particles.push(Particle::new(position, CELL / 4.0, 1000.0, model));
        }
    }
    let mut app = mpm::app(
        "Elasticity (2D)",
        3,
        mpm::GRAVITY * 2.0,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 15,
            colors: vec![Color::srgb(0.39, 0.72, 0.94)],
            particle_measurements: mpm::measurements(
                vec![
                    NexusParticleProbe::at("first", 0),
                    NexusParticleProbe::latest("latest"),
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
    for (position, half, angle) in [
        (Vec2::new(0., -1.), Vec2::new(1000., 1.), 0.),
        (Vec2::new(-20., 0.), Vec2::new(1., 60.), 0.5),
        (Vec2::new(90., 0.), Vec2::new(1., 60.), -0.5),
    ] {
        scene.rectangle(position, half, angle, mpm::SEPARATE);
    }
    scene.camera(Vec2::new(35., 30.), 110.);
}
