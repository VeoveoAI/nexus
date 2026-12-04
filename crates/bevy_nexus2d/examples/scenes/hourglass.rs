//! The upstream hourglass with countable sand transfer across its neck.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusMpmBoundary, NexusMpmSettings, NexusParticleRegion, Particle, ParticleModel,
};

pub(crate) fn run() -> AppExit {
    const CELL: f32 = 0.2;
    let radius = CELL / 4.0;
    let spacing = radius * 2.0;
    let minimum = Vec2::new(-11.0, 13.0);
    let maximum = Vec2::new(11.0, 35.0);
    let nx = ((maximum.x - minimum.x) / spacing) as i32;
    let ny = ((maximum.y - minimum.y) / spacing) as i32;
    let model = ParticleModel::sand(1.0e7, 0.2);
    let mut particles = Vec::with_capacity((nx * ny) as usize);
    for i in 0..nx {
        for j in 0..ny {
            let position = minimum + Vec2::new(i as f32 + 0.5, j as f32 + 0.5) * spacing;
            particles.push(Particle::with_group(
                position, radius, 1500.0, model, j as u32,
            ));
        }
    }
    let colors = (0..ny)
        .map(|j| {
            let t = j as f32 / ny as f32;
            Color::linear_rgb(0.95, 0.75 - 0.35 * t, 0.35 - 0.25 * t)
        })
        .collect();
    let mut app = mpm::app(
        "Hourglass",
        7,
        mpm::GRAVITY,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 15,
            colors,
            particle_measurements: mpm::measurements(
                vec![],
                vec![NexusParticleRegion::all("population").with_plane([0., 1., 0.], 0.)],
            ),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn setup(mut scene: mpm::Scene) {
    for (start, end) in [
        (Vec2::new(0.9, 0.), Vec2::new(12., 12.)),
        (Vec2::new(-0.9, 0.), Vec2::new(-12., 12.)),
        (Vec2::new(-12., 12.), Vec2::new(-12., 38.)),
        (Vec2::new(12., 12.), Vec2::new(12., 38.)),
        (Vec2::new(-12., -18.), Vec2::new(-12., 0.)),
        (Vec2::new(12., -18.), Vec2::new(12., 0.)),
        (Vec2::new(-12., -18.), Vec2::new(12., -18.)),
    ] {
        let delta = end - start;
        scene.rectangle(
            (start + end) / 2.0,
            Vec2::new(delta.length() / 2.0, 0.4),
            delta.y.atan2(delta.x),
            NexusMpmBoundary::Separate { friction: 0.6 },
        );
    }
    scene.camera(Vec2::new(0., 10.), 64.);
}
