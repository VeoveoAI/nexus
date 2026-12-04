//! The upstream snow bank and three snowballs.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusMpmSettings, NexusParticleProbe, NexusParticleRegion, Particle, ParticleModel,
};

pub(crate) fn run() -> AppExit {
    const CELL: f32 = 0.2;
    let radius = CELL / 4.0;
    let spacing = radius * 2.0;
    let model = ParticleModel::snow(1.4e6, 0.2);
    let nx = (24.0 * 2.0 / spacing) as i32;
    let ny = (20.0 / spacing) as i32;
    let mut particles = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            let position = Vec2::new(
                -24.0 + (i as f32 + 0.5) * spacing,
                0.2 + (j as f32 + 0.5) * spacing,
            );
            particles.push(Particle::with_group(position, radius, 400.0, model, 0));
        }
    }
    let mut probes = Vec::new();
    let mut regions = Vec::new();
    measure_group(&mut probes, &mut regions, "bank", 0..particles.len() as u32);
    for (i, (name, center, velocity, ball_radius)) in [
        ("blue", Vec2::new(-16., 30.), Vec2::new(18., 0.), 3.0_f32),
        ("red", Vec2::new(16., 30.), Vec2::new(-18., 0.), 6.0),
        ("green", Vec2::new(0., 45.), Vec2::new(0., -12.), 9.0),
    ]
    .into_iter()
    .enumerate()
    {
        let start = particles.len() as u32;
        let n = (ball_radius / spacing).ceil() as i32;
        for x in -n..=n {
            for y in -n..=n {
                let offset = Vec2::new(x as f32, y as f32) * spacing;
                if offset.length() > ball_radius {
                    continue;
                }
                let mut particle =
                    Particle::with_group(center + offset, radius, 400., model, 1 + i as u32);
                particle.dynamics.velocity = velocity;
                particles.push(particle);
            }
        }
        measure_group(
            &mut probes,
            &mut regions,
            name,
            start..particles.len() as u32,
        );
    }
    let mut app = mpm::app(
        "Snowballs",
        3,
        mpm::GRAVITY,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 25,
            colors: vec![
                Color::linear_rgb(0.70, 0.73, 0.78),
                Color::linear_rgb(0.35, 0.55, 0.85),
                Color::linear_rgb(0.85, 0.45, 0.35),
                Color::linear_rgb(0.45, 0.75, 0.45),
            ],
            particle_measurements: mpm::measurements(probes, regions),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn measure_group(
    positions: &mut Vec<NexusParticleProbe>,
    regions: &mut Vec<NexusParticleRegion>,
    name: &'static str,
    slots: std::ops::Range<u32>,
) {
    positions.push(NexusParticleProbe::at(name, slots.start));
    regions.push(NexusParticleRegion::range(name, slots));
}

fn setup(mut scene: mpm::Scene) {
    for (position, half) in [
        (Vec2::new(0., -1.), Vec2::new(26., 1.)),
        (Vec2::new(-25., 11.), Vec2::new(1., 13.)),
        (Vec2::new(25., 11.), Vec2::new(1., 13.)),
    ] {
        scene.rectangle(position, half, 0., mpm::SEPARATE);
    }
    scene.camera(Vec2::new(0., 24.), 61.);
}
