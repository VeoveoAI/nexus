//! The upstream five neo-Hookean blobs of increasing stiffness.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusMpmBoundary, NexusMpmSettings, NexusParticleRegion, Particle, ParticleModel,
};

pub(crate) fn run() -> AppExit {
    const CELL: f32 = 0.5;
    const YOUNG_MODULI: [f32; 5] = [2.0e5, 5.0e5, 1.5e6, 5.0e6, 2.0e7];
    let radius = CELL / 4.0;
    let spacing = radius * 2.0;
    let n = (3.0 / spacing).ceil() as i32;
    let count = YOUNG_MODULI.len();
    let colors = (0..count)
        .map(|b| {
            let t = b as f32 / (count - 1) as f32;
            Color::linear_rgb(0.95 - 0.7 * t, 0.45, 0.25 + 0.65 * t)
        })
        .collect();
    let mut particles = Vec::new();
    let mut regions = Vec::new();
    for (blob, modulus) in YOUNG_MODULI.into_iter().enumerate() {
        let start = particles.len() as u32;
        let center = Vec3::new((blob as f32 - (count - 1) as f32 / 2.0) * 8.0, 10.0, 0.0);
        let model = ParticleModel::elastic_neo_hookean(modulus, 0.3);
        for i in -n..=n {
            for j in -n..=n {
                for k in -n..=n {
                    let offset = Vec3::new(i as f32, j as f32, k as f32) * spacing;
                    if offset.length() > 3.0 {
                        continue;
                    }
                    particles.push(Particle::with_group(
                        center + offset,
                        radius,
                        1000.,
                        model,
                        blob as u32,
                    ));
                }
            }
        }
        let name = match blob {
            0 => "softest",
            4 => "stiffest",
            _ => continue,
        };
        regions.push(NexusParticleRegion::range(
            name,
            start..particles.len() as u32,
        ));
    }
    let mut app = mpm::app(
        "Jelly drop",
        1,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 20,
            colors,
            particle_measurements: mpm::measurements(vec![], regions),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn setup(mut scene: mpm::Scene) {
    scene.cuboid(
        Vec3::new(0., -1., 0.),
        Vec3::new(40., 1., 20.),
        NexusMpmBoundary::Separate { friction: 0.5 },
    );
    scene.camera(Vec3::new(25., 19., 35.), Vec3::new(0., 5., 0.));
}
