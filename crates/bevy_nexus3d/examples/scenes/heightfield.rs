//! The upstream sinusoidal MPM terrain, converted to its oriented triangle mesh.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus3d::{NexusMpmSettings, NexusParticleProbe, Particle, ParticleModel};
use nexus_rbd3d::parry::{shape::HeightField, utils::Array2};

pub(crate) fn run() -> AppExit {
    let mut particles = Vec::with_capacity(202_500);
    let model = ParticleModel::sand(2.0e9, 0.2);
    for i in 0..45 {
        for j in 0..100 {
            for k in 0..45 {
                let position = Vec3::new(
                    i as f32 + 0.5 - 45.0 / 2.0,
                    j as f32 + 0.5 + 14.0,
                    k as f32 + 0.5 - 45.0 / 2.0,
                ) * 1.0
                    / 2.0;
                particles.push(Particle::new(position, 0.25, 2700., model));
            }
        }
    }
    let probes = [0, 22, 44]
        .into_iter()
        .flat_map(|i| {
            [0, 22, 44]
                .into_iter()
                .map(move |k| NexusParticleProbe::at(format!("bed-{i}-{k}"), i * 4500 + k))
        })
        .collect();
    let mut app = mpm::app(
        "Heightfield",
        1,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: 1.0,
            substeps: 20,
            colors: vec![Color::srgb(0.94, 0.62, 0.25)],
            particle_measurements: mpm::measurements(probes, vec![]),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn setup(mut scene: mpm::Scene) {
    let heights = Array2::from_fn(200, 200, |i, j| {
        (i as f32 / 10.0).sin() * (j as f32 / 10.0).cos()
    });
    let heightfield = HeightField::new(heights, Vec3::new(100., 5., 100.));
    let (vertices, indices) = heightfield.to_trimesh();
    scene.surface(vertices, indices, mpm::SEPARATE);
    scene.camera(Vec3::new(73., 65., 84.), Vec3::new(0., 14., 0.));
}
