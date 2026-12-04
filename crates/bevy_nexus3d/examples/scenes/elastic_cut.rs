//! The upstream spatial elastic slab and three oriented cutting surfaces.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusMpmSettings, NexusParticleProbe, NexusParticleRegion, Particle, ParticleModel,
};
use nexus_rbd3d::parry::{shape::HeightField, utils::Array2};

pub(crate) fn run() -> AppExit {
    let mut particles = Vec::with_capacity(75_000);
    let model = ParticleModel::elastic(1.0e7, 0.2);
    for i in 0..50 {
        for j in 0..30 {
            for k in 0..50 {
                let position = Vec3::new(
                    i as f32 + 0.5 - 50.0 / 2.0,
                    j as f32 + 0.5 + 60.0,
                    k as f32 + 0.5 - 50.0 / 2.0,
                ) * 1.0
                    / 2.0;
                particles.push(Particle::new(position, 0.25, 2700., model));
            }
        }
    }
    let mut app = mpm::app(
        "Elastic cut (3D)",
        4,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: 1.0,
            substeps: 20,
            gravity: Vec3::new(0., -9.81, 0.) * 4.0,
            colors: vec![Color::srgb(0.73, 0.49, 0.92)],
            particle_measurements: mpm::measurements(
                vec![
                    NexusParticleProbe::at("cut-left", 37_518),
                    NexusParticleProbe::at("cut-right", 37_532),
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
    scene.cuboid(
        Vec3::new(0., -4., 0.),
        Vec3::new(100., 1., 100.),
        mpm::SEPARATE,
    );
    for k in 0..3 {
        let heightfield = HeightField::new(Array2::zeros(10, 10), Vec3::new(35., 1., 10.));
        let (mut vertices, indices) = heightfield.to_trimesh();
        let pose = glamx::Pose3::rotation(Vec3::new(1.3, 0., 0.));
        for vertex in &mut vertices {
            *vertex = pose * *vertex + Vec3::new(0., 10., k as f32 * 10.0 - 10.0);
        }
        scene.surface(vertices, indices, mpm::SEPARATE);
    }
    scene.camera(Vec3::new(42., 38., 47.), Vec3::new(0., 16., 0.));
}
