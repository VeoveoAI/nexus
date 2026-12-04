//! The upstream sand column, basin, and velocity-driven tilted blade.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusMpmSettings, NexusParticleProbe, NexusParticleRegion, Particle, ParticleModel,
};

pub(crate) fn run() -> AppExit {
    let mut particles = Vec::with_capacity(202_500);
    let model = ParticleModel::sand(2.0e9, 0.2);
    for i in 0..45 {
        for j in 0..100 {
            for k in 0..45 {
                let position = Vec3::new(
                    i as f32 + 0.5 - 45.0 / 2.0,
                    j as f32 + 0.5 + 10.0,
                    k as f32 + 0.5 - 45.0 / 2.0,
                ) * 1.0
                    / 2.0;
                particles.push(Particle::new(position, 0.25, 2700.0, model));
            }
        }
    }
    let mut app = mpm::app(
        "Sand (3D)",
        6,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: 1.0,
            substeps: 20,
            colors: vec![Color::srgb(0.95, 0.69, 0.28)],
            particle_measurements: mpm::measurements(
                vec![
                    NexusParticleProbe::at("near-bed", 99_022),
                    NexusParticleProbe::at("upper", 103_477),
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
    let thickness = 0.5;
    scene.basin(
        &[
            (Vec3::new(0., -4., 0.), Vec3::new(100., 4., 100.)),
            (Vec3::new(0., 5., -35.), Vec3::new(35., 5., thickness)),
            (Vec3::new(0., 5., 35.), Vec3::new(35., 5., thickness)),
            (Vec3::new(-35., 5., 0.), Vec3::new(thickness, 5., 35.)),
            (Vec3::new(35., 5., 0.), Vec3::new(thickness, 5., 35.)),
        ],
        mpm::SEPARATE,
    );
    let rotor = scene.rotor(
        Transform::from_xyz(0., 2., 0.)
            .with_rotation(Quat::from_scaled_axis(Vec3::new(0., 0., -0.5))),
        Vec3::new(thickness, 2., 30.),
        -Vec3::Y,
    );
    scene.name(rotor, "rotor");
    scene.camera(Vec3::new(77., 69., 85.), Vec3::new(0., 17., 0.));
}
