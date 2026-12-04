//! Five upstream sand columns with increasing cohesion.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus2d::{NexusMpmSettings, NexusParticleRegion, Particle, ParticleModel};

pub(crate) fn run() -> AppExit {
    const COHESIONS: [f32; 5] = [0.0, 0.001, 0.003, 0.01, 0.03];
    const CELL: f32 = 0.2;
    let radius = CELL / 4.0;
    let spacing = radius * 2.0;
    let nx = (3.0 * 2.0 / spacing) as i32;
    let ny = (20.0 / spacing) as i32;
    let count = COHESIONS.len();
    let mut particles = Vec::with_capacity(count * nx as usize * ny as usize);
    for (column, cohesion) in COHESIONS.into_iter().enumerate() {
        let center_x = (column as f32 - (count - 1) as f32 / 2.0) * 22.0;
        let model = ParticleModel::cohesive_sand(1.0e7, 0.2, cohesion);
        for i in 0..nx {
            for j in 0..ny {
                let position = Vec2::new(
                    center_x - 3.0 + (i as f32 + 0.5) * spacing,
                    0.2 + (j as f32 + 0.5) * spacing,
                );
                particles.push(Particle::with_group(
                    position,
                    radius,
                    1600.,
                    model,
                    column as u32,
                ));
            }
        }
    }
    let colors = (0..count)
        .map(|column| {
            let t = column as f32 / (count - 1) as f32;
            Color::linear_rgb(0.92 - 0.5 * t, 0.80 - 0.48 * t, 0.62 - 0.42 * t)
        })
        .collect();
    let span = (nx * ny) as u32;
    let mut app = mpm::app(
        "Cohesion sweep",
        1,
        mpm::GRAVITY,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 15,
            colors,
            particle_measurements: mpm::measurements(
                vec![],
                vec![
                    NexusParticleRegion::range("weakest", 0..span),
                    NexusParticleRegion::range("strongest", 4 * span..5 * span),
                ],
            ),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn setup(mut scene: mpm::Scene) {
    scene.rectangle(Vec2::new(0., -1.), Vec2::new(65., 1.), 0., mpm::SEPARATE);
    scene.camera(Vec2::new(0., 9.), 73.);
}
