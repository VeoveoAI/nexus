//! The upstream granular column and five counter-rotating velocity-driven obstacles.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusMpmSettings, NexusParticleProbe, NexusParticleRegion, Particle,
    ParticleModel,
};

pub(crate) fn run() -> AppExit {
    const ROWS: u32 = 700;
    const CELL: f32 = 0.2;
    let colors = (0..ROWS)
        .map(|j| {
            let t = j as f32 / ROWS as f32;
            Color::linear_rgb(0.95, 0.75 - 0.35 * t, 0.35 - 0.25 * t)
        })
        .rev()
        .collect();
    let mut particles = Vec::with_capacity((700 * ROWS) as usize);
    let model = ParticleModel::sand(1.0e7, 0.2);
    for i in 0..700 {
        for j in 0..ROWS {
            let point = Vec2::new(i as f32 + 0.5, j as f32 + 0.5) * CELL / 2.0 + Vec2::Y * 46.0;
            particles.push(Particle::with_group(point, CELL / 4.0, 1000.0, model, j));
        }
    }
    let mut app = mpm::app(
        "Sand (2D)",
        8,
        mpm::GRAVITY,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 10,
            colors,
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
    for (center, half, angle) in [
        (Vec2::new(35., -1.), Vec2::new(42., 1.), 0.),
        (Vec2::new(-25., 45.), Vec2::new(1., 52.), 0.5),
        (Vec2::new(95., 45.), Vec2::new(1., 52.), -0.5),
    ] {
        scene.rectangle(center, half, angle, mpm::SEPARATE);
    }
    for (index, (center, half, angular)) in [
        (Vec2::new(5., 35.), Vec2::new(1., 10.), 2.),
        (Vec2::new(35., 35.), Vec2::new(10., 1.), -2.),
        (Vec2::new(65., 35.), Vec2::new(1., 10.), 2.),
    ]
    .into_iter()
    .enumerate()
    {
        let entity = scene.rotor(
            NexusCollider::rectangle(half),
            Rectangle::new(half.x * 2.0, half.y * 2.0).into(),
            center,
            angular,
        );
        match index {
            0 => scene.name(entity, "rotor-left"),
            1 => scene.name(entity, "rotor-middle"),
            _ => {}
        }
    }
    scene.rotor(
        NexusCollider::ball(5.),
        Circle::new(5.).into(),
        Vec2::new(20., 20.),
        -2.,
    );
    scene.rotor(
        NexusCollider::capsule_y(5., 3.),
        Capsule2d::new(3., 10.).into(),
        Vec2::new(50., 20.),
        -2.,
    );
    scene.camera(Vec2::new(35., 53.), 133.);
}
