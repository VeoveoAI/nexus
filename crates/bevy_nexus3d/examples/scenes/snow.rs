//! The upstream snow wall and its three incoming projectiles.

use crate::mpm;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusMpmBoundary, NexusMpmSettings, NexusParticleProbe, NexusParticleRegion, Particle,
    ParticleModel,
};

pub(crate) fn run() -> AppExit {
    const CELL: f32 = 0.5;
    let radius = CELL / 4.0;
    let spacing = radius * 2.0;
    let model = ParticleModel::snow(1.4e5, 0.2);
    let mut colors = vec![Color::linear_rgb(0.90, 0.93, 0.98)];
    colors.extend((0..3).map(|n| {
        let t = n as f32 / 2.0;
        Color::linear_rgb(0.30 + 0.55 * t, 0.55, 0.85 - 0.45 * t)
    }));
    let nx = (28. / spacing) as i32;
    let ny = (16. / spacing) as i32;
    let nz = (6. / spacing) as i32;
    let mut particles = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let position = Vec3::new(
                    -14.0 + (i as f32 + 0.5) * spacing,
                    0.2 + (j as f32 + 0.5) * spacing,
                    -3.0 + (k as f32 + 0.5) * spacing,
                );
                particles.push(Particle::with_group(position, radius, 400.0, model, 0));
            }
        }
    }
    let mut probes = vec![NexusParticleProbe::at("wall", 0)];
    let mut regions = vec![NexusParticleRegion::range(
        "wall",
        0..particles.len() as u32,
    )];
    for (group, (name, height, speed)) in [
        ("low", 4.0, 26.0),
        ("middle", 10.0, 30.0),
        ("high", 14.0, 22.0),
    ]
    .into_iter()
    .enumerate()
    {
        let start = particles.len() as u32;
        let center = Vec3::new((group as f32 - 1.0) * 7.0, height, 26.0);
        let velocity = Vec3::new(0., 0., -speed);
        let n = (3.0 / spacing).ceil() as i32;
        for i in -n..=n {
            for j in -n..=n {
                for k in -n..=n {
                    let offset = Vec3::new(i as f32, j as f32, k as f32) * spacing;
                    if offset.length() > 3.0 {
                        continue;
                    }
                    let mut particle = Particle::with_group(
                        center + offset,
                        radius,
                        400.,
                        model,
                        1 + group as u32,
                    );
                    particle.dynamics.velocity = velocity;
                    particles.push(particle);
                }
            }
        }
        probes.push(NexusParticleProbe::at(name, start));
        regions.push(NexusParticleRegion::range(
            name,
            start..particles.len() as u32,
        ));
    }
    let mut app = mpm::app(
        "Snow",
        1,
        NexusMpmSettings {
            particle_capacity: particles.len() as u32,
            cell_width: CELL,
            substeps: 20,
            colors,
            particle_measurements: mpm::measurements(probes, regions),
            ..default()
        },
    );
    mpm::add_initial(&mut app, particles);
    app.add_systems(Startup, setup).run()
}

fn setup(mut scene: mpm::Scene) {
    scene.cuboid(
        Vec3::new(0., -1., 0.),
        Vec3::new(40., 1., 40.),
        NexusMpmBoundary::Separate { friction: 0.7 },
    );
    scene.camera(Vec3::new(38., 31., 48.), Vec3::new(0., 7., 12.));
}
