//! The upstream 80,000-particle dam break with the initial row palette.

use crate::common;

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusFixedInput, NexusMpmBoundary, NexusMpmSettings, NexusParticleBatch,
    NexusParticleEmitter, NexusPhysicsSettings, NexusRigidBody, NexusVisual, Particle,
    ParticleModel, SurgeHistogram,
};

const CELL_WIDTH: f32 = 0.2;
const RADIUS: f32 = CELL_WIDTH / 4.0;
const WIDTH: usize = 320;
const HEIGHT: usize = 250;

#[derive(Component)]
struct InitialWater(Option<Vec<Particle>>);

pub(crate) fn run() -> AppExit {
    let colors = (0..HEIGHT)
        .map(|row| {
            let t = row as f32 / HEIGHT as f32;
            Color::linear_rgb(0.1 + 0.35 * t, 0.45 + 0.35 * t, 0.85 + 0.15 * t)
        })
        .collect();
    common::app(
        "Dam break",
        NexusPhysicsSettings {
            body_capacity: 5,
            mpm: Some(NexusMpmSettings {
                particle_capacity: (WIDTH * HEIGHT) as u32,
                grid_capacity: 32_768,
                cell_width: CELL_WIDTH,
                substeps: 25,
                colors,
                particle_measurements: None,
                surge_histogram: Some(SurgeHistogram {
                    minimum_x: -40.0,
                    bin_width: 0.05,
                    bins: 1600,
                }),
            }),
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .add_systems(FixedUpdate, release_water.in_set(NexusFixedInput))
    .run()
}

fn setup(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>) {
    let rectangle = meshes.add(Rectangle::new(1.0, 1.0));
    for (position, half) in [
        (Vec2::new(0.0, -1.0), Vec2::new(31.0, 1.0)),
        (Vec2::new(0.0, 27.0), Vec2::new(31.0, 1.0)),
        (Vec2::new(-31.0, 13.0), Vec2::new(1.0, 14.0)),
        (Vec2::new(31.0, 13.0), Vec2::new(1.0, 14.0)),
        (Vec2::new(8.0, 2.0), Vec2::new(1.5, 2.0)),
    ] {
        commands.spawn((
            NexusRigidBody::Fixed,
            NexusCollider::rectangle(half),
            NexusMpmBoundary::Separate { friction: 0.0 },
            NexusVisual(LinearRgba::new(0.23, 0.30, 0.37, 1.0)),
            Mesh2d(rectangle.clone()),
            Transform::from_translation(position.extend(0.0)).with_scale((half * 2.0).extend(1.0)),
        ));
    }
    let density = 1000.0;
    let model = ParticleModel::water_for_depth(density, 9.81, 22.0, 0.01);
    let spacing = RADIUS * 2.0;
    let mut water = Vec::with_capacity(WIDTH * HEIGHT);
    for x in 0..WIDTH {
        for row in 0..HEIGHT {
            let position = Vec2::new(
                -29.5 + (x as f32 + 0.5) * spacing,
                0.5 + (row as f32 + 0.5) * spacing,
            );
            water.push(Particle::with_group(
                position, RADIUS, density, model, row as u32,
            ));
        }
    }
    commands.spawn((NexusParticleEmitter, InitialWater(Some(water))));
    common::camera(&mut commands, Vec2::new(0.0, 13.0), 46.0);
}

fn release_water(
    mut water: Query<(Entity, &mut InitialWater)>,
    mut batches: MessageWriter<NexusParticleBatch>,
) {
    for (emitter, mut water) in &mut water {
        if let Some(particles) = water.0.take() {
            batches.write(NexusParticleBatch { emitter, particles });
        }
    }
}
