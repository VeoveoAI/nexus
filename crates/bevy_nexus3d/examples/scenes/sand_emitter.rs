//! The upstream orbiting sand emitter and one-way MPM boundary box.

use crate::common;

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusMpmBoundary, NexusMpmSettings, NexusParticleBatch,
    NexusParticleEmitter, NexusPhysicsSettings, NexusRigidBody, NexusVisual, Particle,
    ParticleModel,
};

const RADIUS: f32 = 0.25;
const BATCH: usize = 1_800;
const CAP: usize = 250_000;

#[derive(Component, Default)]
struct Orbit {
    step: u64,
    seconds: f32,
    emitted: usize,
}

pub(crate) fn run() -> AppExit {
    common::app(
        "Sand emitter",
        NexusPhysicsSettings {
            mpm: Some(NexusMpmSettings {
                particle_capacity: (CAP.div_ceil(BATCH) * BATCH) as u32,
                substeps: 10,
                observe_positions: true,
                colors: vec![Color::srgb(0.91, 0.65, 0.30)],
                ..default()
            }),
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .add_systems(FixedUpdate, emit.in_set(NexusFixedInput))
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let cube = meshes.add(Cuboid::default());
    let wall = materials.add(StandardMaterial {
        base_color: Color::srgba(0.6, 0.8, 1.0, 0.3),
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    for (pos, half) in [
        (Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0)),
        (Vec3::new(0.0, 10.0, -30.0), Vec3::new(30.0, 10.0, 0.5)),
        (Vec3::new(0.0, 10.0, 30.0), Vec3::new(30.0, 10.0, 0.5)),
        (Vec3::new(-30.0, 10.0, 0.0), Vec3::new(0.5, 10.0, 30.0)),
        (Vec3::new(30.0, 10.0, 0.0), Vec3::new(0.5, 10.0, 30.0)),
    ] {
        commands.spawn((
            NexusRigidBody::Fixed,
            NexusCollider::cuboid(half),
            NexusMpmBoundary::Separate { friction: 1.0 },
            Transform::from_translation(pos).with_scale(half * 2.0),
            NexusVisual::default(),
            Mesh3d(cube.clone()),
            MeshMaterial3d(wall.clone()),
        ));
    }
    commands.spawn((NexusParticleEmitter, Orbit::default()));
    common::camera(
        &mut commands,
        Vec3::new(70.0, 52.0, 78.0),
        Vec3::new(0.0, 15.0, 0.0),
        Vec3::Y,
    );
}

fn emit(
    time: Res<Time<Fixed>>,
    mut emitters: Query<(Entity, &mut Orbit), With<NexusParticleEmitter>>,
    mut batches: MessageWriter<NexusParticleBatch>,
) {
    for (emitter, mut orbit) in &mut emitters {
        if orbit.step.is_multiple_of(10) && orbit.emitted < CAP {
            let angle = orbit.seconds * 1.5;
            let center = Vec3::new(10.0 * angle.cos(), 40.0, 10.0 * angle.sin());
            let mut particles = Vec::with_capacity(BATCH);
            let model = ParticleModel::sand(2.0e8, 0.2);
            for i in 0..30 {
                for j in 0..2 {
                    for k in 0..30 {
                        let offset = Vec3::new(i as f32 - 15.0, j as f32 - 1.0, k as f32 - 15.0)
                            * (RADIUS * 2.0);
                        let mut particle = Particle::new(center + offset, RADIUS, 2700.0, model);
                        particle.dynamics.velocity = Vec3::new(0.0, -8.0, 0.0);
                        particles.push(particle);
                    }
                }
            }
            orbit.emitted += particles.len();
            batches.write(NexusParticleBatch { emitter, particles });
        }
        orbit.seconds += time.delta_secs();
        orbit.step += 1;
    }
}
