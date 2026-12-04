#![allow(dead_code)] // Standalone examples use different parts of the shared scene setup.

use bevy::{ecs::system::SystemParam, prelude::*};
use bevy_nexus2d::{
    NexusCollider, NexusCollisionGeometry, NexusFixedInput, NexusInitialVelocity, NexusMpmBoundary,
    NexusMpmSettings, NexusParticleBatch, NexusParticleEmitter, NexusParticleMeasurements,
    NexusParticleProbe, NexusParticleRegion, NexusPhysicsSettings, NexusRigidBody, NexusVisual,
    Particle,
};

use crate::common;

pub fn app(name: &'static str, bodies: u32, gravity: Vec2, settings: NexusMpmSettings) -> App {
    common::app(
        name,
        NexusPhysicsSettings {
            body_capacity: bodies,
            gravity,
            mpm: Some(settings),
            ..default()
        },
    )
}

pub fn measurements(
    positions: Vec<NexusParticleProbe>,
    regions: Vec<NexusParticleRegion>,
) -> Option<NexusParticleMeasurements> {
    let requested = common::option("probe-ticks").is_some()
        && common::option("particle-measurements").as_deref() != Some("off");
    requested.then_some(NexusParticleMeasurements { positions, regions })
}

pub fn add_initial(app: &mut App, particles: Vec<Particle>) {
    app.world_mut()
        .spawn((NexusParticleEmitter, Initial(Some(particles))));
    app.add_systems(FixedUpdate, emit_initial.in_set(NexusFixedInput));
}

#[derive(Component)]
pub struct Initial(Option<Vec<Particle>>);

pub fn emit_initial(
    mut commands: Commands,
    mut initial: Query<(Entity, &mut Initial)>,
    mut batches: MessageWriter<NexusParticleBatch>,
) {
    for (emitter, mut initial) in &mut initial {
        if let Some(particles) = initial.0.take() {
            batches.write(NexusParticleBatch { emitter, particles });
            commands.entity(emitter).remove::<Initial>();
        }
    }
}

pub const GRAVITY: Vec2 = Vec2::new(0.0, -9.81);
pub const SEPARATE: NexusMpmBoundary = NexusMpmBoundary::Separate { friction: 1.0 };

#[derive(SystemParam)]
pub struct Scene<'w, 's> {
    pub commands: Commands<'w, 's>,
    meshes: ResMut<'w, Assets<Mesh>>,
    inspect: ResMut<'w, common::Inspect>,
}

impl Scene<'_, '_> {
    pub fn name(&mut self, entity: Entity, name: &'static str) {
        self.inspect.0.push((name, entity));
    }

    pub fn camera(&mut self, center: Vec2, height: f32) {
        common::camera(&mut self.commands, center, height);
    }

    pub fn rectangle(
        &mut self,
        position: Vec2,
        half: Vec2,
        angle: f32,
        mode: NexusMpmBoundary,
    ) -> Entity {
        self.boundary(
            NexusCollider::rectangle(half),
            Mesh::from(Rectangle::new(half.x * 2.0, half.y * 2.0)),
            pose(position, angle),
            mode,
            None,
        )
    }

    pub fn rotor(
        &mut self,
        collider: NexusCollider,
        mesh: Mesh,
        position: Vec2,
        angular: f32,
    ) -> Entity {
        self.boundary(collider, mesh, pose(position, 0.0), SEPARATE, Some(angular))
    }

    pub fn polyline(&mut self, points: Vec<Vec2>, mode: NexusMpmBoundary) {
        // The authored points are both the visible cutter centerline and its collider.
        let mesh = bevy::mesh::Mesh::new(
            bevy::mesh::PrimitiveTopology::LineStrip,
            bevy::asset::RenderAssetUsages::default(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            points
                .iter()
                .map(|point| [point.x, point.y, 0.])
                .collect::<Vec<_>>(),
        );
        let collider = NexusCollider::shared(
            NexusCollisionGeometry::polyline(points, None).expect("valid MPM polyline"),
        );
        self.boundary(collider, mesh, Transform::IDENTITY, mode, None);
    }

    fn boundary(
        &mut self,
        collider: NexusCollider,
        mesh: Mesh,
        transform: Transform,
        mode: NexusMpmBoundary,
        angular: Option<f32>,
    ) -> Entity {
        let kind = if angular.is_some() {
            NexusRigidBody::KinematicVelocity
        } else {
            NexusRigidBody::Fixed
        };
        let color = if angular.is_some() {
            Color::srgb(0.91, 0.56, 0.27)
        } else {
            Color::srgb(0.43, 0.62, 0.73)
        };
        self.commands
            .spawn((
                kind,
                collider,
                mode,
                transform,
                NexusInitialVelocity {
                    angular: angular.unwrap_or_default(),
                    ..default()
                },
                Mesh2d(self.meshes.add(mesh)),
                NexusVisual(color.to_linear()),
            ))
            .id()
    }
}

fn pose(position: Vec2, angle: f32) -> Transform {
    Transform::from_translation(position.extend(0.0)).with_rotation(Quat::from_rotation_z(angle))
}
