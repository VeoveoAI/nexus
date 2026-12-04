#![allow(dead_code)] // Standalone examples use different parts of the shared scene setup.

use bevy::{
    asset::RenderAssetUsages,
    ecs::system::SystemParam,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_nexus3d::{
    NexusCollider, NexusCollisionGeometry, NexusFixedInput, NexusInitialVelocity, NexusMpmBoundary,
    NexusMpmSettings, NexusParticleBatch, NexusParticleEmitter, NexusParticleMeasurements,
    NexusParticleProbe, NexusParticleRegion, NexusPhysicsSettings, NexusRigidBody, NexusVisual,
    Particle,
};
use nexus_rbd3d::{
    math::Vector,
    parry::shape::{SharedShape, TriMeshFlags},
};

use crate::common;

pub fn app(name: &'static str, bodies: u32, settings: NexusMpmSettings) -> App {
    common::app(
        name,
        NexusPhysicsSettings {
            body_capacity: bodies,
            mpm: Some(settings),
            ..default()
        },
    )
}

pub fn measurements(
    positions: Vec<NexusParticleProbe>,
    regions: Vec<NexusParticleRegion>,
) -> Option<NexusParticleMeasurements> {
    measurements_enabled().then_some(NexusParticleMeasurements { positions, regions })
}

pub fn measurements_enabled() -> bool {
    common::option("probe-ticks").is_some()
        && common::option("particle-measurements").as_deref() != Some("off")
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

pub const SEPARATE: NexusMpmBoundary = NexusMpmBoundary::Separate { friction: 1.0 };

#[derive(SystemParam)]
pub struct Scene<'w, 's> {
    pub commands: Commands<'w, 's>,
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    inspect: ResMut<'w, common::Inspect>,
}

impl Scene<'_, '_> {
    pub fn name(&mut self, entity: Entity, name: &'static str) {
        self.inspect.name(entity, name);
    }

    pub fn camera(&mut self, position: Vec3, target: Vec3) {
        common::camera(&mut self.commands, position, target, Vec3::Y);
    }

    pub fn cuboid(&mut self, position: Vec3, half: Vec3, mode: NexusMpmBoundary) -> Entity {
        self.cuboid_surface(position, half, mode, false)
    }

    pub fn basin(&mut self, walls: &[(Vec3, Vec3)], mode: NexusMpmBoundary) {
        for (index, &(position, half)) in walls.iter().enumerate() {
            self.cuboid_surface(position, half, mode, index != 0);
        }
    }

    fn cuboid_surface(
        &mut self,
        position: Vec3,
        half: Vec3,
        mode: NexusMpmBoundary,
        translucent: bool,
    ) -> Entity {
        self.boundary(
            NexusCollider::cuboid(half),
            Mesh::from(Cuboid::from_size(half * 2.0)),
            Transform::from_translation(position),
            mode,
            None,
            translucent,
        )
    }

    pub fn rotor(&mut self, pose: Transform, half: Vec3, angular: Vec3) -> Entity {
        self.boundary(
            NexusCollider::cuboid(half),
            Mesh::from(Cuboid::from_size(half * 2.0)),
            pose,
            SEPARATE,
            Some(angular),
            false,
        )
    }

    pub fn surface(
        &mut self,
        vertices: Vec<Vector>,
        indices: Vec<[u32; 3]>,
        mode: NexusMpmBoundary,
    ) {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vertices
                .iter()
                .map(|point| point.to_array())
                .collect::<Vec<_>>(),
        )
        .with_inserted_indices(Indices::U32(indices.iter().flatten().copied().collect()));
        mesh.compute_smooth_normals();
        let shape = SharedShape::trimesh_with_flags(vertices, indices, TriMeshFlags::ORIENTED)
            .expect("authored oriented surface");
        let collider = NexusCollider::shared(
            NexusCollisionGeometry::try_from(shape).expect("prepared MPM surface"),
        );
        self.boundary(collider, mesh, Transform::IDENTITY, mode, None, false);
    }

    fn boundary(
        &mut self,
        collider: NexusCollider,
        mesh: Mesh,
        pose: Transform,
        mode: NexusMpmBoundary,
        angular: Option<Vec3>,
        translucent: bool,
    ) -> Entity {
        let (color, alpha_mode) = if angular.is_some() {
            (Color::srgb(0.91, 0.53, 0.21), AlphaMode::Opaque)
        } else if translucent {
            (Color::srgba(0.44, 0.67, 0.81, 0.18), AlphaMode::Blend)
        } else {
            (Color::srgb(0.31, 0.41, 0.49), AlphaMode::Opaque)
        };
        let material = self.materials.add(StandardMaterial {
            base_color: color,
            alpha_mode,
            cull_mode: None,
            ..default()
        });
        let kind = if angular.is_some() {
            NexusRigidBody::KinematicVelocity
        } else {
            NexusRigidBody::Fixed
        };
        self.commands
            .spawn((
                kind,
                collider,
                mode,
                pose,
                NexusVisual::default(),
                NexusInitialVelocity {
                    angular: angular.unwrap_or_default(),
                    ..default()
                },
                Mesh3d(self.meshes.add(mesh)),
                MeshMaterial3d(material),
            ))
            .id()
    }
}
