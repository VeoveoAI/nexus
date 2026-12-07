//! Bevy authoring for the renderer-independent Dimforge stress recipes.

use std::collections::HashMap;

use bevy::prelude::*;
use bevy_nexus3d::{
    CoefficientCombineRule, FrictionModel, NexusCollider, NexusFixedInput, NexusInitialVelocity,
    NexusJoint, NexusJointKind, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual, SphericalJointBuilder,
};

use crate::common as gallery;

#[allow(dead_code)] // This target includes the authoring shared with the direct viewer.
#[path = "../../../examples3d/stress_scenes/recipe.rs"]
pub(crate) mod builder;
#[allow(dead_code)]
#[path = "../../../examples3d/stress_scenes/common.rs"]
mod common;
#[path = "../../../examples3d/stress_scenes/ragdolls_on_cloth.rs"]
pub(crate) mod ragdolls_on_cloth;

#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples3d/stress_scenes/box_columns.rs"]
pub(crate) mod box_columns;
#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples3d/stress_scenes/box_pile.rs"]
pub(crate) mod box_pile;
#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples3d/stress_scenes/brick_ring.rs"]
pub(crate) mod brick_ring;
#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples3d/stress_scenes/brick_walls.rs"]
pub(crate) mod brick_walls;
#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples3d/stress_scenes/jointed_drop.rs"]
pub(crate) mod jointed_drop;

#[derive(Resource)]
struct StartupScene {
    scene: Option<builder::Scene>,
    samples: [(&'static str, usize); 4],
}

pub(crate) fn run(
    title: &'static str,
    scene: builder::Scene,
    samples: [(&'static str, usize); 4],
    pair_capacity: u32,
    rounds: u32,
) -> AppExit {
    gallery::app(
        title,
        NexusPhysicsSettings {
            body_capacity: scene.bodies.len() as u32,
            collision_pair_capacity: pair_capacity,
            solver_colors: 63,
            solver_coloring_round_floor: Some(rounds),
            gravity: Vec3::from_array(builder::GRAVITY),
            friction_model: FrictionModel::Coulomb,
            observe_body_bounds: true,
            audit_unsolved_contacts: true,
            ..default()
        },
    )
    .insert_resource(StartupScene {
        scene: Some(scene),
        samples,
    })
    .add_systems(Startup, setup)
    .add_systems(
        FixedUpdate,
        gallery::apply_stress_viewer_friction.in_set(NexusFixedInput),
    )
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut startup: ResMut<StartupScene>,
    mut inspect: ResMut<gallery::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let scene = startup.scene.take().expect("stress scene authored once");
    let groups = builder::collision_groups(&scene);
    let cube = meshes.add(Cuboid::default());
    let sphere = meshes.add(Sphere::new(1.0));
    let mut colors = HashMap::new();
    let mut bodies = Vec::with_capacity(scene.bodies.len());
    for (index, (body, collision_groups)) in scene.bodies.into_iter().zip(groups).enumerate() {
        let kind = if body.density == 0.0 {
            NexusRigidBody::Fixed
        } else {
            NexusRigidBody::Dynamic
        };
        let (mesh, scale, shape) = if let Some(radius) = body.radius {
            (
                sphere.clone(),
                Vec3::splat(radius),
                NexusCollider::ball(radius),
            )
        } else {
            let size = Vec3::from_array(body.size.to_array());
            (cube.clone(), size, NexusCollider::cuboid(size * 0.5))
        };
        let rgba = body.color.map(|color| color.to_array()).unwrap_or_else(|| {
            if index == 0 {
                [0.23, 0.31, 0.39, 1.0]
            } else {
                builder::rgb_color([0x4fa6ce, 0x8273b8, 0xda9f6d][index % 3]).to_array()
            }
        });
        let material = colors
            .entry(rgba.map(f32::to_bits))
            .or_insert_with(|| materials.add(Color::srgba(rgba[0], rgba[1], rgba[2], rgba[3])));
        bodies.push(
            commands
                .spawn((
                    kind,
                    NexusCollider {
                        density: body.density,
                        friction: body.friction.sqrt(),
                        friction_combine_rule: CoefficientCombineRule::Multiply,
                        collision_groups,
                        ..shape
                    },
                    NexusInitialVelocity {
                        linear: Vec3::from_array(body.linvel.to_array()),
                        angular: Vec3::from_array(body.angvel.to_array()),
                    },
                    NexusVisual::default(),
                    Mesh3d(mesh),
                    MeshMaterial3d(material.clone()),
                    Transform::from_translation(Vec3::from_array(body.position.to_array()))
                        .with_rotation(Quat::from_array(body.rotation.to_array()))
                        .with_scale(scale),
                ))
                .id(),
        );
    }
    for joint in scene.joints {
        commands.spawn(NexusJoint {
            parent: bodies[joint.a],
            child: bodies[joint.b],
            kind: NexusJointKind::Impulse,
            data: SphericalJointBuilder::new()
                .local_anchor1(joint.ra)
                .local_anchor2(joint.rb)
                .into(),
        });
    }
    let selected = startup.samples.map(|(name, ordinal)| {
        let entity = bodies[ordinal];
        inspect.name(entity, name);
        entity
    });
    status.observe(&selected).expect("stress sample selection");
    gallery::camera(
        &mut commands,
        Vec3::from_array(scene.camera.eye().to_array()),
        Vec3::from_array(scene.camera.target.to_array()),
        Vec3::Z,
    );
}
