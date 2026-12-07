//! Bevy authoring for the renderer-independent Dimforge stress recipes.

use bevy::prelude::*;
use bevy_nexus2d::{
    CoefficientCombineRule, NexusCollider, NexusFixedJoint, NexusInitialVelocity,
    NexusPhysicsSettings, NexusRigidBody, NexusVisual,
};

use crate::common;

#[allow(dead_code)] // This target includes the authoring shared with the direct viewer.
#[path = "../../../examples2d/stress_scenes/recipe.rs"]
pub(crate) mod builder;
#[allow(dead_code)] // The independently runnable 4k route uses one of the two sizes.
#[path = "../../../examples2d/stress_scenes/wrecking_ball.rs"]
pub(crate) mod wrecking_ball;

#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples2d/stress_scenes/box_rain.rs"]
pub(crate) mod box_rain;
#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples2d/stress_scenes/joint_lattice.rs"]
pub(crate) mod joint_lattice;
#[allow(dead_code)] // Standalone binaries share one recipe module list.
#[path = "../../../examples2d/stress_scenes/pyramid.rs"]
pub(crate) mod pyramid;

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
    common::app(
        title,
        NexusPhysicsSettings {
            body_capacity: scene.bodies.len() as u32,
            joint_capacity: scene.joints.len() as u32,
            collision_pair_capacity: pair_capacity,
            solver_colors: 63,
            solver_coloring_round_floor: Some(rounds),
            gravity: Vec2::new(builder::GRAVITY[0], builder::GRAVITY[1]),
            ..default()
        },
    )
    .insert_resource(StartupScene {
        scene: Some(scene),
        samples,
    })
    .add_systems(Startup, setup)
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut startup: ResMut<StartupScene>,
    mut inspect: ResMut<common::Inspect>,
) {
    let scene = startup.scene.take().expect("stress scene authored once");
    let groups = builder::collision_groups(&scene);
    let mesh = meshes.add(Rectangle::new(1.0, 1.0));
    let mut bodies = Vec::with_capacity(scene.bodies.len());
    for (index, (body, collision_groups)) in scene.bodies.into_iter().zip(groups).enumerate() {
        let (kind, color) = if body.density == 0.0 {
            (NexusRigidBody::Fixed, Color::srgb(0.24, 0.32, 0.42))
        } else if body.density > 1.0 {
            (NexusRigidBody::Dynamic, Color::srgb(0.95, 0.66, 0.28))
        } else {
            let offset = (index % 7) as f32 * 0.018;
            (
                NexusRigidBody::Dynamic,
                Color::srgb(0.24 + offset, 0.59 + offset, 0.76 + offset),
            )
        };
        let size = Vec2::from_array(body.size.to_array());
        let position = Vec2::from_array(body.position.to_array());
        bodies.push(
            commands
                .spawn((
                    kind,
                    NexusCollider {
                        density: body.density,
                        friction: body.friction.sqrt(),
                        friction_combine_rule: CoefficientCombineRule::Multiply,
                        collision_groups,
                        ..NexusCollider::rectangle(size * 0.5)
                    },
                    NexusInitialVelocity {
                        linear: Vec2::from_array(body.linvel.to_array()),
                        angular: body.angvel,
                    },
                    NexusVisual(color.to_linear()),
                    Mesh2d(mesh.clone()),
                    Transform::from_translation(position.extend(0.0))
                        .with_rotation(Quat::from_rotation_z(body.angle))
                        .with_scale(size.extend(1.0)),
                ))
                .id(),
        );
    }
    for joint in scene.joints {
        commands.spawn(NexusFixedJoint {
            first: bodies[joint.a],
            second: bodies[joint.b],
            anchor_first: Vec2::from_array(joint.ra.to_array()),
            anchor_second: Vec2::from_array(joint.rb.to_array()),
        });
    }
    inspect
        .0
        .extend(startup.samples.map(|(name, index)| (name, bodies[index])));
    common::camera(
        &mut commands,
        Vec2::from_array(scene.camera.center.to_array()),
        780.0 / scene.camera.zoom,
    );
}
