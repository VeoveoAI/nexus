//! The upstream 3D Dynamic insertion scene, authored through Bevy's fixed schedule.

use crate::common;

use bevy::prelude::*;
use bevy_nexus3d::{
    FrictionModel, NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus,
    NexusRigidBody, NexusVisual,
};

const MAX_ADDED: usize = 50_000;
const BATCH_SIZE: usize = 100;

#[derive(Resource)]
struct Insertion {
    cube: Handle<Mesh>,
    ball: Handle<Mesh>,
    cube_material: Handle<StandardMaterial>,
    ball_material: Handle<StandardMaterial>,
    step: u64,
    added: usize,
}

pub(crate) fn run() -> AppExit {
    common::app(
        "Dynamic insertion",
        NexusPhysicsSettings {
            body_capacity: MAX_ADDED as u32 + 16,
            collision_pair_capacity: 310_000,
            friction_model: FrictionModel::Simplified,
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
    let ball = meshes.add(Sphere::new(1.0).mesh().ico(2).expect("unit sphere"));
    let wall = materials.add(StandardMaterial {
        base_color: Color::srgba(0.6, 0.8, 1.0, 0.3),
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    for (at, half) in [
        (Vec3::new(0.0, -0.5, 0.0), Vec3::new(50.0, 0.5, 50.0)),
        (Vec3::new(50.0, 4.0, 0.0), Vec3::new(0.5, 4.0, 50.0)),
        (Vec3::new(-50.0, 4.0, 0.0), Vec3::new(0.5, 4.0, 50.0)),
        (Vec3::new(0.0, 4.0, 50.0), Vec3::new(50.0, 4.0, 0.5)),
        (Vec3::new(0.0, 4.0, -50.0), Vec3::new(50.0, 4.0, 0.5)),
    ] {
        commands.spawn((
            NexusRigidBody::Fixed,
            NexusCollider {
                local_translation: at,
                ..NexusCollider::cuboid(half)
            },
            NexusVisual(Transform::from_translation(at).with_scale(half * 2.0)),
            Mesh3d(cube.clone()),
            MeshMaterial3d(wall.clone()),
        ));
    }
    common::camera(
        &mut commands,
        Vec3::new(83.0, 68.0, 89.0),
        Vec3::new(0.0, 13.0, 0.0),
        Vec3::Y,
    );
    commands.insert_resource(Insertion {
        cube,
        ball,
        ball_material: materials.add(Color::srgb(0.95, 0.48, 0.19)),
        cube_material: materials.add(Color::srgb(0.12, 0.49, 0.73)),
        step: 0,
        added: 0,
    });
}

fn emit(
    mut commands: Commands,
    mut insertion: ResMut<Insertion>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let emit_now = insertion.step.is_multiple_of(2);
    insertion.step += 1;
    if !emit_now || insertion.added == MAX_ADDED {
        return;
    }
    let begin = insertion.added;
    let end = (begin + BATCH_SIZE).min(MAX_ADDED);
    for index in begin..end {
        let cell = index % 400;
        let x = (cell % 20) as f32 - 9.5;
        let z = (cell / 20) as f32 - 9.5;
        let y = 18.0 + (index / 400) as f32 * 1.3;
        let (collider, mesh, material, scale) = if index.is_multiple_of(3) {
            (
                NexusCollider::ball(0.5),
                &insertion.ball,
                &insertion.ball_material,
                0.5,
            )
        } else {
            (
                NexusCollider::cuboid(Vec3::splat(0.4)),
                &insertion.cube,
                &insertion.cube_material,
                0.8,
            )
        };
        let entity = commands
            .spawn((
                NexusRigidBody::Dynamic,
                collider,
                Transform::from_xyz(x * 1.4, y, z * 1.4).with_scale(Vec3::splat(scale)),
                NexusVisual::default(),
                Mesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
            ))
            .id();
        if inspect.0.len() < 4 {
            inspect.0.push(entity);
        }
    }
    if begin == 0 {
        status
            .observe(&inspect.0)
            .expect("initial insertion selection");
    }
    insertion.added = end;
}
