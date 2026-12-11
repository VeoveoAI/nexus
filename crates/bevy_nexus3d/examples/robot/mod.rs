use bevy::{
    asset::{AssetEvent, AssetLoadFailedEvent, AssetMetaCheck},
    ecs::system::SystemParam,
    prelude::*,
};
use bevy_nexus_shared::navigation::GalleryPlayback;
use bevy_nexus3d::{
    FrictionModel, GenericJoint, JointAxis, NexusCollider, NexusFixedInput, NexusJoint,
    NexusPhysicsSettings, NexusRigidBody, NexusVisual,
    robots::{NexusRobot, NexusRobotMotorTarget, NexusRobotPlugin},
};

use crate::common::{Example, Inspect, app_with_assets, camera, option};

type JointSetup = fn(&str, &mut GenericJoint);

#[derive(Resource)]
pub(crate) struct RobotMotion {
    pub period_seconds: u64,
    pub target: fn(&str, &GenericJoint, u64) -> Option<(JointAxis, f32)>,
}

struct Scene {
    path: &'static str,
    subjects: &'static [&'static str],
    eye: Vec3,
    target: Vec3,
    configure_joint: Option<JointSetup>,
}

#[derive(Resource)]
struct PendingRobot {
    scene: Scene,
    handle: Handle<NexusRobot>,
    interactive: bool,
}

#[derive(SystemParam)]
struct RobotLoading<'w, 's> {
    events: MessageReader<'w, 's, AssetEvent<NexusRobot>>,
    failures: MessageReader<'w, 's, AssetLoadFailedEvent<NexusRobot>>,
    robots: Res<'w, Assets<NexusRobot>>,
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    inspect: ResMut<'w, Inspect>,
    time: ResMut<'w, Time<Virtual>>,
    playback: ResMut<'w, GalleryPlayback>,
    example: ResMut<'w, Example>,
}

pub(crate) fn run(
    name: &'static str,
    path: &'static str,
    subjects: &'static [&'static str],
    eye: Vec3,
    target: Vec3,
    configure_joint: Option<JointSetup>,
    motion: RobotMotion,
) -> AppExit {
    let mut app = app_with_assets(
        name,
        NexusPhysicsSettings {
            body_capacity: 96,
            collider_capacity: Some(192),
            collision_pair_capacity: 4096,
            multibody_contact_capacity: 4096,
            friction_model: FrictionModel::Simplified,
            ..Default::default()
        },
        bevy::asset::AssetPlugin {
            meta_check: AssetMetaCheck::Never,
            ..Default::default()
        },
    );
    app.add_plugins(NexusRobotPlugin);
    let path = option("robot").unwrap_or_else(|| path.to_owned());
    let handle = app.world().resource::<AssetServer>().load(path);
    let world = app.world_mut();
    world.resource_mut::<Time<Virtual>>().pause();
    let mut playback = world.resource_mut::<GalleryPlayback>();
    let interactive = std::mem::replace(&mut playback.interactive, false);
    world.resource_mut::<Example>().asset_loading = true;
    world.insert_resource(PendingRobot {
        scene: Scene {
            path: name,
            subjects,
            eye,
            target,
            configure_joint,
        },
        handle,
        interactive,
    });
    app.add_systems(
        PreUpdate,
        load_robot.run_if(bevy::ecs::schedule::common_conditions::resource_exists::<PendingRobot>),
    );
    app.insert_resource(motion)
        .add_systems(FixedUpdate, drive_motors.in_set(NexusFixedInput));
    app.run()
}

fn drive_motors(
    time: Res<Time<Fixed>>,
    motion: Res<RobotMotion>,
    mut last_phase: Local<u64>,
    joints: Query<(Entity, &Name, &NexusJoint)>,
    mut targets: MessageWriter<NexusRobotMotorTarget>,
) {
    let phase = time.elapsed().as_secs() / motion.period_seconds;
    if phase == *last_phase {
        return;
    }
    *last_phase = phase;
    for (joint, name, description) in &joints {
        let Some((axis, mut position)) = (motion.target)(name.as_str(), &description.data, phase)
        else {
            continue;
        };
        if let Some(limits) = description.data.limits(axis) {
            position = position.clamp(limits.min, limits.max);
        }
        targets.write(NexusRobotMotorTarget {
            joint,
            axis,
            position,
        });
    }
}

fn load_robot(mut commands: Commands, pending: Res<PendingRobot>, mut loading: RobotLoading) {
    let id = pending.handle.id();
    let error = loading
        .failures
        .read()
        .find(|event| event.id == id)
        .map(|event| format!("{}: {}: {}", pending.scene.path, event.path, event.error));
    if let Some(error) = error {
        error!("{error}");
        loading.example.error = Some(error);
        loading.example.asset_loading = false;
        commands.remove_resource::<PendingRobot>();
        return;
    }
    if !loading
        .events
        .read()
        .any(|event| event.is_loaded_with_dependencies(id))
    {
        return;
    }
    let Some(robot) = loading.robots.get(&pending.handle) else {
        loading.example.error = Some("loaded robot asset is missing".into());
        loading.example.asset_loading = false;
        commands.remove_resource::<PendingRobot>();
        return;
    };

    let material = loading.materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.48,
        metallic: 0.15,
        ..Default::default()
    });
    let entities = match pending.scene.configure_joint {
        Some(configure) => robot.spawn_with_joints(&mut commands, material, configure),
        None => robot.spawn(&mut commands, material),
    };
    for &name in pending.scene.subjects {
        if let Some((_, entity)) = entities.iter().find(|(actual, _)| actual == name) {
            loading.inspect.name(*entity, name);
        }
    }
    commands.spawn((
        Name::new("Floor"),
        NexusRigidBody::Fixed,
        NexusCollider::cuboid(Vec3::new(4.0, 0.05, 4.0)),
        Transform::from_xyz(0.0, -0.05, 0.0),
        Mesh3d(loading.meshes.add(Cuboid::new(8.0, 0.1, 8.0))),
        MeshMaterial3d(loading.materials.add(Color::srgb(0.22, 0.26, 0.31))),
        NexusVisual::default(),
    ));
    camera(
        &mut commands,
        pending.scene.eye,
        pending.scene.target,
        Vec3::Y,
    );

    loading.playback.interactive = pending.interactive;
    loading.time.unpause();
    loading.example.asset_loading = false;
    commands.remove_resource::<PendingRobot>();
}
