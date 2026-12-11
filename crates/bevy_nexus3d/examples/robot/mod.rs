use bevy::{
    asset::{AssetMetaCheck, AssetTrackingSystems, LoadState, RecursiveDependencyLoadState},
    ecs::system::SystemParam,
    prelude::*,
    world_serialization::WorldAsset,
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
    subjects: &'static [&'static str],
    eye: Vec3,
    target: Vec3,
    configure_joint: Option<JointSetup>,
}

#[derive(Resource)]
struct PendingRobot {
    scene: Scene,
    path: String,
    handle: Option<Handle<NexusRobot>>,
    interactive: bool,
}

#[derive(SystemParam)]
struct RobotLoading<'w> {
    server: Res<'w, AssetServer>,
    robots: Res<'w, Assets<NexusRobot>>,
    scenes: Res<'w, Assets<WorldAsset>>,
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
    let world = app.world_mut();
    world.resource_mut::<Time<Virtual>>().pause();
    let mut playback = world.resource_mut::<GalleryPlayback>();
    let interactive = std::mem::replace(&mut playback.interactive, false);
    world.resource_mut::<Example>().asset_loading = true;
    world.insert_resource(PendingRobot {
        scene: Scene {
            subjects,
            eye,
            target,
            configure_joint,
        },
        path,
        handle: None,
        interactive,
    });
    app.add_systems(Startup, request_robot).add_systems(
        PreUpdate,
        load_robot
            .after(AssetTrackingSystems)
            .run_if(bevy::ecs::schedule::common_conditions::resource_exists::<PendingRobot>),
    );
    app.insert_resource(motion)
        .add_systems(FixedUpdate, drive_motors.in_set(NexusFixedInput));
    app.run()
}

fn request_robot(
    mut commands: Commands,
    server: Res<AssetServer>,
    mut pending: ResMut<PendingRobot>,
) {
    pending.handle = Some(server.load(pending.path.clone()));
    camera(
        &mut commands,
        pending.scene.eye,
        pending.scene.target,
        Vec3::Y,
    );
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
    let Some(handle) = pending.handle.as_ref() else {
        return;
    };
    let robot = match loading.server.get_load_states(handle.id()) {
        Some((LoadState::Failed(error), _, _)) => Err(format!("{}: {error}", pending.path)),
        Some((_, _, RecursiveDependencyLoadState::Failed(error))) => {
            let detail = loading
                .robots
                .get(handle)
                .and_then(|robot| robot.visual_load_error(&loading.server))
                .unwrap_or_else(|| error.to_string());
            Err(format!("{}: {detail}", pending.path))
        }
        Some((LoadState::Loaded, _, RecursiveDependencyLoadState::Loaded)) => loading
            .robots
            .get(handle)
            .ok_or_else(|| format!("loaded robot asset {} is missing", pending.path)),
        _ => return,
    };
    loading.example.asset_loading = false;
    commands.remove_resource::<PendingRobot>();
    let robot = match robot {
        Ok(robot) => robot,
        Err(error) => {
            error!("{error}");
            loading.example.error = Some(error);
            return;
        }
    };

    let entities = match pending.scene.configure_joint {
        Some(configure) => robot.spawn_with_joints(&mut commands, &loading.scenes, configure),
        None => robot.spawn(&mut commands, &loading.scenes),
    };
    let entities = match entities {
        Ok(entities) => entities,
        Err(error) => {
            error!("{error}");
            loading.example.error = Some(error);
            return;
        }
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
    loading.playback.interactive = pending.interactive;
    loading.time.unpause();
}
