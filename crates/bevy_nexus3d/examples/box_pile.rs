//! The seeded upstream 4,000-box pile, with standard Bevy meshes and materials.

mod common;

use bevy::prelude::*;
use bevy_nexus3d::{
    CoefficientCombineRule, FrictionModel, Group, InteractionGroups, InteractionTestMode,
    NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual,
};

fn main() -> AppExit {
    common::app(
        "Box pile (4,000)",
        NexusPhysicsSettings {
            body_capacity: 4_001,
            collision_pair_capacity: 130_000,
            friction_model: FrictionModel::Coulomb,
            observe_body_bounds: true,
            gravity: Vec3::new(0.0, 0.0, -10.0),
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .add_systems(FixedUpdate, match_upstream_friction.in_set(NexusFixedInput))
    .run()
}

fn match_upstream_friction(mut tick: Local<u64>, mut settings: ResMut<NexusPhysicsSettings>) {
    *tick += 1;
    if *tick == 2 {
        // The upstream viewer switches friction during sync after its first step.
        settings.friction_model = FrictionModel::Simplified;
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let cube = meshes.add(Cuboid::default());
    let ground = materials.add(Color::srgb(0.17, 0.22, 0.28));
    let colors = [
        Color::srgb(0.24, 0.57, 0.78),
        Color::srgb(0.18, 0.63, 0.61),
        Color::srgb(0.34, 0.39, 0.73),
    ]
    .map(|color| materials.add(color));
    let groups = InteractionGroups::new(Group::GROUP_32, Group::ALL, InteractionTestMode::And);
    let collider = |half_extents, density| NexusCollider {
        density,
        friction: 0.5_f32.sqrt(),
        friction_combine_rule: CoefficientCombineRule::Multiply,
        collision_groups: groups,
        ..NexusCollider::cuboid(half_extents)
    };
    commands.spawn((
        NexusRigidBody::Fixed,
        collider(Vec3::new(100.0, 100.0, 0.5), 0.0),
        NexusVisual::default(),
        Transform::from_scale(Vec3::new(200.0, 200.0, 1.0)),
        Mesh3d(cube.clone()),
        MeshMaterial3d(ground),
    ));
    let mut random = Seeded(12_345);
    for z in 0..10 {
        for x in 0..20 {
            for y in 0..20 {
                let size = Vec3::new(
                    0.5 + random.next() * 0.7,
                    0.5 + random.next() * 0.7,
                    0.5 + random.next() * 0.7,
                );
                let rotation = Quat::from_xyzw(
                    random.next() - 0.5,
                    random.next() - 0.5,
                    random.next() - 0.5,
                    random.next() - 0.5,
                )
                .normalize();
                let entity = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        collider(size * 0.5, 1.0),
                        NexusVisual::default(),
                        Transform::from_xyz(
                            (x as f32 - 10.0) * 1.6,
                            (y as f32 - 10.0) * 1.6,
                            2.0 + z as f32 * 1.6,
                        )
                        .with_rotation(rotation)
                        .with_scale(size),
                        Mesh3d(cube.clone()),
                        MeshMaterial3d(colors[(x + y + z) % colors.len()].clone()),
                    ))
                    .id();
                if x == 10 && y == 10 && z % 3 == 0 {
                    inspect.0.push(entity);
                }
            }
        }
    }
    status
        .observe(&inspect.0)
        .expect("box pile sample selection");
    common::camera(
        &mut commands,
        Vec3::new(33.0, -33.0, 27.0),
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::Z,
    );
}

struct Seeded(u32);

impl Seeded {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (self.0 as f64 / 4_294_967_296.0) as f32
    }
}
