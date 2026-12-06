//! Shared bin and layer authoring for the four upstream 3D drop scenes.

use bevy::prelude::*;
use bevy_nexus3d::{
    NexusCollider, NexusFixedInput, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody,
    NexusVisual,
};

use crate::common;

#[derive(Clone, Copy, Resource)]
pub(crate) struct Bin {
    pub width: isize,
    pub layers: isize,
    pub half_width: f32,
    pub wall_height: f32,
    pub walls_first: bool,
    pub settings: fn() -> NexusPhysicsSettings,
    pub shapes: fn(&mut Assets<Mesh>, &mut Assets<StandardMaterial>) -> Vec<BodyShape>,
    pub spawn: fn(isize, isize, isize) -> Option<(Vec3, usize)>,
    pub probes: [(isize, isize, isize, &'static str); 4],
}

pub(crate) struct BodyShape {
    pub collider: NexusCollider,
    pub mesh: Handle<Mesh>,
    pub material: Handle<StandardMaterial>,
}

impl BodyShape {
    pub fn new(
        collider: NexusCollider,
        mesh: Handle<Mesh>,
        material: Handle<StandardMaterial>,
    ) -> Self {
        Self {
            collider,
            mesh,
            material,
        }
    }

    #[allow(dead_code)] // Standalone binaries instantiate different palettes.
    pub fn sphere(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        Self::new(
            NexusCollider::ball(0.5),
            meshes.add(Sphere::new(0.5).mesh().ico(1).expect("sphere mesh")),
            materials.add(Color::srgb(0.31, 0.75, 0.88)),
        )
    }

    #[allow(dead_code)]
    pub fn cube(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Self {
        Self::new(
            NexusCollider::cuboid(Vec3::splat(0.5)),
            meshes.add(Cuboid::default()),
            materials.add(Color::srgb(0.86, 0.61, 0.37)),
        )
    }
}

pub(crate) fn run(title: &'static str, bin: Bin) -> AppExit {
    common::app(title, (bin.settings)())
        .insert_resource(bin)
        .add_systems(Startup, setup)
        .add_systems(
            FixedUpdate,
            common::match_upstream_friction.in_set(NexusFixedInput),
        )
        .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
    bin: Res<Bin>,
) {
    let shapes = (bin.shapes)(&mut meshes, &mut materials);
    let walls = walls(&bin, &mut meshes, &mut materials);
    let spawn_walls = |commands: &mut Commands| {
        for (translation, wall) in &walls {
            commands.spawn((
                NexusRigidBody::Fixed,
                wall.collider.clone(),
                NexusVisual(Transform::from_translation(*translation)),
                Mesh3d(wall.mesh.clone()),
                MeshMaterial3d(wall.material.clone()),
            ));
        }
    };
    if bin.walls_first {
        spawn_walls(&mut commands);
    }

    let half = bin.width / 2;
    let mut selected = [Entity::PLACEHOLDER; 4];
    for j in 0..bin.layers {
        for i in -half..half {
            for k in -half..half {
                let Some((position, index)) = (bin.spawn)(j, i, k) else {
                    continue;
                };
                let shape = &shapes[index];
                let entity = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        shape.collider.clone(),
                        Transform::from_translation(position),
                        NexusVisual::default(),
                        Mesh3d(shape.mesh.clone()),
                        MeshMaterial3d(shape.material.clone()),
                    ))
                    .id();
                if let Some(index) = bin
                    .probes
                    .iter()
                    .position(|&(layer, x, z, _)| (j, i, k) == (layer, x, z))
                {
                    selected[index] = entity;
                }
            }
        }
    }

    if !bin.walls_first {
        spawn_walls(&mut commands);
    }
    for ((_, _, _, name), entity) in bin.probes.into_iter().zip(selected) {
        inspect.name(entity, name);
    }
    status.observe(&selected).expect("spatial drop-bin samples");
    common::camera(
        &mut commands,
        Vec3::new(121.0, 121.0, 136.0),
        Vec3::new(0.0, 31.0, 0.0),
        Vec3::Y,
    );
}

fn walls(
    bin: &Bin,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) -> [(Vec3, BodyShape); 5] {
    let half_width = bin.half_width;
    let height = bin.wall_height;
    let floor = materials.add(Color::srgb(0.26, 0.37, 0.47));
    let walls = materials.add(StandardMaterial {
        base_color: Color::srgba(0.61, 0.78, 0.91, 0.32),
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    [
        (
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::new(half_width, 0.5, half_width),
            floor,
        ),
        (
            Vec3::new(half_width, height, 0.0),
            Vec3::new(0.5, height, half_width),
            walls.clone(),
        ),
        (
            Vec3::new(-half_width, height, 0.0),
            Vec3::new(0.5, height, half_width),
            walls.clone(),
        ),
        (
            Vec3::new(0.0, height, half_width),
            Vec3::new(half_width, height, 0.5),
            walls.clone(),
        ),
        (
            Vec3::new(0.0, height, -half_width),
            Vec3::new(half_width, height, 0.5),
            walls,
        ),
    ]
    .map(|(translation, half_extents, material)| {
        let mut collider = NexusCollider::cuboid(half_extents);
        collider.local_translation = translation;
        let mesh = meshes.add(Cuboid::from_size(half_extents * 2.0));
        (translation, BodyShape::new(collider, mesh, material))
    })
}
