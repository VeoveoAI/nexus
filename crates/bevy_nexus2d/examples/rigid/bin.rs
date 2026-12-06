//! Shared 124-column bin from the four upstream drop examples.

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody, NexusVisual,
};

use crate::common;

const COLUMNS: usize = 124;
const ROWS: usize = COLUMNS * 4;
const RADIUS: f32 = 0.5;

#[derive(Clone, Copy, Resource)]
pub(crate) struct Bin {
    pub spacing: f32,
    pub collision_pair_capacity: u32,
    pub solver_colors: u32,
    pub solver_coloring_round_floor: Option<u32>,
    pub shapes: fn(&mut Assets<Mesh>) -> Vec<BodyShape>,
    pub select_shape: fn(usize, usize) -> usize,
    pub probes: [(usize, usize, &'static str); 4],
}

pub(crate) struct BodyShape {
    pub collider: NexusCollider,
    pub mesh: Handle<Mesh>,
    pub visual: NexusVisual,
}

impl BodyShape {
    pub fn new(collider: NexusCollider, mesh: Handle<Mesh>, color: Color) -> Self {
        Self {
            collider,
            mesh,
            visual: NexusVisual(color.to_linear()),
        }
    }

    #[allow(dead_code)] // Each standalone executable uses its own shape palette.
    pub fn ball(meshes: &mut Assets<Mesh>) -> Self {
        Self::new(
            NexusCollider::ball(RADIUS),
            meshes.add(Circle::new(RADIUS)),
            Color::srgb(0.36, 0.75, 0.91),
        )
    }

    #[allow(dead_code)]
    pub fn square(meshes: &mut Assets<Mesh>) -> Self {
        Self::new(
            NexusCollider::rectangle(Vec2::splat(RADIUS)),
            meshes.add(Rectangle::new(1.0, 1.0)),
            Color::srgb(0.88, 0.61, 0.36),
        )
    }
}

pub(crate) fn run(title: &'static str, bin: Bin) -> AppExit {
    common::app(
        title,
        NexusPhysicsSettings {
            body_capacity: (COLUMNS * ROWS + 3) as u32,
            collision_pair_capacity: bin.collision_pair_capacity,
            solver_colors: bin.solver_colors,
            solver_coloring_round_floor: bin.solver_coloring_round_floor,
            ..default()
        },
    )
    .insert_resource(bin)
    .add_systems(Startup, setup)
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
    bin: Res<Bin>,
) {
    let wall_color = NexusVisual(Color::srgb(0.42, 0.56, 0.66).to_linear());
    let wall = meshes.add(Rectangle::new(360.0, 3.0));
    for (translation, angle, half_extents, mesh) in [
        (
            Vec2::ZERO,
            0.0,
            Vec2::new(150.0, 1.5),
            meshes.add(Rectangle::new(300.0, 3.0)),
        ),
        (
            Vec2::new(150.0, 180.0),
            std::f32::consts::FRAC_PI_2,
            Vec2::new(180.0, 1.5),
            wall.clone(),
        ),
        (
            Vec2::new(-150.0, 180.0),
            std::f32::consts::FRAC_PI_2,
            Vec2::new(180.0, 1.5),
            wall,
        ),
    ] {
        commands.spawn((
            NexusRigidBody::Fixed,
            NexusCollider::rectangle(half_extents),
            Transform::from_translation(translation.extend(0.0))
                .with_rotation(Quat::from_rotation_z(angle)),
            wall_color,
            Mesh2d(mesh),
        ));
    }

    let shapes = (bin.shapes)(&mut meshes);
    let shift = RADIUS * 2.0 + bin.spacing;
    let centerx = shift * COLUMNS as f32 / 2.0;
    let centery = shift / 2.0;
    let mut selected = [Entity::PLACEHOLDER; 4];
    for i in 0..COLUMNS {
        for j in 0..ROWS {
            let shape = &shapes[(bin.select_shape)(i, j)];
            let x = i as f32 * shift - centerx + (j % 2) as f32 * 0.2;
            let y = j as f32 * shift + centery + 20.0;
            let entity = commands
                .spawn((
                    NexusRigidBody::Dynamic,
                    shape.collider.clone(),
                    Transform::from_xyz(x, y, 0.0),
                    shape.visual,
                    Mesh2d(shape.mesh.clone()),
                ))
                .id();
            if let Some(index) = bin
                .probes
                .iter()
                .position(|&(column, row, _)| (i, j) == (column, row))
            {
                selected[index] = entity;
            }
        }
    }
    inspect.0.extend(
        bin.probes
            .iter()
            .zip(selected)
            .map(|(&(_, _, name), entity)| (name, entity)),
    );
    status.observe(&selected).expect("drop bin samples");
    common::camera(
        &mut commands,
        Vec2::new(0.0, 0.52 * ROWS as f32 * shift),
        ROWS as f32 * shift + 64.0,
    );
}
