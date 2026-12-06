//! Four 200-layer pyramids of squares, from `rbd_pyramid2.rs`.

use bevy::prelude::*;
use bevy_nexus2d::{
    NexusCollider, NexusPhysicsSettings, NexusPhysicsStatus, NexusRigidBody, NexusVisual,
};

use crate::common;

const PILES: usize = 4;
const LAYERS: usize = 200;
const BODIES: usize = 1 + PILES * LAYERS * (LAYERS + 1) / 2;

pub(crate) fn run() -> AppExit {
    common::app(
        "Pyramid (2D)",
        NexusPhysicsSettings {
            body_capacity: BODIES as u32,
            // Four full stacks start directly in contact.
            collision_pair_capacity: 350_000,
            solver_coloring_round_floor: Some(128),
            ..default()
        },
    )
    .add_systems(Startup, setup)
    .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut inspect: ResMut<common::Inspect>,
    status: Res<NexusPhysicsStatus>,
) {
    let floor_color = NexusVisual(Color::srgb(0.45, 0.57, 0.69).to_linear());
    commands.spawn((
        NexusRigidBody::Fixed,
        NexusCollider::rectangle(Vec2::new(500.0, 1.0)),
        floor_color,
        Mesh2d(meshes.add(Rectangle::new(1000.0, 2.0))),
    ));

    let square = meshes.add(Rectangle::new(1.0, 1.0));
    let collider = NexusCollider::rectangle(Vec2::splat(0.5));
    let colors = [
        Color::srgb(0.20, 0.73, 0.78),
        Color::srgb(0.30, 0.59, 0.90),
        Color::srgb(0.57, 0.47, 0.86),
        Color::srgb(0.89, 0.57, 0.44),
    ]
    .map(|color| NexusVisual(color.to_linear()));
    let shift_x = 0.5 * 2.0 + 0.1;
    let shift_y = 0.5 * 2.0;
    let center_x = shift_x * LAYERS as f32 / 2.0;
    let center_y = shift_y / 2.0 + 1.0;
    for (stack, color) in colors.into_iter().enumerate() {
        for layer in 0..LAYERS {
            for column in layer..LAYERS {
                let (i, j) = (layer as f32, column as f32);
                let x = i * shift_x / 2.0 + (j - i) * shift_x - center_x
                    + (stack as f32 - 1.5) * 0.5 * 2.5 * LAYERS as f32;
                let y = i * shift_y + center_y;
                let entity = commands
                    .spawn((
                        NexusRigidBody::Dynamic,
                        collider.clone(),
                        Transform::from_xyz(x, y, 0.0),
                        color,
                        Mesh2d(square.clone()),
                    ))
                    .id();
                let name = match (stack, layer, column) {
                    (0, 0, 100) => "pyramid-left-base",
                    (0, 199, 199) => "pyramid-left-apex",
                    (3, 0, 100) => "pyramid-right-base",
                    (3, 199, 199) => "pyramid-right-apex",
                    _ => continue,
                };
                inspect.0.push((name, entity));
            }
        }
    }
    let selected: Vec<_> = inspect.0.iter().map(|&(_, entity)| entity).collect();
    status.observe(&selected).expect("pyramid sample bodies");
    common::camera(&mut commands, Vec2::new(0.0, 100.0), 700.0);
}
