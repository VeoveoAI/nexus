//! The upstream cylinder, cube, cone, capsule, ball and seeded hull bin from `rbd_primitives3.rs`.
//! The shared Bevy setup is in [rigid/bin.rs](../rigid/bin.rs).

use bevy::prelude::*;
use bevy_nexus3d::{FrictionModel, NexusPhysicsSettings};

use crate::{
    rigid_bin::{self, Bin, BodyShape},
    rigid_shape::{primitive_shapes, seeded_hulls},
};

pub(crate) fn run() -> AppExit {
    rigid_bin::run(
        "Primitives",
        Bin {
            width: 20,
            layers: 40,
            half_width: 26.0,
            wall_height: 5.0,
            walls_first: false,
            settings: || NexusPhysicsSettings {
                body_capacity: 14_205,
                friction_model: FrictionModel::Simplified,
                collision_pair_capacity: 200_000,
                observe_body_bounds: true,
                ..default()
            },
            shapes,
            spawn: |j, i, k| {
                let index = if j % 6 == 5 {
                    if i % 2 == 0 || k % 2 == 0 {
                        return None;
                    }
                    5 + ((i + 10 + k + 10) as usize % 5)
                } else {
                    (j % 6) as usize
                };
                let x = i as f32 * 1.1 + j as f32 * 0.01;
                let y = j as f32 * 1.6 + 1.0;
                let z = k as f32 * 1.1 + j as f32 * 0.01;
                Some((Vec3::new(x, y, z), index))
            },
            probes: [
                (0, 0, 0, "primitive-cylinder"),
                (1, 0, 0, "primitive-box"),
                (4, 0, 0, "primitive-ball"),
                (5, 1, 1, "primitive-hull"),
            ],
        },
    )
}

fn shapes(meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>) -> Vec<BodyShape> {
    let palette = [
        Color::srgb(0.30, 0.70, 0.88),
        Color::srgb(0.91, 0.61, 0.35),
        Color::srgb(0.49, 0.70, 0.37),
        Color::srgb(0.63, 0.48, 0.86),
        Color::srgb(0.84, 0.46, 0.48),
    ];
    let hull = materials.add(Color::srgb(0.78, 0.73, 0.46));
    let mut shapes: Vec<_> = primitive_shapes(meshes)
        .into_iter()
        .zip(palette)
        .map(|((collider, mesh), color)| BodyShape::new(collider, mesh, materials.add(color)))
        .collect();
    shapes.extend(
        seeded_hulls(meshes)
            .into_iter()
            .map(|(collider, mesh)| BodyShape::new(collider, mesh, hull.clone())),
    );
    shapes
}
