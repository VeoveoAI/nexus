//! Boxes, capsules, five seeded hulls and balls from `rbd_primitives2.rs`.
//! The shared Bevy setup is in [rigid/bin.rs](../rigid/bin.rs).

use crate::{
    rigid_bin::{self, Bin, BodyShape},
    rigid_shape::seeded_hulls,
};

use bevy::prelude::*;
use bevy_nexus2d::NexusCollider;

pub(crate) fn run() -> AppExit {
    rigid_bin::run(
        "Primitives (2D)",
        Bin {
            spacing: 0.4,
            collision_pair_capacity: 250_000,
            solver_colors: 16,
            solver_coloring_round_floor: None,
            shapes: |meshes| {
                let mut shapes = vec![
                    BodyShape::square(meshes),
                    BodyShape::new(
                        NexusCollider::capsule_y(0.5, 0.5),
                        meshes.add(Capsule2d::new(0.5, 1.0)),
                        Color::srgb(0.91, 0.49, 0.44),
                    ),
                    BodyShape::ball(meshes),
                ];
                shapes.extend(seeded_hulls(meshes).into_iter().map(|(collider, mesh)| {
                    BodyShape::new(collider, mesh, Color::srgb(0.62, 0.73, 0.46))
                }));
                shapes
            },
            select_shape: |column, row| match row % 4 {
                0 => 0,
                1 => 1,
                2 => 3 + (column + row) % 5,
                _ => 2,
            },
            probes: [
                (62, 0, "primitive-box"),
                (63, 1, "primitive-capsule"),
                (62, 2, "primitive-hull"),
                (63, 3, "primitive-ball"),
            ],
        },
    )
}
