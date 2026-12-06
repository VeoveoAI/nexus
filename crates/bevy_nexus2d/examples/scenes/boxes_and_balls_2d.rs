//! The upstream alternating box/ball rows from `rbd_boxes_and_balls2.rs`.
//! The shared Bevy setup is in [rigid/bin.rs](../rigid/bin.rs).

use crate::rigid_bin::{self, Bin, BodyShape};

pub(crate) fn run() -> bevy::prelude::AppExit {
    rigid_bin::run(
        "Boxes & Balls (2D)",
        Bin {
            spacing: 0.2,
            collision_pair_capacity: 250_000,
            solver_colors: 48,
            solver_coloring_round_floor: Some(64),
            shapes: |meshes| vec![BodyShape::square(meshes), BodyShape::ball(meshes)],
            select_shape: |_, row| row % 2,
            probes: [
                (62, 0, "mixed-box-bottom"),
                (63, 1, "mixed-ball-second"),
                (62, 248, "mixed-box-middle"),
                (62, 495, "mixed-ball-top"),
            ],
        },
    )
}
