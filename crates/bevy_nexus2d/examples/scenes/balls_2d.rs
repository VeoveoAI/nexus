//! The upstream 124 × 496 grid of balls from `rbd_balls2.rs`.
//! The shared Bevy setup is in [rigid/bin.rs](../rigid/bin.rs).

use crate::rigid_bin::{self, Bin, BodyShape};

pub(crate) fn run() -> bevy::prelude::AppExit {
    rigid_bin::run(
        "Balls (2D)",
        Bin {
            spacing: 0.2,
            collision_pair_capacity: 250_000,
            solver_colors: 63,
            solver_coloring_round_floor: None,
            shapes: |meshes| vec![BodyShape::ball(meshes)],
            select_shape: |_, _| 0,
            probes: [
                (62, 0, "ball-bottom"),
                (63, 1, "ball-second"),
                (62, 248, "ball-middle"),
                (62, 495, "ball-top"),
            ],
        },
    )
}
