//! The upstream 124 × 496 grid of boxes from `rbd_boxes2.rs`.
//! The shared Bevy setup is in [rigid/bin.rs](../rigid/bin.rs).

use crate::rigid_bin::{self, Bin, BodyShape};

pub(crate) fn run() -> bevy::prelude::AppExit {
    rigid_bin::run(
        "Boxes (2D)",
        Bin {
            spacing: 0.2,
            collision_pair_capacity: 450_000,
            solver_colors: 63,
            solver_coloring_round_floor: Some(128),
            shapes: |meshes| vec![BodyShape::square(meshes)],
            select_shape: |_, _| 0,
            probes: [
                (62, 0, "box-bottom"),
                (63, 1, "box-second"),
                (62, 248, "box-middle"),
                (62, 495, "box-top"),
            ],
        },
    )
}
