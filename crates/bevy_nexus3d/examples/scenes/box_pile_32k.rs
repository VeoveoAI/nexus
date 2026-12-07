//! Box pile (32k) follows the [upstream recipe](../../../examples3d/stress_scenes/box_pile.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Box pile (32k)",
        stress::box_pile::box_pile_32k(),
        [
            ("floor", 0),
            ("pile-base", 821),
            ("pile-middle", 16_821),
            ("pile-top", 31_221),
        ],
        300_000,
        128,
    )
}
