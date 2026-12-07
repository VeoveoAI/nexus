//! Brick walls (27k) follows the [upstream recipe](../../../examples3d/stress_scenes/brick_walls.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Brick walls (27k)",
        stress::brick_walls::brick_walls_27k(),
        [
            ("rolling-left", 26_881),
            ("rolling-right", 26_882),
            ("wall-impact", 6_731),
            ("wall-apex", 6_930),
        ],
        180_000,
        192,
    )
}
