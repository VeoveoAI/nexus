//! Pyramids (500k) follows the [upstream recipe](../../../examples3d/stress_scenes/brick_walls.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Pyramids (500k)",
        stress::brick_walls::pyramids_500k(),
        [
            ("rolling-left", 505_921),
            ("rolling-right", 505_922),
            ("wall-impact", 189_736),
            ("wall-apex", 190_185),
        ],
        1_700_000,
        256,
    )
}
