//! Box columns (100k) follows the [upstream recipe](../../../examples3d/stress_scenes/box_columns.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Box columns (100k)",
        stress::box_columns::box_columns_100k(),
        [
            ("floor", 0),
            ("column-base", 50_501),
            ("column-next", 50_502),
            ("column-top", 50_510),
        ],
        160_000,
        192,
    )
}
