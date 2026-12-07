//! Box rain 100x50 (5k) follows the [upstream recipe](../../../examples2d/stress_scenes/box_rain.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Box rain 100x50 (5k)",
        stress::box_rain::box_rain_100x50(),
        [
            ("floor", 0),
            ("rain-front-low", 53),
            ("rain-front-next", 153),
            ("rain-top", 4_953),
        ],
        48_000,
        128,
    )
}
