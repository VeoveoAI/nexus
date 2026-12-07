//! Box rain 40x25 (1k) follows the [upstream recipe](../../../examples2d/stress_scenes/box_rain.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Box rain 40x25 (1k)",
        stress::box_rain::box_rain_40x25(),
        [
            ("floor", 0),
            ("rain-front-low", 23),
            ("rain-front-next", 63),
            ("rain-top", 983),
        ],
        16_384,
        128,
    )
}
