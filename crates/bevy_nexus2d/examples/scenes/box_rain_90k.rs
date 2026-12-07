//! Box rain 900x100 (90k) follows the [upstream recipe](../../../examples2d/stress_scenes/box_rain.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Box rain 900x100 (90k)",
        stress::box_rain::box_rain_900x100(),
        [
            ("floor", 0),
            ("rain-front-low", 453),
            ("rain-front-next", 1_353),
            ("rain-top", 89_553),
        ],
        600_000,
        256,
    )
}
