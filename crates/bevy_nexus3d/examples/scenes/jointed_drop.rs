//! Jointed drop (34k) follows the [upstream recipe](../../../examples3d/stress_scenes/jointed_drop.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Jointed drop (34k)",
        stress::jointed_drop::jointed_drop(),
        [
            ("net-pin", 1),
            ("net-center", 2_081),
            ("drop-lower", 6_871),
            ("drop-upper", 6_872),
        ],
        240_000,
        128,
    )
}
