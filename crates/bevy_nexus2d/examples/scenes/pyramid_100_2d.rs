//! Pyramid 100 (5k) follows the [upstream recipe](../../../examples2d/stress_scenes/pyramid.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Pyramid 100 (5k)",
        stress::pyramid::pyramid_100(),
        [
            ("floor", 0),
            ("base-center", 51),
            ("base-edge", 1),
            ("pyramid-apex", 5_050),
        ],
        32_768,
        128,
    )
}
