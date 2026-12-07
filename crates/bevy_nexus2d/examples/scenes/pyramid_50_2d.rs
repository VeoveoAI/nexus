//! Pyramid 50 (1.3k) follows the [upstream recipe](../../../examples2d/stress_scenes/pyramid.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Pyramid 50 (1.3k)",
        stress::pyramid::pyramid_50(),
        [
            ("floor", 0),
            ("base-center", 26),
            ("base-edge", 1),
            ("pyramid-apex", 1_275),
        ],
        16_384,
        128,
    )
}
