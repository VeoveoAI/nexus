//! Pyramid 200 (20k) follows the [upstream recipe](../../../examples2d/stress_scenes/pyramid.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Pyramid 200 (20k)",
        stress::pyramid::pyramid_200(),
        [
            ("floor", 0),
            ("base-center", 101),
            ("base-edge", 1),
            ("pyramid-apex", 20_100),
        ],
        100_000,
        256,
    )
}
