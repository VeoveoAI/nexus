//! Brick ring (28k) follows the [upstream recipe](../../../examples3d/stress_scenes/brick_ring.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Brick ring (28k)",
        stress::brick_ring::brick_ring_28k(),
        [
            ("floor", 0),
            ("rolling-projectile", 28_113),
            ("ring-impact", 2_536),
            ("ring-top", 28_051),
        ],
        280_000,
        256,
    )
}
