//! Brick ring (110k) follows the [upstream recipe](../../../examples3d/stress_scenes/brick_ring.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Brick ring (110k)",
        stress::brick_ring::brick_ring_110k(),
        [
            ("floor", 0),
            ("rolling-projectile", 110_441),
            ("ring-impact", 4_938),
            ("ring-top", 110_318),
        ],
        1_000_000,
        256,
    )
}
