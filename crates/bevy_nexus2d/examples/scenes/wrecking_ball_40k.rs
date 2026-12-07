//! Wrecking ball 400x100 (40k) follows the [upstream recipe](../../../examples2d/stress_scenes/wrecking_ball.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Wrecking ball 400x100 (40k)",
        stress::wrecking_ball::wrecking_ball_400x100(),
        [
            ("floor", 0),
            ("wrecking-projectile", 40_001),
            ("brick-impact", 20_001),
            ("brick-top", 39_601),
        ],
        220_000,
        256,
    )
}
