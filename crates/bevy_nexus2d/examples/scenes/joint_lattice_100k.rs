//! Joint lattice 320x320 (100k) follows the [upstream recipe](../../../examples2d/stress_scenes/joint_lattice.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Joint lattice 320x320 (100k)",
        stress::joint_lattice::joint_lattice_320x320(),
        [
            ("left pin", 319),
            ("right pin", 102_399),
            ("center lower", 51_359),
            ("center upper", 51_360),
        ],
        4_096,
        64,
    )
}
