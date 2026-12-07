//! Joint lattice 512x512 (262k) follows the [upstream recipe](../../../examples2d/stress_scenes/joint_lattice.rs).
//! The [Bevy authoring systems](../stress/mod.rs) create the bodies, colliders and presentation.

use bevy::prelude::AppExit;

use crate::stress;

pub(crate) fn run() -> AppExit {
    stress::run(
        "Joint lattice 512x512 (262k)",
        stress::joint_lattice::joint_lattice_512x512(),
        [
            ("left pin", 511),
            ("right pin", 262_143),
            ("center lower", 131_327),
            ("center upper", 131_328),
        ],
        4_096,
        64,
    )
}
