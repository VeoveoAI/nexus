//! Load the Unitree A1 MJCF scene, its included model, and the A1 STL visuals.

use bevy::prelude::*;

pub(crate) fn run() -> AppExit {
    crate::common::robot::run(
        "mujoco-menagerie",
        "robots/unitree_a1/scene.xml",
        &["trunk", "FR_hip", "FR_thigh", "FR_calf"],
        Vec3::new(0.87, 0.64, 0.91),
        Vec3::new(0.0, 0.18, 0.0),
        None,
    )
}
