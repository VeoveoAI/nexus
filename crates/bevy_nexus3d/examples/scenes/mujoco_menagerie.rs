//! Load the Unitree A1 MJCF scene, its included model, and the A1 STL visuals.

use bevy::prelude::*;
use bevy_nexus3d::{GenericJoint, JointAxis};

use crate::robot::{RobotMotion, run as run_robot};

pub(crate) fn run() -> AppExit {
    run_robot(
        "mujoco-menagerie",
        "robots/unitree_a1/scene.xml",
        &["trunk", "FR_hip", "FR_thigh", "FR_calf"],
        Vec3::new(0.87, 0.64, 0.91),
        Vec3::new(0.0, 0.18, 0.0),
        None,
        RobotMotion {
            period_seconds: 5,
            target: stance_target,
        },
    )
}

fn stance_target(name: &str, joint: &GenericJoint, phase: u64) -> Option<(JointAxis, f32)> {
    let axis = JointAxis::AngX;
    let home = joint.motor(axis)?.target_pos;
    let offset = if phase.is_multiple_of(2) {
        0.0
    } else if name.ends_with("_thigh_joint") {
        0.08
    } else if name.ends_with("_calf_joint") {
        -0.16
    } else {
        return None;
    };
    Some((axis, home + offset))
}
