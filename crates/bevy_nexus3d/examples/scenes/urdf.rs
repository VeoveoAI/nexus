//! Load the XoQ OpenArm bimanual URDF and its STL links through Bevy's AssetServer.

use bevy::prelude::*;
use bevy_nexus3d::{GenericJoint, JointAxis};

use crate::robot::{RobotMotion, run as run_robot};

pub(crate) fn run() -> AppExit {
    run_robot(
        "urdf",
        "robots/openarm/openarm_v10.urdf",
        &[
            "openarm_body_link0",
            "openarm_left_link1",
            "openarm_left_link6",
            "openarm_right_link6",
        ],
        Vec3::new(1.25, 1.15, 1.78),
        Vec3::new(0.0, 0.7, 0.0),
        Some(drive_arm),
        RobotMotion {
            period_seconds: 5,
            target: arm_target,
        },
    )
}

fn drive_arm(name: &str, joint: &mut GenericJoint) {
    let axis = JointAxis::AngX;
    let Some(limits) = joint.limits(axis).copied() else {
        return;
    };
    let target = arm_angle(name, 0).clamp(limits.min, limits.max);
    joint.set_motor_position(axis, target, 20.0, 3.0);
}

fn arm_target(name: &str, joint: &GenericJoint, phase: u64) -> Option<(JointAxis, f32)> {
    let axis = JointAxis::AngX;
    joint.motor(axis)?;
    Some((axis, arm_angle(name, phase)))
}

fn arm_angle(name: &str, phase: u64) -> f32 {
    let alternate = !phase.is_multiple_of(2);
    if name.ends_with("_J4") {
        // Both elbows have positive-only revolute limits.
        if alternate { 0.95 } else { 0.45 }
    } else {
        let left = name.starts_with("L_");
        if left != alternate { 0.35 } else { -0.35 }
    }
}
