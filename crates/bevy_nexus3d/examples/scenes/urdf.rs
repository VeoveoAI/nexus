//! Load the XoQ OpenArm bimanual URDF and its STL links through Bevy's AssetServer.

use bevy::prelude::*;
use bevy_nexus3d::{GenericJoint, JointAxis, MotorModel};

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
        Vec3::new(1.28, 0.65, 0.36),
        Vec3::new(0.08, 0.37, 0.0),
        Some(drive_arm),
        RobotMotion {
            period_seconds: 5,
            target: arm_target,
        },
    )
}

fn drive_arm(name: &str, joint: &mut GenericJoint) {
    let axis = JointAxis::AngX;
    let Some((index, target)) = arm_angle(name, 0) else {
        return;
    };
    let Some(limits) = joint.limits(axis).copied() else {
        return;
    };
    // The shoulder and elbow carry most of the arm's weight. The imported
    // effort limits still bound each servo's torque.
    let (stiffness, damping) = if index < 4 { (90.0, 9.0) } else { (30.0, 3.5) };
    joint.set_motor_model(axis, MotorModel::ForceBased);
    joint.set_motor_position(
        axis,
        target.clamp(limits.min, limits.max),
        stiffness,
        damping,
    );
}

fn arm_target(name: &str, joint: &GenericJoint, phase: u64) -> Option<(JointAxis, f32)> {
    let axis = JointAxis::AngX;
    joint.motor(axis)?;
    Some((axis, arm_angle(name, phase)?.1))
}

fn arm_angle(name: &str, phase: u64) -> Option<(usize, f32)> {
    // The shoulder lifts with opposite J2 signs. Both J4 elbows flex forward
    // with positive angles. Each row is in the URDF's J1–J7 order, in radians.
    const WIDE_REACH: [[f32; 7]; 2] = [
        [0.02, -0.60, 0.0, 1.17, 0.0, -0.12, 0.10],
        [-0.02, 0.60, 0.0, 1.17, 0.0, 0.12, -0.10],
    ];
    const FORWARD_REACH: [[f32; 7]; 2] = [
        [-0.12, -0.36, -0.12, 1.46, 0.12, 0.12, -0.16],
        [0.08, 0.55, 0.10, 0.95, -0.12, -0.10, 0.13],
    ];
    let (side, number) = name.split_once("_J")?;
    let arm = match side {
        "L" => 0,
        "R" => 1,
        _ => return None,
    };
    let index = number.parse::<usize>().ok()?.checked_sub(1)?;
    let pose = if phase.is_multiple_of(2) {
        WIDE_REACH
    } else {
        FORWARD_REACH
    };
    Some((index, *pose[arm].get(index)?))
}
