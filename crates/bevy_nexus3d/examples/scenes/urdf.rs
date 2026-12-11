//! Load the XoQ OpenArm bimanual URDF and its STL links through Bevy's AssetServer.

use bevy::prelude::*;
use bevy_nexus3d::{GenericJoint, JointAxis};

pub(crate) fn run() -> AppExit {
    crate::common::robot::run(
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
    )
}

fn drive_arm(name: &str, joint: &mut GenericJoint) {
    let axis = JointAxis::AngX;
    let Some(limits) = joint.limits(axis).copied() else {
        return;
    };
    let sign = if name.contains("left") { 1.0 } else { -1.0 };
    let target = (0.45_f32 * sign).clamp(limits.min, limits.max);
    joint.set_motor_position(axis, target, 20.0, 3.0);
}
