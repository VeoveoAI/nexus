//! Independent batches of revolute chains. The [shared scene recipe](revolute_joints.rs)
//! authors each environment's Bevy entities.

pub(crate) fn run() -> bevy::prelude::AppExit {
    super::revolute_joints::run(true)
}
