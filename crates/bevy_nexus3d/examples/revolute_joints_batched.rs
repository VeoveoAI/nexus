//! Standalone entry point for the batched gallery scene.

mod common;
#[path = "scenes/revolute_joints.rs"]
mod revolute_joints;
#[path = "scenes/revolute_joints_batched.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
