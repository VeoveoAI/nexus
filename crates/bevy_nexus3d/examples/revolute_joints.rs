//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/revolute_joints.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run(false)
}
