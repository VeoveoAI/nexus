//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/fixed_joints.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
