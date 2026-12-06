//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/spherical_joints_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
