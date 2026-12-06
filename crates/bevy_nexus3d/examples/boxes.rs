//! Standalone entry point for the gallery scene.

mod common;
#[path = "rigid/bin.rs"]
mod rigid_bin;
#[path = "scenes/boxes.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
