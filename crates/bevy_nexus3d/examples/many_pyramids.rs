//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/many_pyramids.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run(false)
}
