//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/pyramid_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
