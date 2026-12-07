//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/pyramid_100_2d.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
