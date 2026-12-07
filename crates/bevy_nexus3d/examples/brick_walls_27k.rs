//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/brick_walls_27k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
