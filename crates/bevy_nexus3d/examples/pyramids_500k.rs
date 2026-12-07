//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/pyramids_500k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
