//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/jointed_drop.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
