//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/brick_ring_28k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
