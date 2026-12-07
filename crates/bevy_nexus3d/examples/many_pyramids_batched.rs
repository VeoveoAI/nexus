//! Standalone entry point for the batched gallery scene.

mod common;
#[path = "scenes/many_pyramids.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run(true)
}
