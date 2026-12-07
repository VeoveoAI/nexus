//! Standalone entry point for the batched gallery scene.

mod common;
#[path = "scenes/many_pyramids.rs"]
mod many_pyramids;
#[path = "scenes/many_pyramids_batched.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
