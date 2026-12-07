//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/ragdolls_on_cloth.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
