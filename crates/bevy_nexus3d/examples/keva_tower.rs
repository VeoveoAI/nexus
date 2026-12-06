//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/keva_tower.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
