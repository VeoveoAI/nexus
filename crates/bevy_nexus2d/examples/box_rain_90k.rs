//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/box_rain_90k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
