//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/box_columns_100k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
