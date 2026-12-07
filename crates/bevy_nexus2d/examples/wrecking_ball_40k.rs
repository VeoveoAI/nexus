//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/wrecking_ball_40k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
