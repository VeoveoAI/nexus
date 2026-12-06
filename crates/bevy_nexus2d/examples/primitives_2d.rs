//! Standalone entry point for the gallery scene.

mod common;
#[path = "rigid/bin.rs"]
mod rigid_bin;
#[path = "rigid/shape.rs"]
mod rigid_shape;
#[path = "scenes/primitives_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
