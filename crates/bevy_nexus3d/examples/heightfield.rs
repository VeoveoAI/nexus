//! The upstream sinusoidal MPM terrain, converted to its oriented triangle mesh.

mod common;
mod mpm;
#[path = "scenes/heightfield.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
