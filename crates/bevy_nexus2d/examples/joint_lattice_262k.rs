//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/joint_lattice_262k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
