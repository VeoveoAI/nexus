//! Standalone entry point for the gallery scene.

mod common;
#[path = "scenes/joint_lattice_100k.rs"]
mod scene;
mod stress;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
