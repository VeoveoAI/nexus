//! The upstream 3D joints scene, including open chains and mixed joint grids.

mod common;
#[path = "scenes/joints.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
