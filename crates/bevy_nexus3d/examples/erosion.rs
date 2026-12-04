//! The upstream cohesive sand mound and sweeping stream of water.

mod common;
mod mpm;
#[path = "scenes/erosion.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
