//! The upstream planar stress scene, with ordinary Bevy body authoring.

mod common;
#[path = "scenes/dynamic_insertion_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
