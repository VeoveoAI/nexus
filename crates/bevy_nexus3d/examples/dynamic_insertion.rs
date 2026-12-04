//! The upstream 3D Dynamic insertion scene, authored through Bevy's fixed schedule.

mod common;
#[path = "scenes/dynamic_insertion.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
