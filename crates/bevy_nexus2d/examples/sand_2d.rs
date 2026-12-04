//! The upstream granular column and five counter-rotating velocity-driven obstacles.

mod common;
mod mpm;
#[path = "scenes/sand_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
