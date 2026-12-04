//! The upstream snow bank and three snowballs.

mod common;
mod mpm;
#[path = "scenes/snowballs.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
