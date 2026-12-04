//! The upstream snow wall and its three incoming projectiles.

mod common;
mod mpm;
#[path = "scenes/snow.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
