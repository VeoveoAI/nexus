//! The upstream sand column, basin, and velocity-driven tilted blade.

mod common;
mod mpm;
#[path = "scenes/sand.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
