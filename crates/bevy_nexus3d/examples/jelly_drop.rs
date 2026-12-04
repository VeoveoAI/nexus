//! The upstream five neo-Hookean blobs of increasing stiffness.

mod common;
mod mpm;
#[path = "scenes/jelly_drop.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
