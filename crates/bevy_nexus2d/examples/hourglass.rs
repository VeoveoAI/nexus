//! The upstream hourglass with countable sand transfer across its neck.

mod common;
mod mpm;
#[path = "scenes/hourglass.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
