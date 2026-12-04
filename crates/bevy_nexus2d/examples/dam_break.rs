//! The upstream 80,000-particle dam break with the initial row palette.

mod common;
#[path = "scenes/dam_break.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
