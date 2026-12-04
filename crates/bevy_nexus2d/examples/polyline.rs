//! Upstream folded polyline terrain with 30,000 seeded rigid bodies.

mod common;
#[path = "scenes/polyline.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
