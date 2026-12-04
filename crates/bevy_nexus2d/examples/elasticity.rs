//! The upstream full-size planar elasticity example.

mod common;
mod mpm;
#[path = "scenes/elasticity.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
