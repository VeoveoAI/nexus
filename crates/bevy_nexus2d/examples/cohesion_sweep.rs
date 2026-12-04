//! Five upstream sand columns with increasing cohesion.

mod common;
mod mpm;
#[path = "scenes/cohesion_sweep.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
