//! The upstream sweeping planar sand emitter and its two fixed ramps.

mod common;
mod mpm;
#[path = "scenes/sand_emitter_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
