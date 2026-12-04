//! The upstream planar neo-Hookean beam on a sticking clamp.

mod common;
mod mpm;
#[path = "scenes/cantilever_beam_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
