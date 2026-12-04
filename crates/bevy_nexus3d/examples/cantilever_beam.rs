//! The upstream spatial neo-Hookean beam on a sticking clamp.

mod common;
mod mpm;
#[path = "scenes/cantilever_beam.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
