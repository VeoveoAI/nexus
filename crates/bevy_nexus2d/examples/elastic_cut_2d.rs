//! The upstream planar elastic slab crossing a sinusoidal cutter and six bars.

mod common;
mod mpm;
#[path = "scenes/elastic_cut_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
