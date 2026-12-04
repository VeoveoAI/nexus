//! The upstream spatial elastic slab and three oriented cutting surfaces.

mod common;
mod mpm;
#[path = "scenes/elastic_cut.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
