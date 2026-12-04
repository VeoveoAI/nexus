//! The upstream 64-by-64 welded lattice with its two pinned corners.

mod common;
#[path = "scenes/joint_lattice.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
