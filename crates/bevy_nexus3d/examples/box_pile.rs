//! The seeded upstream 4,000-box pile, with standard Bevy meshes and materials.

mod common;
#[path = "scenes/box_pile.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
