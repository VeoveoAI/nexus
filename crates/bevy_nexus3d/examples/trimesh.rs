//! The upstream seeded convex bodies over a fixed triangulated heightfield.

mod common;
#[path = "scenes/trimesh.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
