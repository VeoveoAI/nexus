//! The upstream seeded convex bodies over a fixed triangulated heightfield.

mod common;
#[path = "rigid/shape.rs"]
mod rigid_shape;
#[path = "scenes/trimesh.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
