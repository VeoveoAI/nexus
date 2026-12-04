//! The upstream 10,000 compound-body scene. Collider children use local transforms.

mod common;
#[path = "scenes/compound_colliders.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
