//! The upstream 50-layer pyramid, drawn with one shared Bevy cube mesh.

mod common;
#[path = "scenes/pyramid.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
