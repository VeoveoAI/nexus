//! Upstream planar U bodies with a base collider and two local collider children.

mod common;
#[path = "scenes/compound_colliders_2d.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
