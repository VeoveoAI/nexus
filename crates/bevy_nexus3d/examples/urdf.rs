//! OpenArm, loaded from an external URDF package.

mod common;
mod robot;
#[path = "scenes/urdf.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
