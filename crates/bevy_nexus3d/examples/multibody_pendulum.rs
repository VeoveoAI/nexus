//! The upstream twenty-link reduced-coordinate pendulum.

mod common;
#[path = "scenes/multibody_pendulum.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
