//! The upstream grid of chains with alternating, limited impulse sliders.

mod common;
#[path = "scenes/prismatic_joints.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
