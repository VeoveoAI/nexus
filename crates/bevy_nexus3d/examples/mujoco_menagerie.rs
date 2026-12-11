//! Unitree A1, loaded from an external MuJoCo Menagerie package.

mod common;
mod robot;
#[path = "scenes/mujoco_menagerie.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
