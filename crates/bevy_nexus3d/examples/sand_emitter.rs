//! The upstream orbiting sand emitter and one-way MPM boundary box.

mod common;
#[path = "scenes/sand_emitter.rs"]
mod scene;

fn main() -> bevy::prelude::AppExit {
    scene::run()
}
