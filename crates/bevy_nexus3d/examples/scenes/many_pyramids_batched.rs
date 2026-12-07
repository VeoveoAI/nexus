//! Independent batches of pyramid banks. The [shared scene recipe](many_pyramids.rs)
//! authors each environment's Bevy entities.

pub(crate) fn run() -> bevy::prelude::AppExit {
    super::many_pyramids::run(true)
}
