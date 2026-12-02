use std::{path::PathBuf, time::Duration};

use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use bevy_nexus3d::{NexusController, Phase};
use web_time::Instant;

use super::CaptureEvidence;

#[derive(Resource)]
pub(super) struct Capture {
    pub path: PathBuf,
    state: State,
}

enum State {
    Ready,
    Requested {
        started: Instant,
        generation: u64,
        tick: u32,
    },
    Done(Result<CaptureEvidence, String>),
}

impl Capture {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            state: State::Ready,
        }
    }

    pub fn result(&self) -> Option<&Result<CaptureEvidence, String>> {
        match &self.state {
            State::Done(result) => Some(result),
            _ => None,
        }
    }

    pub fn progress(&self) -> &'static str {
        match &self.state {
            State::Ready => "waiting_for_final_draw",
            State::Requested { .. } => "requested",
            State::Done(Ok(_)) => "saved",
            State::Done(Err(_)) => "error",
        }
    }
}

pub(super) fn request(
    mut commands: Commands,
    capture: Option<ResMut<Capture>>,
    controller: Res<NexusController>,
) {
    let Some(mut capture) = capture else { return };
    let status = controller.status();
    match capture.state {
        State::Ready
            if status.phase == Phase::Complete
                && status.last_draw_tick == Some(status.tick_limit) =>
        {
            capture.state = State::Requested {
                started: Instant::now(),
                generation: status.generation,
                tick: status.tick_limit,
            };
            commands.spawn(Screenshot::primary_window()).observe(saved);
        }
        State::Requested { started, .. } if started.elapsed() > Duration::from_secs(10) => {
            capture.state = State::Done(Err(
                "Bevy did not return the requested window screenshot within 10 seconds".into(),
            ));
        }
        _ => {}
    }
}

fn saved(event: On<ScreenshotCaptured>, mut capture: ResMut<Capture>) {
    let State::Requested {
        generation, tick, ..
    } = capture.state
    else {
        return;
    };
    let result = (|| {
        let image = event
            .image
            .clone()
            .try_into_dynamic()
            .map_err(|error| error.to_string())?
            .to_rgb8();
        image
            .save_with_format(&capture.path, image::ImageFormat::Png)
            .map_err(|error| error.to_string())?;
        let bytes = std::fs::metadata(&capture.path)
            .map_err(|error| error.to_string())?
            .len();
        Ok(CaptureEvidence {
            generation,
            tick,
            path: capture.path.to_string_lossy().into_owned(),
            width: image.width(),
            height: image.height(),
            bytes,
        })
    })()
    .map_err(|error: String| format!("Could not save {}: {error}", capture.path.display()));
    capture.state = State::Done(result);
}
