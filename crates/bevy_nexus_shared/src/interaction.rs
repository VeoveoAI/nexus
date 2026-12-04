//! Bounded main-world to render-world interaction messages and receipts.

use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use serde::Serialize;
use web_time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PickOutcome {
    Hit,
    Miss,
    Fixed,
    Stale,
    Cancelled,
    Unsupported,
    Error,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PickReport<H> {
    pub request_id: u64,
    pub requested_after_tick: u64,
    pub sampled_tick: Option<u64>,
    pub latency_ms: f64,
    pub outcome: PickOutcome,
    pub hit: Option<H>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct InteractionStatus<H, S> {
    pub pick_requests: u64,
    pub pick_completions: u64,
    pub pick_readback_bytes: u64,
    pub pick: Option<PickReport<H>>,
    pub spring: Option<S>,
    pub warning: Option<&'static str>,
}

impl<H, S> Default for InteractionStatus<H, S> {
    fn default() -> Self {
        Self {
            pick_requests: 0,
            pick_completions: 0,
            pick_readback_bytes: 0,
            pick: None,
            spring: None,
            warning: None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct PickCommand<Q> {
    pub id: u64,
    pub query: Q,
    after_tick: u64,
    issued: Instant,
}

pub struct PickHub<Q, H, S> {
    state: Mutex<InteractionState<Q, H, S>>,
    queued: AtomicBool,
}

struct InteractionState<Q, H, S> {
    status: InteractionStatus<H, S>,
    pending: Option<PickCommand<Q>>,
    in_flight: Option<u64>,
    cancelled: bool,
}

impl<Q, H, S> Default for PickHub<Q, H, S> {
    fn default() -> Self {
        Self {
            state: Mutex::new(InteractionState {
                status: InteractionStatus::default(),
                pending: None,
                in_flight: None,
                cancelled: false,
            }),
            queued: AtomicBool::new(false),
        }
    }
}

impl<Q, H: Copy, S: Copy> PickHub<Q, H, S> {
    pub fn status(&self) -> InteractionStatus<H, S> {
        self.state.lock().expect("Nexus interaction lock").status
    }

    pub fn request(&self, query: Q, after_tick: u64) -> Result<u64, &'static str> {
        let mut state = self.state.lock().expect("Nexus interaction lock");
        if state.pending.is_some() || state.in_flight.is_some() {
            return Err("Nexus already has an outstanding pick");
        }
        let id = state.status.pick_requests + 1;
        state.status.pick_requests = id;
        state.pending = Some(PickCommand {
            id,
            query,
            after_tick,
            issued: Instant::now(),
        });
        self.queued.store(true, Ordering::Release);
        Ok(id)
    }

    pub fn cancel(&self, id: u64) {
        let mut state = self.state.lock().expect("Nexus interaction lock");
        if state
            .pending
            .as_ref()
            .is_some_and(|request| request.id == id)
        {
            let request = state.pending.take().expect("queued request");
            self.queued.store(false, Ordering::Release);
            state.complete(request, None, PickOutcome::Cancelled, None, 0);
        } else if state.in_flight == Some(id) {
            state.cancelled = true;
        }
    }

    pub fn take(&self) -> Option<PickCommand<Q>> {
        if !self.queued.load(Ordering::Acquire) {
            return None;
        }
        let mut state = self.state.lock().expect("Nexus interaction lock");
        let request = state.pending.take()?;
        state.in_flight = Some(request.id);
        self.queued.store(false, Ordering::Release);
        Some(request)
    }

    pub fn complete(
        &self,
        request: PickCommand<Q>,
        tick: u64,
        outcome: PickOutcome,
        hit: Option<H>,
        bytes: u64,
    ) {
        let mut state = self.state.lock().expect("Nexus interaction lock");
        state.complete(request, Some(tick), outcome, hit, bytes);
        state.in_flight = None;
        state.cancelled = false;
    }

    pub fn update_spring(&self, update: impl FnOnce(&mut Option<S>)) {
        update(
            &mut self
                .state
                .lock()
                .expect("Nexus interaction lock")
                .status
                .spring,
        );
    }

    pub fn warn(&self, message: &'static str) {
        self.state
            .lock()
            .expect("Nexus interaction lock")
            .status
            .warning = Some(message);
    }
}

impl<Q, H, S> InteractionState<Q, H, S> {
    fn complete(
        &mut self,
        request: PickCommand<Q>,
        tick: Option<u64>,
        outcome: PickOutcome,
        hit: Option<H>,
        bytes: u64,
    ) {
        let (outcome, hit) = if self.cancelled {
            (PickOutcome::Cancelled, None)
        } else {
            (outcome, hit)
        };
        self.status.pick_completions += 1;
        self.status.pick_readback_bytes += bytes;
        self.status.pick = Some(PickReport {
            request_id: request.id,
            requested_after_tick: request.after_tick,
            sampled_tick: tick,
            latency_ms: request.issued.elapsed().as_secs_f64() * 1000.0,
            outcome,
            hit,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_queued_and_in_flight_picks() {
        let queue = PickHub::<u32, u32, ()>::default();
        let queued = queue.request(42, 4).unwrap();
        assert!(queue.request(43, 4).is_err());
        queue.cancel(queued);
        assert!(queue.take().is_none());
        let report = queue.status().pick.unwrap();
        assert_eq!(report.request_id, queued);
        assert_eq!(report.outcome, PickOutcome::Cancelled);
        assert_eq!(report.sampled_tick, None);
        assert_eq!(queue.status().pick_readback_bytes, 0);

        let dispatched = queue.request(12, 6).unwrap();
        let request = queue.take().unwrap();
        assert_eq!(request.query, 12);
        queue.cancel(dispatched);
        queue.complete(request, 7, PickOutcome::Hit, Some(10), 48);
        let status = queue.status();
        let report = status.pick.unwrap();
        assert_eq!(report.request_id, dispatched);
        assert_eq!(report.outcome, PickOutcome::Cancelled);
        assert_eq!(report.requested_after_tick, 6);
        assert_eq!(report.sampled_tick, Some(7));
        assert!(report.hit.is_none());
        assert_eq!(status.pick_readback_bytes, 48);
        assert_eq!(status.pick_completions, 2);
        assert!(queue.request(11, 10).is_ok());
    }
}
