//! Shared scheduling internals for the dimensional Nexus adapters.

#[cfg(feature = "gallery")]
#[doc(hidden)]
pub mod gallery;
#[cfg(feature = "picking")]
#[doc(hidden)]
pub mod interaction;
#[cfg(feature = "gallery")]
#[doc(hidden)]
pub mod navigation;
#[cfg(feature = "particle-measurement")]
#[doc(hidden)]
pub mod particle_measurement;
#[cfg(feature = "picking")]
#[doc(hidden)]
pub mod picking;
#[cfg(feature = "timing")]
#[doc(hidden)]
pub mod timing;

#[doc(hidden)]
#[derive(Default)]
pub struct ExactObservation<T> {
    claimed_tick: u64,
    target: Option<(u64, T)>,
}

impl<T> ExactObservation<T> {
    pub fn request(&mut self, tick: u64, selection: T) -> Result<(), &'static str> {
        if tick <= self.claimed_tick {
            return Err("observation target already started");
        }
        if self.target.is_some() {
            return Err("an exact observation is already pending");
        }
        self.target = Some((tick, selection));
        Ok(())
    }

    /// Called under the same lock as queue consumption.
    pub fn claim_step(&mut self, tick: u64) -> bool {
        if self
            .target
            .as_ref()
            .is_some_and(|&(target, _)| target < tick)
        {
            return false;
        }
        self.claimed_tick = tick;
        true
    }

    /// A pending mapping delays the next copy, which keeps the producer from
    /// claiming the subsequent tick. The GPU copy itself is queue ordered.
    pub fn take_due(&mut self, tick: u64, mapping_pending: bool) -> Option<T> {
        if !mapping_pending
            && self
                .target
                .as_ref()
                .is_some_and(|&(target, _)| target == tick)
        {
            return self.target.take().map(|(_, selection)| selection);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_mapping_stops_multi_tick_drain_until_the_exact_copy() {
        let mut state = ExactObservation::default();
        state.request(2, [7, 9]).unwrap();
        assert!(state.request(3, [1, 2]).is_err());
        assert!(state.claim_step(1));
        assert_eq!(state.take_due(1, false), None);
        assert!(state.claim_step(2));
        assert_eq!(state.take_due(2, true), None);
        assert!(!state.claim_step(3));
        assert!(state.request(2, [3, 4]).is_err());
        assert_eq!(state.take_due(2, false), Some([7, 9]));
        assert!(state.claim_step(3));
    }
}
