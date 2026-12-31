//! The fixed-tick animation clock.
//!
//! # Invariants
//!
//! - Animation systems never read a wall clock. Every tick they consume comes
//!   from [`AnimationTime`], which the host advances explicitly with
//!   [`AnimationTime::advance`] (or [`AnimationTime::advance_frame`]) at a
//!   deterministic boundary — normally once per fixed step.
//! - `delta` is the *nominal* step size and stays constant across a run; a
//!   player's own retimed step is derived from it with [`scaled_delta`], so the
//!   retiming rule has exactly one implementation shared by every system.
//! - Ticks saturate instead of overflowing: a very long session slows the
//!   clock rather than wrapping into the past.

use prism_anim_core::{Rational, Tick};
use prism_ecs::prelude::Resource;

/// Fixed animation clock owned by the world.
///
/// `tick` is the current animation instant; `delta` is the nominal per-step
/// advance. Asset playback is evaluated at `tick`, so a replay that reproduces
/// the same `advance` sequence reproduces the same poses bit for bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnimationTime {
    /// Current animation instant.
    pub tick: Tick,
    /// Nominal per-step advance.
    pub delta: Tick,
}

impl AnimationTime {
    /// Creates a clock at `tick` with the given nominal step.
    #[must_use]
    pub const fn new(tick: Tick, delta: Tick) -> Self {
        Self { tick, delta }
    }

    /// Creates a clock that starts at `tick` and steps by `delta`.
    #[must_use]
    pub const fn at(tick: Tick) -> Self {
        Self {
            tick,
            delta: Tick::ZERO,
        }
    }

    /// Advances the clock by an explicit number of ticks.
    ///
    /// Returns the new tick. Saturation is intentional: a session that runs long
    /// enough to reach `i64::MAX` ticks stops advancing instead of wrapping.
    pub fn advance(&mut self, ticks: Tick) -> Tick {
        self.tick = self.tick.saturating_add(ticks);
        self.tick
    }

    /// Advances the clock by one nominal step.
    pub fn advance_frame(&mut self) -> Tick {
        self.advance(self.delta)
    }

    /// Replaces the nominal step size.
    pub fn set_delta(&mut self, delta: Tick) {
        self.delta = delta;
    }
}

impl Resource for AnimationTime {}

/// Retimes a nominal tick delta by an exact playback rate.
///
/// This is the single retiming rule of the layer: `delta * num / den`, computed
/// in `i128` and saturated into a [`Tick`]. Negative rates are clamped to zero
/// (reverse playback is not part of this layer), and a zero rate freezes the
/// player without stopping its evaluation.
#[must_use]
pub fn scaled_delta(delta: Tick, rate: Rational) -> Tick {
    if rate.is_reverse() || rate.num() == 0 {
        return Tick::ZERO;
    }
    let scaled = i128::from(delta.raw()) * i128::from(rate.num()) / i128::from(rate.den());
    let clamped = scaled.clamp(i128::from(i64::MIN), i128::from(i64::MAX));
    Tick::new(clamped as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::TICKS_PER_SECOND;

    fn rate(num: i64, den: i64) -> Rational {
        Rational::new(num, den).expect("valid rate")
    }

    #[test]
    fn advance_adds_and_saturates() {
        let mut time = AnimationTime::new(Tick::new(10), Tick::new(16));
        assert_eq!(time.advance_frame(), Tick::new(26));
        assert_eq!(time.advance(Tick::ZERO), Tick::new(26));

        let mut saturated = AnimationTime::new(Tick::new(i64::MAX - 1), Tick::new(16));
        assert_eq!(saturated.advance(Tick::new(16)), Tick::new(i64::MAX));
        assert_eq!(saturated.advance(Tick::new(16)), Tick::new(i64::MAX));
    }

    #[test]
    fn scaled_delta_is_exact_for_rational_rates() {
        let delta = Tick::new(100);
        assert_eq!(scaled_delta(delta, Rational::ONE), delta);
        assert_eq!(scaled_delta(delta, rate(1, 2)), Tick::new(50));
        assert_eq!(scaled_delta(delta, rate(3, 2)), Tick::new(150));
        assert_eq!(scaled_delta(delta, rate(2, 3)), Tick::new(66));
        assert_eq!(scaled_delta(delta, Rational::ZERO), Tick::ZERO);
        assert_eq!(scaled_delta(delta, rate(-1, 2)), Tick::ZERO);
    }

    #[test]
    fn scaled_delta_never_overflows() {
        let delta = Tick::new(TICKS_PER_SECOND);
        let scaled = scaled_delta(delta, rate(i64::MAX, 1));
        assert_eq!(scaled.raw(), i64::MAX);
    }
}
