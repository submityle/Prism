//! Deterministic blink driver.
//!
//! [`BlinkDriver`] produces the `0..1` lid weight for one eye pair. The
//! schedule is a pure function of `(seed, tick)`: blink `k` starts at
//!
//! ```text
//! start(k) = phase + k · interval + jitter(k)
//! jitter(k) = (hash(seed, k) mod (2·jitter + 1)) − jitter
//! ```
//!
//! which is `O(1)` to evaluate and therefore safe to scrub, replay and run on
//! a remote peer without any stored state. Construction enforces
//! `duration + 2·jitter < interval`, so blinks can never overlap: at most one
//! blink is active at any tick, and the driver returns the weight of the single
//! blink covering the query tick.
//!
//! The envelope is a smooth attack over 35 % of the duration, a full-closed
//! hold of 20 %, and a smooth release over 45 %. Both ends reach exactly `0`,
//! so the lid weight is C0 continuous and a blink can never pop.

use prism_anim_core::Tick;

use crate::error::FaceError;
use crate::util::{hash2, smoothstep};

/// Attack fraction of the blink duration (per mille, integer math).
const ATTACK_PER_MILLE: i64 = 350;

/// Release fraction of the blink duration (per mille, integer math).
const RELEASE_PER_MILLE: i64 = 450;

/// Deterministic blink schedule and envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlinkDriver {
    interval_range: (Tick, Tick),
    duration: Tick,
    phase: Tick,
    seed: u64,
    /// Midpoint of `interval_range`, normalised into a positive tick count.
    interval: Tick,
    /// Half-width of `interval_range`.
    jitter: Tick,
}

impl BlinkDriver {
    /// Builds a blink schedule.
    ///
    /// - `interval_range` is the `(shortest, longest)` gap between blink
    ///   starts; the driver varies the gap inside it by hashing the blink
    ///   index.
    /// - `duration` is the full eyelid travel time (`1 ms ..= 500 ms` for a
    ///   natural blink).
    /// - `phase` shifts the whole schedule; it is wrapped into one interval,
    ///   so the same phase and seed always give the same absolute schedule.
    /// - `seed` selects the jitter sequence.
    ///
    /// Fails when the range is empty or non-positive, when the duration cannot
    /// fit inside the shortest jittered gap, or when the duration is outside
    /// the natural bound.
    pub fn new(
        interval_range: (Tick, Tick),
        duration: Tick,
        phase: Tick,
        seed: u64,
    ) -> Result<Self, FaceError> {
        let (min, max) = interval_range;
        if min.raw() <= 0 || max.raw() < min.raw() {
            return Err(FaceError::InvalidBlinkTiming {
                field: "interval_range",
            });
        }
        if duration.raw() < 1_000 || duration.raw() > 500_000 {
            return Err(FaceError::InvalidBlinkTiming { field: "duration" });
        }
        let interval = Tick::new(min.raw() / 2 + max.raw() / 2 + (min.raw() % 2 + max.raw() % 2) / 2);
        let jitter = Tick::new((max.raw() - min.raw()) / 2);
        if duration.raw() + 2 * jitter.raw() >= interval.raw() {
            return Err(FaceError::InvalidBlinkTiming {
                field: "duration",
            });
        }
        Ok(Self {
            interval_range,
            duration,
            phase: phase.wrap(Tick::new(interval.raw())),
            seed,
            interval,
            jitter,
        })
    }

    /// Configured `(shortest, longest)` gap.
    pub const fn interval_range(&self) -> (Tick, Tick) {
        self.interval_range
    }

    /// Full blink duration.
    pub const fn duration(&self) -> Tick {
        self.duration
    }

    /// Phase offset of the schedule.
    pub const fn phase(&self) -> Tick {
        self.phase
    }

    /// Seed of the jitter sequence.
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Nominal gap between blink starts.
    pub const fn interval(&self) -> Tick {
        self.interval
    }

    /// Maximum deviation of a start from its nominal slot.
    pub const fn jitter(&self) -> Tick {
        self.jitter
    }

    /// Absolute start tick of blink `index`.
    ///
    /// Negative indices are valid and describe blinks before the phase offset.
    /// The arithmetic saturates, so absurd indices cannot wrap time.
    pub fn blink_start(&self, index: i64) -> Tick {
        let interval = self.interval.raw();
        let jitter = self.jitter.raw();
        let span = (2 * jitter + 1) as u64;
        let offset = (hash2(self.seed, index as u64) % span) as i64 - jitter;
        let start = index
            .saturating_mul(interval)
            .saturating_add(offset)
            .saturating_add(self.phase.raw());
        Tick::new(start)
    }

    /// Lid weight for `tick`, in `[0, 1]`.
    ///
    /// Exactly `0.0` outside a blink, exactly `1.0` across the hold, and
    /// continuous at both ends of the blink.
    pub fn sample(&self, tick: Tick) -> f32 {
        let interval = self.interval.raw().max(1);
        let offset = tick.raw().saturating_sub(self.phase.raw());
        let slot = offset.div_euclid(interval);
        for candidate in [slot.saturating_sub(1), slot, slot.saturating_add(1)] {
            let start = self.blink_start(candidate);
            let local = tick.raw().saturating_sub(start.raw());
            if local >= 0 && local < self.duration.raw() {
                return self.envelope(local);
            }
        }
        0.0
    }

    /// Returns `true` when a blink is in progress at `tick`.
    pub fn is_blinking(&self, tick: Tick) -> bool {
        self.sample(tick) > 0.0
    }

    /// Lid weight `local` ticks into a blink.
    fn envelope(&self, local: i64) -> f32 {
        let duration = self.duration.raw().max(1);
        let attack = (duration * ATTACK_PER_MILLE / 1_000).max(1);
        let release = (duration * RELEASE_PER_MILLE / 1_000).max(1);
        let rise = smoothstep(local as f32 / attack as f32);
        let fall = smoothstep((duration - local) as f32 / release as f32);
        rise.min(fall)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::TICKS_PER_SECOND;

    fn driver(seed: u64) -> BlinkDriver {
        BlinkDriver::new(
            (Tick::new(2 * TICKS_PER_SECOND), Tick::new(4 * TICKS_PER_SECOND)),
            Tick::new(120_000),
            Tick::ZERO,
            seed,
        )
        .unwrap()
    }

    #[test]
    fn envelope_reaches_zero_and_one() {
        let blink = driver(1);
        let start = blink.blink_start(0);
        assert_eq!(blink.sample(start), 0.0);
        assert_eq!(blink.sample(start + Tick::new(120_000)), 0.0);
        assert!(blink.sample(start + Tick::new(119_999)) < 1.0e-3);
        let peak = blink.sample(start + Tick::new(60_000));
        assert!((peak - 1.0).abs() < 1.0e-6, "peak was {peak}");
        let mid_attack = blink.sample(start + Tick::new(20_000));
        assert!(mid_attack > 0.0 && mid_attack < 1.0, "mid was {mid_attack}");
        assert_eq!(blink.sample(start - Tick::new(1)), 0.0);
    }

    #[test]
    fn at_most_one_blink_and_bounded_duration() {
        let blink = driver(2);
        let interval = blink.interval().raw();
        let duration = blink.duration().raw();
        let mut active_since: Option<i64> = None;
        let mut blinks = 0;
        for tick in -interval..=(interval * 20) {
            let weight = blink.sample(Tick::new(tick));
            assert!((0.0..=1.0).contains(&weight));
            match (weight > 0.0, active_since) {
                (true, None) => {
                    blinks += 1;
                    active_since = Some(tick);
                }
                (true, Some(since)) => assert!(
                    tick - since < duration,
                    "blink at {since} lasted past its duration"
                ),
                (false, Some(since)) => {
                    assert!(tick - since <= duration, "blink at {since} overran");
                    active_since = None;
                }
                (false, None) => {}
            }
        }
        assert!(blinks >= 5, "expected several blinks, saw {blinks}");
        assert!(active_since.is_none());
    }

    #[test]
    fn schedule_is_deterministic_from_seed() {
        let a = driver(3);
        let b = driver(3);
        let c = driver(4);
        let mut differs = false;
        for step in 0..2_000 {
            let tick = Tick::new(step * 10_000);
            assert_eq!(a.sample(tick), b.sample(tick));
            differs |= (a.sample(tick) - c.sample(tick)).abs() > 1.0e-9;
        }
        assert!(differs, "different seeds must produce different schedules");
        for index in -3..3 {
            assert_eq!(a.blink_start(index), b.blink_start(index));
        }
    }

    #[test]
    fn phase_shifts_the_schedule() {
        let base = driver(5);
        let shifted = BlinkDriver::new(
            base.interval_range(),
            base.duration(),
            Tick::new(base.interval().raw() / 2),
            5,
        )
        .unwrap();
        assert_eq!(
            shifted.sample(base.blink_start(0) + Tick::new(base.interval().raw() / 2 + 60_000)),
            base.sample(base.blink_start(0) + Tick::new(60_000))
        );
    }

    #[test]
    fn validates_timing() {
        let duration = Tick::new(120_000);
        assert!(matches!(
            BlinkDriver::new((Tick::ZERO, Tick::new(1_000)), duration, Tick::ZERO, 0).unwrap_err(),
            FaceError::InvalidBlinkTiming { field: "interval_range" }
        ));
        assert!(matches!(
            BlinkDriver::new(
                (Tick::new(1_000), Tick::new(2_000)),
                duration,
                Tick::ZERO,
                0
            )
            .unwrap_err(),
            FaceError::InvalidBlinkTiming { .. }
        ));
        assert!(matches!(
            BlinkDriver::new(
                (Tick::new(2_000_000), Tick::new(4_000_000)),
                Tick::new(0),
                Tick::ZERO,
                0
            )
            .unwrap_err(),
            FaceError::InvalidBlinkTiming { field: "duration" }
        ));
    }
}
