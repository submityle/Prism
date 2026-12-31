//! Authoritative integer time for animation.
//!
//! Two rules keep the engine deterministic and drift-free:
//!
//! 1. **Ticks are integers.** [`Tick`] is an `i64` microsecond tick; no float
//!    ever enters the authoritative timeline, so N peers replaying the same
//!    rates land on bit-identical ticks.
//! 2. **Rates are rationals.** [`Rational`] playback rates advance through
//!    [`PlaybackCursor`], which keeps an integer remainder across frames
//!    instead of multiplying a float delta by an elapsed time. Slow-motion
//!    and speed ramps therefore never accumulate drift.
//!
//! [`Phase`] is the normalised counterpart used by sync markers, montage
//! sections and blend spaces; it always lies in `[0, 1)`.

use crate::error::{AnimError, AnimResult};
use core::fmt;

/// Ticks per second of the authoritative timeline (microseconds).
///
/// `1_000_000` gives sub-microsecond authoring precision while an `i64`
/// still spans ~292 000 years of ticks.
pub const TICKS_PER_SECOND: i64 = 1_000_000;

/// An instant or duration on the animation timeline, in microseconds.
///
/// Durations are represented as the difference of two ticks, so the same
/// type serves both roles and no unit confusion is possible.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Tick(pub i64);

impl Tick {
    /// The zero instant.
    pub const ZERO: Self = Self(0);

    /// One second of ticks.
    pub const ONE_SECOND: Self = Self(TICKS_PER_SECOND);

    /// Creates a tick from a raw microsecond count.
    pub const fn new(raw: i64) -> Self {
        Self(raw)
    }

    /// Raw microsecond count.
    pub const fn raw(self) -> i64 {
        self.0
    }

    /// Converts seconds to ticks, rounding to nearest.
    ///
    /// Authoring input only; never used to advance a running timeline.
    pub fn from_seconds(seconds: f64) -> Self {
        if !seconds.is_finite() {
            return Self::ZERO;
        }
        Self((seconds * TICKS_PER_SECOND as f64).round() as i64)
    }

    /// Converts ticks to seconds.
    pub fn to_seconds(self) -> f64 {
        self.0 as f64 / TICKS_PER_SECOND as f64
    }

    /// Converts ticks to an `f32` number of seconds (render/debug boundary).
    pub fn to_seconds_f32(self) -> f32 {
        self.0 as f32 / TICKS_PER_SECOND as f32
    }

    /// Returns the later of two ticks.
    pub const fn max(self, other: Self) -> Self {
        if self.0 >= other.0 { self } else { other }
    }

    /// Returns the earlier of two ticks.
    pub const fn min(self, other: Self) -> Self {
        if self.0 <= other.0 { self } else { other }
    }

    /// Clamps into `[min, max]`; the range is normalised if reversed.
    pub const fn clamp(self, min: Self, max: Self) -> Self {
        let (lo, hi) = if min.0 <= max.0 {
            (min.0, max.0)
        } else {
            (max.0, min.0)
        };
        if self.0 < lo {
            Self(lo)
        } else if self.0 > hi {
            Self(hi)
        } else {
            self
        }
    }

    /// Saturating addition, so an absurd clip duration cannot wrap time.
    pub const fn saturating_add(self, other: Self) -> Self {
        Self(self.0.saturating_add(other.0))
    }

    /// Saturating subtraction.
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }

    /// Wraps this tick into `[0, duration)`, handling negatives.
    ///
    /// Returns `ZERO` for a non-positive duration rather than dividing by
    /// zero.
    pub const fn wrap(self, duration: Self) -> Self {
        if duration.0 <= 0 {
            return Self::ZERO;
        }
        Self(self.0.rem_euclid(duration.0))
    }
}

impl core::ops::Add for Tick {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl core::ops::Sub for Tick {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl core::ops::AddAssign for Tick {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl fmt::Debug for Tick {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tick({} = {:.6}s)", self.0, self.to_seconds())
    }
}

/// An exact playback rate expressed as `num / den`.
///
/// `den` is always positive; construction rejects zero and normalises the
/// sign so comparisons and printing are predictable.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i64,
    den: i64,
}

impl Rational {
    /// The identity rate (`1/1`).
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// The frozen rate (`0/1`).
    pub const ZERO: Self = Self { num: 0, den: 1 };

    /// Creates a rate, rejecting a zero denominator.
    pub fn new(num: i64, den: i64) -> AnimResult<Self> {
        if den == 0 {
            return Err(AnimError::malformed("playback rate denominator is zero"));
        }
        if den < 0 {
            Ok(Self {
                num: -num,
                den: -den,
            })
        } else {
            Ok(Self { num, den })
        }
    }

    /// Numerator of the reduced-free representation.
    pub const fn num(self) -> i64 {
        self.num
    }

    /// Denominator, always positive.
    pub const fn den(self) -> i64 {
        self.den
    }

    /// Floating approximation, for UI display and debug output only.
    pub fn as_f32(self) -> f32 {
        self.num as f32 / self.den as f32
    }

    /// Returns `true` when the rate advances time backwards.
    pub const fn is_reverse(self) -> bool {
        self.num < 0
    }

    /// Returns the inverse rate, or `None` for a zero rate.
    pub fn inverse(self) -> Option<Self> {
        if self.num == 0 {
            return None;
        }
        Self::new(self.den, self.num).ok()
    }
}

impl fmt::Debug for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Rational({}/{})", self.num, self.den)
    }
}

/// Advances an integer [`Tick`] by a rational rate without drift.
///
/// The cursor stores the remainder of the last division, so advancing by one
/// tick at rate `1/3` yields the tick sequence `0, 0, 1, 1, 1, 2, …`
/// exactly, rather than accumulating float error. This is the mechanism
/// behind deterministic speed ramps and the `D0` replay guarantee.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaybackCursor {
    tick: Tick,
    /// Remainder in units of `1/den` of a tick, always in `[0, den)`.
    remainder: i64,
    /// Denominator the remainder is expressed in.
    rem_den: i64,
}

impl PlaybackCursor {
    /// Creates a cursor positioned at `start`.
    pub const fn new(start: Tick) -> Self {
        Self {
            tick: start,
            remainder: 0,
            rem_den: 1,
        }
    }

    /// Current position.
    pub const fn tick(self) -> Tick {
        self.tick
    }

    /// Repositions the cursor and drops any fractional remainder.
    pub fn seek(&mut self, tick: Tick) {
        self.tick = tick;
        self.remainder = 0;
        self.rem_den = 1;
    }

    /// Advances by `delta` ticks scaled by `rate`, returning the new position.
    ///
    /// Uses integer maths throughout; `delta` is expected to be the frame's
    /// tick delta (never a float duration).
    pub fn advance(&mut self, delta: Tick, rate: Rational) -> Tick {
        self.advance_by(delta.raw(), rate)
    }

    /// Advances by a raw tick delta.
    pub fn advance_by(&mut self, delta_ticks: i64, rate: Rational) -> Tick {
        let den = rate.den();
        // Express the carried remainder in the new denominator.
        let carried = if self.rem_den == den {
            self.remainder as i128
        } else {
            (self.remainder as i128 * den as i128) / self.rem_den as i128
        };
        let numer = delta_ticks as i128 * rate.num() as i128 + carried;
        let step = numer.div_euclid(den as i128);
        let rem = numer.rem_euclid(den as i128);
        self.tick.0 = self.tick.0.saturating_add(step as i64);
        self.remainder = rem as i64;
        self.rem_den = den;
        self.tick
    }
}

/// A normalised timeline position in `[0, 1)`.
///
/// Used for sync markers, montage sections, blend spaces and group phase
/// offsets. Construction wraps, so `Phase::new(-0.25) == Phase::new(0.75)`,
/// and non-finite input becomes [`Phase::ZERO`] instead of poisoning a pose.
#[derive(Clone, Copy, Default, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct Phase(f32);

impl Phase {
    /// Phase zero.
    pub const ZERO: Self = Self(0.0);

    /// Phase one half (a literal, not a computed value, for determinism).
    pub const HALF: Self = Self(0.5);

    /// Creates a phase, wrapping into `[0, 1)`.
    pub fn new(value: f32) -> Self {
        if !value.is_finite() {
            return Self::ZERO;
        }
        let wrapped = value - value.floor();
        // `value.floor()` of a huge float can equal the value; and rounding
        // can produce exactly 1.0 for tiny negatives.
        if wrapped >= 1.0 || wrapped < 0.0 {
            Self::ZERO
        } else {
            Self(wrapped)
        }
    }

    /// The underlying value, always in `[0, 1)`.
    pub const fn get(self) -> f32 {
        self.0
    }

    /// Builds a phase from a tick position and a clip duration.
    ///
    /// A non-positive duration yields [`Phase::ZERO`].
    pub fn from_tick(tick: Tick, duration: Tick) -> Self {
        if duration.raw() <= 0 {
            return Self::ZERO;
        }
        Self::new(tick.wrap(duration).raw() as f32 / duration.raw() as f32)
    }

    /// Converts back to a tick inside `[0, duration)`.
    pub fn to_tick(self, duration: Tick) -> Tick {
        if duration.raw() <= 0 {
            return Tick::ZERO;
        }
        Tick((self.0 as f64 * duration.raw() as f64) as i64).wrap(duration)
    }

    /// Advances by whole and fractional cycles, wrapping.
    pub fn advance(self, cycles: f32) -> Self {
        Self::new(self.0 + cycles)
    }

    /// The shortest forward distance from `self` to `other`, in `[0, 1)`.
    pub fn forward_distance(self, other: Self) -> f32 {
        Self::new(other.0 - self.0).0
    }

    /// Mirrored phase (`1 - p`), used by mirroring and by the mirrored pass
    /// of paired animations.
    pub fn mirror(self) -> Self {
        Self::new(1.0 - self.0)
    }

    /// Returns `true` when the two phases are within `tolerance` of each
    /// other, taking the wrap into account.
    pub fn approx_eq(self, other: Self, tolerance: f32) -> bool {
        let d = self.forward_distance(other);
        d <= tolerance || 1.0 - d <= tolerance
    }
}

impl fmt::Debug for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Phase({:.6})", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_seconds_roundtrip() {
        let t = Tick::from_seconds(1.5);
        assert_eq!(t.raw(), TICKS_PER_SECOND + TICKS_PER_SECOND / 2);
        assert!((t.to_seconds() - 1.5).abs() < 1e-9);
    }

    #[test]
    fn non_finite_seconds_are_zero() {
        assert_eq!(Tick::from_seconds(f64::NAN), Tick::ZERO);
        assert_eq!(Tick::from_seconds(f64::INFINITY), Tick::ZERO);
    }

    #[test]
    fn tick_wrap_handles_negatives() {
        assert_eq!(Tick::new(-1).wrap(Tick::new(10)), Tick::new(9));
        assert_eq!(Tick::new(3).wrap(Tick::new(0)), Tick::ZERO);
    }

    #[test]
    fn rational_rejects_zero_denominator() {
        assert!(Rational::new(1, 0).is_err());
        assert_eq!(Rational::new(1, -2).unwrap().den(), 2);
    }

    #[test]
    fn playback_cursor_is_exact_for_thirds() {
        let mut cursor = PlaybackCursor::new(Tick::ZERO);
        let rate = Rational::new(1, 3).unwrap();
        let mut seen = Vec::new();
        for _ in 0..6 {
            seen.push(cursor.advance_by(1, rate).raw());
        }
        assert_eq!(seen, vec![0, 0, 1, 1, 1, 2]);
    }

    #[test]
    fn playback_cursor_reverses_symmetrically() {
        let rate = Rational::new(1, 3).unwrap();
        let mut fwd = PlaybackCursor::new(Tick::ZERO);
        for _ in 0..30 {
            fwd.advance_by(1, rate);
        }
        let mut back = PlaybackCursor::new(fwd.tick());
        for _ in 0..30 {
            back.advance_by(-1, rate);
        }
        assert_eq!(back.tick(), Tick::ZERO);
        assert_eq!(back.remainder, 0);
    }

    #[test]
    fn cursor_rate_change_keeps_remainder() {
        let mut cursor = PlaybackCursor::new(Tick::ZERO);
        cursor.advance_by(1, Rational::new(1, 3).unwrap());
        cursor.advance_by(1, Rational::new(1, 3).unwrap());
        assert_eq!(cursor.tick().raw(), 0);
        cursor.advance_by(1, Rational::new(2, 3).unwrap());
        // 1/3 + 1/3 + 2/3 = 4/3 ticks.
        assert_eq!(cursor.tick().raw(), 1);
    }

    #[test]
    fn phase_wraps_and_rejects_non_finite() {
        assert_eq!(Phase::new(1.25), Phase::new(0.25));
        assert_eq!(Phase::new(-0.25), Phase::new(0.75));
        assert_eq!(Phase::new(f32::NAN), Phase::ZERO);
        assert_eq!(Phase::new(0.999_999), Phase::new(0.999_999));
    }

    #[test]
    fn phase_mirror_is_involution() {
        let p = Phase::new(0.3);
        assert!(p.mirror().mirror().approx_eq(p, 1e-6));
    }

    #[test]
    fn phase_from_tick_roundtrip_is_close() {
        let duration = Tick::from_seconds(2.0);
        let p = Phase::from_tick(Tick::from_seconds(0.5), duration);
        assert!((p.get() - 0.25).abs() < 1e-6);
        let tick = p.to_tick(duration);
        assert!((tick.to_seconds() - 0.5).abs() < 1e-6);
    }
}
