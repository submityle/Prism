//! Exact rational slot phases, phase-sync correction and montage section jumps.
//!
//! # Why rationals
//!
//! A locomotion sync group keeps every slot's phase inside `[0, 1)`. Storing it
//! as an `f32` accumulates rounding error: after a few thousand frames two slots
//! that should share a phase disagree in the low mantissa bits, and a montage
//! section jump lands a tick or two off its authored frame. Design §8.4 fixes the
//! representation instead of the arithmetic: the phase is the exact rational
//! `num / den` with `0 <= num < den`, and every comparison or correction is done
//! by cross-multiplication on integers.
//!
//! # Invariants
//!
//! - [`RationalPhase::den`] is non-zero and at most `u32::MAX`, so the product of
//!   two denominators always fits in a `u64` and the sum/product of two
//!   cross-multiplications always fits in a `u128`.
//! - `num < den` always holds: constructing a phase wraps the numerator into the
//!   unit interval instead of rejecting it, which makes
//!   [`RationalPhase::new`] total for any non-zero denominator.
//! - Values are stored reduced when the reduced form fits, so
//!   `new(2, 4) == new(1, 2)`.
//! - A phase is never advanced by a float. [`SlotPhases::advance`] adds a
//!   rational, [`RationalPhase::to_tick`] is the *only* place a phase becomes an
//!   integer tick and it rounds by truncating one `u128` division.

use prism_anim_core::ids::MAX_SLOTS_PER_CHARACTER;
use prism_anim_core::{AnimError, AnimResult, SlotIndex, Tick};

/// Number of slots a [`SlotPhases`] table covers.
const SLOT_CAPACITY: usize = MAX_SLOTS_PER_CHARACTER as usize;

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

/// An exact phase in `[0, 1)` represented as `num / den`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RationalPhase {
    num: u64,
    den: u64,
}

impl RationalPhase {
    /// The zero phase (`0/1`).
    pub const ZERO: Self = Self { num: 0, den: 1 };

    /// The half phase (`1/2`).
    pub const HALF: Self = Self { num: 1, den: 2 };

    /// The quarter phase (`1/4`).
    pub const QUARTER: Self = Self { num: 1, den: 4 };

    /// Creates `num / den`, wrapping `num` into `[0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when `den` is zero or larger than
    /// `u32::MAX` (which would break the cross-multiplication bound).
    pub fn new(num: u64, den: u64) -> AnimResult<Self> {
        if den == 0 {
            return Err(AnimError::malformed("phase denominator is zero"));
        }
        if den > u64::from(u32::MAX) {
            return Err(AnimError::malformed("phase denominator exceeds u32"));
        }
        Ok(Self::from_scaled(u128::from(num), u128::from(den)))
    }

    /// Builds a phase from a scaled pair, wrapping and reducing it.
    fn from_scaled(num: u128, mut den: u128) -> Self {
        if den == 0 {
            return Self::ZERO;
        }
        let mut num = num % den;
        let divisor = gcd_u128(num, den);
        if divisor > 1 {
            num /= divisor;
            den /= divisor;
        }
        if den > u128::from(u32::MAX) {
            // Extremely fine phases cannot be represented exactly; degrade to the
            // finest denominator we can hold instead of losing the value.
            let scale = u128::from(u32::MAX);
            let scaled = num.saturating_mul(scale) / den;
            return Self {
                num: u64::try_from(scaled.min(scale - 1)).unwrap_or(0),
                den: u64::from(u32::MAX),
            };
        }
        Self {
            num: u64::try_from(num).unwrap_or(0),
            den: u64::try_from(den).unwrap_or(1),
        }
    }

    /// Numerator.
    #[must_use]
    pub const fn num(self) -> u64 {
        self.num
    }

    /// Denominator (never zero).
    #[must_use]
    pub const fn den(self) -> u64 {
        self.den
    }

    /// Reports whether the phase is exactly zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    /// Converts a fraction to a phase, quantized to millionths.
    ///
    /// Values outside `[0, 1)` are wrapped, so `-0.25` and `0.75` agree. The
    /// resolution matches [`Tick`]'s microsecond grid, which is finer than any
    /// phase the animation data can express.
    #[must_use]
    pub fn from_f32(value: f32) -> Self {
        const DEN: u64 = 1_000_000;
        if !value.is_finite() {
            return Self::ZERO;
        }
        let wrapped = value.rem_euclid(1.0);
        let scaled = (f64::from(wrapped) * DEN as f64).round();
        let num = if scaled.is_nan() || scaled <= 0.0 || scaled >= DEN as f64 {
            0
        } else {
            scaled as u64
        };
        Self::from_scaled(u128::from(num), u128::from(DEN))
    }

    /// Converts the phase to `f32` for diagnostics or blending weights.
    #[must_use]
    pub fn as_f32(self) -> f32 {
        self.num as f32 / self.den as f32
    }

    /// Converts the phase to `f32` in double precision first, for tests.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Derives the phase of `tick` inside `duration`.
    ///
    /// # Note
    ///
    /// Use [`RationalPhase::from_f32`] instead when the source is already a
    /// fraction; this entry point exists for tick-domain callers.
    ///
    /// `tick` is wrapped into `[0, duration)` first, so a negative or post-roll
    /// tick still yields a phase in the unit interval.
    #[must_use]
    pub fn from_tick(tick: Tick, duration: Tick) -> Self {
        let span = duration.raw();
        if span <= 0 {
            return Self::ZERO;
        }
        let wrapped = tick.wrap(duration).raw();
        let den = u128::from(u32::MAX);
        if u128::try_from(span).map_or(true, |span| span > den) {
            // The clip is longer than the largest representable denominator;
            // scale the wrapped tick into the representable range.
            let scaled = u128::try_from(wrapped)
                .unwrap_or(0)
                .saturating_mul(den)
                / u128::try_from(span).unwrap_or(1);
            return Self::from_scaled(scaled, den);
        }
        Self::from_scaled(
            u128::try_from(wrapped).unwrap_or(0),
            u128::try_from(span).unwrap_or(1),
        )
    }

    /// Converts the phase back to a tick inside `duration` (truncating).
    #[must_use]
    pub fn to_tick(self, duration: Tick) -> Tick {
        let span = duration.raw();
        if span <= 0 {
            return Tick::ZERO;
        }
        let scaled = (u128::from(self.num) * u128::try_from(span).unwrap_or(1))
            / u128::from(self.den.max(1));
        match i64::try_from(scaled) {
            Ok(value) => Tick::new(value).wrap(duration),
            Err(_) => Tick::ZERO,
        }
    }

    /// Returns the exact forward distance from `self` to `other`, modulo one.
    ///
    /// A positive result always means "advance by this much to reach `other`",
    /// which is what phase sync needs: the result is never the long way round.
    #[must_use]
    pub fn forward_distance(self, other: Self) -> Self {
        let den = u128::from(self.den) * u128::from(other.den);
        let from = u128::from(self.num) * u128::from(other.den);
        let to = u128::from(other.num) * u128::from(self.den);
        let num = if to >= from { to - from } else { den - (from - to) };
        Self::from_scaled(num, den)
    }

    /// Adds another phase, wrapping at one cycle.
    #[must_use]
    pub fn advance(self, delta: Self) -> Self {
        let den = u128::from(self.den) * u128::from(delta.den);
        let num = u128::from(self.num) * u128::from(delta.den)
            + u128::from(delta.num) * u128::from(self.den);
        Self::from_scaled(num, den)
    }

    /// Reports whether two phases are within `tolerance` cycles of each other on
    /// the shortest path around the cycle.
    #[must_use]
    pub fn approx_eq(self, other: Self, tolerance: f32) -> bool {
        let forward = self.forward_distance(other).as_f32();
        forward.min(1.0 - forward) <= tolerance.max(0.0)
    }
}

impl PartialOrd for RationalPhase {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RationalPhase {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        let left = u128::from(self.num) * u128::from(other.den);
        let right = u128::from(other.num) * u128::from(self.den);
        left.cmp(&right)
    }
}

/// Phase ownership for the slots of one character.
///
/// Each slot owns exactly one phase (design §8.4). Movement slots advance their
/// own phase from their own clip; a sync group then pulls the followers toward
/// their leader through [`SlotPhases::sync_toward`], and a montage steers its
/// slot with an exact section phase through [`SlotPhases::jump_to_section`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPhases {
    phases: [RationalPhase; SLOT_CAPACITY],
}

impl Default for SlotPhases {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotPhases {
    /// Creates a table with every slot at phase zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phases: [RationalPhase::ZERO; SLOT_CAPACITY],
        }
    }

    /// Number of slot phases owned.
    #[must_use]
    pub const fn len(&self) -> usize {
        SLOT_CAPACITY
    }

    /// Reports whether the table covers no slots (never true).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        SLOT_CAPACITY == 0
    }

    /// Phase of `slot`; out-of-range slots read as zero.
    #[must_use]
    pub fn get(&self, slot: SlotIndex) -> RationalPhase {
        self.phases
            .get(slot.get() as usize)
            .copied()
            .unwrap_or(RationalPhase::ZERO)
    }

    /// Writes the phase of `slot`. Returns `false` when the slot is out of range.
    pub fn set(&mut self, slot: SlotIndex, phase: RationalPhase) -> bool {
        match self.phases.get_mut(slot.get() as usize) {
            Some(cell) => {
                *cell = phase;
                true
            }
            None => false,
        }
    }

    /// Advances `slot` by `ticks` of its own clip of length `duration`.
    ///
    /// Returns the resulting phase, or `None` when the slot is out of range.
    pub fn advance(
        &mut self,
        slot: SlotIndex,
        ticks: Tick,
        duration: Tick,
    ) -> Option<RationalPhase> {
        let current = self.get(slot);
        let next = current.advance(RationalPhase::from_tick(ticks, duration));
        self.set(slot, next).then_some(next)
    }

    /// Pulls `follower` toward `leader` by at most `max_correction`.
    ///
    /// The correction is the shortest *forward* distance, so the follower never
    /// overshoots the leader: the returned distance shrinks monotonically and
    /// reaches zero instead of oscillating. Returns the correction applied.
    pub fn sync_toward(
        &mut self,
        leader: SlotIndex,
        follower: SlotIndex,
        max_correction: RationalPhase,
    ) -> RationalPhase {
        let leader_phase = self.get(leader);
        let follower_phase = self.get(follower);
        let distance = follower_phase.forward_distance(leader_phase);
        let correction = if distance <= max_correction {
            distance
        } else {
            max_correction
        };
        self.set(follower, follower_phase.advance(correction));
        correction
    }

    /// Snaps `slot` onto an authored section phase.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::InvalidReference`] when `section` is out of range and
    /// [`AnimError::malformed`] when the slot index is invalid.
    pub fn jump_to_section(
        &mut self,
        slot: SlotIndex,
        sections: &[RationalPhase],
        section: u32,
    ) -> AnimResult<RationalPhase> {
        let phase = sections
            .get(section as usize)
            .copied()
            .ok_or(AnimError::InvalidReference {
                kind: "montage section",
            })?;
        if !self.set(slot, phase) {
            return Err(AnimError::malformed("montage slot out of range"));
        }
        Ok(phase)
    }
}

/// Stateless helpers for phase sync, for callers that own their phases directly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseSync;

impl PhaseSync {
    /// The correction that would pull `follower` toward `leader` without
    /// overshooting.
    #[must_use]
    pub fn correction(
        leader: RationalPhase,
        follower: RationalPhase,
        max_correction: RationalPhase,
    ) -> RationalPhase {
        let distance = follower.forward_distance(leader);
        if distance <= max_correction {
            distance
        } else {
            max_correction
        }
    }

    /// The shortest forward distance from `follower` to `leader`.
    #[must_use]
    pub fn distance(leader: RationalPhase, follower: RationalPhase) -> RationalPhase {
        follower.forward_distance(leader)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phase(num: u64, den: u64) -> RationalPhase {
        RationalPhase::new(num, den).expect("phase")
    }

    #[test]
    fn reduces_and_wraps() {
        assert_eq!(phase(2, 4), phase(1, 2));
        assert_eq!(phase(0, 7), RationalPhase::ZERO);
        assert_eq!(phase(9, 4), phase(1, 4));
        assert_eq!(phase(4, 4), RationalPhase::ZERO);
    }

    #[test]
    fn rejects_bad_denominators() {
        assert!(RationalPhase::new(1, 0).is_err());
        assert!(RationalPhase::new(1, u64::from(u32::MAX) + 1).is_err());
    }

    #[test]
    fn ordering_is_numeric() {
        assert!(phase(1, 4) < phase(1, 3));
        assert!(phase(3, 4) > phase(2, 3));
        assert_eq!(phase(1, 2), RationalPhase::HALF);
    }

    #[test]
    fn forward_distance_is_shortest_forward() {
        let lead = phase(1, 10);
        let trail = phase(9, 10);
        let distance = trail.forward_distance(lead);
        assert_eq!(distance, phase(1, 5));
        assert_eq!(lead.forward_distance(lead), RationalPhase::ZERO);
        assert_eq!(lead.forward_distance(phase(3, 10)), phase(1, 5));
    }

    #[test]
    fn tick_round_trip_is_exact_for_thirds() {
        let duration = Tick::from_seconds(1.0);
        let phase = RationalPhase::from_tick(Tick::new(1), Tick::new(3));
        assert_eq!(phase, RationalPhase::new(1, 3).expect("third"));
        assert_eq!(phase.to_tick(duration), Tick::new(333_333));
        let third = phase;
        assert_eq!(third.advance(third).advance(third), RationalPhase::ZERO);
        assert!(RationalPhase::from_tick(Tick::new(333_333), duration).approx_eq(phase, 1.0e-6));
    }

    #[test]
    fn phase_sync_converges_without_overshoot() {
        let mut phases = SlotPhases::new();
        let leader = SlotIndex::new(0);
        let follower = SlotIndex::new(1);
        phases.set(leader, phase(9, 10));
        phases.set(follower, phase(1, 10));
        let max = phase(2, 10);

        let mut previous = phases.get(follower).forward_distance(phases.get(leader));
        for _ in 0..32 {
            let correction = phases.sync_toward(leader, follower, max);
            assert!(correction <= max, "correction {correction:?} exceeded cap");
            let distance = phases.get(follower).forward_distance(phases.get(leader));
            assert!(
                distance <= previous,
                "distance grew from {previous:?} to {distance:?}"
            );
            previous = distance;
        }
        assert_eq!(phases.get(follower), phases.get(leader));
        assert!(previous.is_zero());
    }

    #[test]
    fn phase_sync_never_passes_the_leader() {
        let mut phases = SlotPhases::new();
        let leader = SlotIndex::new(0);
        let follower = SlotIndex::new(1);
        phases.set(leader, phase(5, 10));
        phases.set(follower, RationalPhase::ZERO);
        // Cap above the remaining distance must clamp to the distance, not jump.
        let correction = phases.sync_toward(leader, follower, phase(9, 10));
        assert_eq!(correction, phase(5, 10));
        assert_eq!(phases.get(follower), phases.get(leader));
    }

    #[test]
    fn section_jump_is_exact() {
        let mut phases = SlotPhases::new();
        let slot = SlotIndex::new(2);
        let sections = [RationalPhase::ZERO, phase(1, 3), phase(2, 3)];
        let landed = phases
            .jump_to_section(slot, &sections, 1)
            .expect("jump");
        assert_eq!(landed, phase(1, 3));
        assert_eq!(phases.get(slot).to_tick(Tick::new(900_000)), Tick::new(300_000));
        assert!(phases.jump_to_section(slot, &sections, 3).is_err());
        assert!(phases.jump_to_section(SlotIndex::new(200), &sections, 0).is_err());
    }

    #[test]
    fn slot_advance_wraps() {
        let mut phases = SlotPhases::new();
        let slot = SlotIndex::new(0);
        let duration = Tick::from_seconds(2.0);
        let advanced = phases
            .advance(slot, Tick::from_seconds(1.0), duration)
            .expect("advance");
        assert_eq!(advanced, RationalPhase::HALF);
        let wrapped = phases
            .advance(slot, Tick::from_seconds(2.0), duration)
            .expect("advance");
        assert_eq!(wrapped, RationalPhase::HALF);
        assert!(phases.advance(SlotIndex::new(200), Tick::ZERO, duration).is_none());
    }
}
