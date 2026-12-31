//! Crowd phase de-synchronisation (design §12.5, `FX-09`).
//!
//! A crowd of instances that all play the same clip from phase zero marches in
//! lockstep, which reads as obviously synthetic. §12.5 fixes the initial phase
//! per instance:
//!
//! ```text
//! phase(entity) = (entity · φ⁻¹) mod 1
//! ```
//!
//! The golden-ratio conjugate is the classic low-discrepancy generator: any
//! prefix of the sequence is spread almost uniformly over `[0, 1)`, so no two
//! instances line up and no clump forms as the crowd grows. It is also *stable*
//! under insertion: a new entity's phase does not depend on how many entities
//! already exist, so streaming a crowd in and out never re-phases the ones
//! already visible.
//!
//! # Exactness
//!
//! The offset is computed as an integer multiple of `φ⁻¹` scaled by
//! [`PHASE_DENOMINATOR`] and handed to [`RationalPhase`], so the phase is an
//! exact rational — the same representation [`SlotPhases`] stores and advances.
//! No `f32` is involved, so two clients computing the same entity id agree
//! bit-for-bit, which deterministic replay requires (§19.3).
//!
//! The step is `round(φ⁻¹ · PHASE_DENOMINATOR)`. Because it is coprime with the
//! denominator the sequence visits `PHASE_DENOMINATOR` distinct phases before
//! repeating, so collisions are impossible for any real crowd size.

use prism_anim_core::ids::MAX_SLOTS_PER_CHARACTER;
use prism_anim_core::SlotIndex;

use crate::phase::{RationalPhase, SlotPhases};

/// The golden-ratio conjugate, `1 / φ ≈ 0.618`.
///
/// Exposed as an `f64` for tests and tooling that want to compare a spread
/// against the ideal; the crate's phases are computed from `GOLDEN_STEP`
/// exactly, never from this value.
pub const GOLDEN_RATIO_CONJUGATE: f64 = 0.618_033_988_749_894_8;

/// Denominator of every offset this module produces.
///
/// `u32::MAX` is the largest denominator [`RationalPhase`] accepts, so this is
/// the finest phase resolution available.
pub const PHASE_DENOMINATOR: u64 = u32::MAX as u64;

/// `round(φ⁻¹ · PHASE_DENOMINATOR)`.
///
/// The multiplicative step of the van der Corput sequence in base `φ`; coprime
/// with [`PHASE_DENOMINATOR`], so `entity` maps injectively onto `[0, 1)` for
/// the first `PHASE_DENOMINATOR` ids.
const GOLDEN_STEP: u128 = 2_654_435_768;

/// The initial phase of a crowd instance.
///
/// `phase = (entity_id · φ⁻¹) mod 1`, computed exactly.
///
/// Entity `0` maps to phase zero, entity `1` to `0.618…`, and so on; the
/// sequence never repeats for any id a real scene will reach.
#[must_use]
pub fn phase_offset(entity_id: u64) -> RationalPhase {
    let numerator = (u128::from(entity_id) * GOLDEN_STEP) % u128::from(PHASE_DENOMINATOR);
    let numerator = u64::try_from(numerator).unwrap_or(0);
    RationalPhase::new(numerator, PHASE_DENOMINATOR).unwrap_or(RationalPhase::ZERO)
}

/// The offsets of a batch of entities.
///
/// This is an iterator, not a `Vec`, so filling a crowd's phase table costs no
/// allocation on the scheduling path.
pub fn phase_offsets<'a>(entity_ids: &'a [u64]) -> impl Iterator<Item = RationalPhase> + 'a {
    entity_ids.iter().copied().map(phase_offset)
}

/// A fresh slot-phase table for `entity_id`: every slot starts at the entity's
/// offset.
///
/// Slots of one entity share the offset — it rotates the authored sync group as
/// a whole and preserves the relative phases between its slots. Only the entity
/// level is de-synchronised, which is what `FX-09` asks for.
#[must_use]
pub fn initial_phases(entity_id: u64) -> SlotPhases {
    let mut phases = SlotPhases::new();
    offset_slots(&mut phases, entity_id);
    phases
}

/// Advances every slot of `phases` by `entity_id`'s offset.
///
/// Returns how many slots were written. Safe to call once per entity when it
/// spawns; the offset wraps inside the unit interval, so a slot already at a
/// non-zero phase keeps its position relative to its group.
pub fn offset_slots(phases: &mut SlotPhases, entity_id: u64) -> usize {
    let offset = phase_offset(entity_id);
    let mut written = 0_usize;
    for index in 0..MAX_SLOTS_PER_CHARACTER {
        let slot = SlotIndex(index);
        let shifted = phases.get(slot).advance(offset);
        if phases.set(slot, shifted) {
            written = written.saturating_add(1);
        }
    }
    written
}

/// The smallest forward gap between consecutive offsets, wrapping at one.
///
/// Use this to validate a crowd configuration: a set of phases generated from
/// distinct entity ids should have a minimum gap close to `1 / count`, and a
/// duplicate or a bad generator shows up immediately as a zero gap. Returns
/// `None` for fewer than two offsets.
///
/// This sorts a copy of the input, so it is a diagnostics helper, not part of
/// the spawn path.
#[must_use]
pub fn min_gap(offsets: &[RationalPhase]) -> Option<RationalPhase> {
    if offsets.len() < 2 {
        return None;
    }
    let mut sorted: Vec<RationalPhase> = offsets.to_vec();
    sorted.sort_unstable();
    let mut best: Option<RationalPhase> = None;
    for (index, current) in sorted.iter().copied().enumerate() {
        let next = sorted.get(index + 1).copied().unwrap_or(sorted[0]);
        let gap = current.forward_distance(next);
        best = Some(best.map_or(gap, |value| value.min(gap)));
    }
    best
}

/// A conservative lower bound on the minimum gap of `count` golden-ratio
/// phases, for comparison with [`min_gap`].
///
/// The three-gap theorem makes the gaps of a golden-ratio sequence take three
/// values whose smallest member is close to `1 / (2.3 · count)` for the counts a
/// crowd uses. `1 / (8 · count)` sits safely below that yet still far above the
/// `1 / count²` a set of independent random phases would produce, so a test can
/// distinguish a real de-synchronisation from an accidental one.
#[must_use]
pub fn golden_min_gap_bound(count: usize) -> Option<RationalPhase> {
    let denominator = u64::try_from(count).ok()?.checked_mul(8)?;
    RationalPhase::new(1, denominator).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn offsets_follow_the_golden_ratio() {
        for entity_id in 0..32_u64 {
            let expected = (entity_id as f64 * GOLDEN_RATIO_CONJUGATE).fract();
            let actual = phase_offset(entity_id).as_f64();
            assert!(
                (actual - expected).abs() < 1e-7,
                "entity {entity_id}: {actual} vs {expected}"
            );
            assert!((0.0..1.0).contains(&actual));
        }
    }

    #[test]
    fn offsets_are_distinct() {
        let offsets: Vec<RationalPhase> = (0..1_000_u64).map(phase_offset).collect();
        let unique: HashSet<(u64, u64)> = offsets.iter().map(|p| (p.num(), p.den())).collect();
        assert_eq!(unique.len(), offsets.len());
    }

    #[test]
    fn a_crowd_is_spread_low_discrepancy() {
        let offsets: Vec<RationalPhase> = (0..64_u64).map(phase_offset).collect();
        let gap = min_gap(&offsets).expect("gap");
        let bound = golden_min_gap_bound(offsets.len()).expect("bound");
        assert!(
            gap >= bound,
            "minimum gap {gap:?} fell below the golden-ratio bound {bound:?}"
        );
        // Well above what independent random phases would give (1 / count²).
        let random_min = RationalPhase::new(1, 64 * 64).expect("random");
        assert!(gap >= random_min);
    }

    #[test]
    fn slots_are_offset_and_preserve_relative_phases() {
        let mut phases = SlotPhases::new();
        assert!(phases.set(SlotIndex(0), RationalPhase::HALF));

        let written = offset_slots(&mut phases, 7);
        assert_eq!(written, phases.len());

        let offset = phase_offset(7);
        let half = phases.get(SlotIndex(0));
        let zero = phases.get(SlotIndex(1));
        assert!((half.as_f64() - (0.5 + offset.as_f64()) % 1.0).abs() < 1e-7);
        assert!((zero.as_f64() - offset.as_f64()).abs() < 1e-7);

        // Every slot of a fresh table holds the entity offset.
        let fresh = initial_phases(7);
        for index in 0..phases.len() {
            let slot = SlotIndex(u8::try_from(index).expect("slot"));
            assert_eq!(fresh.get(slot), offset);
        }
    }
}
