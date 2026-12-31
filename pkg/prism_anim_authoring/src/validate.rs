//! Validation: the single gate between editor data and runtime data.
//!
//! Design §22.1 requires the import path to reject a bad asset and locate the
//! failure "to the track and frame", and to never hand a half-validated product
//! to the runtime. [`MontageAsset::validate`] is that gate: it returns a
//! [`ValidatedMontage`] — a distinct type the runtime, the notify compiler and
//! the text writer all consume — so "validated" is a property of the type, not a
//! convention.
//!
//! # Order matters
//!
//! Checks run in a fixed order (durations, identity, sections, layout, links,
//! cycles, slots, transitions, notifies) and each stage reports the *first*
//! failure it finds while iterating indices ascending. Two consequences follow:
//! a montage with several problems always reports the same one, and the report
//! is reproducible across machines, which is what makes golden diagnostics in CI
//! stable.
//!
//! # What validation does *not* do
//!
//! It does not load clips, sample poses or decide whether the gameplay intent is
//! sensible. It checks the montage against its own declared metadata: section
//! bounds against `duration`, section starts against `frame_duration` and, when
//! the montage is short enough for exact rationals (§8.4), against the exact
//! phase grid.

use alloc::boxed::Box;
use alloc::vec::Vec;

use prism_anim_core::ids::MAX_SLOTS_PER_CHARACTER;
use prism_anim_core::Tick;
use prism_anim_runtime::{AnimGraph, RationalPhase};

use crate::convert;
use crate::error::{AuthoringError, AuthoringResult};
use crate::montage::{check_token, MontageAsset, MAX_MONTAGE_SLOTS, MAX_SECTIONS, MAX_TRANSITIONS};
use crate::notify::{NotifyPlan, NotifySection};

/// A montage that passed every structural check.
///
/// Obtained only from [`MontageAsset::validate`]. It owns the asset (a validated
/// montage is a snapshot: later edits to the source require re-validation) and
/// caches the derived data the runtime needs — the exact phase of each section
/// and the compiled notify plan — so neither is recomputed per frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedMontage {
    /// The asset as validated.
    asset: Box<MontageAsset>,
    /// Exact phase of each section start inside the base clip, by section index.
    section_phases: Box<[RationalPhase]>,
    /// Compiled per-section notify lists.
    plan: NotifyPlan,
}

impl ValidatedMontage {
    /// The validated asset.
    #[must_use]
    pub fn asset(&self) -> &MontageAsset {
        &self.asset
    }

    /// Section count.
    #[must_use]
    pub fn section_count(&self) -> usize {
        self.asset.sections.len()
    }

    /// Exact phase of every section start, by section index.
    ///
    /// This is the `sections` argument of [`SlotPhases::jump_to_section`], which
    /// is why it is precomputed rather than derived per jump.
    ///
    /// [`SlotPhases::jump_to_section`]: prism_anim_runtime::SlotPhases::jump_to_section
    #[must_use]
    pub fn section_phases(&self) -> &[RationalPhase] {
        &self.section_phases
    }

    /// Exact phase of one section start.
    #[must_use]
    pub fn section_phase(&self, section: u32) -> Option<RationalPhase> {
        self.section_phases.get(section as usize).copied()
    }

    /// The compiled notify plan.
    #[must_use]
    pub fn notify_plan(&self) -> &NotifyPlan {
        &self.plan
    }

    /// The compiled notify entry for one section.
    #[must_use]
    pub fn notify_section(&self, section: u32) -> Option<&NotifySection> {
        self.plan.for_section(section)
    }

    /// The section covering `tick`, if any.
    #[must_use]
    pub fn section_at(&self, tick: Tick) -> Option<&NotifySection> {
        self.plan.section_at(tick)
    }

    /// Resolves a section name.
    ///
    /// # Errors
    ///
    /// Returns [`AuthoringError::UnknownSectionName`] when no section has that
    /// name.
    pub fn section_by_name(&self, name: &str) -> AuthoringResult<u32> {
        self.asset
            .sections
            .iter()
            .position(|section| &*section.name == name)
            .map(|index| index as u32)
            .ok_or_else(|| AuthoringError::UnknownSectionName { name: name.into() })
    }

    /// Emits the montage into a runtime graph where the mapping is unambiguous.
    ///
    /// See [`crate::convert`] for the supported subset.
    ///
    /// # Errors
    ///
    /// Returns [`AuthoringError::RuntimeUnsupported`] listing every part the
    /// graph node set cannot represent, or [`AuthoringError::RuntimeGraph`] when
    /// the graph itself rejected a node.
    pub fn to_runtime(&self, graph: &mut AnimGraph) -> AuthoringResult<()> {
        convert::emit(self, graph)
    }
}

impl MontageAsset {
    /// Validates this montage, returning the runtime-ready form.
    ///
    /// # Errors
    ///
    /// Returns the first [`AuthoringError`] in validation order; see the module
    /// documentation. Every `AUTH_*` code is stable.
    pub fn validate(&self) -> AuthoringResult<ValidatedMontage> {
        check_durations(self)?;
        check_identity(self)?;
        check_sections(self)?;
        check_overlap(self)?;
        check_links(self)?;
        if let Some(path) = find_cycle(&adjacency(self)) {
            return Err(AuthoringError::Cycle { path });
        }
        check_slots(self)?;
        check_transitions(self)?;
        let plan = NotifyPlan::compile(self)?;

        let mut section_phases = Vec::with_capacity(self.sections.len());
        for section in &self.sections {
            section_phases.push(RationalPhase::from_tick(section.start, self.duration));
        }

        Ok(ValidatedMontage {
            asset: Box::new(self.clone()),
            section_phases: section_phases.into_boxed_slice(),
            plan,
        })
    }
}

/// Durations must be positive before anything can be compared against them.
fn check_durations(asset: &MontageAsset) -> AuthoringResult<()> {
    if asset.duration.raw() <= 0 {
        return Err(AuthoringError::NonPositiveDuration {
            what: "montage.duration",
        });
    }
    if asset.frame_duration.raw() <= 0 {
        return Err(AuthoringError::NonPositiveDuration {
            what: "montage.frame_duration",
        });
    }
    Ok(())
}

/// Identity checks: the montage and its base clip must be real.
fn check_identity(asset: &MontageAsset) -> AuthoringResult<()> {
    check_token("montage.name", &asset.name)?;
    if asset.base_clip.is_sentinel() {
        return Err(AuthoringError::ClipReference {
            what: "montage.base_clip",
        });
    }
    Ok(())
}

/// Per-section structure: names, bounds, span and start alignment.
fn check_sections(asset: &MontageAsset) -> AuthoringResult<()> {
    if asset.sections.is_empty() {
        return Err(AuthoringError::EmptyMontage);
    }
    if asset.sections.len() > MAX_SECTIONS {
        return Err(AuthoringError::Limit {
            what: "sections",
            limit: MAX_SECTIONS as u64,
            actual: asset.sections.len() as u64,
        });
    }

    for (index, section) in asset.sections.iter().enumerate() {
        let index = index as u32;
        check_token("section.name", &section.name)?;
        for earlier in &asset.sections[..index as usize] {
            if earlier.name == section.name {
                return Err(AuthoringError::SectionDuplicateName { section: index });
            }
        }
        if section.start.raw() < 0
            || section.end.raw() > asset.duration.raw()
            || section.start.raw() > asset.duration.raw()
        {
            return Err(AuthoringError::SectionOutOfBounds { section: index });
        }
        if section.end.raw() <= section.start.raw() {
            return Err(AuthoringError::SectionEmpty { section: index });
        }
        if !section.unaligned_start {
            check_alignment(asset, section.start, index)?;
        }
    }
    Ok(())
}

/// A section start must land on the authoring frame grid and, when the clip is
/// short enough for exact phases, on the exact rational grid too.
///
/// The second condition is the one that matters for §8.6: a section jump
/// re-derives the phase from the section start and must do so with zero error.
/// A frame-aligned tick is not automatically phase-exact, and a montage whose
/// duration exceeds `u32::MAX` ticks cannot represent its phases exactly at all,
/// so exactness is only demanded in the representable range.
fn check_alignment(asset: &MontageAsset, start: Tick, section: u32) -> AuthoringResult<()> {
    let frame = asset.frame_duration.raw();
    if frame > 0 && start.raw() % frame != 0 {
        return Err(AuthoringError::SectionUnaligned { section });
    }
    let representable =
        u64::try_from(asset.duration.raw()).is_ok_and(|span| span <= u64::from(u32::MAX));
    if representable {
        let phase = RationalPhase::from_tick(start, asset.duration);
        if phase.to_tick(asset.duration) != start {
            return Err(AuthoringError::SectionUnaligned { section });
        }
    }
    Ok(())
}

/// Sections must not share ticks.
///
/// Checked on a start-sorted copy so the report names the earlier section first;
/// adjacent comparison is sufficient because sorted, non-overlapping intervals
/// are exactly the ones where every section starts at or after its predecessor's
/// end.
fn check_overlap(asset: &MontageAsset) -> AuthoringResult<()> {
    let mut order: Vec<(Tick, u32)> = asset
        .sections
        .iter()
        .enumerate()
        .map(|(index, section)| (section.start, index as u32))
        .collect();
    order.sort_unstable();
    for pair in order.windows(2) {
        let first = pair[0].1;
        let second = pair[1].1;
        let first_end = asset.sections[first as usize].end;
        if first_end > pair[1].0 {
            return Err(AuthoringError::SectionOverlap { first, second });
        }
    }
    Ok(())
}

/// Links must resolve and must not repeat a target.
fn check_links(asset: &MontageAsset) -> AuthoringResult<()> {
    let count = asset.sections.len() as u32;
    for (index, section) in asset.sections.iter().enumerate() {
        let index = index as u32;
        for (position, target) in section.next.iter().enumerate() {
            if *target >= count {
                return Err(AuthoringError::LinkDangling {
                    section: index,
                    target: *target,
                });
            }
            if section.next[..position].contains(target) {
                return Err(AuthoringError::LinkDuplicate {
                    section: index,
                    target: *target,
                });
            }
        }
        if let Some(fallback) = section.fallback {
            if fallback >= count {
                return Err(AuthoringError::LinkDangling {
                    section: index,
                    target: fallback,
                });
            }
            if section.next.contains(&fallback) {
                return Err(AuthoringError::LinkDuplicate {
                    section: index,
                    target: fallback,
                });
            }
        }
    }
    Ok(())
}

/// Builds the link adjacency list: primary links first, then the fallback.
///
/// Both kinds of edge participate in acyclicity: a cycle through a fallback is
/// still a cycle the runtime could spin in when a section's end cannot be
/// resolved.
fn adjacency(asset: &MontageAsset) -> Vec<Vec<u32>> {
    asset
        .sections
        .iter()
        .map(|section| {
            let mut edges = section.next.clone();
            if let Some(fallback) = section.fallback {
                edges.push(fallback);
            }
            edges
        })
        .collect()
}

/// Finds a cycle with an iterative depth-first search.
///
/// Iterative on purpose: the parser and validator must not recurse, and a deep
/// section chain is author data, not trusted input. Roots and children are
/// visited in index order, so the reported cycle is a deterministic function of
/// the asset; it is then rotated to start at its lowest index, because "the cycle
/// starting at section 3" is what a diagnostic should name rather than whichever
/// node the search happened to enter through.
fn find_cycle(edges: &[Vec<u32>]) -> Option<Box<[u32]>> {
    const WHITE: u8 = 0;
    const GRAY: u8 = 1;
    const BLACK: u8 = 2;

    let mut color = vec![WHITE; edges.len()];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut path: Vec<u32> = Vec::new();

    for root in 0..edges.len() {
        if color[root] != WHITE {
            continue;
        }
        color[root] = GRAY;
        stack.push((root, 0));
        path.push(root as u32);
        while let Some(&(node, child)) = stack.last() {
            if child >= edges[node].len() {
                stack.pop();
                path.pop();
                color[node] = BLACK;
                continue;
            }
            if let Some(entry) = stack.last_mut() {
                entry.1 += 1;
            }
            let next = edges[node][child] as usize;
            match color[next] {
                WHITE => {
                    color[next] = GRAY;
                    stack.push((next, 0));
                    path.push(next as u32);
                }
                GRAY => {
                    let position = path.iter().position(|&node| node as usize == next)?;
                    return Some(close_cycle(&path[position..]));
                }
                _ => {}
            }
        }
    }
    None
}

/// Rotates a cycle so its lowest section index comes first, then repeats it.
fn close_cycle(cycle: &[u32]) -> Box<[u32]> {
    let Some(minimum) = cycle.iter().enumerate().min_by_key(|(_, node)| **node) else {
        return Box::default();
    };
    let (offset, first) = (minimum.0, *minimum.1);
    let mut closed = Vec::with_capacity(cycle.len() + 1);
    closed.extend_from_slice(&cycle[offset..]);
    closed.extend_from_slice(&cycle[..offset]);
    closed.push(first);
    closed.into_boxed_slice()
}

/// Slot bindings: cap, index range, uniqueness, rate, clip and clip span.
fn check_slots(asset: &MontageAsset) -> AuthoringResult<()> {
    if asset.slots.len() > MAX_MONTAGE_SLOTS {
        return Err(AuthoringError::SlotLimit {
            count: asset.slots.len() as u32,
        });
    }
    for (index, binding) in asset.slots.iter().enumerate() {
        let slot = binding.slot.get();
        if slot >= MAX_SLOTS_PER_CHARACTER {
            return Err(AuthoringError::SlotRange { slot });
        }
        for earlier in &asset.slots[..index] {
            if earlier.slot == binding.slot {
                return Err(AuthoringError::SlotDuplicate { slot });
            }
        }
        let asset_data = &binding.asset;
        if asset_data.clip.is_sentinel() {
            return Err(AuthoringError::ClipReference { what: "slot.clip" });
        }
        if asset_data.duration.raw() <= 0 {
            return Err(AuthoringError::NonPositiveDuration {
                what: "slot.duration",
            });
        }
        if asset_data.playback_rate.num() <= 0 {
            return Err(AuthoringError::SlotRate { slot });
        }
        let inertial = asset_data.inertialize;
        if inertial.duration.raw() <= 0
            || inertial.min_duration.raw() <= 0
            || inertial.max_duration.raw() < inertial.min_duration.raw()
        {
            return Err(AuthoringError::NonPositiveDuration {
                what: "slot.inertialize",
            });
        }
    }
    Ok(())
}

/// Transition rules: endpoints, self-transitions, duplicate pairs, blend
/// duration and condition names.
fn check_transitions(asset: &MontageAsset) -> AuthoringResult<()> {
    if asset.transitions.len() > MAX_TRANSITIONS {
        return Err(AuthoringError::Limit {
            what: "transitions",
            limit: MAX_TRANSITIONS as u64,
            actual: asset.transitions.len() as u64,
        });
    }
    let count = asset.sections.len() as u32;
    let names = asset.notify_names();
    for (index, rule) in asset.transitions.iter().enumerate() {
        let index = index as u32;
        if rule.from_section >= count {
            return Err(AuthoringError::TransitionSection {
                rule: index,
                section: rule.from_section,
            });
        }
        if rule.to_section >= count {
            return Err(AuthoringError::TransitionSection {
                rule: index,
                section: rule.to_section,
            });
        }
        if rule.from_section == rule.to_section {
            return Err(AuthoringError::TransitionSelf { rule: index });
        }
        if rule.duration.raw() <= 0 {
            return Err(AuthoringError::TransitionDuration { rule: index });
        }
        for earlier in &asset.transitions[..index as usize] {
            if earlier.from_section == rule.from_section && earlier.to_section == rule.to_section {
                return Err(AuthoringError::TransitionDuplicate { rule: index });
            }
        }
        if let Some(name) = rule.condition.name() {
            check_token("transition.condition", name)?;
        }
        if let crate::montage::TransitionCondition::OnNotify(name) = &rule.condition
            && !names.contains(&&**name)
        {
            return Err(AuthoringError::TransitionNotify { rule: index });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::montage::{
        LoopMode, MontageSection, NotifyKind, NotifyTrack, SlotAsset, SlotBinding,
        TransitionCondition, TransitionRule,
    };
    use prism_anim_core::{ClipId, SlotIndex};

    fn base() -> MontageAsset {
        let mut montage = MontageAsset::new(
            "attack",
            ClipId::new(7),
            Tick::new(1_000_000),
            Tick::new(10_000),
        );
        let windup = montage.push_section(MontageSection::new(
            "windup",
            Tick::new(0),
            Tick::new(400_000),
            LoopMode::Once,
        ));
        let strike = montage.push_section(MontageSection::new(
            "strike",
            Tick::new(400_000),
            Tick::new(700_000),
            LoopMode::Once,
        ));
        let recover = montage.push_section(MontageSection::new(
            "recover",
            Tick::new(700_000),
            Tick::new(1_000_000),
            LoopMode::Once,
        ));
        montage.sections[windup as usize].next.push(strike);
        montage.sections[strike as usize].next.push(recover);
        montage.push_track({
            let mut track = NotifyTrack::new("combat");
            track.push(crate::montage::AnimNotify::new(
                Tick::new(500_000),
                NotifyKind::Gameplay,
                "hit",
            ));
            track
        });
        montage
    }

    #[test]
    fn valid_montage_validates() {
        let validated = base().validate().expect("valid");
        assert_eq!(validated.section_count(), 3);
        assert_eq!(validated.section_phases().len(), 3);
        assert_eq!(validated.notify_section(1).unwrap().notifies.len(), 1);
        assert_eq!(validated.section_by_name("strike").unwrap(), 1);
    }

    #[test]
    fn empty_montage_is_rejected() {
        let montage = MontageAsset::new("empty", ClipId::new(1), Tick::new(1_000), Tick::new(10));
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::EmptyMontage
        );
    }

    #[test]
    fn zero_duration_is_rejected_first() {
        let mut montage = base();
        montage.duration = Tick::ZERO;
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::NonPositiveDuration {
                what: "montage.duration"
            }
        );
    }

    #[test]
    fn section_out_of_bounds_is_rejected() {
        let mut montage = base();
        montage.sections[2].end = Tick::new(2_000_000);
        assert!(matches!(
            montage.validate(),
            Err(AuthoringError::SectionOutOfBounds { section: 2 })
        ));
    }

    #[test]
    fn overlapping_sections_are_rejected() {
        let mut montage = base();
        montage.sections[1].start = Tick::new(300_000);
        assert!(matches!(
            montage.validate(),
            Err(AuthoringError::SectionOverlap { .. })
        ));
    }

    #[test]
    fn empty_section_is_rejected() {
        let mut montage = base();
        montage.sections[1].end = montage.sections[1].start;
        assert!(matches!(
            montage.validate(),
            Err(AuthoringError::SectionEmpty { section: 1 })
        ));
    }

    #[test]
    fn duplicate_section_name_is_rejected() {
        let mut montage = base();
        montage.sections[1].name = montage.sections[0].name.clone();
        assert!(matches!(
            montage.validate(),
            Err(AuthoringError::SectionDuplicateName { section: 1 })
        ));
    }

    #[test]
    fn unaligned_start_is_rejected_unless_flagged() {
        let mut montage = base();
        montage.sections[1].start = Tick::new(400_005);
        assert!(matches!(
            montage.validate(),
            Err(AuthoringError::SectionUnaligned { section: 1 })
        ));
        montage.sections[1].unaligned_start = true;
        assert!(montage.validate().is_ok());
    }

    #[test]
    fn dangling_link_is_rejected() {
        let mut montage = base();
        montage.sections[0].next.push(9);
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::LinkDangling {
                section: 0,
                target: 9
            }
        );
    }

    #[test]
    fn duplicate_link_is_rejected() {
        let mut montage = base();
        montage.sections[0].next.push(1);
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::LinkDuplicate {
                section: 0,
                target: 1
            }
        );
    }

    #[test]
    fn cycle_is_rejected_with_deterministic_path() {
        let mut montage = base();
        montage.sections[2].next.push(0);
        let error = montage.validate().unwrap_err();
        assert_eq!(
            error,
            AuthoringError::Cycle {
                path: vec![0, 1, 2, 0].into_boxed_slice()
            }
        );
        // Same input, same report, even after repeated runs.
        for _ in 0..4 {
            assert_eq!(montage.validate().unwrap_err(), error);
        }
    }

    #[test]
    fn self_cycle_reports_single_section() {
        let mut montage = base();
        montage.sections[1].next.push(1);
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::Cycle {
                path: vec![1, 1].into_boxed_slice()
            }
        );
    }

    #[test]
    fn fallback_participates_in_acyclicity() {
        let mut montage = base();
        montage.sections[2].fallback = Some(0);
        montage.sections[2].next.clear();
        assert!(matches!(
            montage.validate(),
            Err(AuthoringError::Cycle { .. })
        ));
    }

    #[test]
    fn slot_checks() {
        let mut montage = base();
        montage.push_slot(SlotBinding::new(
            SlotIndex::new(0),
            SlotAsset::new(ClipId::new(3), Tick::new(500_000)),
        ));
        assert!(montage.validate().is_ok());

        let mut duplicate = montage.clone();
        duplicate.push_slot(SlotBinding::new(
            SlotIndex::new(0),
            SlotAsset::new(ClipId::new(4), Tick::new(500_000)),
        ));
        assert_eq!(
            duplicate.validate().unwrap_err(),
            AuthoringError::SlotDuplicate { slot: 0 }
        );

        let mut too_many = montage.clone();
        for slot in 1..=8_u8 {
            too_many.push_slot(SlotBinding::new(
                SlotIndex::new(slot),
                SlotAsset::new(ClipId::new(4), Tick::new(500_000)),
            ));
        }
        assert_eq!(
            too_many.validate().unwrap_err(),
            AuthoringError::SlotLimit { count: 9 }
        );
    }

    #[test]
    fn slot_rate_must_be_positive() {
        let mut montage = base();
        let mut asset = SlotAsset::new(ClipId::new(3), Tick::new(500_000));
        asset.playback_rate = prism_anim_core::Rational::new(-1, 2).unwrap();
        montage.push_slot(SlotBinding::new(SlotIndex::new(0), asset));
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::SlotRate { slot: 0 }
        );
    }

    #[test]
    fn transition_checks() {
        let mut montage = base();
        montage.push_transition(TransitionRule::new(
            0,
            2,
            Tick::new(100_000),
            TransitionCondition::on_end(),
        ));
        assert!(montage.validate().is_ok());

        let mut self_loop = montage.clone();
        self_loop.push_transition(TransitionRule::new(
            1,
            1,
            Tick::new(100_000),
            TransitionCondition::on_end(),
        ));
        assert_eq!(
            self_loop.validate().unwrap_err(),
            AuthoringError::TransitionSelf { rule: 1 }
        );

        let mut dangling = montage.clone();
        dangling.push_transition(TransitionRule::new(
            1,
            5,
            Tick::new(100_000),
            TransitionCondition::on_end(),
        ));
        assert_eq!(
            dangling.validate().unwrap_err(),
            AuthoringError::TransitionSection {
                rule: 1,
                section: 5
            }
        );

        let mut unknown_notify = montage.clone();
        unknown_notify.push_transition(TransitionRule::new(
            1,
            0,
            Tick::new(100_000),
            TransitionCondition::on_notify("nope"),
        ));
        assert_eq!(
            unknown_notify.validate().unwrap_err(),
            AuthoringError::TransitionNotify { rule: 1 }
        );

        let mut duplicate = montage.clone();
        duplicate.push_transition(TransitionRule::new(
            0,
            2,
            Tick::new(50_000),
            TransitionCondition::on_input("attack"),
        ));
        assert_eq!(
            duplicate.validate().unwrap_err(),
            AuthoringError::TransitionDuplicate { rule: 1 }
        );

        let mut zero_blend = montage.clone();
        zero_blend.push_transition(TransitionRule::new(
            2,
            0,
            Tick::ZERO,
            TransitionCondition::on_end(),
        ));
        assert_eq!(
            zero_blend.validate().unwrap_err(),
            AuthoringError::TransitionDuration { rule: 1 }
        );
    }

    #[test]
    fn notify_outside_section_is_rejected_by_validation() {
        let mut montage = base();
        montage.notify_tracks[0].push(crate::montage::AnimNotify::new(
            Tick::new(1_500_000),
            NotifyKind::Gameplay,
            "late",
        ));
        assert!(matches!(
            montage.validate(),
            Err(AuthoringError::NotifyOutsideSection { track: 0, .. })
        ));
    }

    #[test]
    fn duplicate_track_name_is_rejected() {
        let mut montage = base();
        montage.push_track(NotifyTrack::new("combat"));
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::NotifyTrackDuplicateName { track: 1 }
        );
    }

    #[test]
    fn non_finite_payload_is_rejected() {
        let mut montage = base();
        montage.notify_tracks[0].push(
            crate::montage::AnimNotify::new(Tick::new(100_000), NotifyKind::Cosmetic, "spark")
                .with_payload(crate::montage::NotifyPayload::Scalar(f32::NAN)),
        );
        assert_eq!(
            montage.validate().unwrap_err(),
            AuthoringError::NonFinite {
                field: "notify.payload"
            }
        );
    }

    #[test]
    fn section_phases_are_exact_and_roundtrip() {
        let validated = base().validate().expect("valid");
        for (index, section) in validated.asset().sections.iter().enumerate() {
            let phase = validated.section_phase(index as u32).expect("phase");
            assert_eq!(
                phase,
                RationalPhase::from_tick(section.start, validated.asset().duration)
            );
            assert_eq!(
                phase.to_tick(validated.asset().duration),
                section.start,
                "section {index} phase is not exact"
            );
            assert!(phase.as_f64() >= 0.0 && phase.as_f64() < 1.0);
        }
        assert_eq!(validated.section_phase(99), None);
        assert_eq!(
            validated.section_by_name("missing"),
            Err(AuthoringError::UnknownSectionName {
                name: "missing".into()
            })
        );
    }

    #[test]
    fn cycle_search_is_deterministic_for_branching_graphs() {
        let mut montage =
            MontageAsset::new("branch", ClipId::new(1), Tick::new(4_000), Tick::new(1_000));
        for index in 0..4 {
            montage.push_section(MontageSection::new(
                alloc::format!("s{index}"),
                Tick::new(i64::from(index) * 1_000),
                Tick::new(i64::from(index) * 1_000 + 1_000),
                LoopMode::Once,
            ));
        }
        montage.sections[0].next = vec![1, 2];
        montage.sections[2].next = vec![3];
        montage.sections[3].next = vec![0];
        let first = montage.validate().unwrap_err();
        assert_eq!(
            first,
            AuthoringError::Cycle {
                path: vec![0, 2, 3, 0].into_boxed_slice()
            }
        );
        for _ in 0..8 {
            assert_eq!(montage.validate().unwrap_err(), first);
        }
    }
}
