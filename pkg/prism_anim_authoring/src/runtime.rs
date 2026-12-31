//! The montage state machine.
//!
//! [`MontageRuntime`] is the small, deterministic core the gameplay layer drives:
//! it owns a playhead inside one section, asks the [`NotifyCursor`] what was
//! crossed, evaluates transition rules in declaration order and, when something
//! fires, moves to the destination section. Everything it reports is a plain
//! value, so a replay can be compared byte for byte.
//!
//! # Determinism rules
//!
//! - The playhead only moves by integer ticks; the slot phase is *derived* from
//!   the tick position, never accumulated in floating point (§8.6).
//! - Transitions are tried in declaration order and the first match wins, so
//!   overlapping conditions have an authored, not an incidental, priority.
//! - `bools` and `inputs` are sorted vectors, so parameter iteration never
//!   depends on hash seeds.
//! - Entering a section resets the local position and the notify cursor; the
//!   frame that caused the change does **not** also emit notifies from the new
//!   section. One frame, one section's worth of notifies.

use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use prism_anim_core::{SlotIndex, Tick};
use prism_anim_runtime::{RationalPhase, SlotPhases};

use crate::error::{AuthoringError, AuthoringResult};
use crate::montage::{LoopMode, TransitionCondition};
use crate::notify::{NotifyCursor, ScheduledNotify};
use crate::validate::ValidatedMontage;

/// Why the current section changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeReason {
    /// An explicit [`MontageRuntime::play`] call.
    Played,
    /// The section ended and followed its authored link or fallback.
    EndOfSection,
    /// A transition rule matched.
    Transition,
    /// An explicit jump to a section.
    Jump,
}

impl ChangeReason {
    /// Canonical text form, used by replay logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Played => "played",
            Self::EndOfSection => "end",
            Self::Transition => "transition",
            Self::Jump => "jump",
        }
    }
}

/// One section change observed during an advance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionChange {
    /// Section left, or `None` when the montage started here.
    pub from: Option<u32>,
    /// Section entered.
    pub to: u32,
    /// Why it changed.
    pub reason: ChangeReason,
}

/// Everything one advance produced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdvanceReport {
    /// Notifies crossed this frame, in ascending tick and declaration order.
    pub notifies: Vec<ScheduledNotify>,
    /// Section changes this frame; a transition and a follow-up link cannot both
    /// happen in one frame, so this holds at most one entry today.
    pub section_changes: Vec<SectionChange>,
    /// Whether the montage finished during this frame.
    pub finished: bool,
}

impl AdvanceReport {
    /// Returns `true` when the frame produced nothing observable.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.notifies.is_empty() && self.section_changes.is_empty()
    }

    /// Formats the frame as one stable replay line.
    ///
    /// The format is intentionally trivial and total: `section=…;notifies=a,b;…`.
    /// Replay tests compare two runs by comparing these lines, which is exactly
    /// the "same input, same output" property §22.1 asks for.
    #[must_use]
    pub fn to_line(&self) -> String {
        let notifies: Vec<&str> = self
            .notifies
            .iter()
            .map(|notify| notify.name.as_ref())
            .collect();
        let changes: Vec<String> = self
            .section_changes
            .iter()
            .map(|change| match change.from {
                Some(from) => format!("{from}->{}:{}", change.to, change.reason.as_str()),
                None => format!("->{}:{}", change.to, change.reason.as_str()),
            })
            .collect();
        format!(
            "notifies={};changes={};finished={}",
            notifies.join(","),
            changes.join(","),
            self.finished
        )
    }
}

/// A deterministic montage player over validated data.
#[derive(Clone, Debug)]
pub struct MontageRuntime {
    montage: ValidatedMontage,
    section: u32,
    /// Unwrapped local position since entering `section`.
    raw: Tick,
    finished: bool,
    cursor: NotifyCursor,
    /// Boolean parameters, sorted by name.
    bools: Vec<(Box<str>, bool)>,
    /// Inputs pressed since the previous advance, sorted and de-duplicated.
    inputs: Vec<Box<str>>,
}

impl MontageRuntime {
    /// Creates a runtime positioned at the start of section `0`.
    ///
    /// # Errors
    ///
    /// Returns [`AuthoringError::UnknownSection`] when the montage has no
    /// sections, which validation already prevents — the signature stays
    /// fallible so an empty hand-built montage cannot become a runtime.
    pub fn new(montage: ValidatedMontage) -> AuthoringResult<Self> {
        if montage.section_count() == 0 {
            return Err(AuthoringError::UnknownSection { section: 0 });
        }
        Ok(Self {
            montage,
            section: 0,
            raw: Tick::ZERO,
            finished: false,
            cursor: NotifyCursor::new(),
            bools: Vec::new(),
            inputs: Vec::new(),
        })
    }

    /// The validated montage this runtime plays.
    #[must_use]
    pub fn montage(&self) -> &ValidatedMontage {
        &self.montage
    }

    /// Current section index.
    #[must_use]
    pub fn section(&self) -> u32 {
        self.section
    }

    /// Current section name.
    #[must_use]
    pub fn section_name(&self) -> &str {
        self.montage
            .asset()
            .sections
            .get(self.section as usize)
            .map_or("", |section| section.name.as_ref())
    }

    /// Position inside the current section, clamped to its last tick.
    #[must_use]
    pub fn position(&self) -> Tick {
        let len = self.section_len();
        if len <= 0 {
            return Tick::ZERO;
        }
        Tick::new(self.raw.raw().min(len - 1))
    }

    /// Whether the montage stopped (a non-looping section with no continuation).
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Records a boolean parameter.
    pub fn set_bool(&mut self, name: impl Into<Box<str>>, value: bool) {
        let name = name.into();
        match self.bools.binary_search_by(|(key, _)| (**key).cmp(&*name)) {
            Ok(index) => self.bools[index].1 = value,
            Err(index) => self.bools.insert(index, (name, value)),
        }
    }

    /// Reads a boolean parameter.
    #[must_use]
    pub fn bool_value(&self, name: &str) -> Option<bool> {
        self.bools
            .binary_search_by(|(key, _)| (**key).cmp(name))
            .ok()
            .map(|index| self.bools[index].1)
    }

    /// Queues an input press for the next advance (consumed once).
    pub fn press_input(&mut self, name: impl Into<Box<str>>) {
        let name = name.into();
        match self.inputs.binary_search_by(|key| (**key).cmp(&*name)) {
            Ok(index) => self.inputs[index] = name,
            Err(index) => self.inputs.insert(index, name),
        }
    }

    /// Starts `section` from its first tick.
    ///
    /// # Errors
    ///
    /// Returns [`AuthoringError::UnknownSection`] when the index does not exist.
    pub fn play(&mut self, section: u32, phases: &mut SlotPhases) -> AuthoringResult<()> {
        if section as usize >= self.montage.section_count() {
            return Err(AuthoringError::UnknownSection { section });
        }
        self.enter(section, phases);
        Ok(())
    }

    /// Starts the section with the given name.
    ///
    /// # Errors
    ///
    /// Returns [`AuthoringError::UnknownSectionName`] when no section has that
    /// name.
    pub fn play_named(&mut self, name: &str, phases: &mut SlotPhases) -> AuthoringResult<()> {
        let section = self.montage.section_by_name(name)?;
        self.enter(section, phases);
        Ok(())
    }

    /// Advances the playhead by `delta` ticks.
    ///
    /// # Errors
    ///
    /// - [`AuthoringError::UnknownSection`] if the current section vanished
    ///   (impossible through the public API, checked defensively).
    /// - [`AuthoringError::NotifyBound`] when one frame would emit more than
    ///   [`MAX_NOTIFIES_PER_FRAME`](crate::MAX_NOTIFIES_PER_FRAME). The playhead
    ///   does not move in that case, so the frame can be retried with a smaller
    ///   delta.
    pub fn advance(
        &mut self,
        delta: Tick,
        phases: &mut SlotPhases,
    ) -> AuthoringResult<AdvanceReport> {
        let mut report = AdvanceReport::default();
        if delta.raw() <= 0 || self.finished {
            self.inputs.clear();
            return Ok(report);
        }
        let len = self.section_len();
        if len <= 0 {
            return Err(AuthoringError::UnknownSection {
                section: self.section,
            });
        }
        let mode = self.montage.asset().sections[self.section as usize].loop_mode;
        let target = self.raw.raw().saturating_add(delta.raw());
        let looping = mode == LoopMode::Loop;
        let effective = if looping { target } else { target.min(len) };

        self.cursor.advance(
            self.montage.notify_plan(),
            self.section,
            Tick::new(effective),
            &mut report.notifies,
        )?;

        let ended = !looping && target >= len;
        self.raw = Tick::new(effective);
        let position = self.position();
        self.sync_phases(position, phases);

        if let Some(to) = self.first_matching_transition(ended, &report.notifies) {
            report.section_changes.push(SectionChange {
                from: Some(self.section),
                to,
                reason: ChangeReason::Transition,
            });
            self.enter(to, phases);
        } else if ended {
            if let Some(to) = self.continuation(self.section) {
                report.section_changes.push(SectionChange {
                    from: Some(self.section),
                    to,
                    reason: ChangeReason::EndOfSection,
                });
                self.enter(to, phases);
            } else {
                self.finished = true;
                report.finished = true;
            }
        }

        self.inputs.clear();
        Ok(report)
    }

    /// Length of the current section in ticks.
    fn section_len(&self) -> i64 {
        self.montage
            .asset()
            .sections
            .get(self.section as usize)
            .map_or(0, |section| section.len().raw())
    }

    /// Enters `section`, resetting the local position and notify cursor.
    fn enter(&mut self, section: u32, phases: &mut SlotPhases) {
        self.section = section;
        self.raw = Tick::ZERO;
        self.finished = false;
        self.cursor.reset();
        let position = Tick::ZERO;
        self.sync_phases(position, phases);
    }

    /// Writes each bound slot's phase from the tick position.
    ///
    /// The phase is derived, not accumulated: `position × rate` into the clip's
    /// own length. A non-looping clip clamps at its last tick so the phase never
    /// wraps backwards at the end.
    fn sync_phases(&self, position: Tick, phases: &mut SlotPhases) {
        for binding in &self.montage.asset().slots {
            let asset = &binding.asset;
            if asset.duration.raw() <= 0 {
                continue;
            }
            let rate = asset.playback_rate;
            let scaled = i64::try_from(
                i128::from(position.raw()).saturating_mul(i128::from(rate.num()))
                    / i128::from(rate.den().max(1)),
            )
            .unwrap_or(i64::MAX);
            let tick = if asset.looped {
                Tick::new(scaled)
            } else {
                Tick::new(scaled.min(asset.duration.raw() - 1))
            };
            let _ = phases.set(
                SlotIndex::new(binding.slot.get()),
                RationalPhase::from_tick(tick, asset.duration),
            );
        }
    }

    /// First transition rule, in declaration order, whose condition holds.
    fn first_matching_transition(&self, ended: bool, notifies: &[ScheduledNotify]) -> Option<u32> {
        let asset = self.montage.asset();
        for rule in &asset.transitions {
            if rule.from_section != self.section {
                continue;
            }
            let holds = match &rule.condition {
                TransitionCondition::OnEnd => ended,
                TransitionCondition::OnNotify(name) => notifies
                    .iter()
                    .any(|notify| notify.name.as_ref() == name.as_ref()),
                TransitionCondition::OnInput(name) => self
                    .inputs
                    .binary_search_by(|key| (**key).cmp(&**name))
                    .is_ok(),
                TransitionCondition::OnBool { name, value } => {
                    self.bool_value(name) == Some(*value)
                }
            };
            if holds {
                return Some(rule.to_section);
            }
        }
        None
    }

    /// Section following `section` when it ends without a transition.
    fn continuation(&self, section: u32) -> Option<u32> {
        let section = self.montage.asset().sections.get(section as usize)?;
        section.next.first().copied().or(section.fallback)
    }

    /// A replay trace of the runtime's parameters, for diagnostics.
    #[must_use]
    pub fn parameter_trace(&self) -> String {
        let mut out = String::new();
        for (name, value) in &self.bools {
            out.push_str(&format!("{name}={value};"));
        }
        out
    }

    /// Copies a parameter name (used by tests to build a stable trace).
    #[must_use]
    pub fn parameter_names(&self) -> Vec<String> {
        self.bools
            .iter()
            .map(|(name, _)| name.to_string())
            .collect()
    }

    /// Returns the sorted pending input names.
    #[must_use]
    pub fn pending_inputs(&self) -> Vec<&str> {
        self.inputs.iter().map(|name| &**name).collect()
    }

    /// Queues an input from an owned string (allocating helper for bindings).
    pub fn press_input_owned(&mut self, name: &str) {
        self.press_input(name.to_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::montage::{
        AnimNotify, MontageAsset, MontageSection, NotifyKind, NotifyTrack, SlotAsset, SlotBinding,
        TransitionCondition, TransitionRule,
    };
    use prism_anim_core::ClipId;

    const FRAME: i64 = 10_000;

    fn rig() -> (ValidatedMontage, MontageAsset) {
        let mut montage = MontageAsset::new(
            "swing",
            ClipId::new(2),
            Tick::new(1_200_000),
            Tick::new(FRAME),
        );
        let windup = montage.push_section(MontageSection::new(
            "windup",
            Tick::new(0),
            Tick::new(300_000),
            LoopMode::Once,
        ));
        let strike = montage.push_section(MontageSection::new(
            "strike",
            Tick::new(300_000),
            Tick::new(600_000),
            LoopMode::Once,
        ));
        let chain = montage.push_section(MontageSection::new(
            "chain",
            Tick::new(600_000),
            Tick::new(1_200_000),
            LoopMode::Loop,
        ));
        montage.sections[windup as usize].next.push(strike);
        montage.sections[strike as usize].next.push(chain);
        montage.push_track({
            let mut track = NotifyTrack::new("combat");
            track.push(AnimNotify::new(
                Tick::new(250_000),
                NotifyKind::Gameplay,
                "hit",
            ));
            track.push(AnimNotify::new(
                Tick::new(400_000),
                NotifyKind::Cosmetic,
                "spark",
            ));
            track.push(AnimNotify::new(
                Tick::new(650_000),
                NotifyKind::Gameplay,
                "chain_hit",
            ));
            track
        });
        montage.push_transition(TransitionRule::new(
            windup,
            chain,
            Tick::new(60_000),
            TransitionCondition::on_input("cancel"),
        ));
        montage.push_transition(TransitionRule::new(
            strike,
            windup,
            Tick::new(60_000),
            TransitionCondition::on_notify("spark"),
        ));
        let validated = montage.validate().expect("valid");
        (validated, montage)
    }

    #[test]
    fn play_moves_to_section_start() {
        let (validated, _) = rig();
        let mut runtime = MontageRuntime::new(validated).expect("runtime");
        let mut phases = SlotPhases::new();
        runtime.play_named("chain", &mut phases).unwrap();
        assert_eq!(runtime.section_name(), "chain");
        assert_eq!(runtime.position(), Tick::ZERO);
        assert!(runtime.play(9, &mut phases).is_err());
        assert!(runtime.play_named("nope", &mut phases).is_err());
    }

    #[test]
    fn end_of_section_follows_link_once() {
        let (validated, _) = rig();
        let mut runtime = MontageRuntime::new(validated).expect("runtime");
        let mut phases = SlotPhases::new();
        let report = runtime
            .advance(Tick::new(300_000), &mut phases)
            .expect("advance");
        assert_eq!(
            report.section_changes,
            vec![SectionChange {
                from: Some(0),
                to: 1,
                reason: ChangeReason::EndOfSection
            }]
        );
        assert!(report.notifies.iter().any(|n| n.name.as_ref() == "hit"));
        assert_eq!(runtime.section(), 1);
        assert_eq!(runtime.position(), Tick::ZERO);
    }

    #[test]
    fn transition_fires_exactly_once() {
        let (validated, _) = rig();
        let mut runtime = MontageRuntime::new(validated).expect("runtime");
        let mut phases = SlotPhases::new();
        runtime.press_input("cancel");
        let report = runtime.advance(Tick::new(1), &mut phases).expect("advance");
        assert_eq!(
            report.section_changes,
            vec![SectionChange {
                from: Some(0),
                to: 2,
                reason: ChangeReason::Transition
            }]
        );
        // The input was consumed; the next frame does not re-fire.
        let mut seen = 0;
        for _ in 0..200 {
            let report = runtime.advance(Tick::new(1), &mut phases).expect("advance");
            seen += report
                .section_changes
                .iter()
                .filter(|change| change.reason == ChangeReason::Transition)
                .count();
        }
        assert_eq!(seen, 0, "nothing could match from a looping section");
    }

    #[test]
    fn transition_on_notify_requires_the_notify() {
        let (validated, _) = rig();
        let mut runtime = MontageRuntime::new(validated).expect("runtime");
        let mut phases = SlotPhases::new();
        runtime.play(1, &mut phases).unwrap();
        // "spark" sits at 400_000; the section starts at 300_000, so it is 100_000
        // ticks in.
        let early = runtime
            .advance(Tick::new(10_000), &mut phases)
            .expect("advance");
        assert!(early.section_changes.is_empty());
        let hit = runtime
            .advance(Tick::new(90_000), &mut phases)
            .expect("advance");
        assert!(hit.notifies.iter().any(|n| n.name.as_ref() == "spark"));
        assert_eq!(
            hit.section_changes,
            vec![SectionChange {
                from: Some(1),
                to: 0,
                reason: ChangeReason::Transition
            }]
        );
    }

    #[test]
    fn bool_condition_reads_parameter() {
        let (validated, _) = rig();
        let mut runtime = MontageRuntime::new(validated).expect("runtime");
        runtime.set_bool("charged", true);
        assert_eq!(runtime.bool_value("charged"), Some(true));
        assert_eq!(runtime.bool_value("missing"), None);
        assert_eq!(runtime.parameter_names(), vec![String::from("charged")]);
        assert!(runtime.parameter_trace().contains("charged=true"));
        runtime.press_input_owned("cancel");
        assert_eq!(runtime.pending_inputs(), vec!["cancel"]);
    }

    #[test]
    fn looped_section_wraps_and_keeps_firing_notifies() {
        let mut montage = MontageAsset::new(
            "loop",
            ClipId::new(1),
            Tick::new(100_000),
            Tick::new(10_000),
        );
        montage.push_section(MontageSection::new(
            "loop",
            Tick::new(0),
            Tick::new(100_000),
            LoopMode::Loop,
        ));
        montage.push_track({
            let mut track = NotifyTrack::new("tick");
            track.push(AnimNotify::new(
                Tick::new(50_000),
                NotifyKind::Cosmetic,
                "half",
            ));
            track
        });
        let mut runtime = MontageRuntime::new(montage.validate().expect("valid")).expect("runtime");
        let mut phases = SlotPhases::new();
        let mut fired = 0;
        for _ in 0..10 {
            fired += runtime
                .advance(Tick::new(20_000), &mut phases)
                .expect("advance")
                .notifies
                .len();
        }
        // 200_000 ticks over a 100_000-tick section: two passes, one notify each.
        assert_eq!(fired, 2);
    }

    #[test]
    fn finishing_stops_the_machine() {
        let mut montage =
            MontageAsset::new("one", ClipId::new(1), Tick::new(100_000), Tick::new(10_000));
        montage.push_section(MontageSection::new(
            "only",
            Tick::new(0),
            Tick::new(100_000),
            LoopMode::Once,
        ));
        let mut runtime = MontageRuntime::new(montage.validate().expect("valid")).expect("runtime");
        let mut phases = SlotPhases::new();
        let report = runtime
            .advance(Tick::new(100_000), &mut phases)
            .expect("advance");
        assert!(report.finished);
        assert!(runtime.is_finished());
        assert!(runtime
            .advance(Tick::new(1), &mut phases)
            .expect("advance")
            .is_empty());
    }

    #[test]
    fn slot_phases_are_derived_from_position() {
        let mut montage = MontageAsset::new(
            "slots",
            ClipId::new(1),
            Tick::new(400_000),
            Tick::new(10_000),
        );
        montage.push_section(MontageSection::new(
            "act",
            Tick::new(0),
            Tick::new(400_000),
            LoopMode::Loop,
        ));
        montage.push_slot(SlotBinding::new(
            SlotIndex::new(2),
            SlotAsset::new(ClipId::new(5), Tick::new(200_000))
                .with_rate(1, 2)
                .expect("rate"),
        ));
        let mut runtime = MontageRuntime::new(montage.validate().expect("valid")).expect("runtime");
        let mut phases = SlotPhases::new();
        runtime
            .advance(Tick::new(100_000), &mut phases)
            .expect("advance");
        // 100_000 ticks at rate 1/2 into a 200_000-tick clip is a quarter.
        let phase = phases.get(SlotIndex::new(2));
        assert_eq!(
            phase,
            RationalPhase::from_tick(Tick::new(50_000), Tick::new(200_000))
        );
    }

    #[test]
    fn replay_is_deterministic() {
        let (validated, _) = rig();
        let mut first = MontageRuntime::new(validated.clone()).expect("runtime");
        let mut second = MontageRuntime::new(validated).expect("runtime");
        let mut phases_a = SlotPhases::new();
        let mut phases_b = SlotPhases::new();
        let mut log_a = Vec::new();
        let mut log_b = Vec::new();
        for tick in 0..600 {
            if tick == 120 {
                first.press_input("cancel");
                second.press_input("cancel");
            }
            if tick == 200 {
                first.set_bool("charged", true);
                second.set_bool("charged", true);
            }
            log_a.push(
                first
                    .advance(Tick::new(FRAME), &mut phases_a)
                    .expect("advance")
                    .to_line(),
            );
            log_b.push(
                second
                    .advance(Tick::new(FRAME), &mut phases_b)
                    .expect("advance")
                    .to_line(),
            );
        }
        assert_eq!(log_a, log_b);
        assert!(log_a
            .iter()
            .any(|line| line.contains("notifies=") && line.contains("hit")));
    }
}
