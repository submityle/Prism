//! The authoring data model: montages, sections, slots, transitions and notifies.
//!
//! This module is the *editable* shape of the data (design §8.6). It is plain
//! owned data with public fields, so an editor can build and mutate it directly;
//! nothing here validates, indexes or compiles. [`MontageAsset::validate`]
//! turns an instance of this model into a
//! [`ValidatedMontage`](crate::ValidatedMontage), which is what the runtime and
//! the notify compiler consume.
//!
//! # Shape
//!
//! ```text
//! MontageAsset
//! ├── sections:  [MontageSection]        ordered, non-overlapping tick spans
//! │      └── next links + at most one fallback (must form a DAG)
//! ├── slots:     [SlotBinding]           ≤ 8, each with a clip, rate and
//! │                                      inertialization tuning
//! ├── transitions: [TransitionRule]      (from, to, duration, condition)
//! └── notify_tracks: [NotifyTrack]       → [AnimNotify] at exact ticks
//! ```
//!
//! # Why sections index into a flat table
//!
//! Sections reference each other by index, not by name, because the runtime
//! needs `O(1)` jumps and because the text format must round-trip byte for byte:
//! indices are canonical, names are authoring sugar validated for uniqueness.
//!
//! # Determinism
//!
//! Every collection is an ordered `Vec`. There is no map, so iteration order is
//! insertion order on every machine, which is what makes serialization and
//! notify ordering reproducible (§22.1 "可复现").

use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::vec::Vec;

use prism_anim_core::{ClipId, Rational, SlotIndex, Tick};
use prism_anim_runtime::InertializeSettings;

use crate::error::{AuthoringError, AuthoringResult};

/// Maximum slot bindings per montage (mirrors
/// [`MAX_SLOTS_PER_CHARACTER`](prism_anim_core::ids::MAX_SLOTS_PER_CHARACTER)).
pub const MAX_MONTAGE_SLOTS: usize = 8;

/// Maximum sections per montage.
pub const MAX_SECTIONS: usize = 64;

/// Maximum transition rules per montage.
pub const MAX_TRANSITIONS: usize = 256;

/// Maximum notify tracks per montage.
pub const MAX_TRACKS: usize = 16;

/// Maximum notifies per montage (across all tracks).
pub const MAX_NOTIFIES: usize = 4096;

/// Maximum length of a name or tag token, in bytes.
pub const MAX_NAME_LEN: usize = 64;

/// Returns `true` when `text` is a canonical name token.
///
/// A token is 1–[`MAX_NAME_LEN`] ASCII bytes from `[A-Za-z0-9_.-]`, and its
/// first byte is alphanumeric or `_`. The grammar is deliberately narrow: it
/// keeps the text format whitespace-free, honours the `key=value` framing, and
/// avoids `:` (which separates condition discriminators) and `=` (which splits
/// fields).
#[must_use]
pub fn is_canonical_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    let Some(first) = bytes.first() else {
        return false;
    };
    if bytes.len() > MAX_NAME_LEN {
        return false;
    }
    if !(first.is_ascii_alphanumeric() || *first == b'_') {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Checks that `text` is a canonical token, reporting the owning field.
///
/// # Errors
///
/// Returns [`AuthoringError::InvalidToken`] when the token is empty, too long,
/// or contains a character outside the grammar.
pub fn check_token(field: &'static str, text: &str) -> AuthoringResult<()> {
    if is_canonical_token(text) {
        Ok(())
    } else {
        Err(AuthoringError::InvalidToken {
            field,
            text: text.to_owned().into_boxed_str(),
        })
    }
}

/// What happens when the playhead reaches a section's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    /// Play the section once, then follow the authored link or stop.
    Once,
    /// Wrap back to the section start and keep playing.
    Loop,
}

impl LoopMode {
    /// Canonical text form.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Once => "once",
            Self::Loop => "loop",
        }
    }

    /// Parses the canonical text form.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "once" => Some(Self::Once),
            "loop" => Some(Self::Loop),
            _ => None,
        }
    }
}

/// Gameplay weight of a notify (design §8.6 semantics tiering).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NotifyKind {
    /// Authoritative: hit windows, spawns, applied effects. Replayed from the
    /// snapshot and never dropped.
    Gameplay,
    /// Presentation only: sound, VFX, cues. May be dropped by a local client.
    Cosmetic,
}

impl NotifyKind {
    /// Canonical text form.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gameplay => "gameplay",
            Self::Cosmetic => "cosmetic",
        }
    }

    /// Parses the canonical text form.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "gameplay" => Some(Self::Gameplay),
            "cosmetic" => Some(Self::Cosmetic),
            _ => None,
        }
    }
}

/// Data carried by a notify.
///
/// Floats are stored as written; the text format serializes them by IEEE-754 bit
/// pattern so a round trip is byte-identical even for `-0.0` and subnormals. A
/// `Tag` payload names an asset the consumer resolves (a sound cue, a VFX id).
#[derive(Clone, Debug, PartialEq)]
pub enum NotifyPayload {
    /// No payload.
    Empty,
    /// One scalar (magnitude, angle, blend weight).
    Scalar(f32),
    /// One point in local space.
    Point([f32; 3]),
    /// A token naming an external asset or effect.
    Tag(Box<str>),
}

impl NotifyPayload {
    /// Returns `true` when every contained float is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        match self {
            Self::Empty | Self::Tag(_) => true,
            Self::Scalar(value) => value.is_finite(),
            Self::Point(point) => point.iter().all(|value| value.is_finite()),
        }
    }
}

/// One notify: a precise tick that carries gameplay meaning.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimNotify {
    /// Tick in the montage's clip timeline (not section-relative).
    pub time: Tick,
    /// Gameplay or cosmetic weight.
    pub kind: NotifyKind,
    /// Stable authoring name; transitions wait on it and replays match it.
    pub name: Box<str>,
    /// Payload handed to the consumer.
    pub payload: NotifyPayload,
}

impl AnimNotify {
    /// Creates a notify with no payload.
    #[must_use]
    pub fn new(time: Tick, kind: NotifyKind, name: impl Into<Box<str>>) -> Self {
        Self {
            time,
            kind,
            name: name.into(),
            payload: NotifyPayload::Empty,
        }
    }

    /// Sets the payload.
    #[must_use]
    pub fn with_payload(mut self, payload: NotifyPayload) -> Self {
        self.payload = payload;
        self
    }
}

/// A named group of notifies.
///
/// Tracks keep authoring concerns apart (combat vs. audio vs. VFX) without
/// changing trigger order: the notify plan flattens all tracks into one
/// tick-sorted list per section, breaking ties by track index and then by
/// declaration order.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct NotifyTrack {
    /// Track name; unique within a montage.
    pub name: Box<str>,
    /// Notifies in declaration order.
    pub notifies: Vec<AnimNotify>,
}

impl NotifyTrack {
    /// Creates an empty track.
    #[must_use]
    pub fn new(name: impl Into<Box<str>>) -> Self {
        Self {
            name: name.into(),
            notifies: Vec::new(),
        }
    }

    /// Appends a notify.
    pub fn push(&mut self, notify: AnimNotify) -> &mut Self {
        self.notifies.push(notify);
        self
    }
}

/// One playable span of the base clip.
///
/// `start` is inclusive and `end` exclusive, so sections can be butted together
/// without sharing a tick. `start` must be frame-aligned (see
/// [`MontageAsset::frame_duration`]) unless [`MontageSection::unaligned_start`]
/// is set: a section jump re-derives the phase from the section start, and an
/// off-grid start would make that phase inexact (§8.6).
#[derive(Clone, Debug, PartialEq)]
pub struct MontageSection {
    /// Authoring name; unique within a montage.
    pub name: Box<str>,
    /// First tick of the section, inclusive.
    pub start: Tick,
    /// One past the last tick of the section.
    pub end: Tick,
    /// What happens at the end.
    pub loop_mode: LoopMode,
    /// Sections to continue into when the section ends, in authoring order. The
    /// first entry is the default; a DAG with at most one fallback.
    pub next: Vec<u32>,
    /// Section to enter when the primary chain cannot continue.
    pub fallback: Option<u32>,
    /// Allows `start` to be off the frame grid (and off the exact rational
    /// phase grid). Off by default; validation rejects unaligned starts unless
    /// this is set.
    pub unaligned_start: bool,
}

impl MontageSection {
    /// Creates a section spanning `[start, end)` with no links.
    #[must_use]
    pub fn new(name: impl Into<Box<str>>, start: Tick, end: Tick, loop_mode: LoopMode) -> Self {
        Self {
            name: name.into(),
            start,
            end,
            loop_mode,
            next: Vec::new(),
            fallback: None,
            unaligned_start: false,
        }
    }

    /// Appends a continuation target.
    #[must_use]
    pub fn with_link(mut self, target: u32) -> Self {
        self.next.push(target);
        self
    }

    /// Sets the single fallback target.
    #[must_use]
    pub fn with_fallback(mut self, target: u32) -> Self {
        self.fallback = Some(target);
        self
    }

    /// Marks the start as deliberately off the frame grid.
    #[must_use]
    pub fn with_unaligned_start(mut self) -> Self {
        self.unaligned_start = true;
        self
    }

    /// Section length in ticks.
    #[must_use]
    pub fn len(&self) -> Tick {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when the section covers no ticks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// A clip played on one slot, with its own rate and transition tuning.
///
/// `duration` is the clip's own length, kept here so the authoring crate can
/// convert a tick position into an exact phase without loading the clip.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotAsset {
    /// Clip sampled on the slot.
    pub clip: ClipId,
    /// Clip length in ticks.
    pub duration: Tick,
    /// Whether the clip wraps at `duration`.
    pub looped: bool,
    /// Exact playback rate; must be positive.
    pub playback_rate: Rational,
    /// Inertialization tuning for entering and leaving the slot (§7).
    pub inertialize: InertializeSettings,
}

impl SlotAsset {
    /// Creates a looping, unit-rate slot asset with default inertialization.
    #[must_use]
    pub fn new(clip: ClipId, duration: Tick) -> Self {
        Self {
            clip,
            duration,
            looped: true,
            playback_rate: Rational::ONE,
            inertialize: InertializeSettings::default(),
        }
    }

    /// Sets the playback rate from an exact fraction.
    ///
    /// # Errors
    ///
    /// Returns [`prism_anim_core::AnimError::Malformed`] when the denominator is
    /// zero (wrapped by the caller into an authoring rejection).
    pub fn with_rate(mut self, num: i64, den: i64) -> AuthoringResult<Self> {
        let rate = Rational::new(num, den).map_err(|_| AuthoringError::SlotRate { slot: 0 })?;
        self.playback_rate = rate;
        Ok(self)
    }

    /// Sets the inertialization tuning.
    #[must_use]
    pub fn with_inertialize(mut self, settings: InertializeSettings) -> Self {
        self.inertialize = settings;
        self
    }

    /// Sets whether the clip wraps.
    #[must_use]
    pub fn with_looped(mut self, looped: bool) -> Self {
        self.looped = looped;
        self
    }
}

/// Binds a [`SlotAsset`] to a character slot.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotBinding {
    /// Slot index on the character, `< MAX_MONTAGE_SLOTS`.
    pub slot: SlotIndex,
    /// What the slot plays.
    pub asset: SlotAsset,
}

impl SlotBinding {
    /// Creates a binding.
    #[must_use]
    pub fn new(slot: SlotIndex, asset: SlotAsset) -> Self {
        Self { slot, asset }
    }
}

/// When a transition may fire.
///
/// The conditions are deliberately a closed set: the runtime evaluates them in
/// transition order and takes the first match, so an open-ended predicate would
/// make evaluation depend on evaluation order of user code (§8.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransitionCondition {
    /// The current section reached its end (once, or every loop wrap).
    OnEnd,
    /// A notify with this name was crossed in the current section.
    OnNotify(Box<str>),
    /// The named input was pressed since the previous advance (consumed once).
    OnInput(Box<str>),
    /// The named boolean parameter currently equals `value`.
    OnBool {
        /// Parameter name.
        name: Box<str>,
        /// Required value.
        value: bool,
    },
}

impl TransitionCondition {
    /// The `OnEnd` condition.
    #[must_use]
    pub const fn on_end() -> Self {
        Self::OnEnd
    }

    /// The `OnNotify` condition.
    #[must_use]
    pub fn on_notify(name: impl Into<Box<str>>) -> Self {
        Self::OnNotify(name.into())
    }

    /// The `OnInput` condition.
    #[must_use]
    pub fn on_input(name: impl Into<Box<str>>) -> Self {
        Self::OnInput(name.into())
    }

    /// The `OnBool` condition.
    #[must_use]
    pub fn on_bool(name: impl Into<Box<str>>, value: bool) -> Self {
        Self::OnBool {
            name: name.into(),
            value,
        }
    }

    /// Short discriminant, used by diagnostics.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::OnEnd => "on_end",
            Self::OnNotify(_) => "on_notify",
            Self::OnInput(_) => "on_input",
            Self::OnBool { .. } => "on_bool",
        }
    }

    /// The parameter or notify name this condition reads, when it reads one.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::OnEnd => None,
            Self::OnNotify(name) | Self::OnInput(name) | Self::OnBool { name, .. } => Some(name),
        }
    }
}

/// One authored transition between sections.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionRule {
    /// Section the rule belongs to.
    pub from_section: u32,
    /// Section entered when the rule fires.
    pub to_section: u32,
    /// Blend duration in ticks (§7 inertialization window).
    pub duration: Tick,
    /// Gate evaluated by the runtime.
    pub condition: TransitionCondition,
}

impl TransitionRule {
    /// Creates a transition rule.
    #[must_use]
    pub fn new(
        from_section: u32,
        to_section: u32,
        duration: Tick,
        condition: TransitionCondition,
    ) -> Self {
        Self {
            from_section,
            to_section,
            duration,
            condition,
        }
    }
}

/// The editable montage: base clip, sections, slots, transitions and notifies.
#[derive(Clone, Debug, PartialEq)]
pub struct MontageAsset {
    /// Montage name (metadata; never used for lookup).
    pub name: Box<str>,
    /// Clip the section ticks index into.
    pub base_clip: ClipId,
    /// Length of the base clip in ticks.
    pub duration: Tick,
    /// Authoring frame grid. Section starts must be multiples of it unless
    /// flagged, so a section jump lands on an exact authored frame.
    pub frame_duration: Tick,
    /// Sections in index order (must be non-overlapping and non-empty).
    pub sections: Vec<MontageSection>,
    /// Slot bindings, at most [`MAX_MONTAGE_SLOTS`].
    pub slots: Vec<SlotBinding>,
    /// Transition rules, evaluated in declaration order.
    pub transitions: Vec<TransitionRule>,
    /// Notify tracks, flattened into one tick order by the notify plan.
    pub notify_tracks: Vec<NotifyTrack>,
}

impl MontageAsset {
    /// Creates an empty montage.
    ///
    /// `frame_duration` is usually `Tick::from_seconds(1.0 / fps)`; it only has
    /// to be positive and divide section starts.
    #[must_use]
    pub fn new(
        name: impl Into<Box<str>>,
        base_clip: ClipId,
        duration: Tick,
        frame_duration: Tick,
    ) -> Self {
        Self {
            name: name.into(),
            base_clip,
            duration,
            frame_duration,
            sections: Vec::new(),
            slots: Vec::new(),
            transitions: Vec::new(),
            notify_tracks: Vec::new(),
        }
    }

    /// Appends a section and returns its index.
    pub fn push_section(&mut self, section: MontageSection) -> u32 {
        let index = self.sections.len() as u32;
        self.sections.push(section);
        index
    }

    /// Appends a slot binding.
    pub fn push_slot(&mut self, binding: SlotBinding) -> &mut Self {
        self.slots.push(binding);
        self
    }

    /// Appends a transition rule.
    pub fn push_transition(&mut self, rule: TransitionRule) -> &mut Self {
        self.transitions.push(rule);
        self
    }

    /// Appends a notify track and returns its index.
    pub fn push_track(&mut self, track: NotifyTrack) -> u32 {
        let index = self.notify_tracks.len() as u32;
        self.notify_tracks.push(track);
        index
    }

    /// Number of sections.
    #[must_use]
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    /// Names every declared notify, in track order.
    ///
    /// Used by validation to resolve `OnNotify` transitions and by tools that
    /// list the gameplay-facing surface of a montage.
    #[must_use]
    pub fn notify_names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        for track in &self.notify_tracks {
            for notify in &track.notifies {
                names.push(notify.name.as_ref());
            }
        }
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::TICKS_PER_SECOND;

    #[test]
    fn token_grammar_is_narrow() {
        assert!(is_canonical_token("windup"));
        assert!(is_canonical_token("hit_window"));
        assert!(is_canonical_token("v2.light-1"));
        assert!(is_canonical_token("_internal"));
        assert!(!is_canonical_token(""));
        assert!(!is_canonical_token("-lead"));
        assert!(!is_canonical_token("has space"));
        assert!(!is_canonical_token("has:colon"));
        assert!(!is_canonical_token("has=equals"));
        assert!(!is_canonical_token(&"x".repeat(MAX_NAME_LEN + 1)));
    }

    #[test]
    fn loop_mode_roundtrips() {
        for mode in [LoopMode::Once, LoopMode::Loop] {
            assert_eq!(LoopMode::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(LoopMode::parse("pingpong"), None);
    }

    #[test]
    fn notify_kind_roundtrips() {
        for kind in [NotifyKind::Gameplay, NotifyKind::Cosmetic] {
            assert_eq!(NotifyKind::parse(kind.as_str()), Some(kind));
        }
        assert_eq!(NotifyKind::parse("Gameplay"), None);
    }

    #[test]
    fn section_length_and_emptiness() {
        let section = MontageSection::new(
            "windup",
            Tick::new(0),
            Tick::new(TICKS_PER_SECOND),
            LoopMode::Once,
        );
        assert_eq!(section.len(), Tick::new(TICKS_PER_SECOND));
        assert!(!section.is_empty());
        let empty = MontageSection::new("bad", Tick::new(5), Tick::new(5), LoopMode::Once);
        assert!(empty.is_empty());
    }

    #[test]
    fn slot_rate_rejects_zero_denominator() {
        let asset = SlotAsset::new(ClipId::new(1), Tick::new(1000));
        assert!(asset.clone().with_rate(1, 2).is_ok());
        assert!(matches!(
            asset.with_rate(1, 0),
            Err(AuthoringError::SlotRate { .. })
        ));
    }
}
