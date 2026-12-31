//! Typed authoring failures with stable, machine-readable `AUTH_*` codes.
//!
//! The authoring crate sits in front of the runtime: it consumes editor data
//! and text assets, which are untrusted by definition. Every entry point that
//! can reject input returns [`AuthoringError`] instead of panicking, and every
//! variant exposes a stable [`AuthoringError::code`] so build logs, editor
//! diagnostics and CI gates can key on a string that never changes silently
//! (design §22.1: "拒绝导入 + 精确到轨道/帧的定位").
//!
//! Two rules keep this enum useful:
//!
//! - **Additive evolution.** New variants may appear; existing codes may not be
//!   renamed or reused for a different meaning.
//! - **Carry the locator.** A rejection names the record it failed on (section,
//!   transition, track, slot) so an author can jump straight to it.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use core::fmt;

/// Result alias used by every fallible authoring API.
pub type AuthoringResult<T> = Result<T, AuthoringError>;

/// A rejected montage, text asset or runtime request.
///
/// The variant is the structured form; [`AuthoringError::code`] is the stable
/// string form. Both are public because the editor renders the details and the
/// build log only records the code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthoringError {
    /// The text asset does not start with the `PRSMG1` magic line.
    Header,
    /// The text asset ended before every declared record was read.
    Truncated {
        /// 1-based line number where the asset ended.
        line: u32,
    },
    /// Content after the last well-formed record.
    TrailingGarbage {
        /// 1-based line number of the unexpected content.
        line: u32,
    },
    /// A record name this build does not know.
    UnknownRecord {
        /// The record name as written.
        name: Box<str>,
    },
    /// A field key this record does not define.
    UnknownKey {
        /// The key as written.
        key: Box<str>,
    },
    /// A field key that appeared twice in one record.
    DuplicateKey {
        /// The duplicated key.
        key: Box<str>,
    },
    /// A required field was absent from a record.
    MissingField {
        /// The absent key.
        key: &'static str,
    },
    /// A numeric field is not a canonical integer or is out of range.
    Number {
        /// Canonical key of the field.
        key: &'static str,
        /// The offending text.
        text: Box<str>,
    },
    /// An identifier, name or separator token is not canonical.
    InvalidToken {
        /// Canonical key or pseudo-key of the field.
        field: &'static str,
        /// The offending text.
        text: Box<str>,
    },
    /// Records appeared in an order the format does not allow.
    RecordOrder {
        /// Record kind that broke the order.
        record: &'static str,
        /// Index or id that was expected.
        index: u32,
    },
    /// A hard size or count limit would be exceeded.
    Limit {
        /// What is being counted (`lines`, `sections`, `notifies`, …).
        what: &'static str,
        /// Inclusive limit.
        limit: u64,
        /// Value the asset requested.
        actual: u64,
    },
    /// The montage declares no sections.
    EmptyMontage,
    /// A duration (clip span, section span, transition or frame) is not positive.
    NonPositiveDuration {
        /// What the duration belongs to.
        what: &'static str,
    },
    /// A `ClipId` field holds the sentinel instead of a real clip.
    ClipReference {
        /// What referenced the clip.
        what: &'static str,
    },
    /// A section ends before it starts.
    SectionEmpty {
        /// Section index.
        section: u32,
    },
    /// A section leaves the clip or starts before tick zero.
    SectionOutOfBounds {
        /// Section index.
        section: u32,
    },
    /// Two sections share a name.
    SectionDuplicateName {
        /// Section index that reused the name.
        section: u32,
    },
    /// Two sections cover overlapping tick ranges.
    SectionOverlap {
        /// Earlier section (sorted by start tick).
        first: u32,
        /// Later section.
        second: u32,
    },
    /// A section start is not representable as an exact frame-aligned rational
    /// phase and the section is not flagged as unaligned.
    SectionUnaligned {
        /// Section index.
        section: u32,
    },
    /// A section link or fallback names a section that does not exist.
    LinkDangling {
        /// Section that owns the link.
        section: u32,
        /// Target that does not resolve.
        target: u32,
    },
    /// A section lists the same link target twice.
    LinkDuplicate {
        /// Section that owns the link.
        section: u32,
        /// Duplicated target.
        target: u32,
    },
    /// The section links are not a DAG.
    Cycle {
        /// The cycle, starting at its lowest section index and repeating that
        /// index at the end so the loop is explicit.
        path: Box<[u32]>,
    },
    /// A notify tick falls outside every section.
    NotifyOutsideSection {
        /// Index of the track that owns the notify.
        track: u32,
        /// Index of the notify inside its track.
        notify: u32,
    },
    /// Two notifies share the same tick, kind and name.
    NotifyDuplicate {
        /// Index of the track owning the later notify.
        track: u32,
        /// Index of the later notify inside its track.
        notify: u32,
    },
    /// Two notify tracks share a name.
    NotifyTrackDuplicateName {
        /// Track index that reused the name.
        track: u32,
    },
    /// A notify payload carries a non-finite float.
    NonFinite {
        /// Canonical key of the offending value.
        field: &'static str,
    },
    /// More than [`MAX_MONTAGE_SLOTS`](crate::MAX_MONTAGE_SLOTS) slot bindings.
    SlotLimit {
        /// Declared binding count.
        count: u32,
    },
    /// A slot index is outside the per-character slot table.
    SlotRange {
        /// The offending slot number.
        slot: u8,
    },
    /// Two bindings target the same slot.
    SlotDuplicate {
        /// The duplicated slot number.
        slot: u8,
    },
    /// A slot playback rate is zero or negative.
    SlotRate {
        /// The offending slot number.
        slot: u8,
    },
    /// A transition names a section that does not exist.
    TransitionSection {
        /// Transition index.
        rule: u32,
        /// Target or source that does not resolve.
        section: u32,
    },
    /// Two transitions share the same `(from, to)` pair.
    TransitionDuplicate {
        /// Index of the later transition.
        rule: u32,
    },
    /// A transition starts and ends in the same section.
    TransitionSelf {
        /// Transition index.
        rule: u32,
    },
    /// A transition blend duration is not positive.
    TransitionDuration {
        /// Transition index.
        rule: u32,
    },
    /// A transition waits for a notify that no track declares.
    TransitionNotify {
        /// Transition index.
        rule: u32,
    },
    /// A section index does not resolve at runtime.
    UnknownSection {
        /// The requested section.
        section: u32,
    },
    /// A section name does not resolve at runtime.
    UnknownSectionName {
        /// The requested name.
        name: Box<str>,
    },
    /// A single frame would emit more notifies than the per-frame guard allows.
    NotifyBound {
        /// Notifies the frame would have emitted.
        emitted: u32,
    },
    /// The montage uses features the graph node set cannot represent.
    RuntimeUnsupported {
        /// Unsupported parts, sorted and de-duplicated.
        parts: Box<[Box<str>]>,
    },
    /// Compiling into the graph failed.
    RuntimeGraph {
        /// Stable [`AnimError`](prism_anim_core::AnimError) code.
        code: &'static str,
    },
}

impl AuthoringError {
    /// Stable machine-readable code.
    ///
    /// These strings are part of the observable contract: logs, editor
    /// diagnostics and CI gates match on them, so they must never be renamed
    /// without a migration note.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Header => "AUTH_PARSE_HEADER",
            Self::Truncated { .. } => "AUTH_PARSE_TRUNCATED",
            Self::TrailingGarbage { .. } => "AUTH_PARSE_TRAILING_GARBAGE",
            Self::UnknownRecord { .. } => "AUTH_PARSE_RECORD",
            Self::UnknownKey { .. } => "AUTH_PARSE_UNKNOWN_KEY",
            Self::DuplicateKey { .. } => "AUTH_PARSE_DUPLICATE_KEY",
            Self::MissingField { .. } => "AUTH_PARSE_MISSING_FIELD",
            Self::Number { .. } => "AUTH_PARSE_NUMBER",
            Self::InvalidToken { .. } => "AUTH_INVALID_TOKEN",
            Self::RecordOrder { .. } => "AUTH_PARSE_ORDER",
            Self::Limit { .. } => "AUTH_LIMIT_EXCEEDED",
            Self::EmptyMontage => "AUTH_EMPTY_MONTAGE",
            Self::NonPositiveDuration { .. } => "AUTH_DURATION",
            Self::ClipReference { .. } => "AUTH_CLIP_REFERENCE",
            Self::SectionEmpty { .. } => "AUTH_SECTION_EMPTY",
            Self::SectionOutOfBounds { .. } => "AUTH_SECTION_OUT_OF_BOUNDS",
            Self::SectionDuplicateName { .. } => "AUTH_SECTION_DUPLICATE_NAME",
            Self::SectionOverlap { .. } => "AUTH_SECTION_OVERLAP",
            Self::SectionUnaligned { .. } => "AUTH_SECTION_UNALIGNED",
            Self::LinkDangling { .. } => "AUTH_LINK_DANGLING",
            Self::LinkDuplicate { .. } => "AUTH_LINK_DUPLICATE",
            Self::Cycle { .. } => "AUTH_CYCLE",
            Self::NotifyOutsideSection { .. } => "AUTH_NOTIFY_OUTSIDE",
            Self::NotifyDuplicate { .. } => "AUTH_NOTIFY_DUPLICATE",
            Self::NotifyTrackDuplicateName { .. } => "AUTH_NOTIFY_TRACK_DUPLICATE_NAME",
            Self::NonFinite { .. } => "AUTH_NON_FINITE",
            Self::SlotLimit { .. } => "AUTH_SLOT_LIMIT",
            Self::SlotRange { .. } => "AUTH_SLOT_RANGE",
            Self::SlotDuplicate { .. } => "AUTH_SLOT_DUPLICATE",
            Self::SlotRate { .. } => "AUTH_SLOT_RATE",
            Self::TransitionSection { .. } => "AUTH_TRANSITION_SECTION",
            Self::TransitionDuplicate { .. } => "AUTH_TRANSITION_DUPLICATE",
            Self::TransitionSelf { .. } => "AUTH_TRANSITION_SELF",
            Self::TransitionDuration { .. } => "AUTH_TRANSITION_DURATION",
            Self::TransitionNotify { .. } => "AUTH_TRANSITION_NOTIFY",
            Self::UnknownSection { .. } => "AUTH_UNKNOWN_SECTION",
            Self::UnknownSectionName { .. } => "AUTH_UNKNOWN_SECTION_NAME",
            Self::NotifyBound { .. } => "AUTH_NOTIFY_BOUND",
            Self::RuntimeUnsupported { .. } => "AUTH_RUNTIME_UNSUPPORTED",
            Self::RuntimeGraph { .. } => "AUTH_RUNTIME_GRAPH",
        }
    }

    /// Short human-readable detail, without the code prefix.
    fn detail(&self) -> String {
        match self {
            Self::Header => "expected the `PRSMG1` magic line".into(),
            Self::Truncated { line } => {
                format!("asset ended at line {line} before all records were read")
            }
            Self::TrailingGarbage { line } => format!("unexpected content at line {line}"),
            Self::UnknownRecord { name } => format!("unknown record `{name}`"),
            Self::UnknownKey { key } => format!("unknown key `{key}`"),
            Self::DuplicateKey { key } => format!("duplicate key `{key}`"),
            Self::MissingField { key } => format!("missing field `{key}`"),
            Self::Number { key, text } => {
                format!("field `{key}` is not a canonical number: `{text}`")
            }
            Self::InvalidToken { field, text } => {
                format!("field `{field}` is not a canonical token: `{text}`")
            }
            Self::RecordOrder { record, index } => {
                format!("record `{record}` out of order at index {index}")
            }
            Self::Limit {
                what,
                limit,
                actual,
            } => format!("{what} limit is {limit}, asset declares {actual}"),
            Self::EmptyMontage => "montage declares no sections".into(),
            Self::NonPositiveDuration { what } => format!("{what} must be positive"),
            Self::ClipReference { what } => format!("{what} references the clip sentinel"),
            Self::SectionEmpty { section } => {
                format!("section {section} ends before it starts")
            }
            Self::SectionOutOfBounds { section } => {
                format!("section {section} leaves the authored clip span")
            }
            Self::SectionDuplicateName { section } => {
                format!("section {section} reuses an existing section name")
            }
            Self::SectionOverlap { first, second } => {
                format!("sections {first} and {second} overlap")
            }
            Self::SectionUnaligned { section } => {
                format!("section {section} starts off an exact frame-aligned phase boundary")
            }
            Self::LinkDangling { section, target } => {
                format!("section {section} links to missing section {target}")
            }
            Self::LinkDuplicate { section, target } => {
                format!("section {section} links to section {target} twice")
            }
            Self::Cycle { path } => format!("section links form a cycle: {path:?}"),
            Self::NotifyOutsideSection { track, notify } => {
                format!("notify {notify} of track {track} is outside every section")
            }
            Self::NotifyDuplicate { track, notify } => {
                format!("notify {notify} of track {track} repeats a tick, kind and name")
            }
            Self::NotifyTrackDuplicateName { track } => {
                format!("notify track {track} reuses an existing track name")
            }
            Self::NonFinite { field } => format!("field `{field}` must be a finite float"),
            Self::SlotLimit { count } => format!("{count} slot bindings exceed the slot cap"),
            Self::SlotRange { slot } => format!("slot {slot} is outside the slot table"),
            Self::SlotDuplicate { slot } => format!("slot {slot} is bound twice"),
            Self::SlotRate { slot } => format!("slot {slot} has a non-positive playback rate"),
            Self::TransitionSection { rule, section } => {
                format!("transition {rule} names missing section {section}")
            }
            Self::TransitionDuplicate { rule } => {
                format!("transition {rule} repeats an existing (from, to) pair")
            }
            Self::TransitionSelf { rule } => {
                format!("transition {rule} starts and ends in the same section")
            }
            Self::TransitionDuration { rule } => {
                format!("transition {rule} has a non-positive duration")
            }
            Self::TransitionNotify { rule } => {
                format!("transition {rule} waits for a notify no track declares")
            }
            Self::UnknownSection { section } => format!("section {section} does not exist"),
            Self::UnknownSectionName { name } => format!("section `{name}` does not exist"),
            Self::NotifyBound { emitted } => {
                format!("frame would emit {emitted} notifies, above the per-frame guard")
            }
            Self::RuntimeUnsupported { parts } => {
                format!("montage cannot be fully represented in a graph: {parts:?}")
            }
            Self::RuntimeGraph { code } => format!("graph rejected the montage: {code}"),
        }
    }
}

impl fmt::Display for AuthoringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.detail())
    }
}

impl core::error::Error for AuthoringError {}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn corpus() -> Vec<AuthoringError> {
        vec![
            AuthoringError::Header,
            AuthoringError::Truncated { line: 4 },
            AuthoringError::TrailingGarbage { line: 9 },
            AuthoringError::UnknownRecord {
                name: "bogus".into(),
            },
            AuthoringError::UnknownKey {
                key: "extra".into(),
            },
            AuthoringError::DuplicateKey { key: "name".into() },
            AuthoringError::MissingField { key: "duration" },
            AuthoringError::Number {
                key: "duration",
                text: "01".into(),
            },
            AuthoringError::InvalidToken {
                field: "name",
                text: "a b".into(),
            },
            AuthoringError::RecordOrder {
                record: "section",
                index: 3,
            },
            AuthoringError::Limit {
                what: "notifies",
                limit: 4096,
                actual: 5000,
            },
            AuthoringError::EmptyMontage,
            AuthoringError::NonPositiveDuration { what: "frame" },
            AuthoringError::ClipReference { what: "slot" },
            AuthoringError::SectionEmpty { section: 0 },
            AuthoringError::SectionOutOfBounds { section: 1 },
            AuthoringError::SectionDuplicateName { section: 2 },
            AuthoringError::SectionOverlap {
                first: 0,
                second: 1,
            },
            AuthoringError::SectionUnaligned { section: 3 },
            AuthoringError::LinkDangling {
                section: 0,
                target: 9,
            },
            AuthoringError::LinkDuplicate {
                section: 0,
                target: 1,
            },
            AuthoringError::Cycle {
                path: Box::from([0_u32, 1, 0]),
            },
            AuthoringError::NotifyOutsideSection {
                track: 0,
                notify: 1,
            },
            AuthoringError::NotifyDuplicate {
                track: 0,
                notify: 2,
            },
            AuthoringError::NotifyTrackDuplicateName { track: 1 },
            AuthoringError::NonFinite { field: "payload" },
            AuthoringError::SlotLimit { count: 9 },
            AuthoringError::SlotRange { slot: 8 },
            AuthoringError::SlotDuplicate { slot: 3 },
            AuthoringError::SlotRate { slot: 4 },
            AuthoringError::TransitionSection {
                rule: 1,
                section: 7,
            },
            AuthoringError::TransitionDuplicate { rule: 2 },
            AuthoringError::TransitionSelf { rule: 3 },
            AuthoringError::TransitionDuration { rule: 4 },
            AuthoringError::TransitionNotify { rule: 5 },
            AuthoringError::UnknownSection { section: 6 },
            AuthoringError::UnknownSectionName {
                name: "dash".into(),
            },
            AuthoringError::NotifyBound { emitted: 300 },
            AuthoringError::RuntimeUnsupported {
                parts: Box::from([Box::from("montage transitions")]),
            },
            AuthoringError::RuntimeGraph {
                code: "ANIM_MALFORMED",
            },
        ]
    }

    #[test]
    fn codes_are_unique_and_stable() {
        let errors = corpus();
        let mut codes: Vec<&'static str> = errors.iter().map(AuthoringError::code).collect();
        codes.sort_unstable();
        let total = codes.len();
        codes.dedup();
        assert_eq!(codes.len(), total, "two variants share a code");
        for code in &codes {
            assert!(
                code.starts_with("AUTH_"),
                "code {code} lacks the AUTH_ prefix"
            );
        }
    }

    #[test]
    fn codes_match_pinned_literals() {
        // Pinned so a rename cannot slip through a refactor.
        assert_eq!(AuthoringError::Header.code(), "AUTH_PARSE_HEADER");
        assert_eq!(AuthoringError::EmptyMontage.code(), "AUTH_EMPTY_MONTAGE");
        assert_eq!(
            AuthoringError::NotifyOutsideSection {
                track: 0,
                notify: 0
            }
            .code(),
            "AUTH_NOTIFY_OUTSIDE"
        );
        assert_eq!(
            AuthoringError::SectionOverlap {
                first: 0,
                second: 1
            }
            .code(),
            "AUTH_SECTION_OVERLAP"
        );
        assert_eq!(
            AuthoringError::RuntimeUnsupported {
                parts: Box::from([])
            }
            .code(),
            "AUTH_RUNTIME_UNSUPPORTED"
        );
    }

    #[test]
    fn display_leads_with_the_code() {
        let err = AuthoringError::SectionOverlap {
            first: 0,
            second: 2,
        };
        let text = err.to_string();
        assert!(text.starts_with("AUTH_SECTION_OVERLAP: "));
        assert!(text.contains('0') && text.contains('2'));
    }
}
