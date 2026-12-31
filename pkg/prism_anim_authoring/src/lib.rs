//! Authoring data for Prism's animation engine: montages, sections, slots and
//! notifies (design §8.6), plus the tooling rules of §22.
//!
//! The crate sits between the editor and the runtime. It owns one editable model
//! ([`MontageAsset`]), one validation gate ([`MontageAsset::validate`] →
//! [`ValidatedMontage`]), one deterministic on-disk format ([`MontageAsset::to_text`]
//! / [`MontageAsset::from_text`]) and one small runtime ([`MontageRuntime`]).
//! Nothing in it renders, edits or schedules anything: an editor holds the
//! mutable model, a loader holds the text, and the game holds the validated
//! form.
//!
//! # Data flow
//!
//! ```text
//! PRSMG1 text ──from_text──▶ MontageAsset ──validate──▶ ValidatedMontage ──▶ MontageRuntime
//!        ▲                        │                          │
//!        └────────to_text─────────┘                          └──▶ NotifyPlan / AnimGraph
//! ```
//!
//! Validation is a one-way door: the runtime only accepts [`ValidatedMontage`],
//! so an unchecked asset cannot reach gameplay by accident (§22.5: the runtime
//! reads immutable, validated assets; the editor writes candidate → validate →
//! atomic replace).
//!
//! # Guarantees
//!
//! - **No panics on input.** Every fallible entry point returns
//!   [`AuthoringError`] with a stable `AUTH_*` [`code`](AuthoringError::code).
//! - **Deterministic text.** Serialization is byte-identical for the same asset,
//!   floats travel as IEEE-754 bit patterns, and the parser accepts only the
//!   canonical spelling.
//! - **Exactly-once notifies.** [`NotifyCursor`] keys on an unwrapped tick, so a
//!   frame that crosses several notifies emits all of them in order and a loop
//!   wrap emits none twice.
//! - **Exact phases.** Section starts are checked against the authored frame grid
//!   and the exact rational phase grid, because a section jump re-derives the
//!   phase from the section start with zero error.
//!
//! # Limits
//!
//! [`MAX_MONTAGE_SLOTS`] = 8, [`MAX_SECTIONS`] = 64, [`MAX_TRANSITIONS`] = 256,
//! [`MAX_TRACKS`] = 16, [`MAX_NOTIFIES`] = 4096, [`MAX_NOTIFIES_PER_FRAME`] = 64,
//! and a text asset may hold [`MAX_TEXT_LINES`] lines of [`MAX_LINE_BYTES`] bytes.

#![forbid(unsafe_code)]

extern crate alloc;

mod convert;
mod error;
mod montage;
mod notify;
mod runtime;
mod text;
mod validate;

pub use error::{AuthoringError, AuthoringResult};
pub use montage::{
    check_token, is_canonical_token, AnimNotify, LoopMode, MontageAsset, MontageSection,
    NotifyKind, NotifyPayload, NotifyTrack, SlotAsset, SlotBinding, TransitionCondition,
    TransitionRule, MAX_MONTAGE_SLOTS, MAX_NAME_LEN, MAX_NOTIFIES, MAX_SECTIONS, MAX_TRACKS,
    MAX_TRANSITIONS,
};
pub use notify::{
    NotifyCursor, NotifyPlan, NotifySection, ScheduledNotify, MAX_NOTIFIES_PER_FRAME,
};
pub use runtime::{AdvanceReport, ChangeReason, MontageRuntime, SectionChange};
pub use text::{MAGIC, MAX_LINE_BYTES, MAX_TEXT_LINES};
pub use validate::ValidatedMontage;
