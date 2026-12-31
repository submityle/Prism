//! Deterministic receive-side jitter buffer.
//!
//! The transport simulator in [`crate::transport_sim`] can reorder and drop
//! packets, and the session driver in [`crate::session_driver`] assumes the
//! application sees frames in sequence order. Something has to sit between them.
//! This module is that something: it holds out-of-order frames until their
//! predecessors arrive, exposes the *contiguous* prefix that is safe to play out,
//! and refuses to let a released sequence number come back to life.
//!
//! # Ordering contract
//!
//! The buffer owns one cursor, [`JitterBuffer::next_expected`]. Every frame with
//! a sequence below it has already been played out or deliberately skipped, and
//! the cursor only ever moves forward. That single monotonic rule is what makes
//! the "released index never resurrects" property hold:
//!
//! ```text
//! sequence <  next_expected  ->  Late, counted, dropped (business state untouched)
//! sequence == next_expected  ->  buffered; playable prefix immediately grows
//! sequence >  next_expected  ->  buffered as a hole filler
//! ```
//!
//! [`JitterBuffer::drain_playable`] removes the contiguous prefix and advances the
//! cursor over it. [`JitterBuffer::skip_through`] advances the cursor over a gap
//! the caller has given up on; it never moves backward, so it cannot be used to
//! re-open a released index either.
//!
//! # Capacity is fail-closed
//!
//! Three independent limits are checked *before* the frame is copied:
//!
//! | 维度 | 上限 | 拒绝错误 |
//! | --- | --- | --- |
//! | 槽位 | `max_slots` | `QueueFull` |
//! | 缓冲字节 | `max_bytes` | `ByteLimitExceeded` |
//! | 序列跨度 | `max_span` | `SequenceOutOfWindow` |
//!
//! A rejection bumps only the diagnostic counters; the frame map, the byte
//! counter, and the cursor stay byte-identical. The same holds for an empty
//! payload, which is refused because a zero-byte slot consumes queue capacity
//! without ever delivering anything.
//!
//! # Determinism
//!
//! Frames live in a [`alloc::collections::BTreeMap`], so iteration order — and
//! therefore [`JitterBuffer::signature`] — depends only on the sequence numbers.
//! There is no clock: a frame is late because its sequence is behind the cursor,
//! never because wall time passed.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Default number of buffered slots.
pub const DEFAULT_MAX_SLOTS: usize = 256;

/// Default byte capacity of the buffer (256 KiB).
pub const DEFAULT_MAX_BYTES: usize = 256 * 1024;

/// Default tolerated sequence distance between the cursor and an arriving frame.
pub const DEFAULT_MAX_SPAN: u64 = 1024;

/// One fail-closed dimension of [`JitterLimits`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum JitterBudgetKind {
    /// The number of buffered frames.
    Slots,
    /// The buffered byte count.
    Bytes,
    /// The tolerated sequence distance.
    Span,
}

impl JitterBudgetKind {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Slots => "slots",
            Self::Bytes => "bytes",
            Self::Span => "span",
        }
    }
}

/// Errors of the jitter buffer.
///
/// Every variant leaves the buffer's business state untouched: no frame is
/// inserted, no byte is charged, and the playout cursor does not move.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum JitterError {
    /// A limit is outside its accepted range.
    InvalidLimits {
        /// Stable name of the offending field.
        field: &'static str,
        /// Smallest accepted value.
        minimum: usize,
        /// Rejected value.
        value: usize,
    },
    /// The buffer already holds `max_slots` frames.
    QueueFull {
        /// Configured slot limit.
        limit: usize,
        /// Slots the buffer would have needed.
        requested: usize,
    },
    /// The frame would push the buffered byte count over `max_bytes`.
    ByteLimitExceeded {
        /// Configured byte limit.
        limit: usize,
        /// Byte count the buffer would have needed.
        requested: usize,
    },
    /// The frame's sequence is further ahead of the cursor than `max_span` allows.
    SequenceOutOfWindow {
        /// Configured span limit.
        limit: u64,
        /// Distance between the frame and the cursor.
        distance: u64,
    },
    /// The frame carries no payload.
    EmptyPayload,
}

impl JitterError {
    /// Returns the stable field name of a limits refusal.
    ///
    /// Returns `None` for the per-frame refusals.
    pub fn field(&self) -> Option<&'static str> {
        match self {
            Self::InvalidLimits { field, .. } => Some(field),
            Self::QueueFull { .. }
            | Self::ByteLimitExceeded { .. }
            | Self::SequenceOutOfWindow { .. }
            | Self::EmptyPayload => None,
        }
    }

    /// Returns the fail-closed dimension this refusal belongs to.
    pub fn kind(&self) -> Option<JitterBudgetKind> {
        match self {
            Self::InvalidLimits {
                field: "max_slots", ..
            }
            | Self::QueueFull { .. } => Some(JitterBudgetKind::Slots),
            Self::InvalidLimits {
                field: "max_bytes", ..
            }
            | Self::ByteLimitExceeded { .. } => Some(JitterBudgetKind::Bytes),
            Self::InvalidLimits {
                field: "max_span", ..
            }
            | Self::SequenceOutOfWindow { .. } => Some(JitterBudgetKind::Span),
            Self::InvalidLimits { .. } | Self::EmptyPayload => None,
        }
    }
}

/// Fail-closed limits of one [`JitterBuffer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JitterLimits {
    max_slots: usize,
    max_bytes: usize,
    max_span: u64,
}

impl JitterLimits {
    /// Default limits: 256 slots, 256 KiB, and a 1024-sequence span.
    pub const DEFAULT: Self = Self::new(DEFAULT_MAX_SLOTS, DEFAULT_MAX_BYTES, DEFAULT_MAX_SPAN);

    /// Creates limits from the three dimensions.
    pub const fn new(max_slots: usize, max_bytes: usize, max_span: u64) -> Self {
        Self {
            max_slots,
            max_bytes,
            max_span,
        }
    }

    /// Validates every dimension.
    ///
    /// # Errors
    ///
    /// Returns [`JitterError::InvalidLimits`] for the first zero field, in the
    /// fixed order `max_slots`, `max_bytes`, `max_span`.
    pub const fn validate(&self) -> Result<(), JitterError> {
        if self.max_slots == 0 {
            return Err(JitterError::InvalidLimits {
                field: "max_slots",
                minimum: 1,
                value: 0,
            });
        }
        if self.max_bytes == 0 {
            return Err(JitterError::InvalidLimits {
                field: "max_bytes",
                minimum: 1,
                value: 0,
            });
        }
        if self.max_span == 0 {
            return Err(JitterError::InvalidLimits {
                field: "max_span",
                minimum: 1,
                value: 0,
            });
        }
        Ok(())
    }

    /// Returns the slot limit.
    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Returns the byte limit.
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the sequence-span limit.
    pub const fn max_span(&self) -> u64 {
        self.max_span
    }
}

/// What [`JitterBuffer::push`] did with a frame.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum JitterPushOutcome {
    /// The frame was inserted, leaving this many contiguous frames playable.
    Buffered {
        /// Sequence of the inserted frame.
        sequence: u64,
        /// Length of the contiguous prefix starting at the cursor.
        playable_len: usize,
    },
    /// The sequence was already buffered; nothing was inserted.
    Duplicate {
        /// Sequence of the duplicate.
        sequence: u64,
    },
    /// The sequence was already released (played out or skipped) and was dropped.
    Late {
        /// Sequence of the dropped frame.
        sequence: u64,
        /// The cursor the frame fell behind.
        next_expected: u64,
    },
}

/// One frame handed back by [`JitterBuffer::drain_playable`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JitterFrame {
    sequence: u64,
    bytes: Vec<u8>,
}

impl JitterFrame {
    /// Returns the frame's sequence number.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns the frame's payload.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the frame's payload length in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns whether the payload is empty.
    ///
    /// Always `false` for frames produced by the buffer: empty payloads are
    /// refused at [`JitterBuffer::push`].
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Cumulative counters of one [`JitterBuffer`].
///
/// Diagnostics only: a rejected push bumps exactly one `rejected_*` counter and
/// nothing else, which is what lets a caller tell "the link is reordering" from
/// "the buffer is too small".
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct JitterStats {
    accepted: u64,
    played: u64,
    duplicates: u64,
    late: u64,
    skipped: u64,
    rejected_full: u64,
    rejected_bytes: u64,
    rejected_span: u64,
    rejected_empty: u64,
}

impl JitterStats {
    /// Returns how many frames were inserted.
    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Returns how many frames were played out by [`JitterBuffer::drain_playable`].
    pub const fn played(&self) -> u64 {
        self.played
    }

    /// Returns how many duplicate sequences were seen.
    pub const fn duplicates(&self) -> u64 {
        self.duplicates
    }

    /// Returns how many frames arrived behind the cursor and were dropped.
    pub const fn late(&self) -> u64 {
        self.late
    }

    /// Returns how many sequences the cursor jumped over without a frame.
    pub const fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Returns how many pushes were refused for lack of slots.
    pub const fn rejected_full(&self) -> u64 {
        self.rejected_full
    }

    /// Returns how many pushes were refused for lack of bytes.
    pub const fn rejected_bytes(&self) -> u64 {
        self.rejected_bytes
    }

    /// Returns how many pushes were refused for an out-of-window sequence.
    pub const fn rejected_span(&self) -> u64 {
        self.rejected_span
    }

    /// Returns how many pushes were refused for an empty payload.
    pub const fn rejected_empty(&self) -> u64 {
        self.rejected_empty
    }
}

/// Reorder-and-buffer queue for receive-side replication frames.
///
/// See the module documentation for the ordering contract and the capacity
/// discipline.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JitterBuffer {
    limits: JitterLimits,
    slots: BTreeMap<u64, Vec<u8>>,
    next_expected: u64,
    bytes_used: usize,
    terminal: bool,
    stats: JitterStats,
}

impl JitterBuffer {
    /// Creates an empty buffer starting at sequence `first_sequence`.
    ///
    /// # Errors
    ///
    /// Returns every [`JitterError::InvalidLimits`] of [`JitterLimits::validate`].
    pub fn new(limits: JitterLimits, first_sequence: u64) -> Result<Self, JitterError> {
        limits.validate()?;
        Ok(Self {
            limits,
            slots: BTreeMap::new(),
            next_expected: first_sequence,
            bytes_used: 0,
            terminal: false,
            stats: JitterStats::default(),
        })
    }

    /// Creates an empty buffer with [`JitterLimits::DEFAULT`] starting at zero.
    ///
    /// # Errors
    ///
    /// Infallible for the crate's own defaults, but the signature stays a
    /// `Result` so a caller cannot accidentally depend on that.
    pub fn with_defaults() -> Result<Self, JitterError> {
        Self::new(JitterLimits::DEFAULT, 0)
    }

    /// Returns the limits.
    pub const fn limits(&self) -> &JitterLimits {
        &self.limits
    }

    /// Returns the sequence the playout is waiting for.
    pub const fn next_expected(&self) -> u64 {
        self.next_expected
    }

    /// Returns how many frames are buffered, holes included.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns whether no frame is buffered.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Returns the buffered byte count.
    pub const fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    /// Returns whether the sequence space is exhausted at `u64::MAX`.
    ///
    /// Once the cursor reaches the last sequence there is no successor to move
    /// to, so every later arrival is late by definition. This is unreachable in
    /// any real session, but stating it keeps the "released index never
    /// resurrects" invariant total instead of "total except at 2^64".
    pub const fn is_terminal(&self) -> bool {
        self.terminal
    }

    /// Returns the cumulative counters.
    pub const fn stats(&self) -> JitterStats {
        self.stats
    }

    /// Returns whether a sequence is currently buffered.
    pub fn contains(&self, sequence: u64) -> bool {
        self.slots.contains_key(&sequence)
    }

    /// Returns the length of the contiguous prefix starting at the cursor.
    ///
    /// This is the playable upper bound: every sequence in
    /// `[next_expected, next_expected + len)` is buffered, so playing that prefix
    /// cannot starve a predecessor.
    pub fn playable_len(&self) -> usize {
        let mut len = 0usize;
        let mut cursor = self.next_expected;
        while self.slots.contains_key(&cursor) {
            len += 1;
            match cursor.checked_add(1) {
                Some(next) => cursor = next,
                None => break,
            }
        }
        len
    }

    /// Returns the exclusive upper bound of the playable prefix.
    ///
    /// Equal to `next_expected + playable_len()`, saturating at `u64::MAX`.
    pub fn playable_upper_bound(&self) -> u64 {
        let len = self.playable_len() as u64;
        self.next_expected.saturating_add(len)
    }

    /// Inserts one frame, or explains why it was dropped.
    ///
    /// # Errors
    ///
    /// Returns [`JitterError::EmptyPayload`] for a zero-byte frame,
    /// [`JitterError::SequenceOutOfWindow`] when the sequence is `max_span` or
    /// more ahead of the cursor, [`JitterError::QueueFull`] when every slot is
    /// taken, and [`JitterError::ByteLimitExceeded`] when the payload would not
    /// fit in `max_bytes`. All four leave the buffer byte-identical apart from
    /// the matching `rejected_*` counter.
    ///
    /// A sequence behind the cursor is not an error: it is dropped and counted as
    /// [`JitterPushOutcome::Late`], which is what "late packets are dropped" means
    /// for a caller that cannot act on it.
    pub fn push(&mut self, sequence: u64, bytes: &[u8]) -> Result<JitterPushOutcome, JitterError> {
        if bytes.is_empty() {
            self.stats.rejected_empty = self.stats.rejected_empty.saturating_add(1);
            return Err(JitterError::EmptyPayload);
        }
        if self.terminal || sequence < self.next_expected {
            self.stats.late = self.stats.late.saturating_add(1);
            return Ok(JitterPushOutcome::Late {
                sequence,
                next_expected: self.next_expected,
            });
        }
        let distance = sequence - self.next_expected;
        if distance >= self.limits.max_span {
            self.stats.rejected_span = self.stats.rejected_span.saturating_add(1);
            return Err(JitterError::SequenceOutOfWindow {
                limit: self.limits.max_span,
                distance,
            });
        }
        if self.slots.contains_key(&sequence) {
            self.stats.duplicates = self.stats.duplicates.saturating_add(1);
            return Ok(JitterPushOutcome::Duplicate { sequence });
        }
        if self.slots.len() >= self.limits.max_slots {
            self.stats.rejected_full = self.stats.rejected_full.saturating_add(1);
            return Err(JitterError::QueueFull {
                limit: self.limits.max_slots,
                requested: self.slots.len().saturating_add(1),
            });
        }
        let required = self.bytes_used.saturating_add(bytes.len());
        if required > self.limits.max_bytes {
            self.stats.rejected_bytes = self.stats.rejected_bytes.saturating_add(1);
            return Err(JitterError::ByteLimitExceeded {
                limit: self.limits.max_bytes,
                requested: required,
            });
        }

        let mut payload = Vec::with_capacity(bytes.len());
        payload.extend_from_slice(bytes);
        self.slots.insert(sequence, payload);
        self.bytes_used = required;
        self.stats.accepted = self.stats.accepted.saturating_add(1);
        Ok(JitterPushOutcome::Buffered {
            sequence,
            playable_len: self.playable_len(),
        })
    }

    /// Moves the contiguous prefix into `out` and advances the cursor over it.
    ///
    /// Returns how many frames were played. The cursor advances past every played
    /// frame, so those sequences are [`JitterPushOutcome::Late`] from then on.
    pub fn drain_playable(&mut self, out: &mut Vec<JitterFrame>) -> usize {
        let mut played = 0usize;
        loop {
            let Some(bytes) = self.slots.remove(&self.next_expected) else {
                break;
            };
            self.bytes_used = self.bytes_used.saturating_sub(bytes.len());
            out.push(JitterFrame {
                sequence: self.next_expected,
                bytes,
            });
            played += 1;
            self.stats.played = self.stats.played.saturating_add(1);
            match self.next_expected.checked_add(1) {
                Some(next) => self.next_expected = next,
                None => {
                    self.terminal = true;
                    break;
                }
            }
        }
        played
    }

    /// Advances the cursor to `through`, discarding whatever the gap still holds.
    ///
    /// Returns how many sequences the cursor jumped over. This is the explicit
    /// "give up on this gap" operation a playout timer would call; it never moves
    /// the cursor backward, and the skipped sequences are unreachable afterwards.
    /// A `through` at or behind the cursor is a no-op returning zero.
    pub fn skip_through(&mut self, through: u64) -> usize {
        if self.terminal || through < self.next_expected {
            return 0;
        }
        let jumped = through - self.next_expected;
        match through.checked_add(1) {
            Some(target) => {
                self.drop_below(target);
                self.next_expected = target;
                self.stats.skipped = self.stats.skipped.saturating_add(jumped.saturating_add(1));
                usize::try_from(jumped.saturating_add(1)).unwrap_or(usize::MAX)
            }
            None => {
                // `through` is the last representable sequence: there is no
                // successor to advance to, so the buffer becomes terminal.
                self.drop_below(u64::MAX);
                if let Some(payload) = self.slots.remove(&u64::MAX) {
                    self.bytes_used = self.bytes_used.saturating_sub(payload.len());
                }
                self.next_expected = u64::MAX;
                self.terminal = true;
                let jumped = jumped.saturating_add(1);
                self.stats.skipped = self.stats.skipped.saturating_add(jumped);
                usize::try_from(jumped).unwrap_or(usize::MAX)
            }
        }
    }

    /// Returns the FNV-1a signature of the buffer contents.
    ///
    /// The map is ordered, so two buffers that received the same sequence of
    /// pushes have equal signatures even if they were fed in different orders only
    /// when the resulting *contents* are equal — which is exactly the property a
    /// replay test wants to assert.
    pub fn signature(&self) -> u64 {
        let mut state = 0xcbf2_9ce4_8422_2325;
        state = mix(state, self.next_expected);
        state = mix(state, self.bytes_used as u64);
        state = mix(state, self.slots.len() as u64);
        state = mix(state, u64::from(self.terminal));
        for (sequence, payload) in &self.slots {
            state = mix(state, *sequence);
            state = mix(state, payload.len() as u64);
            for byte in payload {
                state = mix(state, u64::from(*byte));
            }
        }
        state
    }

    /// Removes and discards every buffered frame below `bound`.
    ///
    /// Returns how many frames were discarded, and keeps `bytes_used` in step.
    /// Frames at or above `bound` stay buffered.
    fn drop_below(&mut self, bound: u64) -> usize {
        let mut dropped = 0usize;
        while let Some((sequence, payload)) = self.slots.pop_first() {
            if sequence >= bound {
                self.slots.insert(sequence, payload);
                break;
            }
            self.bytes_used = self.bytes_used.saturating_sub(payload.len());
            dropped += 1;
        }
        dropped
    }

    /// Discards every buffered frame without moving the playout cursor.
    ///
    /// Use on session teardown: the frames are gone but the cursor keeps its
    /// position, so an in-flight frame from the old session cannot be mistaken for
    /// the next one.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.bytes_used = 0;
    }
}

/// Folds one `u64` into an FNV-1a state, little-endian.
fn mix(state: u64, value: u64) -> u64 {
    let mut state = state;
    for byte in value.to_le_bytes() {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x0000_0100_0000_01B3);
    }
    state
}

#[cfg(test)]
#[path = "../text/unit/jitter_buffer_tests.rs"]
mod jitter_buffer_tests;
