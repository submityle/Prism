//! Segmented journal files with a checkpoint-anchored replay bound.
//!
//! The version-2 [`crate::FileJournal`] is one file that grows without bound:
//! every restart replays the whole history, and a single damaged byte costs the
//! entire log. This module keeps the same record framing but stores the log as a
//! run of segment files beside one lock file:
//!
//! ```text
//! <base>.lock        exclusivity, never written after creation
//! <base>.j0          segment 0: 32-byte header followed by records
//! <base>.j1          segment 1
//! ...
//! ```
//!
//! A segment header is 32 bytes, little-endian, checksummed over its first 28
//! bytes: magic `"PWJS"`, the segment version, the segment index, the first
//! sequence the segment holds, four reserved zero bytes, and a CRC-32 in the
//! last four bytes. Records keep the version-2 layout
//! `payload_len u32 | sequence u64 | payload | crc32 u32` with the CRC covering
//! the 12 header bytes and the payload, so every record is self-checking.
//!
//! # Frame shapes
//!
//! A single append is one self-checking record and needs no commit marker: the
//! record CRC plus the append-only sequence rule already make it atomic, so a
//! torn append is detectable and discarded on its own.
//!
//! A multi-record batch cannot work that way, because atomicity must span every
//! record of the batch. Batches therefore reuse the version-2 commit frame
//! exactly: the high bit of each member record's length word is set to mark it
//! as a batch member (payloads are capped at 16 MiB, so the bit is never part of
//! a real length), and the member run is closed by one commit record whose
//! sequence word is [`COMMIT_SEQUENCE`] and whose payload is
//! `PBAT | count u32 | start u64 | hash u32`, with `hash` the CRC-32 of the
//! member record bytes in order. Recovery publishes a batch only when the commit
//! record is present and its count, start sequence, and hash all agree with the
//! members it closes; anything else discards the whole member run, so a crash
//! can never expose a half batch.
//!
//! Segment version `1` (no commit frames, one record per append) stays readable.
//! The first batch append to a legacy journal rolls to a version-2 segment first,
//! so a batch frame is never written into a header that does not announce it.
//!
//! # Rolling
//!
//! The journal rolls to the next index *before* an append when the active
//! segment already holds [`SegmentLimits::max_records_per_segment`] records or
//! when the record would push it past [`SegmentLimits::roll_bytes`]. The new
//! header is written to a temporary file, synced, and renamed into place, so a
//! crash either leaves the previous segment alone or leaves one complete new
//! header. A single-record segment is always allowed, so a record larger than
//! the roll threshold still makes progress as long as it fits the byte budget.
//!
//! A batch frame never spans two segments: the roll decision is made for the
//! whole frame before its first byte is written, so a frame is either entirely
//! inside one segment or rejected with
//! [`SegmentError::BatchExceedsSegment`].
//!
//! # Replay bound
//!
//! Recovery never replays the whole history. The caller supplies a *floor*: the
//! first sequence not covered by a committed checkpoint. Retained records form a
//! contiguous sequence range, so the exact number of records at or after the
//! floor is `end_sequence - floor`, and [`ReplayPlan::replay_upper_bound`]
//! reports it before any state is materialized. Records below the floor are
//! checksum-verified but neither decoded nor applied, and the in-memory
//! [`AppendOnlyLog`] is seeded at the floor with [`AppendOnlyLog::starting_at`].
//!
//! # Segment numbering and deletion
//!
//! Retained indices must form one contiguous run. A checkpoint may cover and
//! delete a *prefix* of the run ([`SegmentedJournal::prune_covered`]), which is
//! the only legal reason for the run to start above zero: the first retained
//! segment must still start at or before the floor. An interior gap
//! ([`SegmentError::MissingSegment`]), a sequence hole
//! ([`SegmentError::SegmentGap`]), and an overlap
//! ([`SegmentError::SegmentOverlap`]) are all reported instead of skipped.
//!
//! # Damage
//!
//! Damage to the last segment is repaired: recovery keeps the last complete
//! record, truncates the invalid tail, and reports exactly how many bytes were
//! discarded through [`SegmentRecovery`]. Damage anywhere else is fail-closed
//! ([`SegmentError::CorruptSegment`]): a middle segment is never truncated and
//! never skipped, because that would silently drop confirmed history.

use alloc::vec::Vec;
use core::fmt;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::durable::{commit_payload, decode_commit, encode_raw_record, COMMIT_SEQUENCE};
use crate::hash::checksum32;
use crate::{
    decode_transaction, encode_transaction, AppendOnlyLog, CheckpointError, CheckpointFallback,
    CheckpointStore, CodecError, LogError, Snapshot, Timeline, TimelineError, Transaction,
    WorldState,
};

const SEGMENT_MAGIC: [u8; 4] = *b"PWJS";
/// Layout version this crate writes for segments that hold batch frames.
const SEGMENT_VERSION: u32 = 2;
/// Layout version for segments that only ever hold independent records.
///
/// New segments start here so a journal that never batch-appends stays
/// byte-identical to the original layout. A segment moves to
/// [`SEGMENT_VERSION`] only when it must hold a commit frame.
const SEGMENT_VERSION_BASE: u32 = 1;
const HEADER_CRC_OFFSET: usize = 28;
const RECORD_HEADER_LEN: u64 = 12;
const RECORD_TRAILER_LEN: u64 = 4;
const MAX_RECORD_PAYLOAD: u32 = 16 * 1024 * 1024;
const BATCH_MEMBER_FLAG: u32 = 1 << 31;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Byte length of one segment header.
pub const SEGMENT_HEADER_LEN: u64 = 32;

/// Fail-closed limits applied to a segmented journal.
///
/// The four budgets are inclusive: a journal exactly at a limit is accepted and
/// one byte or record above it is rejected. Every check runs before the first
/// byte of a rejected open or append reaches the disk, so a rejected operation
/// leaves the directory byte-identical.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentLimits {
    max_segments: usize,
    max_segment_bytes: u64,
    max_total_bytes: u64,
    max_replay_records: usize,
    max_records_per_segment: usize,
    roll_bytes: u64,
    max_batch_records: usize,
    max_batch_bytes: u64,
}

impl SegmentLimits {
    /// Creates limits whose rolling follows the per-segment byte budget.
    pub const fn new(
        max_segments: usize,
        max_segment_bytes: u64,
        max_total_bytes: u64,
        max_replay_records: usize,
    ) -> Self {
        Self {
            max_segments,
            max_segment_bytes,
            max_total_bytes,
            max_replay_records,
            max_records_per_segment: if max_replay_records == 0 {
                1
            } else {
                max_replay_records
            },
            roll_bytes: max_segment_bytes,
            max_batch_records: crate::durable::MAX_JOURNAL_BATCH_TRANSACTIONS,
            max_batch_bytes: crate::durable::MAX_JOURNAL_BATCH_BYTES as u64,
        }
    }

    /// Returns limits that roll after `max_records_per_segment` records or when
    /// the next record would push the active segment past `roll_bytes`.
    pub const fn with_rolling(self, max_records_per_segment: usize, roll_bytes: u64) -> Self {
        Self {
            max_segments: self.max_segments,
            max_segment_bytes: self.max_segment_bytes,
            max_total_bytes: self.max_total_bytes,
            max_replay_records: self.max_replay_records,
            max_records_per_segment,
            roll_bytes,
            max_batch_records: self.max_batch_records,
            max_batch_bytes: self.max_batch_bytes,
        }
    }

    /// Returns limits that reject a batch frame holding more than
    /// `max_batch_records` transactions or more than `max_batch_bytes` bytes.
    ///
    /// The defaults are the single-file journal's own batch limits
    /// (`MAX_JOURNAL_BATCH_TRANSACTIONS` and `MAX_JOURNAL_BATCH_BYTES`), so both
    /// layouts reject the same batches.
    pub const fn with_batch_limits(self, max_batch_records: usize, max_batch_bytes: u64) -> Self {
        Self {
            max_segments: self.max_segments,
            max_segment_bytes: self.max_segment_bytes,
            max_total_bytes: self.max_total_bytes,
            max_replay_records: self.max_replay_records,
            max_records_per_segment: self.max_records_per_segment,
            roll_bytes: self.roll_bytes,
            max_batch_records,
            max_batch_bytes,
        }
    }

    /// Returns the maximum number of retained segment files.
    pub const fn max_segments(self) -> usize {
        self.max_segments
    }

    /// Returns the maximum byte length of one segment file.
    pub const fn max_segment_bytes(self) -> u64 {
        self.max_segment_bytes
    }

    /// Returns the maximum byte length of all segment files together.
    pub const fn max_total_bytes(self) -> u64 {
        self.max_total_bytes
    }

    /// Returns the maximum number of records replayed after the floor.
    pub const fn max_replay_records(self) -> usize {
        self.max_replay_records
    }

    /// Returns the record count that triggers a roll.
    pub const fn max_records_per_segment(self) -> usize {
        self.max_records_per_segment
    }

    /// Returns the active-segment byte length that triggers a roll.
    pub const fn roll_bytes(self) -> u64 {
        self.roll_bytes
    }

    /// Returns the maximum number of transactions one batch frame may hold.
    pub const fn max_batch_records(self) -> usize {
        self.max_batch_records
    }

    /// Returns the maximum byte length of one batch frame.
    pub const fn max_batch_bytes(self) -> u64 {
        self.max_batch_bytes
    }

    /// Normalizes a caller-supplied limit set into one the journal can honor.
    fn normalized(self) -> Self {
        let max_segment_bytes = self.max_segment_bytes.max(SEGMENT_HEADER_LEN);
        let roll_bytes = self.roll_bytes.clamp(SEGMENT_HEADER_LEN, max_segment_bytes);
        Self {
            max_segments: self.max_segments.max(1),
            max_segment_bytes,
            max_total_bytes: self.max_total_bytes.max(SEGMENT_HEADER_LEN),
            max_replay_records: self.max_replay_records,
            max_records_per_segment: self.max_records_per_segment.max(1),
            roll_bytes,
            // The commit frame's record count must stay readable by
            // `decode_commit`, which is shared with the single-file journal.
            max_batch_records: self
                .max_batch_records
                .clamp(1, crate::durable::MAX_JOURNAL_BATCH_TRANSACTIONS),
            max_batch_bytes: self.max_batch_bytes.max(1),
        }
    }
}

/// Default limits: eight segments of at most one mebibyte each, eight mebibytes
/// of log, 4096 records per segment, and one million replayed records.
pub const DEFAULT_SEGMENT_LIMITS: SegmentLimits =
    SegmentLimits::new(8, 1024 * 1024, 8 * 1024 * 1024, 1_048_576).with_rolling(4096, 1024 * 1024);

/// Why a segment near the end of the log could not be used as written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SegmentRecoveryReason {
    /// The segment header itself was cut short.
    TruncatedHeader,
    /// The segment header magic, version, or checksum did not validate.
    InvalidHeader,
    /// A record header, payload, or checksum was cut short.
    TruncatedRecord,
    /// A record checksum did not match its header and payload.
    ChecksumMismatch,
    /// A record declared an impossible payload length or did not decode.
    InvalidPayload,
    /// A record sequence disagreed with its position in the journal.
    SequenceMismatch,
    /// The decoded transaction violated append-only log rules.
    LogValidation,
    /// A batch member run reached the end of the segment without its commit
    /// frame, so the whole run is discarded.
    BatchIncomplete,
    /// A batch commit frame was present but its checksum disagreed with the
    /// member records it closes.
    BatchChecksumMismatch,
    /// A batch commit frame disagreed with the members on count or start
    /// sequence, or a member run was closed by an independent record.
    BatchShapeMismatch,
}

/// Details of the tail repair performed while opening a segmented journal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentRecovery {
    segment_index: u64,
    truncated_bytes: u64,
    reason: SegmentRecoveryReason,
}

impl SegmentRecovery {
    /// Returns the segment index the discarded bytes were read from.
    pub const fn segment_index(self) -> u64 {
        self.segment_index
    }

    /// Returns how many bytes were discarded from the invalid tail.
    pub const fn truncated_bytes(self) -> u64 {
        self.truncated_bytes
    }

    /// Returns why the tail was discarded.
    pub const fn reason(self) -> SegmentRecoveryReason {
        self.reason
    }
}

/// One retained segment file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentMeta {
    index: u64,
    start_sequence: u64,
    end_sequence: u64,
    records: usize,
    bytes: u64,
    version: u32,
}

impl SegmentMeta {
    /// Returns the segment index, which is also its file-name suffix.
    pub const fn index(self) -> u64 {
        self.index
    }

    /// Returns the first sequence stored in this segment.
    pub const fn start_sequence(self) -> u64 {
        self.start_sequence
    }

    /// Returns the first sequence after this segment.
    pub const fn end_sequence(self) -> u64 {
        self.end_sequence
    }

    /// Returns how many records this segment stores.
    pub const fn records(self) -> usize {
        self.records
    }

    /// Returns the byte length of this segment file.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// Returns the on-disk layout version this segment declares.
    ///
    /// Version `1` segments predate batch commit frames. Reading one is fully
    /// supported; the first batch append after one rolls to a version-2 segment.
    pub const fn version(self) -> u32 {
        self.version
    }
}

/// What recovery may skip, and the hard upper bound on its replay work.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplayPlan {
    floor: u64,
    first_replayed_segment: Option<u64>,
    covered_segments: Vec<u64>,
    replay_upper_bound: usize,
}

impl ReplayPlan {
    /// Returns the first sequence not covered by the checkpoint.
    pub const fn floor(&self) -> u64 {
        self.floor
    }

    /// Returns the segment the replay starts in, if any record is replayed.
    pub const fn first_replayed_segment(&self) -> Option<u64> {
        self.first_replayed_segment
    }

    /// Returns the segments entirely covered by the checkpoint, oldest first.
    ///
    /// These are the only segments a prune may remove; the returned order is
    /// exactly the deletion order.
    pub fn covered_segments(&self) -> &[u64] {
        &self.covered_segments
    }

    /// Returns the exact number of records replay can apply.
    ///
    /// Retained sequences are contiguous, so this is `end - floor`: it is a
    /// bound a caller may assert against its own replay budget before any state
    /// is materialized.
    pub const fn replay_upper_bound(&self) -> usize {
        self.replay_upper_bound
    }
}

/// What a checkpoint-gated prune removed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PruneOutcome {
    removed: Vec<u64>,
    first_retained: u64,
    bytes_reclaimed: u64,
}

impl PruneOutcome {
    /// Returns the removed segment indices in deletion order.
    pub fn removed(&self) -> &[u64] {
        &self.removed
    }

    /// Returns the index of the oldest segment still retained.
    pub const fn first_retained(&self) -> u64 {
        self.first_retained
    }

    /// Returns how many bytes of segment files were removed.
    pub const fn bytes_reclaimed(&self) -> u64 {
        self.bytes_reclaimed
    }
}

/// Errors from opening, appending to, or pruning a segmented journal.
#[derive(Debug)]
pub enum SegmentError {
    /// The operating system rejected a file operation.
    Io(io::Error),
    /// Another handle holds the journal lock.
    Locked,
    /// An exclusive operating-system file lock could not be acquired.
    Lock(io::Error),
    /// A previous I/O failure requires dropping and reopening this journal.
    Poisoned,
    /// An append failed and its rollback of the file boundary also failed.
    RollbackFailed {
        /// The original write failure.
        operation: io::Error,
        /// The failure encountered while restoring the previous boundary.
        rollback: io::Error,
    },
    /// A journal base path has no usable file name.
    InvalidPath,
    /// The header of a non-last segment was cut short.
    TruncatedHeader {
        /// Segment index.
        index: u64,
    },
    /// A segment header had the wrong magic, version, or checksum.
    InvalidHeader {
        /// Segment index.
        index: u64,
    },
    /// A segment header declared a version this crate cannot read.
    UnsupportedVersion {
        /// Segment index.
        index: u64,
        /// Version found in the header.
        version: u32,
    },
    /// A segment header did not name the index its file name did.
    HeaderIndexMismatch {
        /// Index parsed from the file name.
        name: u64,
        /// Index stored in the header.
        header: u64,
    },
    /// A segment index is missing between two retained segments.
    MissingSegment {
        /// Index that should have existed.
        expected: u64,
        /// Index that was found instead.
        actual: u64,
    },
    /// Two adjacent segments leave a hole in the global sequence.
    SegmentGap {
        /// Previous segment index.
        previous_index: u64,
        /// First sequence after the previous segment.
        previous_end: u64,
        /// First sequence of the next segment.
        next_start: u64,
    },
    /// Two adjacent segments claim the same sequences.
    SegmentOverlap {
        /// Previous segment index.
        previous_index: u64,
        /// First sequence after the previous segment.
        previous_end: u64,
        /// First sequence claimed by the next segment.
        next_start: u64,
    },
    /// The first retained segment does not start where the journal must start.
    SegmentStartMismatch {
        /// Segment index.
        index: u64,
        /// Start sequence found in the header.
        start_sequence: u64,
    },
    /// The checkpoint floor is not covered by the retained segments.
    CoverageGap {
        /// First sequence not covered by the checkpoint.
        floor: u64,
        /// First retained record sequence, when any segment exists.
        first_retained: Option<u64>,
    },
    /// A non-last segment holds no record.
    EmptySegment {
        /// Segment index.
        index: u64,
    },
    /// A non-last segment is damaged and must not be repaired or skipped.
    CorruptSegment {
        /// Segment index.
        index: u64,
        /// Byte offset of the first invalid record.
        offset: u64,
        /// What was wrong with the segment.
        reason: SegmentRecoveryReason,
    },
    /// A transaction did not fit the record frame.
    RecordTooLarge(u32),
    /// A record payload was not a valid transaction frame.
    Codec(CodecError),
    /// The in-memory log rejected a transaction.
    Log(LogError),
    /// The record sequence disagreed with the decoded transaction sequence.
    RecordSequenceMismatch {
        /// Sequence stored in the record.
        record: u64,
        /// Sequence stored in the transaction.
        transaction: u64,
    },
    /// Rolling would exceed the segment-count budget.
    SegmentCountExceeded {
        /// Segments that would exist.
        segments: usize,
        /// Configured maximum.
        max: usize,
    },
    /// A segment would exceed the per-segment byte budget.
    SegmentBytesExceeded {
        /// Segment index that would overflow.
        segment: u64,
        /// Bytes that would exist.
        bytes: u64,
        /// Configured maximum.
        max: u64,
    },
    /// The log would exceed the total byte budget.
    TotalBytesExceeded {
        /// Bytes that would exist.
        bytes: u64,
        /// Configured maximum.
        max: u64,
    },
    /// The replay bound would exceed the recovery budget.
    ReplayBudgetExceeded {
        /// Records that would be replayed.
        records: usize,
        /// Configured maximum.
        max: usize,
    },
    /// A batch frame would exceed the per-frame transaction budget.
    BatchRecordsExceeded {
        /// Transactions the frame would hold.
        transactions: usize,
        /// Configured maximum.
        max: usize,
    },
    /// A batch frame would exceed the per-frame byte budget.
    BatchBytesExceeded {
        /// Bytes the frame would hold.
        bytes: u64,
        /// Configured maximum.
        max: u64,
    },
    /// A batch frame cannot fit in one segment, and a frame may not span two.
    BatchExceedsSegment {
        /// Bytes the frame would hold.
        batch_bytes: u64,
        /// Bytes one segment may hold.
        max: u64,
    },
    /// A checkpoint covers sequences the journal no longer holds.
    ManifestAheadOfJournal {
        /// Sequence covered by the checkpoint.
        covered: u64,
        /// First sequence after the journal.
        end: u64,
    },
    /// A prune requires a committed checkpoint and none exists.
    NoCommittedCheckpoint,
    /// The checkpoint store rejected an operation.
    Checkpoint(CheckpointError),
    /// Replaying retained records onto the checkpoint state was rejected.
    Replay(TimelineError),
}

impl fmt::Display for SegmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "segment I/O error: {error}"),
            Self::Locked => formatter.write_str("journal is locked by another handle"),
            Self::Lock(error) => write!(formatter, "journal exclusive lock error: {error}"),
            Self::Poisoned => {
                formatter.write_str("journal is poisoned; drop and reopen to recover")
            }
            Self::RollbackFailed {
                operation,
                rollback,
            } => write!(
                formatter,
                "{operation}; segment rollback also failed: {rollback}"
            ),
            Self::InvalidPath => formatter.write_str("journal path has no usable file name"),
            Self::TruncatedHeader { index } => {
                write!(formatter, "segment {index} header is truncated")
            }
            Self::InvalidHeader { index } => write!(formatter, "segment {index} header is invalid"),
            Self::UnsupportedVersion { index, version } => {
                write!(formatter, "segment {index} has unsupported version {version}")
            }
            Self::HeaderIndexMismatch { name, header } => write!(
                formatter,
                "segment file {name} contains header index {header}"
            ),
            Self::MissingSegment { expected, actual } => write!(
                formatter,
                "segment {expected} is missing; next retained segment is {actual}"
            ),
            Self::SegmentGap {
                previous_index,
                previous_end,
                next_start,
            } => write!(
                formatter,
                "segment {previous_index} ends at sequence {previous_end} but the next segment starts at {next_start}"
            ),
            Self::SegmentOverlap {
                previous_index,
                previous_end,
                next_start,
            } => write!(
                formatter,
                "segment {previous_index} already reached sequence {previous_end} but the next segment restarts at {next_start}"
            ),
            Self::SegmentStartMismatch {
                index,
                start_sequence,
            } => write!(
                formatter,
                "segment {index} starts at {start_sequence} but the journal must start at zero"
            ),
            Self::CoverageGap {
                floor,
                first_retained,
            } => match first_retained {
                Some(first) => write!(
                    formatter,
                    "journal starts at sequence {first} but the checkpoint covers only up to {floor}"
                ),
                None => write!(
                    formatter,
                    "no segment remains to cover the checkpoint at sequence {floor}"
                ),
            },
            Self::EmptySegment { index } => {
                write!(formatter, "segment {index} is empty but is not the last segment")
            }
            Self::CorruptSegment {
                index,
                offset,
                reason,
            } => write!(
                formatter,
                "segment {index} is corrupt at byte {offset}: {reason:?}"
            ),
            Self::RecordTooLarge(length) => {
                write!(formatter, "journal record is too large: {length}")
            }
            Self::Codec(error) => write!(formatter, "journal codec error: {error:?}"),
            Self::Log(error) => write!(formatter, "journal log error: {error:?}"),
            Self::RecordSequenceMismatch {
                record,
                transaction,
            } => write!(
                formatter,
                "record sequence {record} differs from transaction sequence {transaction}"
            ),
            Self::SegmentCountExceeded { segments, max } => write!(
                formatter,
                "journal would hold {segments} segments, over the {max}-segment limit"
            ),
            Self::SegmentBytesExceeded {
                segment,
                bytes,
                max,
            } => write!(
                formatter,
                "segment {segment} would hold {bytes} bytes, over the {max}-byte limit"
            ),
            Self::TotalBytesExceeded { bytes, max } => write!(
                formatter,
                "journal would hold {bytes} bytes, over the {max}-byte limit"
            ),
            Self::ReplayBudgetExceeded { records, max } => write!(
                formatter,
                "replay of {records} records exceeds the {max}-record recovery budget"
            ),
            Self::BatchRecordsExceeded { transactions, max } => write!(
                formatter,
                "batch frame would hold {transactions} transactions, over the {max}-transaction limit"
            ),
            Self::BatchBytesExceeded { bytes, max } => write!(
                formatter,
                "batch frame would hold {bytes} bytes, over the {max}-byte limit"
            ),
            Self::BatchExceedsSegment { batch_bytes, max } => write!(
                formatter,
                "batch frame holds {batch_bytes} bytes and cannot fit one {max}-byte segment"
            ),
            Self::ManifestAheadOfJournal { covered, end } => write!(
                formatter,
                "checkpoint covers sequence {covered} but the journal ends at {end}"
            ),
            Self::NoCommittedCheckpoint => {
                formatter.write_str("pruning requires a committed checkpoint generation")
            }
            Self::Checkpoint(error) => write!(formatter, "checkpoint error: {error}"),
            Self::Replay(error) => write!(formatter, "journal replay error: {error:?}"),
        }
    }
}

impl std::error::Error for SegmentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) | Self::Lock(error) => Some(error),
            Self::RollbackFailed { operation, .. } => Some(operation),
            Self::Checkpoint(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for SegmentError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<CodecError> for SegmentError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

impl From<LogError> for SegmentError {
    fn from(error: LogError) -> Self {
        Self::Log(error)
    }
}

impl From<CheckpointError> for SegmentError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
    }
}

impl From<TimelineError> for SegmentError {
    fn from(error: TimelineError) -> Self {
        Self::Replay(error)
    }
}

/// An append-only log stored as a run of segment files under one base path.
///
/// The base path itself is never created: segment `n` lives at `<base>.j<n>` and
/// the lock file at `<base>.lock`. Holds an exclusive operating-system lock on
/// the lock file until dropped.
pub struct SegmentedJournal {
    base: PathBuf,
    limits: SegmentLimits,
    /// Exclusive operating-system lock held for this journal's lifetime.
    _lock: File,
    log: AppendOnlyLog,
    segments: Vec<SegmentMeta>,
    active: Option<File>,
    active_end: u64,
    end_sequence: u64,
    floor: u64,
    recovery: Option<SegmentRecovery>,
    poisoned: bool,
}

/// A repair discovered while scanning but not yet applied.
enum PendingRepair {
    /// The whole file is unusable; rewrite its header at `start_sequence`.
    Discard { start_sequence: u64, discarded: u64 },
    /// Keep the prefix ending at `valid_end`.
    Truncate {
        valid_end: u64,
        reason: SegmentRecoveryReason,
    },
}

impl SegmentedJournal {
    /// Opens or creates a segmented journal with a zero recovery floor.
    pub fn open(base: impl Into<PathBuf>, limits: SegmentLimits) -> Result<Self, SegmentError> {
        Self::open_with_floor(base, limits, 0)
    }

    /// Opens or creates a segmented journal whose recovery starts at `floor`.
    ///
    /// `floor` is the first sequence a committed checkpoint does not cover.
    /// Every retained segment is validated in index order: headers are checked
    /// against their file names, adjacent segments must agree on the global
    /// sequence, and every record is checksum-verified. Records at or after the
    /// floor are decoded into the in-memory log; earlier records are verified
    /// but not decoded, so only the tail is materialized.
    ///
    /// All validation and every budget check complete before any repair is
    /// applied, so a rejected open leaves the directory byte-identical. A
    /// damaged last segment is then truncated to its last complete record and
    /// reported; a damaged earlier segment fails closed with
    /// [`SegmentError::CorruptSegment`].
    pub fn open_with_floor(
        base: impl Into<PathBuf>,
        limits: SegmentLimits,
        floor: u64,
    ) -> Result<Self, SegmentError> {
        let base = base.into();
        let limits = limits.normalized();
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path(&base))?;
        lock.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => SegmentError::Locked,
            TryLockError::Error(error) => SegmentError::Lock(error),
        })?;

        let indices = scan_segment_indices(&base)?;
        if indices.is_empty() {
            if floor > 0 {
                return Err(SegmentError::CoverageGap {
                    floor,
                    first_retained: None,
                });
            }
            check_initial_budgets(&limits)?;
            let file = create_segment(&segment_path(&base, 0), 0, 0, SEGMENT_VERSION_BASE)?;
            return Ok(Self {
                base,
                limits,
                _lock: lock,
                log: AppendOnlyLog::starting_at(0),
                segments: alloc::vec![SegmentMeta {
                    index: 0,
                    start_sequence: 0,
                    end_sequence: 0,
                    records: 0,
                    bytes: SEGMENT_HEADER_LEN,
                    version: SEGMENT_VERSION_BASE,
                }],
                active: Some(file),
                active_end: SEGMENT_HEADER_LEN,
                end_sequence: 0,
                floor,
                recovery: None,
                poisoned: false,
            });
        }

        let mut segments: Vec<SegmentMeta> = Vec::with_capacity(indices.len());
        let mut files: Vec<File> = Vec::with_capacity(indices.len());
        let mut log = AppendOnlyLog::starting_at(floor);
        let mut pending: Option<(u64, PendingRepair)> = None;
        let mut previous_index: Option<u64> = None;
        let mut previous_end: Option<u64> = None;
        let count = indices.len();

        for (position, index) in indices.iter().copied().enumerate() {
            if let Some(previous) = previous_index
                && index != previous.saturating_add(1)
            {
                return Err(SegmentError::MissingSegment {
                    expected: previous.saturating_add(1),
                    actual: index,
                });
            }
            let is_last = position.saturating_add(1) == count;
            let path = segment_path(&base, index);
            let file_len = fs::metadata(&path)?.len();
            let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
            let header = read_segment_header(&mut file, file_len, index, is_last)?;

            let Some((header_index, start_sequence, header_version)) = header else {
                // Only the last segment may be discarded: its whole file is the
                // invalid tail, recreated empty at the sequence it must start at.
                let start = previous_end.unwrap_or(floor);
                pending = Some((
                    index,
                    PendingRepair::Discard {
                        start_sequence: start,
                        discarded: file_len,
                    },
                ));
                segments.push(SegmentMeta {
                    index,
                    start_sequence: start,
                    end_sequence: start,
                    records: 0,
                    bytes: SEGMENT_HEADER_LEN,
                    // The repair rewrites the header at the current version.
                    version: SEGMENT_VERSION_BASE,
                });
                files.push(file);
                previous_end = Some(start);
                break;
            };
            if header_index != index {
                return Err(SegmentError::HeaderIndexMismatch {
                    name: index,
                    header: header_index,
                });
            }

            match previous_end {
                None => {
                    if index == 0 && start_sequence != 0 {
                        return Err(SegmentError::SegmentStartMismatch {
                            index,
                            start_sequence,
                        });
                    }
                    if start_sequence > floor {
                        return Err(SegmentError::CoverageGap {
                            floor,
                            first_retained: Some(start_sequence),
                        });
                    }
                }
                Some(previous_end) if start_sequence < previous_end => {
                    return Err(SegmentError::SegmentOverlap {
                        previous_index: previous_index.unwrap_or(0),
                        previous_end,
                        next_start: start_sequence,
                    });
                }
                Some(previous_end) if start_sequence > previous_end => {
                    return Err(SegmentError::SegmentGap {
                        previous_index: previous_index.unwrap_or(0),
                        previous_end,
                        next_start: start_sequence,
                    });
                }
                Some(_) => {}
            }

            let (valid_end, records, repair) = scan_segment(
                &mut file,
                index,
                start_sequence,
                file_len,
                floor,
                is_last,
                &mut log,
            )?;
            if !is_last && records == 0 {
                return Err(SegmentError::EmptySegment { index });
            }
            if let Some(reason) = repair {
                if !is_last {
                    return Err(SegmentError::CorruptSegment {
                        index,
                        offset: valid_end,
                        reason,
                    });
                }
                pending = Some((index, PendingRepair::Truncate { valid_end, reason }));
            }
            segments.push(SegmentMeta {
                index,
                start_sequence,
                end_sequence: start_sequence.saturating_add(records as u64),
                records,
                bytes: if repair.is_some() {
                    valid_end
                } else {
                    file_len
                },
                version: header_version,
            });
            files.push(file);
            previous_index = Some(index);
            previous_end = Some(start_sequence.saturating_add(records as u64));
        }

        let end_sequence = previous_end.unwrap_or(floor);
        check_segment_budgets(&segments, &limits, end_sequence, floor)?;

        let mut active = files.pop().ok_or(SegmentError::InvalidPath)?;
        let recovery = match pending {
            Some((
                index,
                PendingRepair::Discard {
                    start_sequence,
                    discarded,
                },
            )) => {
                active.set_len(0)?;
                active.seek(SeekFrom::Start(0))?;
                active.write_all(&segment_header_at(
                    index,
                    start_sequence,
                    SEGMENT_VERSION_BASE,
                ))?;
                active.sync_all()?;
                Some(SegmentRecovery {
                    segment_index: index,
                    truncated_bytes: discarded,
                    reason: SegmentRecoveryReason::InvalidHeader,
                })
            }
            Some((index, PendingRepair::Truncate { valid_end, reason })) => {
                let discarded = fs::metadata(segment_path(&base, index))?
                    .len()
                    .saturating_sub(valid_end);
                active.set_len(valid_end)?;
                active.seek(SeekFrom::Start(valid_end))?;
                active.sync_all()?;
                Some(SegmentRecovery {
                    segment_index: index,
                    truncated_bytes: discarded,
                    reason,
                })
            }
            None => {
                active.seek(SeekFrom::Start(
                    segments
                        .last()
                        .map(|meta| meta.bytes())
                        .unwrap_or(SEGMENT_HEADER_LEN),
                ))?;
                None
            }
        };
        let active_end = segments
            .last()
            .map(|meta| meta.bytes())
            .unwrap_or(SEGMENT_HEADER_LEN);
        Ok(Self {
            base,
            limits,
            _lock: lock,
            log,
            segments,
            active: Some(active),
            active_end,
            end_sequence,
            floor,
            recovery,
            poisoned: false,
        })
    }

    /// Returns the base path shared by the lock file and every segment.
    pub fn base_path(&self) -> &Path {
        &self.base
    }

    /// Returns the normalized limits this journal enforces.
    pub const fn limits(&self) -> SegmentLimits {
        self.limits
    }

    /// Returns the first sequence not covered by the recovered checkpoint.
    pub const fn floor(&self) -> u64 {
        self.floor
    }

    /// Returns the first sequence after the last retained record.
    pub const fn end_sequence(&self) -> u64 {
        self.end_sequence
    }

    /// Returns the cursor at the end of the validated log.
    pub const fn cursor(&self) -> u64 {
        self.end_sequence
    }

    /// Returns the retained segments in index order.
    pub fn segments(&self) -> &[SegmentMeta] {
        &self.segments
    }

    /// Returns the tail repair performed while opening, when there was one.
    pub const fn recovery(&self) -> Option<SegmentRecovery> {
        self.recovery
    }

    /// Returns the validated in-memory log of records at or after the floor.
    pub const fn log(&self) -> &AppendOnlyLog {
        &self.log
    }

    /// Returns the total byte length of all retained segment files.
    pub fn total_bytes(&self) -> u64 {
        self.segments.iter().map(|meta| meta.bytes()).sum()
    }

    /// Returns what a recovery from the floor may skip and must replay.
    pub fn replay_plan(&self) -> Result<ReplayPlan, SegmentError> {
        if self.floor > self.end_sequence {
            return Err(SegmentError::ManifestAheadOfJournal {
                covered: self.floor,
                end: self.end_sequence,
            });
        }
        let Some(first) = self.segments.first().copied() else {
            return Err(SegmentError::CoverageGap {
                floor: self.floor,
                first_retained: None,
            });
        };
        if first.start_sequence() > self.floor {
            return Err(SegmentError::CoverageGap {
                floor: self.floor,
                first_retained: Some(first.start_sequence()),
            });
        }
        let mut covered = Vec::new();
        let mut first_replayed = None;
        for meta in &self.segments {
            if meta.end_sequence() <= self.floor {
                covered.push(meta.index());
            } else if first_replayed.is_none() {
                first_replayed = Some(meta.index());
            }
        }
        Ok(ReplayPlan {
            floor: self.floor,
            first_replayed_segment: first_replayed,
            covered_segments: covered,
            replay_upper_bound: usize::try_from(self.end_sequence - self.floor)
                .unwrap_or(usize::MAX),
        })
    }

    /// Appends one transaction as a self-checking record and syncs it.
    ///
    /// Every budget is checked before the first byte is written, so a rejected
    /// append leaves the segment files unchanged and keeps the handle usable.
    pub fn append(&mut self, transaction: Transaction) -> Result<(), SegmentError> {
        if self.poisoned {
            return Err(SegmentError::Poisoned);
        }
        self.log.validate_append(&transaction)?;
        let record = encode_record(&transaction)?;
        let record_len = record.len() as u64;
        let Some(last) = self.segments.last().copied() else {
            return Err(SegmentError::InvalidPath);
        };
        let roll = last.records() > 0
            && (last.records() >= self.limits.max_records_per_segment
                || last.bytes().saturating_add(record_len) > self.limits.roll_bytes);
        let next_index = last.index().saturating_add(1);
        let segment = if roll { next_index } else { last.index() };
        let projected_segment_bytes = if roll {
            SEGMENT_HEADER_LEN.saturating_add(record_len)
        } else {
            last.bytes().saturating_add(record_len)
        };
        if projected_segment_bytes > self.limits.max_segment_bytes {
            return Err(SegmentError::SegmentBytesExceeded {
                segment,
                bytes: projected_segment_bytes,
                max: self.limits.max_segment_bytes,
            });
        }
        if roll && self.segments.len().saturating_add(1) > self.limits.max_segments {
            return Err(SegmentError::SegmentCountExceeded {
                segments: self.segments.len().saturating_add(1),
                max: self.limits.max_segments,
            });
        }
        let projected_total = self
            .total_bytes()
            .saturating_add(record_len)
            .saturating_add(if roll { SEGMENT_HEADER_LEN } else { 0 });
        if projected_total > self.limits.max_total_bytes {
            return Err(SegmentError::TotalBytesExceeded {
                bytes: projected_total,
                max: self.limits.max_total_bytes,
            });
        }
        let projected_replay = self
            .end_sequence
            .saturating_add(1)
            .saturating_sub(self.floor);
        if projected_replay > self.limits.max_replay_records as u64 {
            return Err(SegmentError::ReplayBudgetExceeded {
                records: usize::try_from(projected_replay).unwrap_or(usize::MAX),
                max: self.limits.max_replay_records,
            });
        }

        if roll {
            self.roll(next_index, transaction.sequence(), SEGMENT_VERSION_BASE)?;
        }
        self.write_record(&record)?;
        self.log.append(transaction)?;
        self.end_sequence = self.end_sequence.saturating_add(1);
        if let Some(meta) = self.segments.last_mut() {
            *meta = SegmentMeta {
                index: meta.index(),
                start_sequence: meta.start_sequence(),
                end_sequence: self.end_sequence,
                records: meta.records().saturating_add(1),
                bytes: self.active_end,
                version: meta.version(),
            };
        }
        Ok(())
    }

    /// Appends a batch of transactions as one commit frame.
    ///
    /// The whole batch is either durable and recoverable or absent: the member
    /// records and their commit record are written with one `write_all` and one
    /// `sync_all`, and recovery publishes members only after the commit record
    /// validates, so a crash can never expose a prefix of the batch.
    ///
    /// A frame never spans two segments: the roll decision is made for the whole
    /// frame before its first byte is written, and a frame that cannot fit one
    /// segment is rejected with [`SegmentError::BatchExceedsSegment`]. An empty
    /// batch is a no-op and writes nothing.
    ///
    /// Every budget is checked before the first byte reaches the disk, so a
    /// rejected batch leaves the segment files unchanged and keeps the handle
    /// usable.
    pub fn append_batch(&mut self, transactions: &[Transaction]) -> Result<(), SegmentError> {
        if self.poisoned {
            return Err(SegmentError::Poisoned);
        }
        if transactions.is_empty() {
            return Ok(());
        }
        let limits = self.limits;
        if transactions.len() > limits.max_batch_records() {
            return Err(SegmentError::BatchRecordsExceeded {
                transactions: transactions.len(),
                max: limits.max_batch_records(),
            });
        }
        let Some(last) = self.segments.last().copied() else {
            return Err(SegmentError::InvalidPath);
        };

        // Validate against a scratch copy so a rejected batch mutates nothing.
        let mut probe = self.log.clone();
        probe.append_batch(transactions)?;
        let start_sequence = self.log.next_sequence();
        let frame = encode_batch_image(transactions, start_sequence)?;
        let frame_len = frame.len() as u64;
        if frame_len > limits.max_batch_bytes() {
            return Err(SegmentError::BatchBytesExceeded {
                bytes: frame_len,
                max: limits.max_batch_bytes(),
            });
        }
        if SEGMENT_HEADER_LEN.saturating_add(frame_len) > limits.max_segment_bytes() {
            return Err(SegmentError::BatchExceedsSegment {
                batch_bytes: frame_len,
                max: limits.max_segment_bytes(),
            });
        }

        // A base-version segment cannot hold a commit frame. An empty one is
        // upgraded in place, because rolling away from it would leave an empty
        // non-active segment that recovery rightly rejects; a non-empty one
        // rolls at the same thresholds as a single append.
        let legacy = last.version() < SEGMENT_VERSION;
        let upgrade = legacy && last.records() == 0;
        let roll = (legacy && !upgrade)
            || (last.records() > 0
                && (last.records() >= limits.max_records_per_segment()
                    || last.bytes().saturating_add(frame_len) > limits.roll_bytes()));
        let next_index = last.index().saturating_add(1);

        if roll && self.segments.len().saturating_add(1) > limits.max_segments() {
            return Err(SegmentError::SegmentCountExceeded {
                segments: self.segments.len().saturating_add(1),
                max: limits.max_segments(),
            });
        }
        let projected_total = self
            .total_bytes()
            .saturating_add(frame_len)
            .saturating_add(if roll { SEGMENT_HEADER_LEN } else { 0 });
        if projected_total > limits.max_total_bytes() {
            return Err(SegmentError::TotalBytesExceeded {
                bytes: projected_total,
                max: limits.max_total_bytes(),
            });
        }
        let projected_replay = self
            .end_sequence
            .saturating_add(transactions.len() as u64)
            .saturating_sub(self.floor);
        if projected_replay > limits.max_replay_records() as u64 {
            return Err(SegmentError::ReplayBudgetExceeded {
                records: usize::try_from(projected_replay).unwrap_or(usize::MAX),
                max: limits.max_replay_records(),
            });
        }
        if upgrade {
            self.upgrade_active()?;
        } else if roll {
            self.roll(next_index, start_sequence, SEGMENT_VERSION)?;
        }
        self.write_record(&frame)?;
        if let Err(error) = self.log.append_batch(transactions) {
            // The frame is on disk but unpublishable in memory; the next open
            // replays it, so the handle must not keep writing after this.
            self.poisoned = true;
            return Err(SegmentError::Log(error));
        }
        self.end_sequence = self.end_sequence.saturating_add(transactions.len() as u64);
        if let Some(meta) = self.segments.last_mut() {
            *meta = SegmentMeta {
                index: meta.index(),
                start_sequence: meta.start_sequence(),
                end_sequence: self.end_sequence,
                records: meta.records().saturating_add(transactions.len()),
                bytes: self.active_end,
                version: meta.version(),
            };
        }
        Ok(())
    }

    /// Rewrites the active segment header at [`SEGMENT_VERSION`].
    ///
    /// Only called for an active segment that holds no records, so the rewrite
    /// cannot invalidate anything already published. A torn rewrite is
    /// recoverable too: the damaged header belongs to the last segment, whose
    /// recovery path recreates the segment and keeps the handle poisoned until
    /// then.
    fn upgrade_active(&mut self) -> Result<(), SegmentError> {
        let Some(meta) = self.segments.last().copied() else {
            return Err(SegmentError::Poisoned);
        };
        let header = segment_header_at(meta.index(), meta.start_sequence(), SEGMENT_VERSION);
        let Some(file) = self.active.as_mut() else {
            return Err(SegmentError::Poisoned);
        };
        let written = (|| -> io::Result<()> {
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&header)?;
            file.sync_all()
        })();
        if let Err(error) = written {
            self.poisoned = true;
            return Err(SegmentError::Io(error));
        }
        if let Some(meta) = self.segments.last_mut() {
            *meta = SegmentMeta {
                version: SEGMENT_VERSION,
                ..*meta
            };
        }
        Ok(())
    }

    /// Removes the segment prefix that a committed checkpoint fully covers.
    ///
    /// `covered_sequence` must be the sequence of a *committed* checkpoint
    /// generation: the manifest is the commit point, so it is written before
    /// any segment is deleted and a crash can only leave extra segments, never
    /// a hole. The segment that contains `covered_sequence` is always retained,
    /// and the active segment is never removed, so recovery from
    /// `covered_sequence` always finds every record it needs.
    pub fn prune_covered(&mut self, covered_sequence: u64) -> Result<PruneOutcome, SegmentError> {
        if covered_sequence > self.end_sequence {
            return Err(SegmentError::ManifestAheadOfJournal {
                covered: covered_sequence,
                end: self.end_sequence,
            });
        }
        let Some(first) = self.segments.first().copied() else {
            return Err(SegmentError::CoverageGap {
                floor: covered_sequence,
                first_retained: None,
            });
        };
        if first.start_sequence() > covered_sequence {
            return Err(SegmentError::CoverageGap {
                floor: covered_sequence,
                first_retained: Some(first.start_sequence()),
            });
        }
        let last_index = self.segments.last().map(|meta| meta.index()).unwrap_or(0);
        let mut retained_from = last_index;
        for meta in &self.segments {
            if meta.end_sequence() > covered_sequence {
                retained_from = meta.index();
                break;
            }
        }

        let mut removed = Vec::new();
        let mut bytes_reclaimed = 0_u64;
        while self.segments.len() > 1 {
            let Some(first) = self.segments.first().copied() else {
                break;
            };
            if first.index() >= retained_from {
                break;
            }
            match fs::remove_file(segment_path(&self.base, first.index())) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(SegmentError::Io(error)),
            }
            self.segments.remove(0);
            removed.push(first.index());
            bytes_reclaimed = bytes_reclaimed.saturating_add(first.bytes());
        }
        if !removed.is_empty() {
            sync_directory(parent_directory(&self.base))?;
        }
        let first_retained = self.segments.first().map(|meta| meta.index()).unwrap_or(0);
        Ok(PruneOutcome {
            removed,
            first_retained,
            bytes_reclaimed,
        })
    }

    /// Writes and syncs one record at the active segment's end, rolling back the
    /// file boundary when the write fails.
    fn write_record(&mut self, record: &[u8]) -> Result<(), SegmentError> {
        let Some(file) = self.active.as_mut() else {
            return Err(SegmentError::Poisoned);
        };
        let boundary = self.active_end;
        let written = (|| -> io::Result<()> {
            // Seek explicitly: the handle's position after a scan or an upgrade
            // is not the append boundary, and appending must never overwrite.
            file.seek(SeekFrom::Start(boundary))?;
            file.write_all(record)?;
            file.sync_all()
        })();
        if let Err(operation) = written {
            let rollback = (|| -> io::Result<()> {
                file.set_len(boundary)?;
                file.seek(SeekFrom::Start(boundary))?;
                file.sync_all()
            })();
            self.poisoned = true;
            return Err(match rollback {
                Ok(()) => SegmentError::Io(operation),
                Err(rollback) => SegmentError::RollbackFailed {
                    operation,
                    rollback,
                },
            });
        }
        self.active_end = boundary.saturating_add(record.len() as u64);
        Ok(())
    }

    /// Creates and adopts segment `index` starting at `start_sequence`.
    fn roll(&mut self, index: u64, start_sequence: u64, version: u32) -> Result<(), SegmentError> {
        match create_segment(
            &segment_path(&self.base, index),
            index,
            start_sequence,
            version,
        ) {
            Ok(file) => {
                self.active = Some(file);
                self.active_end = SEGMENT_HEADER_LEN;
                self.segments.push(SegmentMeta {
                    index,
                    start_sequence,
                    end_sequence: start_sequence,
                    records: 0,
                    bytes: SEGMENT_HEADER_LEN,
                    version,
                });
                Ok(())
            }
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }
}

/// A recovered world: one checkpoint generation plus the segmented journal tail.
///
/// Recovery reads the newest committed checkpoint, opens the journal with that
/// checkpoint's sequence as the floor, and replays only the retained tail. The
/// report states both the number of replayed records and the upper bound that
/// was checked before any state was materialized.
pub struct SegmentedWorld {
    store: CheckpointStore,
    journal: SegmentedJournal,
    state: WorldState,
    report: SegmentWorldReport,
}

impl SegmentedWorld {
    /// Opens the journal and recovers it on top of the newest usable checkpoint.
    ///
    /// A checkpoint that covers sequences the journal no longer holds is not
    /// trusted: recovery falls back to the newest generation at or before the
    /// journal end and records that fallback in the report.
    pub fn open(
        checkpoint_base: impl AsRef<Path>,
        journal_base: impl AsRef<Path>,
        limits: SegmentLimits,
    ) -> Result<Self, SegmentError> {
        let store = CheckpointStore::new(checkpoint_base.as_ref().to_path_buf());
        let committed = store.load()?;
        let candidate = committed
            .as_ref()
            .map(|loaded| loaded.snapshot().sequence())
            .unwrap_or(0);
        let journal_base = journal_base.as_ref().to_path_buf();
        let (journal, loaded) =
            match SegmentedJournal::open_with_floor(journal_base.clone(), limits, candidate) {
                Ok(journal) => (journal, committed),
                Err(SegmentError::ManifestAheadOfJournal { end, .. }) => {
                    let fallback = store.load_at_most(end)?;
                    let floor = fallback
                        .as_ref()
                        .map(|loaded| loaded.snapshot().sequence())
                        .unwrap_or(0);
                    (
                        SegmentedJournal::open_with_floor(journal_base, limits, floor)?,
                        fallback,
                    )
                }
                Err(other) => return Err(other),
            };

        let (snapshot, base_sequence, generation, rollback) = match loaded {
            Some(loaded) => {
                let generation = loaded.generation();
                let rollback = loaded.rollback().map(|rollback| rollback.reason());
                (
                    loaded.snapshot().clone(),
                    loaded.snapshot().sequence(),
                    Some(generation),
                    rollback,
                )
            }
            None => (Snapshot::new(0, WorldState::new()), 0, None, None),
        };
        let plan = journal.replay_plan()?;
        let state = Timeline::replay(&snapshot, journal.log())?;
        let report = SegmentWorldReport {
            base_generation: generation,
            base_sequence,
            replayed_transactions: journal.log().len(),
            replay_upper_bound: plan.replay_upper_bound(),
            covered_segments: plan.covered_segments().to_vec(),
            rollback,
            journal_recovery: journal.recovery(),
        };
        Ok(Self {
            store,
            journal,
            state,
            report,
        })
    }

    /// Appends one transaction to the journal and the materialized state.
    pub fn append(&mut self, transaction: Transaction) -> Result<(), SegmentError> {
        self.journal.append(transaction.clone())?;
        self.state
            .apply_delta(transaction.object(), transaction.delta());
        Ok(())
    }

    /// Commits the current state as a new checkpoint generation.
    pub fn checkpoint(&self) -> Result<u64, SegmentError> {
        let snapshot = Snapshot::new(self.journal.cursor(), self.state.clone());
        self.store.save(&snapshot).map_err(SegmentError::Checkpoint)
    }

    /// Appends a batch atomically to the journal and the materialized state.
    ///
    /// The journal publishes the batch with one commit frame, so recovery either
    /// replays all of it or none of it. The in-memory state is only advanced
    /// after the frame is durable, which keeps the two in step across a crash:
    /// a frame that reached the disk is replayed on the next open, and one that
    /// did not was never applied here either.
    pub fn append_batch(&mut self, transactions: &[Transaction]) -> Result<(), SegmentError> {
        self.journal.append_batch(transactions)?;
        for transaction in transactions {
            self.state
                .apply_delta(transaction.object(), transaction.delta());
        }
        Ok(())
    }

    /// Commits a checkpoint, then prunes the segments it covers.
    ///
    /// The order is the whole point and is enforced here rather than by the
    /// caller: the generation file and the manifest are committed first, and
    /// only then may segments be deleted. A crash between the two steps leaves
    /// extra segments to remove later, which is harmless; the reverse order
    /// could delete segments whose replacement was never committed, which would
    /// lose confirmed writes. [`Self::prune_covered_segments`] also re-reads the
    /// committed manifest, so even a direct call cannot prune ahead of it.
    pub fn checkpoint_and_prune(&mut self) -> Result<(u64, PruneOutcome), SegmentError> {
        let generation = self.checkpoint()?;
        let outcome = self.prune_covered_segments()?;
        Ok((generation, outcome))
    }

    /// Removes the segment prefix covered by the committed checkpoint.
    ///
    /// The covered sequence is read from the committed manifest, never from a
    /// caller argument, so a segment can only be deleted after the generation
    /// that replaces it has been committed.
    pub fn prune_covered_segments(&mut self) -> Result<PruneOutcome, SegmentError> {
        let Some(committed) = self.store.load()? else {
            return Err(SegmentError::NoCommittedCheckpoint);
        };
        self.journal.prune_covered(committed.snapshot().sequence())
    }

    /// Returns the recovered materialized state.
    pub const fn state(&self) -> &WorldState {
        &self.state
    }

    /// Returns the journal this world appends to.
    pub const fn journal(&self) -> &SegmentedJournal {
        &self.journal
    }

    /// Returns the checkpoint store used by [`Self::checkpoint`].
    pub const fn store(&self) -> &CheckpointStore {
        &self.store
    }

    /// Returns what recovery did, including the replay upper bound it honored.
    pub const fn report(&self) -> &SegmentWorldReport {
        &self.report
    }
}

/// What recovery did when opening a [`SegmentedWorld`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentWorldReport {
    base_generation: Option<u64>,
    base_sequence: u64,
    replayed_transactions: usize,
    replay_upper_bound: usize,
    covered_segments: Vec<u64>,
    rollback: Option<CheckpointFallback>,
    journal_recovery: Option<SegmentRecovery>,
}

impl SegmentWorldReport {
    /// Returns the generation recovery started from, or `None` without one.
    pub const fn base_generation(&self) -> Option<u64> {
        self.base_generation
    }

    /// Returns the first journal sequence not covered by the checkpoint.
    pub const fn base_sequence(&self) -> u64 {
        self.base_sequence
    }

    /// Returns how many retained records were applied onto the checkpoint.
    pub const fn replayed_transactions(&self) -> usize {
        self.replayed_transactions
    }

    /// Returns the exact replay count recovery checked before materializing state.
    pub const fn replay_upper_bound(&self) -> usize {
        self.replay_upper_bound
    }

    /// Returns the checkpoint-covered segments that a prune may remove.
    pub fn covered_segments(&self) -> &[u64] {
        &self.covered_segments
    }

    /// Returns why a newer checkpoint generation was not used, when relevant.
    pub const fn rollback(&self) -> Option<CheckpointFallback> {
        self.rollback
    }

    /// Returns the journal tail repair performed while opening, if any.
    pub const fn journal_recovery(&self) -> Option<SegmentRecovery> {
        self.journal_recovery
    }
}

/// Result of scanning one segment: valid end, record count, and repair reason.
type ScanResult = (u64, usize, Option<SegmentRecoveryReason>);

/// Stops scanning: repairs the last segment, fails closed on any other one.
fn stop_scan(
    is_last: bool,
    index: u64,
    offset: u64,
    reason: SegmentRecoveryReason,
    records: usize,
) -> Result<ScanResult, SegmentError> {
    if is_last {
        Ok((offset, records, Some(reason)))
    } else {
        Err(SegmentError::CorruptSegment {
            index,
            offset,
            reason,
        })
    }
}

/// One framed record read from a segment, or the defect that stopped the read.
enum RecordStep {
    Record {
        sequence: u64,
        member: bool,
        payload: Vec<u8>,
        raw: Vec<u8>,
        total_len: u64,
    },
    Defect(SegmentRecoveryReason),
}

/// Validates one segment and appends its post-floor records to `log`.
fn scan_segment(
    file: &mut File,
    index: u64,
    start_sequence: u64,
    file_len: u64,
    floor: u64,
    is_last: bool,
    log: &mut AppendOnlyLog,
) -> Result<ScanResult, SegmentError> {
    let mut offset = SEGMENT_HEADER_LEN;
    let mut records = 0_usize;
    let mut expected = start_sequence;
    let mut pending: Option<PendingBatch> = None;
    while offset < file_len {
        let record_start = offset;
        let (sequence, member, payload, raw, total_len) =
            match read_record(file, record_start, file_len.saturating_sub(record_start))? {
                RecordStep::Record {
                    sequence,
                    member,
                    payload,
                    raw,
                    total_len,
                } => (sequence, member, payload, raw, total_len),
                RecordStep::Defect(reason) => {
                    // A defect inside an open member run invalidates the whole
                    // run, so the repair point is the run's first byte.
                    let repair_at = repair_offset(&pending, record_start);
                    return stop_scan(is_last, index, repair_at, reason, records);
                }
            };

        if sequence == COMMIT_SEQUENCE {
            let Some(batch) = pending.take() else {
                return stop_scan(
                    is_last,
                    index,
                    record_start,
                    SegmentRecoveryReason::BatchShapeMismatch,
                    records,
                );
            };
            if let Err(reason) = validate_commit(&payload, &batch) {
                return stop_scan(is_last, index, batch.start_offset, reason, records);
            }
            if !batch.transactions.is_empty()
                && let Err(error) = log.append_batch(&batch.transactions)
            {
                return stop_scan(
                    is_last,
                    index,
                    batch.start_offset,
                    log_reason(error),
                    records,
                );
            }
            records = records.saturating_add(batch.members);
            offset = offset.saturating_add(total_len);
            continue;
        }

        let repair_at = repair_offset(&pending, record_start);
        if sequence != expected {
            return stop_scan(
                is_last,
                index,
                repair_at,
                SegmentRecoveryReason::SequenceMismatch,
                records,
            );
        }

        if member {
            let batch = pending.get_or_insert_with(|| PendingBatch {
                start_sequence: sequence,
                start_offset: record_start,
                members: 0,
                raw: Vec::new(),
                transactions: Vec::new(),
            });
            batch.members = batch.members.saturating_add(1);
            batch.raw.extend_from_slice(&raw);
            if sequence >= floor {
                match decode_transaction(&payload) {
                    Ok(transaction) if transaction.sequence() == sequence => {
                        batch.transactions.push(transaction);
                    }
                    _ => {
                        return stop_scan(
                            is_last,
                            index,
                            repair_at,
                            SegmentRecoveryReason::InvalidPayload,
                            records,
                        );
                    }
                }
            }
            offset = offset.saturating_add(total_len);
            expected = expected.saturating_add(1);
            continue;
        }

        if pending.is_some() {
            // An independent record closed a run that never got its commit
            // frame, so the run was never committed.
            return stop_scan(
                is_last,
                index,
                repair_at,
                SegmentRecoveryReason::BatchShapeMismatch,
                records,
            );
        }

        if sequence >= floor {
            let transaction = match decode_transaction(&payload) {
                Ok(transaction) => transaction,
                Err(_) => {
                    return stop_scan(
                        is_last,
                        index,
                        record_start,
                        SegmentRecoveryReason::InvalidPayload,
                        records,
                    );
                }
            };
            if transaction.sequence() != sequence {
                return stop_scan(
                    is_last,
                    index,
                    record_start,
                    SegmentRecoveryReason::SequenceMismatch,
                    records,
                );
            }
            if let Err(error) = log.append(transaction) {
                let reason = match error {
                    LogError::InvalidTransaction(_) => SegmentRecoveryReason::InvalidPayload,
                    _ => SegmentRecoveryReason::LogValidation,
                };
                return stop_scan(is_last, index, record_start, reason, records);
            }
        }
        offset = offset.saturating_add(total_len);
        expected = expected.saturating_add(1);
        records = records.saturating_add(1);
    }
    if let Some(batch) = pending {
        // The run reached the end of the segment without a commit frame.
        return stop_scan(
            is_last,
            index,
            batch.start_offset,
            SegmentRecoveryReason::BatchIncomplete,
            records,
        );
    }
    Ok((offset, records, None))
}

/// One member run being validated while scanning a segment.
struct PendingBatch {
    /// Sequence of the run's first member record.
    start_sequence: u64,
    /// Byte offset of the run's first member record.
    start_offset: u64,
    /// How many member records the run holds, including those below the floor.
    members: usize,
    /// The member record bytes exactly as stored, for the commit hash.
    raw: Vec<u8>,
    /// Members at or above the floor, decoded and ready to publish.
    transactions: Vec<Transaction>,
}

/// Chooses where recovery must repair: the open run's start, else this record.
const fn repair_offset(pending: &Option<PendingBatch>, record_start: u64) -> u64 {
    match pending {
        Some(batch) => batch.start_offset,
        None => record_start,
    }
}

/// Checks a commit frame against the member run it closes.
fn validate_commit(payload: &[u8], batch: &PendingBatch) -> Result<(), SegmentRecoveryReason> {
    let Some((count, start, hash)) = decode_commit(payload) else {
        return Err(SegmentRecoveryReason::BatchShapeMismatch);
    };
    if count != batch.members || start != batch.start_sequence {
        return Err(SegmentRecoveryReason::BatchShapeMismatch);
    }
    if checksum32(&batch.raw) != hash {
        return Err(SegmentRecoveryReason::BatchChecksumMismatch);
    }
    Ok(())
}

/// Maps a log rejection onto the recovery vocabulary.
fn log_reason(error: LogError) -> SegmentRecoveryReason {
    match error {
        LogError::InvalidTransaction(_) => SegmentRecoveryReason::InvalidPayload,
        _ => SegmentRecoveryReason::LogValidation,
    }
}

/// Reads one framed record at `offset`, reporting truncation as a defect.
fn read_record(file: &mut File, offset: u64, remaining: u64) -> Result<RecordStep, SegmentError> {
    if remaining < RECORD_HEADER_LEN.saturating_add(RECORD_TRAILER_LEN) {
        return Ok(RecordStep::Defect(SegmentRecoveryReason::TruncatedRecord));
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut header = [0_u8; RECORD_HEADER_LEN as usize];
    if !read_full(file, &mut header)? {
        return Ok(RecordStep::Defect(SegmentRecoveryReason::TruncatedRecord));
    }
    let length_word = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let member = length_word & BATCH_MEMBER_FLAG != 0;
    let payload_len = length_word & !BATCH_MEMBER_FLAG;
    if payload_len > MAX_RECORD_PAYLOAD {
        return Ok(RecordStep::Defect(SegmentRecoveryReason::InvalidPayload));
    }
    let total_len = RECORD_HEADER_LEN
        .saturating_add(u64::from(payload_len))
        .saturating_add(RECORD_TRAILER_LEN);
    if total_len > remaining {
        return Ok(RecordStep::Defect(SegmentRecoveryReason::TruncatedRecord));
    }
    let sequence = u64::from_le_bytes([
        header[4], header[5], header[6], header[7], header[8], header[9], header[10], header[11],
    ]);
    let mut payload = alloc::vec![0_u8; payload_len as usize];
    if !read_full(file, &mut payload)? {
        return Ok(RecordStep::Defect(SegmentRecoveryReason::TruncatedRecord));
    }
    let mut trailer = [0_u8; RECORD_TRAILER_LEN as usize];
    if !read_full(file, &mut trailer)? {
        return Ok(RecordStep::Defect(SegmentRecoveryReason::TruncatedRecord));
    }
    let mut covered = Vec::with_capacity(header.len().saturating_add(payload.len()));
    covered.extend_from_slice(&header);
    covered.extend_from_slice(&payload);
    if checksum32(&covered) != u32::from_le_bytes(trailer) {
        return Ok(RecordStep::Defect(SegmentRecoveryReason::ChecksumMismatch));
    }
    covered.extend_from_slice(&trailer);
    Ok(RecordStep::Record {
        sequence,
        member,
        payload,
        raw: covered,
        total_len,
    })
}

/// Reads a segment header; `None` means the last segment must be discarded.
fn read_segment_header(
    file: &mut File,
    file_len: u64,
    index: u64,
    is_last: bool,
) -> Result<Option<(u64, u64, u32)>, SegmentError> {
    if file_len < SEGMENT_HEADER_LEN {
        if is_last {
            return Ok(None);
        }
        return Err(SegmentError::TruncatedHeader { index });
    }
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = [0_u8; SEGMENT_HEADER_LEN as usize];
    if !read_full(file, &mut bytes)? {
        if is_last {
            return Ok(None);
        }
        return Err(SegmentError::TruncatedHeader { index });
    }
    match parse_segment_header(&bytes) {
        HeaderRead::Valid {
            index: stored,
            start_sequence,
            version,
        } => Ok(Some((stored, start_sequence, version))),
        HeaderRead::UnsupportedVersion(version) => {
            Err(SegmentError::UnsupportedVersion { index, version })
        }
        HeaderRead::Invalid => {
            if is_last {
                Ok(None)
            } else {
                Err(SegmentError::InvalidHeader { index })
            }
        }
    }
}

/// Outcome of parsing one segment header.
enum HeaderRead {
    /// The header is complete and self-consistent.
    Valid {
        /// Segment index stored in the header.
        index: u64,
        /// First sequence stored in the header.
        start_sequence: u64,
        /// On-disk layout version stored in the header.
        version: u32,
    },
    /// The header names a version this crate cannot read.
    UnsupportedVersion(u32),
    /// The header magic, version, or checksum is wrong.
    Invalid,
}

/// Parses a 32-byte segment header.
fn parse_segment_header(bytes: &[u8; SEGMENT_HEADER_LEN as usize]) -> HeaderRead {
    if bytes[..4] != SEGMENT_MAGIC {
        return HeaderRead::Invalid;
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != SEGMENT_VERSION && version != SEGMENT_VERSION_BASE {
        return HeaderRead::UnsupportedVersion(version);
    }
    let expected = u32::from_le_bytes([
        bytes[HEADER_CRC_OFFSET],
        bytes[HEADER_CRC_OFFSET + 1],
        bytes[HEADER_CRC_OFFSET + 2],
        bytes[HEADER_CRC_OFFSET + 3],
    ]);
    if checksum32(&bytes[..HEADER_CRC_OFFSET]) != expected {
        return HeaderRead::Invalid;
    }
    let index = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let start_sequence = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    HeaderRead::Valid {
        index,
        start_sequence,
        version,
    }
}

/// Encodes one self-checking record for `transaction`.
fn encode_record(transaction: &Transaction) -> Result<Vec<u8>, SegmentError> {
    encode_record_image(transaction, false)
}

/// Encodes one record, optionally flagging it as a batch member.
///
/// The flag is the high bit of the length word, which is free because payloads
/// are capped at [`MAX_RECORD_PAYLOAD`]. An independent record keeps the plain
/// length, so single appends stay byte-identical to the version-2 layout.
fn encode_record_image(transaction: &Transaction, member: bool) -> Result<Vec<u8>, SegmentError> {
    let payload = encode_transaction(transaction)?;
    let payload_len =
        u32::try_from(payload.len()).map_err(|_| SegmentError::RecordTooLarge(u32::MAX))?;
    if payload_len > MAX_RECORD_PAYLOAD {
        return Err(SegmentError::RecordTooLarge(payload_len));
    }
    let length_word = if member {
        payload_len | BATCH_MEMBER_FLAG
    } else {
        payload_len
    };
    let mut record =
        Vec::with_capacity((RECORD_HEADER_LEN + RECORD_TRAILER_LEN) as usize + payload.len());
    record.extend_from_slice(&length_word.to_le_bytes());
    record.extend_from_slice(&transaction.sequence().to_le_bytes());
    record.extend_from_slice(&payload);
    record.extend_from_slice(&checksum32(&record).to_le_bytes());
    Ok(record)
}

/// Encodes a complete batch frame: member records plus the commit record.
///
/// The commit record's hash covers the member record bytes exactly as written,
/// so recovery can prove it is publishing the members that were committed.
fn encode_batch_image(
    transactions: &[Transaction],
    start_sequence: u64,
) -> Result<Vec<u8>, SegmentError> {
    let mut bytes = Vec::new();
    for (index, transaction) in transactions.iter().enumerate() {
        let expected = start_sequence.saturating_add(index as u64);
        if transaction.sequence() != expected || transaction.sequence() == COMMIT_SEQUENCE {
            return Err(SegmentError::RecordSequenceMismatch {
                record: expected,
                transaction: transaction.sequence(),
            });
        }
        bytes.extend_from_slice(&encode_record_image(transaction, true)?);
    }
    let commit = commit_payload(transactions.len(), start_sequence, checksum32(&bytes));
    bytes.extend_from_slice(&encode_raw_record(COMMIT_SEQUENCE, &commit));
    Ok(bytes)
}

/// Serializes a segment header with a CRC-32 over its first 28 bytes.
pub(crate) fn segment_header_at(
    index: u64,
    start_sequence: u64,
    version: u32,
) -> [u8; SEGMENT_HEADER_LEN as usize] {
    let mut header = [0_u8; SEGMENT_HEADER_LEN as usize];
    header[..4].copy_from_slice(&SEGMENT_MAGIC);
    header[4..8].copy_from_slice(&version.to_le_bytes());
    header[8..16].copy_from_slice(&index.to_le_bytes());
    header[16..24].copy_from_slice(&start_sequence.to_le_bytes());
    let checksum = checksum32(&header[..HEADER_CRC_OFFSET]);
    header[HEADER_CRC_OFFSET..].copy_from_slice(&checksum.to_le_bytes());
    header
}

/// Creates a new segment through a synced temporary file and an atomic rename.
fn create_segment(
    path: &Path,
    index: u64,
    start_sequence: u64,
    version: u32,
) -> Result<File, SegmentError> {
    let temporary = temporary_path(path)?;
    let result = (|| -> io::Result<File> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&segment_header_at(index, start_sequence, version))?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        sync_directory(parent_directory(path))?;
        Ok(file)
    })();
    match result {
        Ok(file) => Ok(file),
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            Err(SegmentError::Io(error))
        }
    }
}

/// Rejects a first segment that cannot fit the byte budgets before creating it.
fn check_initial_budgets(limits: &SegmentLimits) -> Result<(), SegmentError> {
    if SEGMENT_HEADER_LEN > limits.max_segment_bytes {
        return Err(SegmentError::SegmentBytesExceeded {
            segment: 0,
            bytes: SEGMENT_HEADER_LEN,
            max: limits.max_segment_bytes,
        });
    }
    if SEGMENT_HEADER_LEN > limits.max_total_bytes {
        return Err(SegmentError::TotalBytesExceeded {
            bytes: SEGMENT_HEADER_LEN,
            max: limits.max_total_bytes,
        });
    }
    Ok(())
}

/// Checks every budget against the scanned segments, before any repair.
fn check_segment_budgets(
    segments: &[SegmentMeta],
    limits: &SegmentLimits,
    end_sequence: u64,
    floor: u64,
) -> Result<(), SegmentError> {
    if segments.len() > limits.max_segments {
        return Err(SegmentError::SegmentCountExceeded {
            segments: segments.len(),
            max: limits.max_segments,
        });
    }
    let mut total = 0_u64;
    for meta in segments {
        if meta.bytes() > limits.max_segment_bytes {
            return Err(SegmentError::SegmentBytesExceeded {
                segment: meta.index(),
                bytes: meta.bytes(),
                max: limits.max_segment_bytes,
            });
        }
        total = total.saturating_add(meta.bytes());
    }
    if total > limits.max_total_bytes {
        return Err(SegmentError::TotalBytesExceeded {
            bytes: total,
            max: limits.max_total_bytes,
        });
    }
    if floor > end_sequence {
        return Err(SegmentError::ManifestAheadOfJournal {
            covered: floor,
            end: end_sequence,
        });
    }
    let replay = end_sequence.saturating_sub(floor);
    if replay > limits.max_replay_records as u64 {
        return Err(SegmentError::ReplayBudgetExceeded {
            records: usize::try_from(replay).unwrap_or(usize::MAX),
            max: limits.max_replay_records,
        });
    }
    Ok(())
}

/// Lists retained segment indices in ascending order.
fn scan_segment_indices(base: &Path) -> Result<Vec<u64>, SegmentError> {
    let prefix = segment_prefix(base)?;
    let mut indices = Vec::new();
    let entries = match fs::read_dir(parent_directory(base)) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(indices),
        Err(error) => return Err(SegmentError::Io(error)),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(digits) = name.strip_prefix(&prefix) else {
            continue;
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        if let Ok(index) = digits.parse::<u64>() {
            indices.push(index);
        }
    }
    indices.sort_unstable();
    Ok(indices)
}

/// Returns the `<base>.j` stem shared by every segment file name.
fn segment_prefix(base: &Path) -> Result<String, SegmentError> {
    let name = base.file_name().ok_or(SegmentError::InvalidPath)?;
    Ok(std::format!("{}.j", name.to_string_lossy()))
}

/// Returns the path of one segment file.
pub(crate) fn segment_path(base: &Path, index: u64) -> PathBuf {
    parent_directory(base).join(std::format!("{}{}", file_name(base), suffix(index)))
}

/// Returns the path of the journal lock file.
fn lock_path(base: &Path) -> PathBuf {
    parent_directory(base).join(std::format!("{}.lock", file_name(base)))
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn suffix(index: u64) -> String {
    std::format!(".j{index}")
}

fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn temporary_path(path: &Path) -> Result<PathBuf, SegmentError> {
    let name = path.file_name().ok_or(SegmentError::InvalidPath)?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(parent_directory(path).join(std::format!(
        ".{}.tmp-{}-{}",
        name.to_string_lossy(),
        std::process::id(),
        counter
    )))
}

fn read_full(file: &mut File, bytes: &mut [u8]) -> io::Result<bool> {
    match file.read_exact(bytes) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    }
}

/// Syncs the directory entry so a completed rename survives a power loss.
fn sync_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(path)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

#[cfg(test)]
#[path = "../text/unit/journal_segments_tests.rs"]
mod journal_segments_tests;

#[cfg(test)]
#[path = "../text/unit/journal_batch_tests.rs"]
mod journal_batch_tests;
