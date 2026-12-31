//! Durable, replayable segments of scene edit records.
//!
//! # Why a second segment family
//!
//! The world already has a segmented append-only journal
//! ([`crate::journal_segments`]) and a checkpoint bundle with named tail frames
//! (snapshot, scene, physics, prefab). Edit records fit neither:
//!
//! * A journal record's payload is, by construction, an [`crate::Transaction`]:
//!   [`Transaction::new`](crate::Transaction::new) refuses a delta whose inverse
//!   does not cover the same fields, so every record is a symmetric delta pair.
//!   An edit record carries a unit id, per-slot forward/inverse payloads,
//!   structural spawn/despawn seeds and canonical override sets; none of that
//!   can be expressed as a field delta, and pretending otherwise would mean
//!   widening [`OverrideDelta`](crate::OverrideDelta) into a second, lossy
//!   encoding of the same information.
//! * A checkpoint tail frame would have to be threaded through
//!   `split_tail_frames`, `decode_archive_complete`, `ArchiveBundle`,
//!   `ArchiveVersions`, the checkpoint parser's failure classifier and the
//!   integrity scanner, changing the meaning of every existing generation file
//!   test. The edit stream also grows per edit, not per checkpoint, so it must
//!   not be rewritten by a checkpoint at all.
//!
//! What is *not* new is the framing. This module deliberately mirrors the
//! segmented journal's shape so both families obey one set of rules:
//!
//! * a 32-byte self-checking segment header (`PWJE | version | index |
//!   first_sequence | reserved | crc32`), checksummed over its first 28 bytes;
//! * records framed exactly like [`crate::durable::encode_raw_record`]
//!   (`payload_len | sequence | payload | crc32`, checksum over header and
//!   payload), so a single record is byte-identical to the durable journal's;
//! * sequences assigned by the writer, strictly increasing, one per published
//!   record, contiguous across segments;
//! * batch frames published through the shared commit payload
//!   ([`crate::durable::commit_payload`], `PBAT | count | start | hash`), where
//!   the hash is the CRC-32 of the member record bytes as written, so a run of
//!   members without its commit frame is never visible;
//! * tail repair on open: the last segment is truncated to its last complete
//!   frame and the repair is reported, while damage anywhere earlier is
//!   fail-closed.
//!
//! # Payload envelope
//!
//! A record payload is `work u32 little-endian | frame bytes`. The four-byte
//! prefix keeps the producer-declared work term of every record on disk, so the
//! three-dimensional budget (records, bytes, work) still holds after a reopen
//! instead of resetting per process. The frame bytes themselves are opaque here:
//! they are the `PWED` unit frame produced by `prism_scene::edit_log`, and this
//! crate has no dependencies, so it neither parses nor rewrites them.
//!
//! # Budgets
//!
//! All three dimensions are checked against the totals *after* an accepted
//! write, before the first byte reaches the file, so a refused append leaves the
//! journal exactly as it was — no partial frame, no counter drift.

use alloc::vec::Vec;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::durable::{commit_payload, decode_commit, encode_raw_record, COMMIT_SEQUENCE};
use crate::hash::checksum32;

/// Magic that opens every edit-journal segment.
pub const EDIT_MAGIC: [u8; 4] = *b"PWJE";

/// Current segment version: batch frames are published through a commit frame.
pub const EDIT_VERSION: u32 = 2;

/// First readable segment version: independent records only, no commit frames.
pub const EDIT_VERSION_BASE: u32 = 1;

/// Length of the self-checking segment header.
pub const EDIT_SEGMENT_HEADER_LEN: u64 = 32;

/// Offset of the header checksum inside the segment header.
const HEADER_CRC_OFFSET: usize = 28;

/// Length of a record header (`payload_len u32 | sequence u64`).
const RECORD_HEADER_LEN: usize = 12;

/// Length of a record trailer (the checksum).
const RECORD_TRAILER_LEN: usize = 4;

/// Length of the work prefix ahead of every record's frame bytes.
const WORK_PREFIX_LEN: usize = 4;

/// The high bit of the length word marks a record as a batch member.
///
/// Payloads are capped far below `1 << 31`, so the bit is free; using it keeps
/// the record layout identical to the durable journal's.
const BATCH_MEMBER_FLAG: u32 = 1 << 31;

/// Largest payload this module accepts, work prefix included.
pub const MAX_EDIT_ENTRY_BYTES: u32 = 4 * 1024 * 1024;

/// Largest number of entries one batch may publish.
pub const MAX_EDIT_ENTRIES_PER_BATCH: usize = 4096;

/// Largest number of segments one journal may hold.
pub const MAX_EDIT_SEGMENTS: usize = 64;

/// Which budget dimension refused a write.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EditBudgetKind {
    /// The number of published records.
    Records,
    /// The total number of bytes on disk, segment headers included.
    Bytes,
    /// The summed producer-declared work term.
    Work,
}

impl EditBudgetKind {
    /// A stable label for diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Records => "records",
            Self::Bytes => "bytes",
            Self::Work => "work",
        }
    }
}

/// Three-dimensional write budget for an edit journal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EditJournalBudget {
    /// Maximum number of published records.
    pub max_records: u64,
    /// Maximum total bytes on disk, segment headers included.
    pub max_bytes: u64,
    /// Maximum summed work term.
    pub max_work: u64,
}

impl EditJournalBudget {
    /// The default budget: 4096 records, 8 MiB and 262144 work terms.
    pub const DEFAULT: Self = Self {
        max_records: 4096,
        max_bytes: 8 * 1024 * 1024,
        max_work: 262_144,
    };

    /// Builds a budget.
    pub const fn new(max_records: u64, max_bytes: u64, max_work: u64) -> Self {
        Self {
            max_records,
            max_bytes,
            max_work,
        }
    }

    /// Maximum number of published records.
    pub const fn max_records(self) -> u64 {
        self.max_records
    }

    /// Maximum total bytes on disk.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }

    /// Maximum summed work term.
    pub const fn max_work(self) -> u64 {
        self.max_work
    }
}

impl Default for EditJournalBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One edit record as the journal stores it.
///
/// `frame` is opaque: the caller supplies the canonical unit frame and its work
/// term, and gets exactly those bytes back on recovery.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EditEntry {
    work: u32,
    frame: Vec<u8>,
}

impl EditEntry {
    /// Builds an entry from a declared work term and an opaque frame.
    pub fn new(work: u32, frame: impl Into<Vec<u8>>) -> Self {
        Self {
            work,
            frame: frame.into(),
        }
    }

    /// The producer-declared work term of this record.
    pub const fn work(&self) -> u32 {
        self.work
    }

    /// The opaque frame bytes.
    pub fn frame(&self) -> &[u8] {
        &self.frame
    }

    /// Bytes this entry occupies as a payload, work prefix included.
    pub fn payload_len(&self) -> usize {
        WORK_PREFIX_LEN + self.frame.len()
    }

    /// Bytes this entry occupies on disk, framing included.
    pub fn encoded_len(&self) -> usize {
        RECORD_HEADER_LEN + RECORD_TRAILER_LEN + self.payload_len()
    }
}

/// Why the tail of the newest segment could not be used as written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EditRecoveryReason {
    /// The segment header was cut short.
    TruncatedHeader,
    /// The segment header magic, version, or checksum did not validate.
    InvalidHeader,
    /// A record header, payload, or checksum was cut short.
    TruncatedRecord,
    /// A record checksum did not match its header and payload.
    ChecksumMismatch,
    /// A record declared an impossible length or work prefix.
    InvalidPayload,
    /// A run of batch members reached the end of the file without its commit
    /// frame, so the whole run was discarded.
    UnpublishedBatch,
    /// A commit frame disagreed with the members it was supposed to close.
    BatchShapeMismatch,
}

impl EditRecoveryReason {
    /// A stable label for diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::TruncatedHeader => "truncated-header",
            Self::InvalidHeader => "invalid-header",
            Self::TruncatedRecord => "truncated-record",
            Self::ChecksumMismatch => "checksum-mismatch",
            Self::InvalidPayload => "invalid-payload",
            Self::UnpublishedBatch => "unpublished-batch",
            Self::BatchShapeMismatch => "batch-shape-mismatch",
        }
    }
}

/// Details of the tail repair performed while opening a journal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EditRecovery {
    segment_index: u64,
    truncated_bytes: u64,
    reason: EditRecoveryReason,
}

impl EditRecovery {
    /// Index of the repaired segment.
    pub const fn segment_index(self) -> u64 {
        self.segment_index
    }

    /// Bytes removed from the segment tail.
    pub const fn truncated_bytes(self) -> u64 {
        self.truncated_bytes
    }

    /// Why the tail was removed.
    pub const fn reason(self) -> EditRecoveryReason {
        self.reason
    }
}

/// What one segment holds, as rebuilt from its bytes on open.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EditSegmentMeta {
    index: u64,
    first_sequence: u64,
    last_sequence: u64,
    records: u64,
    bytes: u64,
    version: u32,
}

impl EditSegmentMeta {
    /// Segment index, counting from zero.
    pub const fn index(self) -> u64 {
        self.index
    }

    /// Sequence of the first record in the segment.
    pub const fn first_sequence(self) -> u64 {
        self.first_sequence
    }

    /// Sequence of the last published record, or `first_sequence - 1` when empty.
    pub const fn last_sequence(self) -> u64 {
        self.last_sequence
    }

    /// Number of published records.
    pub const fn records(self) -> u64 {
        self.records
    }

    /// Bytes the segment occupies on disk, header included.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// Segment layout version found in the header.
    pub const fn version(self) -> u32 {
        self.version
    }
}

/// Failures of the edit journal.
#[derive(Debug)]
pub enum EditJournalError {
    /// A file operation failed.
    Io(io::Error),
    /// A write failed and the file boundary could not be restored.
    RollbackFailed {
        /// The write that failed.
        operation: io::Error,
        /// The rollback that failed.
        rollback: io::Error,
    },
    /// The segment directory holds a non-contiguous or excessive index set.
    SegmentIndex {
        /// Index that broke the contiguity rule.
        index: u64,
        /// Index that was expected there.
        expected: u64,
    },
    /// A segment header is damaged, so appending to it cannot be safe.
    CorruptSegment {
        /// Index of the damaged segment.
        index: u64,
        /// What was wrong.
        reason: EditRecoveryReason,
    },
    /// A segment's first sequence does not continue the previous segment.
    SequenceGap {
        /// Index of the segment that broke the chain.
        index: u64,
        /// Sequence the segment declares.
        found: u64,
        /// Sequence that was expected.
        expected: u64,
    },
    /// A record's sequence does not match its position in the segment.
    RecordSequence {
        /// Index of the segment holding the record.
        index: u64,
        /// Sequence the record declares.
        found: u64,
        /// Sequence that was expected.
        expected: u64,
    },
    /// An entry is larger than [`MAX_EDIT_ENTRY_BYTES`].
    EntryTooLarge {
        /// The offending payload length.
        bytes: u32,
    },
    /// A batch was empty.
    EmptyBatch,
    /// A batch holds more entries than [`MAX_EDIT_ENTRIES_PER_BATCH`].
    BatchTooLarge {
        /// The offending entry count.
        entries: usize,
    },
    /// A budget dimension refused the write.
    Budget {
        /// Which dimension refused.
        kind: EditBudgetKind,
        /// The configured limit.
        limit: u64,
        /// The total the write would have reached.
        requested: u64,
    },
    /// A previous write failure left the handle unusable.
    Poisoned,
}

impl fmt::Display for EditJournalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "edit journal io error: {error}"),
            Self::RollbackFailed {
                operation,
                rollback,
            } => write!(
                formatter,
                "edit journal write failed ({operation}) and rollback failed ({rollback})"
            ),
            Self::SegmentIndex { index, expected } => write!(
                formatter,
                "edit journal segment index {index} is not the expected {expected}"
            ),
            Self::CorruptSegment { index, reason } => write!(
                formatter,
                "edit journal segment {index} is corrupt: {}",
                reason.label()
            ),
            Self::SequenceGap {
                index,
                found,
                expected,
            } => write!(
                formatter,
                "edit journal segment {index} declares sequence {found}, expected {expected}"
            ),
            Self::RecordSequence {
                index,
                found,
                expected,
            } => write!(
                formatter,
                "edit journal segment {index} holds record {found} where {expected} was expected"
            ),
            Self::EntryTooLarge { bytes } => write!(
                formatter,
                "edit journal entry of {bytes} bytes exceeds the {MAX_EDIT_ENTRY_BYTES} byte limit"
            ),
            Self::EmptyBatch => write!(formatter, "edit journal batch was empty"),
            Self::BatchTooLarge { entries } => write!(
                formatter,
                "edit journal batch of {entries} entries exceeds the {MAX_EDIT_ENTRIES_PER_BATCH} entry limit"
            ),
            Self::Budget {
                kind,
                limit,
                requested,
            } => write!(
                formatter,
                "edit journal {} budget of {limit} would be exceeded by {requested}",
                kind.label()
            ),
            Self::Poisoned => write!(formatter, "edit journal handle is poisoned"),
        }
    }
}

impl std::error::Error for EditJournalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::RollbackFailed { operation, .. } => Some(operation),
            _ => None,
        }
    }
}

impl From<io::Error> for EditJournalError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// One published record recovered from a segment file.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Published {
    sequence: u64,
    work: u32,
    frame: Vec<u8>,
}

/// A batch member run that has not been closed by its commit frame yet.
struct PendingBatch {
    start: u64,
    members: Vec<Published>,
    member_bytes: Vec<u8>,
}

/// The outcome of scanning one segment file.
struct Scan {
    first_sequence: u64,
    version: u32,
    published: Vec<Published>,
    valid_end: u64,
    reason: Option<EditRecoveryReason>,
}

/// A durable, replayable log of scene edit records.
///
/// Records are appended in sequence order; a batch becomes visible only when its
/// commit frame lands. Opening repairs the tail of the newest segment, so a
/// process that died mid-append loses at most the frames that were never
/// committed.
pub struct EditJournal {
    base: PathBuf,
    budget: EditJournalBudget,
    active: Option<File>,
    active_version: u32,
    active_end: u64,
    segments: Vec<EditSegmentMeta>,
    recovery: Option<EditRecovery>,
    end_sequence: u64,
    records: u64,
    work: u64,
    total_bytes: u64,
    poisoned: bool,
}

impl EditJournal {
    /// Opens (or creates) the journal that lives beside `base`.
    ///
    /// Segment files are named `<base>.e<N>`. The newest segment is truncated to
    /// its last complete frame and the repair is reported through
    /// [`EditJournal::recovery`]; damage to any earlier segment is an error,
    /// because truncating it would leave a gap in the sequence.
    pub fn open(
        base: impl Into<PathBuf>,
        budget: EditJournalBudget,
    ) -> Result<Self, EditJournalError> {
        let base = base.into();
        fs::create_dir_all(parent_directory(&base))?;

        let indices = scan_segment_indices(&base)?;
        let last_index = indices.last().copied();
        let mut segments = Vec::with_capacity(indices.len());
        let mut record_count = 0_u64;
        let mut recovery = None;
        let mut end_sequence = 0_u64;
        let mut work = 0_u64;
        let mut total_bytes = 0_u64;

        for index in &indices {
            let path = segment_path(&base, *index);
            let bytes = fs::read(&path)?;
            let scan = scan_segment(*index, &bytes)?;
            let expected_first = end_sequence.saturating_add(1);
            if scan.first_sequence != expected_first {
                return Err(EditJournalError::SequenceGap {
                    index: *index,
                    found: scan.first_sequence,
                    expected: expected_first,
                });
            }
            let is_last = Some(*index) == last_index;
            if !is_last && let Some(reason) = scan.reason {
                return Err(EditJournalError::CorruptSegment {
                    index: *index,
                    reason,
                });
            }
            for entry in &scan.published {
                end_sequence = end_sequence.saturating_add(1);
                work = work.saturating_add(u64::from(entry.work));
            }
            record_count = record_count.saturating_add(scan.published.len() as u64);
            let last_sequence = scan
                .first_sequence
                .saturating_add(scan.published.len() as u64)
                .saturating_sub(1)
                .max(scan.first_sequence.saturating_sub(1));
            let mut segment_bytes = scan.valid_end;
            if is_last {
                if let Some(reason) = scan.reason {
                    let keep = scan.valid_end;
                    let removed = (bytes.len() as u64).saturating_sub(keep);
                    let file = OpenOptions::new().write(true).open(&path)?;
                    file.set_len(keep)?;
                    file.sync_all()?;
                    if removed > 0 {
                        recovery = Some(EditRecovery {
                            segment_index: *index,
                            truncated_bytes: removed,
                            reason,
                        });
                    }
                }
                segment_bytes = fs::metadata(&path)?.len();
            }
            total_bytes = total_bytes.saturating_add(segment_bytes);
            segments.push(EditSegmentMeta {
                index: *index,
                first_sequence: scan.first_sequence,
                last_sequence,
                records: scan.published.len() as u64,
                bytes: segment_bytes,
                version: scan.version,
            });
        }

        let mut journal = Self {
            base,
            budget,
            active: None,
            active_version: 0,
            active_end: 0,
            segments,
            recovery,
            end_sequence,
            records: record_count,
            work,
            total_bytes,
            poisoned: false,
        };

        match last_index {
            Some(index) => {
                let path = segment_path(&journal.base, index);
                journal.active = Some(OpenOptions::new().read(true).write(true).open(&path)?);
                journal.active_version = journal
                    .segments
                    .last()
                    .map(|segment| segment.version)
                    .unwrap_or(EDIT_VERSION_BASE);
                journal.active_end = journal.segments.last().map_or(0, |segment| segment.bytes);
            }
            None => journal.create_first_segment()?,
        }

        journal.check_existing_budget()?;
        Ok(journal)
    }

    /// Base path the segments are named after.
    pub fn base_path(&self) -> &Path {
        &self.base
    }

    /// The budget this journal enforces.
    pub const fn budget(&self) -> EditJournalBudget {
        self.budget
    }

    /// Sequence of the newest published record, or zero when empty.
    pub const fn end_sequence(&self) -> u64 {
        self.end_sequence
    }

    /// Number of published records.
    pub const fn records(&self) -> u64 {
        self.records
    }

    /// Summed work term of all published records.
    pub const fn work(&self) -> u64 {
        self.work
    }

    /// Total bytes on disk, segment headers included.
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// The segments the journal holds, oldest first.
    pub fn segments(&self) -> &[EditSegmentMeta] {
        &self.segments
    }

    /// The tail repair performed while opening, if any.
    pub const fn recovery(&self) -> Option<EditRecovery> {
        self.recovery
    }

    /// Whether no record has been published yet.
    pub const fn is_empty(&self) -> bool {
        self.records == 0
    }

    /// Appends one record as an independent (non-batch) frame.
    ///
    /// The sequence is assigned by the journal, so the record becomes visible as
    /// soon as the write is synced.
    pub fn append(&mut self, entry: EditEntry) -> Result<(), EditJournalError> {
        self.ensure_writable()?;
        self.check_entry(&entry)?;
        let sequence = self.end_sequence.saturating_add(1);
        let frame_len = entry.encoded_len() as u64;
        self.check_budget(1, frame_len, u64::from(entry.work()))?;

        let record = encode_frame(sequence, &encode_payload(&entry), false);
        self.write_bytes(&record)?;

        self.end_sequence = sequence;
        self.records = self.records.saturating_add(1);
        self.work = self.work.saturating_add(u64::from(entry.work()));
        self.note_bytes(frame_len, 1);
        Ok(())
    }

    /// Appends a whole batch: all entries become visible together or not at all.
    ///
    /// The frame is written as member records plus one commit frame, exactly like
    /// the world journal's batch layout. An empty batch is refused, and the
    /// budget is checked for the complete batch before the first byte is written.
    pub fn append_batch(&mut self, entries: &[EditEntry]) -> Result<(), EditJournalError> {
        if entries.is_empty() {
            return Err(EditJournalError::EmptyBatch);
        }
        if entries.len() > MAX_EDIT_ENTRIES_PER_BATCH {
            return Err(EditJournalError::BatchTooLarge {
                entries: entries.len(),
            });
        }
        self.ensure_writable()?;
        for entry in entries {
            self.check_entry(entry)?;
        }

        let mut image_len = 0_u64;
        let mut batch_work = 0_u64;
        for entry in entries {
            image_len = image_len.saturating_add(entry.encoded_len() as u64);
            batch_work = batch_work.saturating_add(u64::from(entry.work()));
        }
        let commit_len = (RECORD_HEADER_LEN + RECORD_TRAILER_LEN + 20) as u64;
        image_len = image_len.saturating_add(commit_len);
        self.check_budget(entries.len() as u64, image_len, batch_work)?;
        self.upgrade_active()?;

        let start_sequence = self.end_sequence.saturating_add(1);
        let image = encode_batch_image(entries, start_sequence);
        self.write_bytes(&image)?;

        self.end_sequence = start_sequence.saturating_add(entries.len() as u64 - 1);
        self.records = self.records.saturating_add(entries.len() as u64);
        self.work = self.work.saturating_add(batch_work);
        self.note_bytes(image_len, entries.len() as u64);
        Ok(())
    }

    /// Reads every published record back, oldest first.
    ///
    /// The bytes returned for each record are exactly the frame bytes that were
    /// appended. A tail that no longer parses is an error here: [`open`]
    /// repairs the tail, so damage discovered later means the file changed under
    /// the handle.
    ///
    /// [`open`]: EditJournal::open
    pub fn entries(&self) -> Result<Vec<EditEntry>, EditJournalError> {
        let mut entries = Vec::with_capacity(self.records as usize);
        for segment in &self.segments {
            let path = segment_path(&self.base, segment.index);
            let bytes = fs::read(&path)?;
            let scan = scan_segment(segment.index, &bytes)?;
            if let Some(reason) = scan.reason {
                return Err(EditJournalError::CorruptSegment {
                    index: segment.index,
                    reason,
                });
            }
            for entry in scan.published {
                entries.push(EditEntry {
                    work: entry.work,
                    frame: entry.frame,
                });
            }
        }
        Ok(entries)
    }

    /// Creates the first segment of an empty journal.
    fn create_first_segment(&mut self) -> Result<(), EditJournalError> {
        let path = segment_path(&self.base, 0);
        let created = create_segment(&path, 0, 1, EDIT_VERSION_BASE);
        match created {
            Ok(file) => {
                self.active = Some(file);
                self.active_version = EDIT_VERSION_BASE;
                self.active_end = EDIT_SEGMENT_HEADER_LEN;
                self.total_bytes = self.total_bytes.saturating_add(EDIT_SEGMENT_HEADER_LEN);
                self.segments.push(EditSegmentMeta {
                    index: 0,
                    first_sequence: 1,
                    last_sequence: 0,
                    records: 0,
                    bytes: EDIT_SEGMENT_HEADER_LEN,
                    version: EDIT_VERSION_BASE,
                });
                Ok(())
            }
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    /// Refuses to append through a handle that already lost a write.
    fn ensure_writable(&self) -> Result<(), EditJournalError> {
        if self.poisoned {
            return Err(EditJournalError::Poisoned);
        }
        if self.active.is_none() {
            return Err(EditJournalError::Poisoned);
        }
        Ok(())
    }

    /// Rejects an entry that can never fit the frame layout.
    fn check_entry(&self, entry: &EditEntry) -> Result<(), EditJournalError> {
        let payload_len = entry.payload_len();
        if payload_len > MAX_EDIT_ENTRY_BYTES as usize {
            return Err(EditJournalError::EntryTooLarge {
                bytes: u32::try_from(payload_len).unwrap_or(u32::MAX),
            });
        }
        Ok(())
    }

    /// Checks the three totals a write would reach, in a fixed order.
    fn check_budget(&self, records: u64, bytes: u64, work: u64) -> Result<(), EditJournalError> {
        let next_records = self.records.saturating_add(records);
        if next_records > self.budget.max_records {
            return Err(EditJournalError::Budget {
                kind: EditBudgetKind::Records,
                limit: self.budget.max_records,
                requested: next_records,
            });
        }
        let next_bytes = self.total_bytes.saturating_add(bytes);
        if next_bytes > self.budget.max_bytes {
            return Err(EditJournalError::Budget {
                kind: EditBudgetKind::Bytes,
                limit: self.budget.max_bytes,
                requested: next_bytes,
            });
        }
        let next_work = self.work.saturating_add(work);
        if next_work > self.budget.max_work {
            return Err(EditJournalError::Budget {
                kind: EditBudgetKind::Work,
                limit: self.budget.max_work,
                requested: next_work,
            });
        }
        Ok(())
    }

    /// Refuses to open a journal whose contents already exceed the budget.
    fn check_existing_budget(&self) -> Result<(), EditJournalError> {
        if self.records > self.budget.max_records {
            return Err(EditJournalError::Budget {
                kind: EditBudgetKind::Records,
                limit: self.budget.max_records,
                requested: self.records,
            });
        }
        if self.total_bytes > self.budget.max_bytes {
            return Err(EditJournalError::Budget {
                kind: EditBudgetKind::Bytes,
                limit: self.budget.max_bytes,
                requested: self.total_bytes,
            });
        }
        if self.work > self.budget.max_work {
            return Err(EditJournalError::Budget {
                kind: EditBudgetKind::Work,
                limit: self.budget.max_work,
                requested: self.work,
            });
        }
        Ok(())
    }

    /// Records what a committed append added to the active segment.
    fn note_bytes(&mut self, bytes: u64, records: u64) {
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        if let Some(segment) = self.segments.last_mut() {
            segment.bytes = segment.bytes.saturating_add(bytes);
            segment.records = segment.records.saturating_add(records);
            segment.last_sequence = self.end_sequence;
        }
    }

    /// Rewrites the active segment header to the batch-capable version.
    ///
    /// Only the version word and the header checksum change, so records already
    /// in the segment keep their bytes and an older reader still sees a segment
    /// it can frame.
    fn upgrade_active(&mut self) -> Result<(), EditJournalError> {
        let version = self.active_version;
        if version >= EDIT_VERSION {
            return Ok(());
        }
        let Some(file) = self.active.as_mut() else {
            return Err(EditJournalError::Poisoned);
        };
        let upgraded = (|| -> io::Result<()> {
            let mut header = [0_u8; EDIT_SEGMENT_HEADER_LEN as usize];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut header)?;
            header[4..8].copy_from_slice(&EDIT_VERSION.to_le_bytes());
            let checksum = checksum32(&header[..HEADER_CRC_OFFSET]);
            header[HEADER_CRC_OFFSET..].copy_from_slice(&checksum.to_le_bytes());
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&header)?;
            file.sync_all()
        })();
        match upgraded {
            Ok(()) => {
                self.active_version = EDIT_VERSION;
                if let Some(segment) = self.segments.last_mut() {
                    segment.version = EDIT_VERSION;
                }
                Ok(())
            }
            Err(error) => {
                self.poisoned = true;
                Err(EditJournalError::Io(error))
            }
        }
    }

    /// Writes an image at the append boundary and rolls the boundary back on
    /// failure, so a torn write never survives in the counters.
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), EditJournalError> {
        let boundary = self.active_end;
        let Some(file) = self.active.as_mut() else {
            return Err(EditJournalError::Poisoned);
        };
        let written = (|| -> io::Result<()> {
            file.seek(SeekFrom::Start(boundary))?;
            file.write_all(bytes)?;
            file.sync_all()
        })();
        match written {
            Ok(()) => {
                self.active_end = boundary.saturating_add(bytes.len() as u64);
                Ok(())
            }
            Err(operation) => {
                let rollback = (|| -> io::Result<()> {
                    file.set_len(boundary)?;
                    file.seek(SeekFrom::Start(boundary))?;
                    file.sync_all()
                })();
                self.poisoned = true;
                Err(match rollback {
                    Ok(()) => EditJournalError::Io(operation),
                    Err(rollback) => EditJournalError::RollbackFailed {
                        operation,
                        rollback,
                    },
                })
            }
        }
    }
}

/// Builds the payload the journal stores for one entry: work, then the frame.
pub(crate) fn encode_payload(entry: &EditEntry) -> Vec<u8> {
    let mut payload = Vec::with_capacity(entry.payload_len());
    payload.extend_from_slice(&entry.work.to_le_bytes());
    payload.extend_from_slice(&entry.frame);
    payload
}

/// Encodes one self-checking record frame.
///
/// A non-member frame is byte-identical to [`encode_raw_record`], which is what
/// keeps this family's single-record layout interchangeable with the durable
/// journal's; the member flag reuses the high bit of the length word, exactly as
/// the segmented journal does.
pub(crate) fn encode_frame(sequence: u64, payload: &[u8], member: bool) -> Vec<u8> {
    let length = payload.len() as u32;
    let word = if member {
        length | BATCH_MEMBER_FLAG
    } else {
        length
    };
    let mut frame = Vec::with_capacity(RECORD_HEADER_LEN + payload.len() + RECORD_TRAILER_LEN);
    frame.extend_from_slice(&word.to_le_bytes());
    frame.extend_from_slice(&sequence.to_le_bytes());
    frame.extend_from_slice(payload);
    frame.extend_from_slice(&checksum32(&frame).to_le_bytes());
    frame
}

/// Encodes a batch image: member frames followed by the shared commit frame.
fn encode_batch_image(entries: &[EditEntry], start_sequence: u64) -> Vec<u8> {
    let mut image = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let sequence = start_sequence.saturating_add(index as u64);
        image.extend_from_slice(&encode_frame(sequence, &encode_payload(entry), true));
    }
    let commit = commit_payload(entries.len(), start_sequence, checksum32(&image));
    image.extend_from_slice(&encode_raw_record(COMMIT_SEQUENCE, &commit));
    image
}

/// Serializes a segment header with a CRC-32 over its first 28 bytes.
pub(crate) fn segment_header(
    index: u64,
    first_sequence: u64,
    version: u32,
) -> [u8; EDIT_SEGMENT_HEADER_LEN as usize] {
    let mut header = [0_u8; EDIT_SEGMENT_HEADER_LEN as usize];
    header[..4].copy_from_slice(&EDIT_MAGIC);
    header[4..8].copy_from_slice(&version.to_le_bytes());
    header[8..16].copy_from_slice(&index.to_le_bytes());
    header[16..24].copy_from_slice(&first_sequence.to_le_bytes());
    let checksum = checksum32(&header[..HEADER_CRC_OFFSET]);
    header[HEADER_CRC_OFFSET..].copy_from_slice(&checksum.to_le_bytes());
    header
}

/// Reads a segment header, refusing anything this version cannot continue.
fn parse_header(bytes: &[u8], index: u64) -> Result<(u64, u32), EditJournalError> {
    if bytes.len() < EDIT_SEGMENT_HEADER_LEN as usize {
        return Err(EditJournalError::CorruptSegment {
            index,
            reason: EditRecoveryReason::TruncatedHeader,
        });
    }
    if bytes[..4] != EDIT_MAGIC {
        return Err(EditJournalError::CorruptSegment {
            index,
            reason: EditRecoveryReason::InvalidHeader,
        });
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != EDIT_VERSION && version != EDIT_VERSION_BASE {
        return Err(EditJournalError::CorruptSegment {
            index,
            reason: EditRecoveryReason::InvalidHeader,
        });
    }
    let expected = u32::from_le_bytes([
        bytes[HEADER_CRC_OFFSET],
        bytes[HEADER_CRC_OFFSET + 1],
        bytes[HEADER_CRC_OFFSET + 2],
        bytes[HEADER_CRC_OFFSET + 3],
    ]);
    if checksum32(&bytes[..HEADER_CRC_OFFSET]) != expected {
        return Err(EditJournalError::CorruptSegment {
            index,
            reason: EditRecoveryReason::InvalidHeader,
        });
    }
    let declared_index = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    if declared_index != index {
        return Err(EditJournalError::SegmentIndex {
            index: declared_index,
            expected: index,
        });
    }
    let first_sequence = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    Ok((first_sequence, version))
}

/// Scans one segment file into its published records plus any tail damage.
///
/// Every record is checksummed before it is trusted, batch members stay invisible
/// until their commit frame closes them, and scanning stops at the first frame
/// that cannot be read — which is exactly the truncation point.
fn scan_segment(index: u64, bytes: &[u8]) -> Result<Scan, EditJournalError> {
    let (first_sequence, version) = parse_header(bytes, index)?;
    let mut published: Vec<Published> = Vec::new();
    let mut offset = EDIT_SEGMENT_HEADER_LEN as usize;
    let mut valid_end = offset as u64;
    let mut pending: Option<PendingBatch> = None;
    let mut reason = None;

    while offset < bytes.len() {
        let remaining = bytes.len() - offset;
        if remaining < RECORD_HEADER_LEN + RECORD_TRAILER_LEN {
            reason = Some(EditRecoveryReason::TruncatedRecord);
            break;
        }
        let word = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]);
        let member = word & BATCH_MEMBER_FLAG != 0;
        let payload_len = (word & !BATCH_MEMBER_FLAG) as usize;
        if payload_len as u32 > MAX_EDIT_ENTRY_BYTES {
            reason = Some(EditRecoveryReason::InvalidPayload);
            break;
        }
        let frame_len = RECORD_HEADER_LEN + payload_len + RECORD_TRAILER_LEN;
        if remaining < frame_len {
            reason = Some(EditRecoveryReason::TruncatedRecord);
            break;
        }
        let body_end = offset + RECORD_HEADER_LEN + payload_len;
        let expected = u32::from_le_bytes([
            bytes[body_end],
            bytes[body_end + 1],
            bytes[body_end + 2],
            bytes[body_end + 3],
        ]);
        if checksum32(&bytes[offset..body_end]) != expected {
            reason = Some(EditRecoveryReason::ChecksumMismatch);
            break;
        }
        let sequence = u64::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
            bytes[offset + 8],
            bytes[offset + 9],
            bytes[offset + 10],
            bytes[offset + 11],
        ]);
        let payload = &bytes[offset + RECORD_HEADER_LEN..body_end];

        if sequence == COMMIT_SEQUENCE {
            let Some((count, start, hash)) = decode_commit(payload) else {
                reason = Some(EditRecoveryReason::InvalidPayload);
                break;
            };
            let Some(batch) = pending.take() else {
                reason = Some(EditRecoveryReason::BatchShapeMismatch);
                break;
            };
            if batch.members.len() != count
                || batch.start != start
                || checksum32(&batch.member_bytes) != hash
            {
                pending = Some(batch);
                reason = Some(EditRecoveryReason::BatchShapeMismatch);
                break;
            }
            published.extend(batch.members);
            offset += frame_len;
            valid_end = offset as u64;
            continue;
        }

        let Some(work) = payload
            .get(..WORK_PREFIX_LEN)
            .map(|prefix| u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]))
        else {
            reason = Some(EditRecoveryReason::InvalidPayload);
            break;
        };
        let entry = Published {
            sequence,
            work,
            frame: payload[WORK_PREFIX_LEN..].to_vec(),
        };

        if member {
            match pending.as_mut() {
                Some(batch) => {
                    if sequence != batch.start.saturating_add(batch.members.len() as u64) {
                        reason = Some(EditRecoveryReason::BatchShapeMismatch);
                        break;
                    }
                    batch
                        .member_bytes
                        .extend_from_slice(&bytes[offset..offset + frame_len]);
                    batch.members.push(entry);
                }
                None => {
                    let mut member_bytes = Vec::with_capacity(frame_len);
                    member_bytes.extend_from_slice(&bytes[offset..offset + frame_len]);
                    pending = Some(PendingBatch {
                        start: sequence,
                        members: vec![entry],
                        member_bytes,
                    });
                }
            }
            offset += frame_len;
            continue;
        }

        if pending.is_some() {
            reason = Some(EditRecoveryReason::BatchShapeMismatch);
            break;
        }
        let position = first_sequence.saturating_add(published.len() as u64);
        if sequence != position {
            return Err(EditJournalError::RecordSequence {
                index,
                found: sequence,
                expected: position,
            });
        }
        published.push(entry);
        offset += frame_len;
        valid_end = offset as u64;
    }

    if pending.is_some() && reason.is_none() {
        reason = Some(EditRecoveryReason::UnpublishedBatch);
    }

    Ok(Scan {
        first_sequence,
        version,
        published,
        valid_end,
        reason,
    })
}

/// Lists the segment indices that exist for `base`, requiring a contiguous run.
fn scan_segment_indices(base: &Path) -> Result<Vec<u64>, EditJournalError> {
    let directory = parent_directory(base);
    let prefix = segment_prefix(base)?;
    let mut indices = Vec::new();
    if directory.exists() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let Some(rest) = name.strip_prefix(&prefix) else {
                continue;
            };
            let Some(suffix) = rest.strip_prefix(".e") else {
                continue;
            };
            if let Ok(index) = suffix.parse::<u64>() {
                indices.push(index);
            }
        }
    }
    indices.sort_unstable();
    indices.dedup();
    if indices.len() > MAX_EDIT_SEGMENTS {
        return Err(EditJournalError::SegmentIndex {
            index: indices[MAX_EDIT_SEGMENTS],
            expected: MAX_EDIT_SEGMENTS as u64,
        });
    }
    for (position, index) in indices.iter().enumerate() {
        if *index != position as u64 {
            return Err(EditJournalError::SegmentIndex {
                index: *index,
                expected: position as u64,
            });
        }
    }
    Ok(indices)
}

/// Creates a new segment through a synced temporary file and an atomic rename.
fn create_segment(
    path: &Path,
    index: u64,
    first_sequence: u64,
    version: u32,
) -> Result<File, EditJournalError> {
    let temporary = temporary_path(path);
    let created = (|| -> io::Result<File> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&segment_header(index, first_sequence, version))?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        Ok(file)
    })();
    match created {
        Ok(file) => Ok(file),
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            Err(EditJournalError::Io(error))
        }
    }
}

/// The file name prefix shared by every segment of `base`.
fn segment_prefix(base: &Path) -> Result<String, EditJournalError> {
    let name = base.file_name().and_then(|name| name.to_str());
    match name {
        Some(name) => Ok(std::string::String::from(name)),
        None => Err(EditJournalError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "edit journal base path needs a file name",
        ))),
    }
}

/// Path of segment `index` for `base`.
pub(crate) fn segment_path(base: &Path, index: u64) -> PathBuf {
    let mut name = segment_prefix(base).unwrap_or_else(|_| std::string::String::from("journal"));
    name.push_str(".e");
    name.push_str(&std::format!("{index}"));
    parent_directory(base).join(name)
}

/// Sibling path used while creating a segment.
fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| std::string::String::from("journal"));
    name.push_str(".tmp");
    parent_directory(path).join(name)
}

/// The directory a path lives in, defaulting to the current directory.
fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

#[cfg(test)]
#[path = "../text/unit/edit_journal.rs"]
mod edit_journal_tests;
