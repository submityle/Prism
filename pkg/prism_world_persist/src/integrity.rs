//! Read-only integrity verification for one persisted world.
//!
//! [`IntegrityScanner`] inspects the checkpoint artifacts (`<base>.g<N>` and
//! `<base>.manifest`) and the journal artifacts (`<base>.j<index>` segments or
//! one `PWRJ` journal file) named by one base path and reports what a recovery
//! would find. The scan never writes, never renames, and never takes the
//! journal lock, so it is safe to run on a directory that is being inspected.
//!
//! The scanner re-implements the manifest and record framing instead of
//! calling the recovery code it is meant to check: a tool that trusts the very
//! decoder it validates cannot report a decoder bug as corruption. Both
//! implementations are pinned to the same wire format, so they agree on every
//! healthy file.
//!
//! Every scan is bounded by [`IntegrityBudget`]. A ceiling that would be
//! exceeded fails the scan closed with [`IntegrityError::Budget`] rather than
//! returning a report that silently skipped artifacts, and the report records
//! what the scan actually spent in [`BudgetUsage`].
//!
//! Reports are path free and totally ordered: scanning the same bytes twice
//! yields field-identical reports, and two directories holding the same
//! artifacts produce reports that compare equal.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::checkpoint::{decode_manifest, ManifestFields, MAX_CHECKPOINT_BYTES};
use crate::durable::{decode_commit, COMMIT_SEQUENCE};
use crate::hash::{checksum32, hash64};
use crate::physics::{PhysicsSegmentBudget, PhysicsSegmentError};
use crate::physics_codec::{decode_archive, decode_physics_frame_versioned, split_tail_frames};
use crate::prefab::{PrefabSegmentBudget, PrefabSegmentError};
use crate::prefab_codec::decode_prefab_frame_versioned;
use crate::scene::{SceneSegmentBudget, SceneSegmentError};
use crate::scene_codec::decode_scene_frame_versioned;
use crate::snapshot_delta::{SnapshotDelta, MAX_DELTA_CHAIN};
use crate::{CheckpointFallback, Snapshot, DELTA_MAGIC};

/// Default ceiling on directory entries inspected by one scan.
pub const DEFAULT_MAX_SCAN_FILES: usize = 4096;

/// Default ceiling on bytes read by one scan (256 MiB).
pub const DEFAULT_MAX_SCAN_BYTES: u64 = 256 * 1024 * 1024;

/// Default ceiling on repair operations applied by one plan (64).
pub const DEFAULT_MAX_REPAIR_OPS: usize = 64;

/// Default ceiling on decode work units spent by one scan.
pub const DEFAULT_MAX_SCAN_WORK: u64 = 4 * 1024 * 1024;

/// Segment header length of the `<base>.j<index>` layout.
const SEGMENT_HEADER_LEN: u64 = 32;

/// Byte offset of the segment header CRC-32.
const SEGMENT_HEADER_CRC_OFFSET: usize = 28;

/// Header length of the single-file `PWRJ` journal.
const JOURNAL_HEADER_LEN: u64 = 8;

/// One record frame header: length word and sequence.
const RECORD_HEADER_LEN: u64 = 12;

/// One record frame trailer: CRC-32 over header and payload.
const RECORD_TRAILER_LEN: u64 = 4;

/// High bit of the length word marking a batch member record.
const BATCH_MEMBER_FLAG: u32 = 1 << 31;

/// Largest payload the record framing can express.
const MAX_RECORD_PAYLOAD: u64 = 16 * 1024 * 1024;

/// Magic of the `<base>.j<index>` layout.
const SEGMENT_MAGIC: [u8; 4] = *b"PWJS";

/// Segment version holding self-checking records and batch frames.
const SEGMENT_VERSION_BATCH: u32 = 2;

/// Segment version holding self-checking records only.
const SEGMENT_VERSION_BASE: u32 = 1;

/// Magic of the single-file journal.
const JOURNAL_MAGIC: [u8; 4] = *b"PWRJ";

/// Ceiling on one scan, one planned repair, or one applied repair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegrityBudget {
    max_files: usize,
    max_bytes: u64,
    max_repair_ops: usize,
    max_work: u64,
}

impl IntegrityBudget {
    /// Builds a budget from its four ceilings.
    pub const fn new(
        max_files: usize,
        max_bytes: u64,
        max_repair_ops: usize,
        max_work: u64,
    ) -> Self {
        Self {
            max_files,
            max_bytes,
            max_repair_ops,
            max_work,
        }
    }

    /// Returns the default ceilings.
    pub const fn default_limits() -> Self {
        Self {
            max_files: DEFAULT_MAX_SCAN_FILES,
            max_bytes: DEFAULT_MAX_SCAN_BYTES,
            max_repair_ops: DEFAULT_MAX_REPAIR_OPS,
            max_work: DEFAULT_MAX_SCAN_WORK,
        }
    }

    /// Returns the ceiling on directory entries inspected.
    pub const fn max_files(self) -> usize {
        self.max_files
    }

    /// Returns the ceiling on bytes read.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }

    /// Returns the ceiling on repair operations planned or applied.
    pub const fn max_repair_ops(self) -> usize {
        self.max_repair_ops
    }

    /// Returns the ceiling on decode work units.
    pub const fn max_work(self) -> u64 {
        self.max_work
    }

    /// Replaces the ceiling on directory entries inspected.
    pub const fn with_max_files(mut self, max_files: usize) -> Self {
        self.max_files = max_files;
        self
    }

    /// Replaces the ceiling on bytes read.
    pub const fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Replaces the ceiling on repair operations planned or applied.
    pub const fn with_max_repair_ops(mut self, max_repair_ops: usize) -> Self {
        self.max_repair_ops = max_repair_ops;
        self
    }

    /// Replaces the ceiling on decode work units.
    pub const fn with_max_work(mut self, max_work: u64) -> Self {
        self.max_work = max_work;
        self
    }
}

impl Default for IntegrityBudget {
    fn default() -> Self {
        Self::default_limits()
    }
}

/// Which of the four ceilings a scan or repair exceeded.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum BudgetKind {
    /// Directory entries inspected.
    Files,
    /// Bytes read.
    Bytes,
    /// Mutation operations planned or applied.
    RepairOps,
    /// Decode work units spent.
    Work,
}

impl BudgetKind {
    /// Returns a stable lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Files => "files",
            Self::Bytes => "bytes",
            Self::RepairOps => "repair_ops",
            Self::Work => "work",
        }
    }
}

impl fmt::Display for BudgetKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What one scan, plan, or repair actually spent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BudgetUsage {
    files: usize,
    bytes: u64,
    repair_ops: usize,
    work: u64,
}

impl BudgetUsage {
    /// Builds a ledger from its four counters.
    pub const fn new(files: usize, bytes: u64, repair_ops: usize, work: u64) -> Self {
        Self {
            files,
            bytes,
            repair_ops,
            work,
        }
    }

    /// Returns the directory entries inspected.
    pub const fn files(self) -> usize {
        self.files
    }

    /// Returns the bytes read.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// Returns the repair operations planned or applied.
    ///
    /// A scan-only ledger reports zero; the field is filled by a repair plan
    /// or a repair receipt.
    pub const fn repair_ops(self) -> usize {
        self.repair_ops
    }

    /// Returns the decode work units spent.
    pub const fn work(self) -> u64 {
        self.work
    }

    /// Records a repair operation count on this ledger.
    pub const fn with_repair_ops(mut self, repair_ops: usize) -> Self {
        self.repair_ops = repair_ops;
        self
    }
}

/// Why one artifact problem is, or is not, repairable.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum IssueClass {
    /// The repair restores every recoverable sequence and proves it.
    Safe,
    /// The repair needs a human decision about which data to discard.
    NeedsHuman,
    /// A repair would hide confirmed loss, so none is offered.
    Refused,
}

impl IssueClass {
    /// Returns a stable lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Safe => "safe",
            Self::NeedsHuman => "needs_human",
            Self::Refused => "refused",
        }
    }
}

impl fmt::Display for IssueClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The base path an artifact belongs to.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ArtifactRole {
    /// A checkpoint artifact: `<base>.g<N>` or `<base>.manifest`.
    Checkpoint,
    /// A journal artifact: `<base>.j<index>` or the `<base>` journal file.
    Journal,
}

/// One artifact a diagnostic is about.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ArtifactRef {
    /// The commit record `<base>.manifest`.
    Manifest,
    /// One checkpoint generation `<base>.g<N>`.
    Generation {
        /// Generation number.
        generation: u64,
    },
    /// One journal segment `<base>.j<index>`.
    Segment {
        /// Segment index.
        index: u64,
    },
    /// The single-file journal at `<base>`.
    Journal,
    /// One leftover temporary file.
    Temporary {
        /// File name, without its directory.
        name: String,
        /// Base path the temporary file belongs to.
        role: ArtifactRole,
    },
}

impl fmt::Display for ArtifactRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest => formatter.write_str("manifest"),
            Self::Generation { generation } => write!(formatter, "generation {generation}"),
            Self::Segment { index } => write!(formatter, "segment {index}"),
            Self::Journal => formatter.write_str("journal"),
            Self::Temporary { name, .. } => write!(formatter, "temporary {name}"),
        }
    }
}

/// A defect inside one framed record.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum RecordFault {
    /// The frame is cut short by the end of the file.
    Truncated,
    /// The frame CRC-32 disagrees with the framed bytes.
    ChecksumMismatch,
    /// The length word exceeds the largest payload the framing can express.
    InvalidPayloadLength,
    /// The stored sequence is not the next expected one.
    SequenceMismatch {
        /// Sequence the walk expected.
        expected: u64,
        /// Sequence found on disk.
        actual: u64,
    },
    /// A batch run was still open when the file ended.
    UnterminatedBatch,
    /// The commit frame does not describe the run it closes.
    BatchShapeMismatch,
    /// A commit frame appeared with no open run.
    CommitWithoutBatch,
}

/// A defect inside one segment header or journal header.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HeaderFault {
    /// The file is shorter than a header.
    Truncated,
    /// The four-byte magic is wrong.
    InvalidMagic,
    /// The header names a version this crate cannot read.
    UnsupportedVersion {
        /// Version found on disk.
        version: u32,
    },
    /// The header CRC-32 disagrees with the header bytes.
    ChecksumMismatch,
    /// The stored index is not the index the file name names.
    IndexMismatch {
        /// Index stored in the header.
        stored: u64,
        /// Index the file name names.
        expected: u64,
    },
}

/// A defect that keeps the scanner from using one generation.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum GenerationFault {
    /// The generation bytes are invalid.
    Bytes(CheckpointFallback),
    /// The generation is larger than the checkpoint byte ceiling.
    Oversized {
        /// File length.
        bytes: u64,
        /// Ceiling the store enforces.
        max: u64,
    },
    /// The delta chain the generation needs cannot be followed.
    Chain(ChainFault),
}

/// A defect inside a delta chain.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ChainFault {
    /// The base generation file is absent.
    MissingBase {
        /// Base generation the chain names.
        base: u64,
    },
    /// The chain is longer than [`MAX_DELTA_CHAIN`].
    TooLong {
        /// Links followed before giving up.
        links: u64,
    },
    /// The chain's generation numbers and sequences do not line up.
    Inconsistent,
}

/// What a diagnostic says about one artifact.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum DiagnosticKind {
    /// The commit record is absent.
    ManifestMissing {
        /// Generation a repair would promote, when promotion is proven safe.
        repairable_to: Option<u64>,
    },
    /// The commit record exists but cannot be parsed.
    ManifestInvalid {
        /// File length.
        bytes: u64,
        /// Generation a repair would promote, when promotion is proven safe.
        repairable_to: Option<u64>,
    },
    /// The commit record names a generation file that is absent.
    ManifestNamesMissingGeneration {
        /// Generation the record names.
        generation: u64,
        /// Generation a repair would promote, when promotion is proven safe.
        repairable_to: Option<u64>,
    },
    /// The commit record covers sequences the journal no longer holds.
    ManifestAheadOfJournal {
        /// Sequence the commit record covers.
        covered: u64,
        /// Sequence after the last committed journal record.
        journal_end: u64,
    },
    /// The generation the commit record names cannot be used.
    CommittedGenerationDamaged {
        /// Why the generation cannot be used.
        fault: GenerationFault,
    },
    /// A generation outside the commit record is damaged.
    GenerationDamaged {
        /// Generation number.
        generation: u64,
        /// Why the generation cannot be used.
        fault: GenerationFault,
    },
    /// A complete generation is newer than the commit record.
    GenerationUncommitted {
        /// Generation number.
        generation: u64,
    },
    /// A damaged generation that the plan's promotion supersedes.
    GenerationSuperseded {
        /// Generation number.
        generation: u64,
    },
    /// Two retained segment indices are not adjacent.
    SegmentIndexGap {
        /// Index the run expects.
        expected: u64,
        /// Index found instead.
        actual: u64,
    },
    /// Two adjacent segments do not meet on the same sequence.
    SegmentSequenceGap {
        /// Index of the segment before the gap.
        previous_index: u64,
        /// Last sequence the earlier segment covers.
        previous_end: u64,
        /// First sequence the later segment covers.
        next_start: u64,
    },
    /// Two adjacent segments cover the same sequence.
    SegmentOverlap {
        /// Index of the earlier segment.
        previous_index: u64,
        /// Last sequence the earlier segment covers.
        previous_end: u64,
        /// First sequence the later segment covers.
        next_start: u64,
    },
    /// The first retained segment starts after the committed checkpoint.
    SegmentCoverageGap {
        /// Sequence the committed checkpoint covers.
        floor: u64,
        /// First sequence the journal still holds.
        first_retained: u64,
    },
    /// A segment cannot be read to its end while more segments follow it.
    SegmentCorrupt {
        /// Segment index.
        index: u64,
        /// Byte offset of the defect.
        offset: u64,
    },
    /// A segment header is invalid.
    SegmentInvalidHeader {
        /// Segment index.
        index: u64,
    },
    /// A segment holds no committed record but more segments follow it.
    SegmentEmpty {
        /// Segment index.
        index: u64,
    },
    /// The active segment ends in a partial record.
    SegmentTornTail {
        /// Segment index.
        index: u64,
        /// Byte offset of the partial record.
        offset: u64,
        /// Bytes that would be discarded.
        bytes: u64,
    },
    /// A segment is entirely covered by the committed checkpoint.
    SegmentCoveredByCheckpoint {
        /// Segment index.
        index: u64,
    },
    /// The single-file journal header is invalid.
    JournalHeaderInvalid,
    /// The single-file journal is damaged before its end.
    JournalCorrupt {
        /// Byte offset of the defect.
        offset: u64,
    },
    /// The single-file journal ends in a partial record.
    JournalTornTail {
        /// Byte offset of the partial record.
        offset: u64,
        /// Bytes that would be discarded.
        bytes: u64,
    },
    /// A leftover temporary file from an interrupted atomic write.
    TemporaryFile {
        /// File length.
        bytes: u64,
    },
}

/// One structured problem found by a scan.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Diagnostic {
    artifact: ArtifactRef,
    kind: DiagnosticKind,
    class: IssueClass,
}

impl Diagnostic {
    /// Builds a diagnostic.
    pub const fn new(artifact: ArtifactRef, kind: DiagnosticKind, class: IssueClass) -> Self {
        Self {
            artifact,
            kind,
            class,
        }
    }

    /// Returns the artifact the problem is about.
    pub const fn artifact(&self) -> &ArtifactRef {
        &self.artifact
    }

    /// Returns the structured description of the problem.
    pub const fn kind(&self) -> DiagnosticKind {
        self.kind
    }

    /// Returns how the problem can be repaired.
    pub const fn class(&self) -> IssueClass {
        self.class
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}: {:?} ({})",
            self.artifact,
            self.kind,
            self.class.as_str()
        )
    }
}

/// Fields of the commit record `<base>.manifest`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ManifestRecord {
    generation: u64,
    sequence: u64,
    bytes_len: u64,
    bytes_crc32: u32,
}

impl ManifestRecord {
    /// Builds a commit record value.
    pub const fn new(generation: u64, sequence: u64, bytes_len: u64, bytes_crc32: u32) -> Self {
        Self {
            generation,
            sequence,
            bytes_len,
            bytes_crc32,
        }
    }

    /// Returns the generation the record names.
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Returns the highest sequence the named generation covers.
    pub const fn sequence(self) -> u64 {
        self.sequence
    }

    /// Returns the byte length the record expects.
    pub const fn bytes_len(self) -> u64 {
        self.bytes_len
    }

    /// Returns the CRC-32 the record expects.
    pub const fn bytes_crc32(self) -> u32 {
        self.bytes_crc32
    }
}

impl From<ManifestFields> for ManifestRecord {
    fn from(fields: ManifestFields) -> Self {
        Self {
            generation: fields.generation,
            sequence: fields.sequence,
            bytes_len: fields.bytes_len,
            bytes_crc32: fields.bytes_crc32,
        }
    }
}

impl From<ManifestRecord> for ManifestFields {
    fn from(record: ManifestRecord) -> Self {
        Self {
            generation: record.generation,
            sequence: record.sequence,
            bytes_len: record.bytes_len,
            bytes_crc32: record.bytes_crc32,
        }
    }
}

/// State of the commit record `<base>.manifest`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ManifestStatus {
    /// The record is present and self-consistent.
    Valid(ManifestRecord),
    /// No commit record exists.
    Missing,
    /// The record exists but cannot be parsed.
    Invalid {
        /// File length.
        bytes: u64,
    },
}

impl ManifestStatus {
    /// Returns the commit record when it is valid.
    pub const fn record(&self) -> Option<ManifestRecord> {
        match self {
            Self::Valid(record) => Some(*record),
            Self::Missing | Self::Invalid { .. } => None,
        }
    }

    /// Returns the generation the record names, when it is valid.
    pub const fn generation(&self) -> Option<u64> {
        match self {
            Self::Valid(record) => Some(record.generation),
            Self::Missing | Self::Invalid { .. } => None,
        }
    }

    /// Returns the highest sequence the record covers, when it is valid.
    pub const fn sequence(&self) -> Option<u64> {
        match self {
            Self::Valid(record) => Some(record.sequence),
            Self::Missing | Self::Invalid { .. } => None,
        }
    }
}

/// How one generation file is framed.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum GenerationLayout {
    /// The file holds one complete snapshot.
    Snapshot,
    /// The file holds one delta link against an older generation.
    Delta,
}

/// How much of one generation the scan could prove.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum GenerationVerdict {
    /// The file decodes on its own.
    Complete,
    /// The file decodes and its delta chain resolves to a complete snapshot.
    Chained,
    /// The file cannot be used.
    Damaged(GenerationFault),
}

/// Status of one checkpoint generation file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GenerationStatus {
    generation: u64,
    bytes: u64,
    crc32: u32,
    layout: Option<GenerationLayout>,
    sequence: Option<u64>,
    delta_links: u64,
    verdict: GenerationVerdict,
}

impl GenerationStatus {
    /// Returns the generation number.
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Returns the file length.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// Returns the CRC-32 of the file bytes.
    pub const fn crc32(self) -> u32 {
        self.crc32
    }

    /// Returns how the file is framed, when it decodes.
    pub const fn layout(self) -> Option<GenerationLayout> {
        self.layout
    }

    /// Returns the sequence the generation covers, when it is usable.
    pub const fn sequence(self) -> Option<u64> {
        self.sequence
    }

    /// Returns how many delta links the chain holds.
    pub const fn delta_links(self) -> u64 {
        self.delta_links
    }

    /// Returns the verdict for this generation.
    pub const fn verdict(self) -> GenerationVerdict {
        self.verdict
    }

    /// Returns whether recovery can start from this generation.
    pub const fn is_usable(self) -> bool {
        matches!(
            self.verdict,
            GenerationVerdict::Complete | GenerationVerdict::Chained
        )
    }

    /// Returns the fault that makes the generation unusable, when damaged.
    pub const fn fault(self) -> Option<GenerationFault> {
        match self.verdict {
            GenerationVerdict::Damaged(fault) => Some(fault),
            GenerationVerdict::Complete | GenerationVerdict::Chained => None,
        }
    }
}

/// How much of one segment or journal file the scan could prove.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LogVerdict {
    /// Every framed record read back cleanly.
    Complete,
    /// The active file ends in a partial record.
    TornTail {
        /// Byte offset of the partial record.
        offset: u64,
        /// Bytes that would be discarded.
        bytes: u64,
    },
    /// The file is damaged before its end.
    Corrupt {
        /// Byte offset of the defect.
        offset: u64,
        /// What is wrong at that offset.
        fault: RecordFault,
    },
    /// The file header is invalid.
    InvalidHeader {
        /// What is wrong with the header.
        fault: HeaderFault,
    },
}

/// Status of one journal segment, or of the single-file journal.
///
/// `index` is `None` for the single-file journal at `<base>`, which has no
/// segment header and always starts at sequence zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LogSegmentStatus {
    index: Option<u64>,
    version: u32,
    start_sequence: u64,
    end_sequence: u64,
    records: u64,
    bytes: u64,
    valid_bytes: u64,
    verdict: LogVerdict,
}

impl LogSegmentStatus {
    /// Returns the segment index, or `None` for the single-file journal.
    pub const fn index(self) -> Option<u64> {
        self.index
    }

    /// Returns the layout version stored in the header.
    pub const fn version(self) -> u32 {
        self.version
    }

    /// Returns the first sequence the file holds.
    pub const fn start_sequence(self) -> u64 {
        self.start_sequence
    }

    /// Returns the sequence after the last committed record.
    pub const fn end_sequence(self) -> u64 {
        self.end_sequence
    }

    /// Returns how many committed records the file holds.
    pub const fn records(self) -> u64 {
        self.records
    }

    /// Returns the file length.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// Returns the offset just past the last committed record.
    pub const fn valid_bytes(self) -> u64 {
        self.valid_bytes
    }

    /// Returns the verdict for this file.
    pub const fn verdict(self) -> LogVerdict {
        self.verdict
    }

    /// Returns whether recovery can replay this file to its end.
    pub const fn is_complete(self) -> bool {
        matches!(self.verdict, LogVerdict::Complete)
    }

    /// Returns whether the file header could not be read.
    pub const fn is_header_invalid(self) -> bool {
        matches!(self.verdict, LogVerdict::InvalidHeader { .. })
    }
}

/// One leftover temporary file from an interrupted atomic write.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemporaryArtifact {
    name: String,
    role: ArtifactRole,
    bytes: u64,
}

impl TemporaryArtifact {
    /// Returns the file name, without its directory.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the base path the temporary file belongs to.
    pub const fn role(&self) -> ArtifactRole {
        self.role
    }

    /// Returns the file length.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// One generation recovery could start from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecoveryCandidate {
    generation: u64,
    sequence: u64,
    layout: GenerationLayout,
    delta_links: u64,
}

impl RecoveryCandidate {
    /// Returns the generation number.
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Returns the sequence the generation covers.
    pub const fn sequence(self) -> u64 {
        self.sequence
    }

    /// Returns how the generation file is framed.
    pub const fn layout(self) -> GenerationLayout {
        self.layout
    }

    /// Returns how many delta links the candidate needs.
    pub const fn delta_links(self) -> u64 {
        self.delta_links
    }
}

/// Where the recoverable prefix ends.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecoverySource {
    /// Nothing is recoverable; the directory holds no committed state.
    Empty,
    /// The newest usable generation, and no replayable journal tail.
    Checkpoint,
    /// The newest usable generation plus a contiguous journal tail.
    JournalTail,
}

/// The newest point a recovery can reach without losing a sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecoveryPoint {
    generation: Option<u64>,
    sequence: u64,
    source: RecoverySource,
}

impl RecoveryPoint {
    /// Builds a recovery point.
    pub const fn new(generation: Option<u64>, sequence: u64, source: RecoverySource) -> Self {
        Self {
            generation,
            sequence,
            source,
        }
    }

    /// Returns the generation the point starts from.
    pub const fn generation(self) -> Option<u64> {
        self.generation
    }

    /// Returns the sequence after the last recoverable record.
    pub const fn sequence(self) -> u64 {
        self.sequence
    }

    /// Returns where the recoverable prefix ends.
    pub const fn source(self) -> RecoverySource {
        self.source
    }
}

/// One contiguous range of sequences that cannot be recovered.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SequenceLoss {
    start: u64,
    end: u64,
}

impl SequenceLoss {
    /// Builds a loss range covering `[start, end)`.
    pub const fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    /// Returns the first lost sequence.
    pub const fn start(self) -> u64 {
        self.start
    }

    /// Returns the sequence after the last lost sequence.
    pub const fn end(self) -> u64 {
        self.end
    }

    /// Returns how many sequences the range holds.
    pub const fn sequences(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Returns whether the range holds no sequence.
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

impl fmt::Display for SequenceLoss {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "[{}..{}) = {} sequences",
            self.start,
            self.end,
            self.sequences()
        )
    }
}

/// Which journal layout the directory holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JournalStatus {
    /// No journal artifact exists.
    Absent,
    /// The directory holds `<base>.j<index>` segments.
    Segmented,
    /// The directory holds one `PWRJ` journal file at `<base>`.
    Single,
}

/// Everything one read-only scan found.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegrityReport {
    manifest: ManifestStatus,
    generations: Vec<GenerationStatus>,
    journal: JournalStatus,
    segments: Vec<LogSegmentStatus>,
    single_journal: Option<LogSegmentStatus>,
    temporaries: Vec<TemporaryArtifact>,
    diagnostics: Vec<Diagnostic>,
    candidates: Vec<RecoveryCandidate>,
    latest: RecoveryPoint,
    losses: Vec<SequenceLoss>,
    usage: BudgetUsage,
}

impl IntegrityReport {
    /// Returns the state of the commit record.
    pub const fn manifest(&self) -> &ManifestStatus {
        &self.manifest
    }

    /// Returns the generations, oldest first.
    pub fn generations(&self) -> &[GenerationStatus] {
        &self.generations
    }

    /// Returns the journal layout the directory holds.
    pub const fn journal_status(&self) -> JournalStatus {
        self.journal
    }

    /// Returns the segments, lowest index first.
    pub fn segments(&self) -> &[LogSegmentStatus] {
        &self.segments
    }

    /// Returns the single-file journal status, when one exists.
    pub const fn single_journal(&self) -> Option<LogSegmentStatus> {
        self.single_journal
    }

    /// Returns the leftover temporary files, sorted by name.
    pub fn temporaries(&self) -> &[TemporaryArtifact] {
        &self.temporaries
    }

    /// Returns the problems found, in a stable order.
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// Returns the generations recovery could start from, newest first.
    pub fn candidates(&self) -> &[RecoveryCandidate] {
        &self.candidates
    }

    /// Returns the newest point a recovery can reach.
    pub const fn latest_recoverable(&self) -> RecoveryPoint {
        self.latest
    }

    /// Returns the sequence ranges that cannot be recovered.
    pub fn losses(&self) -> &[SequenceLoss] {
        &self.losses
    }

    /// Returns how many sequences cannot be recovered.
    pub fn lost_sequences(&self) -> u64 {
        self.losses.iter().map(|loss| loss.sequences()).sum()
    }

    /// Returns what the scan spent against its budget.
    pub const fn usage(&self) -> BudgetUsage {
        self.usage
    }

    /// Returns the first sequence the journal still holds.
    pub fn journal_start(&self) -> u64 {
        match self.journal {
            JournalStatus::Segmented => self
                .segments
                .first()
                .map_or(0, |segment| segment.start_sequence),
            JournalStatus::Single => self
                .single_journal
                .map_or(0, |journal| journal.start_sequence),
            JournalStatus::Absent => 0,
        }
    }

    /// Returns the sequence after the last committed journal record.
    pub fn journal_end(&self) -> u64 {
        match self.journal {
            JournalStatus::Segmented => self
                .segments
                .iter()
                .map(|segment| segment.end_sequence)
                .max()
                .unwrap_or(0),
            JournalStatus::Single => self
                .single_journal
                .map_or(0, |journal| journal.end_sequence),
            JournalStatus::Absent => 0,
        }
    }

    /// Returns one generation by number.
    pub fn generation(&self, generation: u64) -> Option<&GenerationStatus> {
        self.generations
            .iter()
            .find(|status| status.generation == generation)
    }

    /// Returns whether the scan found nothing to repair or to report.
    pub fn is_clean(&self) -> bool {
        self.diagnostics.is_empty()
    }

    /// Returns the diagnostics of one class.
    pub fn issues(&self, class: IssueClass) -> impl Iterator<Item = &Diagnostic> + '_ {
        self.diagnostics
            .iter()
            .filter(move |diagnostic| diagnostic.class == class)
    }

    /// Returns a stable 64-bit digest of every report field.
    ///
    /// The digest covers the same fields as [`Self`]'s equality, so a repair
    /// plan can prove the directory did not change between planning and
    /// applying without storing a second copy of the report.
    pub fn fingerprint(&self) -> u64 {
        hash64(format!("{self:?}").as_bytes())
    }
}

/// Why a scan could not complete.
#[derive(Debug)]
pub enum IntegrityError {
    /// Reading a directory or file failed.
    Io(io::Error),
    /// The base path has no file name component.
    InvalidBase,
    /// The scan would exceed its budget, so it stopped instead.
    Budget {
        /// Which ceiling was exceeded.
        kind: BudgetKind,
        /// What the scan had reached.
        observed: u64,
        /// The configured ceiling.
        max: u64,
    },
}

impl fmt::Display for IntegrityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "integrity scan io error: {error}"),
            Self::InvalidBase => formatter.write_str("integrity scan base path has no file name"),
            Self::Budget {
                kind,
                observed,
                max,
            } => write!(
                formatter,
                "integrity budget exceeded: {kind} reached {observed} of {max}"
            ),
        }
    }
}

impl std::error::Error for IntegrityError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidBase | Self::Budget { .. } => None,
        }
    }
}

impl From<io::Error> for IntegrityError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Accumulates what one scan spends and fails closed past a ceiling.
struct Meter {
    budget: IntegrityBudget,
    files: usize,
    bytes: u64,
    work: u64,
}

impl Meter {
    /// Starts a meter with nothing spent.
    const fn new(budget: IntegrityBudget) -> Self {
        Self {
            budget,
            files: 0,
            bytes: 0,
            work: 0,
        }
    }

    /// Returns what the scan has spent so far.
    const fn usage(&self) -> BudgetUsage {
        BudgetUsage {
            files: self.files,
            bytes: self.bytes,
            repair_ops: 0,
            work: self.work,
        }
    }

    /// Charges one inspected directory entry.
    fn charge_entry(&mut self) -> Result<(), IntegrityError> {
        self.files = self.files.saturating_add(1);
        if self.files > self.budget.max_files {
            return Err(IntegrityError::Budget {
                kind: BudgetKind::Files,
                observed: self.files as u64,
                max: self.budget.max_files as u64,
            });
        }
        Ok(())
    }

    /// Charges bytes about to be read.
    fn charge_bytes(&mut self, bytes: u64) -> Result<(), IntegrityError> {
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes > self.budget.max_bytes {
            return Err(IntegrityError::Budget {
                kind: BudgetKind::Bytes,
                observed: self.bytes,
                max: self.budget.max_bytes,
            });
        }
        Ok(())
    }

    /// Charges decode work units.
    fn charge_work(&mut self, units: u64) -> Result<(), IntegrityError> {
        self.work = self.work.saturating_add(units);
        if self.work > self.budget.max_work {
            return Err(IntegrityError::Budget {
                kind: BudgetKind::Work,
                observed: self.work,
                max: self.budget.max_work,
            });
        }
        Ok(())
    }

    /// Reads one file, charging its length before the read.
    fn read(&mut self, path: &Path) -> Result<Vec<u8>, IntegrityError> {
        let bytes = fs::metadata(path)?.len();
        self.charge_bytes(bytes)?;
        let contents = fs::read(path)?;
        let extra = (contents.len() as u64).saturating_sub(bytes);
        if extra > 0 {
            self.charge_bytes(extra)?;
        }
        Ok(contents)
    }
}

/// One directory entry the scan may care about.
#[derive(Clone)]
struct Entry {
    name: String,
    bytes: u64,
}

/// The artifact kinds one base path names inside one directory.
enum Name {
    Manifest,
    BaseFile,
    Generation(u64),
    Segment(u64),
    Temporary,
}

/// Read-only integrity scanner over one persisted world.
///
/// The scanner inspects the checkpoint artifacts named by
/// [`Self::checkpoint_base`] and the journal artifacts named by
/// [`Self::journal_base`]. Both default to the same base path, which is the
/// layout [`SegmentedWorld`](crate::SegmentedWorld) expects; call
/// [`Self::with_journal_base`] for the split layout.
///
/// The scan assumes no other process is writing. It never takes the journal
/// lock, so an active writer can make it see a half-written frame; run it
/// while the world is closed for a stable answer.
#[derive(Clone, Debug)]
pub struct IntegrityScanner {
    checkpoint_base: PathBuf,
    journal_base: PathBuf,
    budget: IntegrityBudget,
    scene_budget: SceneSegmentBudget,
    physics_budget: PhysicsSegmentBudget,
}

impl IntegrityScanner {
    /// Builds a scanner for one base path shared by both artifact families.
    pub fn new(base: impl Into<PathBuf>) -> Self {
        let base = base.into();
        Self {
            journal_base: base.clone(),
            checkpoint_base: base,
            budget: IntegrityBudget::default_limits(),
            scene_budget: SceneSegmentBudget::DEFAULT,
            physics_budget: PhysicsSegmentBudget::DEFAULT,
        }
    }

    /// Points the journal artifacts at a different base path.
    pub fn with_journal_base(mut self, base: impl Into<PathBuf>) -> Self {
        self.journal_base = base.into();
        self
    }

    /// Replaces the scan budget.
    pub const fn with_budget(mut self, budget: IntegrityBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Replaces the scene-segment budget used to validate generation files.
    pub const fn with_scene_budget(mut self, budget: SceneSegmentBudget) -> Self {
        self.scene_budget = budget;
        self
    }

    /// Replaces the physics-segment budget used to validate generation files.
    pub const fn with_physics_budget(mut self, budget: PhysicsSegmentBudget) -> Self {
        self.physics_budget = budget;
        self
    }

    /// Returns the checkpoint base path.
    pub fn checkpoint_base(&self) -> &Path {
        &self.checkpoint_base
    }

    /// Returns the journal base path.
    pub fn journal_base(&self) -> &Path {
        &self.journal_base
    }

    /// Returns the configured budget.
    pub const fn budget(&self) -> IntegrityBudget {
        self.budget
    }

    /// Scans the artifacts and reports what a recovery would find.
    ///
    /// The scan is read-only, deterministic, and fail closed: any ceiling in
    /// the budget stops the scan with [`IntegrityError::Budget`] instead of
    /// returning a report that missed artifacts.
    pub fn scan(&self) -> Result<IntegrityReport, IntegrityError> {
        let checkpoint_name = base_name(&self.checkpoint_base)?;
        let journal_name = base_name(&self.journal_base)?;
        let checkpoint_dir = parent_directory(&self.checkpoint_base);
        let journal_dir = parent_directory(&self.journal_base);
        let mut meter = Meter::new(self.budget);

        let same_directory = checkpoint_dir == journal_dir;
        let checkpoint_listing = list_directory(&checkpoint_dir, &mut meter)?;
        let journal_listing = if same_directory {
            checkpoint_listing.clone()
        } else {
            list_directory(&journal_dir, &mut meter)?
        };

        let journal =
            scan_journal_artifacts(&journal_listing, &journal_dir, &journal_name, &mut meter)?;
        let checkpoint = scan_checkpoint_artifacts(
            &checkpoint_listing,
            &checkpoint_dir,
            &checkpoint_name,
            &mut meter,
            self.scene_budget,
            self.physics_budget,
        )?;

        let journal_start = journal_start(&journal);
        let journal_end = journal_end(&journal);

        let mut generations = Vec::with_capacity(checkpoint.probes.len());
        for probe in &checkpoint.probes {
            generations.push(classify_generation(&checkpoint.probes, probe));
        }

        let manifest = checkpoint.manifest;
        let mut candidates: Vec<RecoveryCandidate> = generations
            .iter()
            .filter(|status| status.is_usable())
            .filter_map(|status| {
                let sequence = status.sequence?;
                if sequence > journal_end {
                    return None;
                }
                Some(RecoveryCandidate {
                    generation: status.generation,
                    sequence,
                    layout: status.layout?,
                    delta_links: status.delta_links,
                })
            })
            .collect();
        candidates.sort_by_key(|candidate| core::cmp::Reverse(candidate.generation));

        let (latest, losses) = summarize(&journal, manifest, candidates.first().copied());

        let mut temporaries = checkpoint.temporaries;
        temporaries.extend(journal.temporaries.iter().cloned());
        temporaries.sort_by(|left, right| {
            left.name
                .as_str()
                .cmp(right.name.as_str())
                .then(left.role.cmp(&right.role))
        });

        let mut diagnostics = Vec::new();
        for temporary in &temporaries {
            diagnostics.push(Diagnostic::new(
                ArtifactRef::Temporary {
                    name: temporary.name.clone(),
                    role: temporary.role,
                },
                DiagnosticKind::TemporaryFile {
                    bytes: temporary.bytes,
                },
                IssueClass::Safe,
            ));
        }
        diagnostics.extend(diagnose_checkpoint(
            &generations,
            manifest,
            journal_start,
            journal_end,
            &losses,
        ));
        diagnostics.extend(diagnose_journal(&journal, manifest, journal_start));
        diagnostics.sort();

        Ok(IntegrityReport {
            manifest,
            generations,
            journal: journal.status,
            segments: journal.segments,
            single_journal: journal.single,
            temporaries,
            diagnostics,
            candidates,
            latest,
            losses,
            usage: meter.usage(),
        })
    }
}

/// Returns the file name component of a base path.
fn base_name(base: &Path) -> Result<String, IntegrityError> {
    match base.file_name() {
        Some(name) => Ok(name.to_string_lossy().into_owned()),
        None => Err(IntegrityError::InvalidBase),
    }
}

/// Returns the directory holding a base path.
fn parent_directory(base: &Path) -> PathBuf {
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Lists one directory, charging the budget per entry and sorting by name.
fn list_directory(directory: &Path, meter: &mut Meter) -> Result<Vec<Entry>, IntegrityError> {
    let mut entries = Vec::new();
    match fs::read_dir(directory) {
        Ok(reader) => {
            for entry in reader {
                let entry = entry?;
                meter.charge_entry()?;
                entries.push(Entry {
                    name: entry.file_name().to_string_lossy().into_owned(),
                    bytes: entry.metadata().map(|meta| meta.len()).unwrap_or(0),
                });
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(IntegrityError::Io(error)),
    }
    entries.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(entries)
}

/// Classifies one directory entry against one base name.
fn classify_name(name: &str, base: &str) -> Option<Name> {
    if name == base {
        return Some(Name::BaseFile);
    }
    if name == format!("{base}.manifest") {
        return Some(Name::Manifest);
    }
    if let Some(rest) = name.strip_prefix(&format!("{base}.g"))
        && let Some(generation) = parse_decimal(rest)
    {
        return Some(Name::Generation(generation));
    }
    if let Some(rest) = name.strip_prefix(&format!("{base}.j"))
        && let Some(index) = parse_decimal(rest)
    {
        return Some(Name::Segment(index));
    }
    if name.starts_with(&format!(".{base}.")) && name.contains(".tmp-") {
        return Some(Name::Temporary);
    }
    None
}

/// Parses a non-empty run of ASCII digits.
fn parse_decimal(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let mut value = 0_u64;
    for byte in text.bytes() {
        value = value.checked_mul(10)?.checked_add(u64::from(byte - b'0'))?;
    }
    Some(value)
}

/// One decoded generation frame, kept for chain resolution.
enum Frame {
    /// A complete snapshot covering one sequence.
    Snapshot {
        /// Sequence the snapshot covers.
        sequence: u64,
    },
    /// One delta link.
    Delta {
        /// Generation the link applies to.
        base_generation: u64,
        /// Sequence of that generation.
        base_sequence: u64,
        /// Sequence the link produces.
        target_sequence: u64,
    },
}

/// One generation file as read by the scan.
struct Probe {
    generation: u64,
    bytes: u64,
    crc32: u32,
    frame: Option<Frame>,
    fault: Option<GenerationFault>,
}

/// Result of scanning the checkpoint artifacts.
struct CheckpointScan {
    manifest: ManifestStatus,
    probes: Vec<Probe>,
    temporaries: Vec<TemporaryArtifact>,
}

/// Result of scanning the journal artifacts.
struct JournalScan {
    status: JournalStatus,
    segments: Vec<LogSegmentStatus>,
    single: Option<LogSegmentStatus>,
    temporaries: Vec<TemporaryArtifact>,
}

/// Scans the checkpoint artifacts of one directory listing.
fn scan_checkpoint_artifacts(
    listing: &[Entry],
    directory: &Path,
    name: &str,
    meter: &mut Meter,
    scene_budget: SceneSegmentBudget,
    physics_budget: PhysicsSegmentBudget,
) -> Result<CheckpointScan, IntegrityError> {
    let mut manifest_entry = None;
    let mut generation_entries = Vec::new();
    let mut temporaries = Vec::new();
    for entry in listing {
        match classify_name(&entry.name, name) {
            Some(Name::Manifest) => manifest_entry = Some(entry),
            Some(Name::Generation(generation)) => generation_entries.push((generation, entry)),
            Some(Name::Temporary) => temporaries.push(TemporaryArtifact {
                name: entry.name.clone(),
                role: ArtifactRole::Checkpoint,
                bytes: entry.bytes,
            }),
            Some(Name::BaseFile | Name::Segment(_)) | None => {}
        }
    }
    generation_entries.sort_by_key(|(generation, _)| *generation);

    let manifest = match manifest_entry {
        None => ManifestStatus::Missing,
        Some(entry) => {
            let bytes = meter.read(&directory.join(&entry.name))?;
            meter.charge_work(1)?;
            match decode_manifest(&bytes) {
                Some(fields) => ManifestStatus::Valid(ManifestRecord::from(fields)),
                None => ManifestStatus::Invalid { bytes: entry.bytes },
            }
        }
    };

    let mut probes = Vec::with_capacity(generation_entries.len());
    for (generation, entry) in generation_entries {
        let bytes = meter.read(&directory.join(&entry.name))?;
        let crc32 = checksum32(&bytes);
        meter.charge_work(1)?;
        let (frame, fault) = if entry.bytes > MAX_CHECKPOINT_BYTES {
            (
                None,
                Some(GenerationFault::Oversized {
                    bytes: entry.bytes,
                    max: MAX_CHECKPOINT_BYTES,
                }),
            )
        } else {
            match decode_generation_frame(&bytes, scene_budget, physics_budget) {
                Ok(frame) => (Some(frame), None),
                Err(fallback) => (None, Some(GenerationFault::Bytes(fallback))),
            }
        };
        probes.push(Probe {
            generation,
            bytes: entry.bytes,
            crc32,
            frame,
            fault,
        });
    }
    Ok(CheckpointScan {
        manifest,
        probes,
        temporaries,
    })
}

/// Scans the journal artifacts of one directory listing.
fn scan_journal_artifacts(
    listing: &[Entry],
    directory: &Path,
    name: &str,
    meter: &mut Meter,
) -> Result<JournalScan, IntegrityError> {
    let mut segment_entries = Vec::new();
    let mut base_entry = None;
    let mut temporaries = Vec::new();
    for entry in listing {
        match classify_name(&entry.name, name) {
            Some(Name::Segment(index)) => segment_entries.push((index, entry)),
            Some(Name::BaseFile) => base_entry = Some(entry),
            Some(Name::Temporary) => temporaries.push(TemporaryArtifact {
                name: entry.name.clone(),
                role: ArtifactRole::Journal,
                bytes: entry.bytes,
            }),
            Some(Name::Manifest | Name::Generation(_)) | None => {}
        }
    }
    segment_entries.sort_by_key(|(index, _)| *index);
    let last_index = segment_entries.last().map(|(index, _)| *index);

    let mut segments = Vec::with_capacity(segment_entries.len());
    for (index, entry) in segment_entries {
        let bytes = meter.read(&directory.join(&entry.name))?;
        meter.charge_work(1)?;
        segments.push(walk_segment(
            &bytes,
            index,
            Some(index) == last_index,
            meter,
        )?);
    }

    let mut single = None;
    if let Some(entry) = base_entry {
        let bytes = meter.read(&directory.join(&entry.name))?;
        meter.charge_work(1)?;
        if bytes.len() >= JOURNAL_MAGIC.len() && bytes[..JOURNAL_MAGIC.len()] == JOURNAL_MAGIC {
            single = Some(walk_single_journal(&bytes, meter)?);
        }
    }

    let status = if !segments.is_empty() {
        JournalStatus::Segmented
    } else if single.is_some() {
        JournalStatus::Single
    } else {
        JournalStatus::Absent
    };
    Ok(JournalScan {
        status,
        segments,
        single,
        temporaries,
    })
}

/// Decodes one generation file into its frame, independently of the loader.
fn decode_generation_frame(
    bytes: &[u8],
    scene_budget: SceneSegmentBudget,
    physics_budget: PhysicsSegmentBudget,
) -> Result<Frame, CheckpointFallback> {
    if bytes.starts_with(&DELTA_MAGIC) {
        let (delta, consumed) =
            SnapshotDelta::decode_prefix(bytes).map_err(|_| CheckpointFallback::DeltaCorrupt)?;
        let frames = split_tail_frames(&bytes[consumed..]).map_err(physics_fallback)?;
        if let Some(frame) = frames.scene {
            decode_scene_frame_versioned(frame, scene_budget).map_err(scene_fallback)?;
        }
        if let Some(frame) = frames.physics {
            // The physics frame is validated like the loader validates it, so a
            // generation that carries a body runtime is neither reported corrupt
            // for being new nor accepted while its bodies are unbound.
            decode_physics_frame_versioned(frame, physics_budget).map_err(physics_fallback)?;
        }
        if let Some(frame) = frames.prefab {
            // The scanner validates the override segment with the default budget:
            // it is an integrity probe, not the loader, so it has no caller budget
            // to honour and must not report a generation corrupt because the
            // loader would have used a different limit.
            decode_prefab_frame_versioned(frame, PrefabSegmentBudget::DEFAULT)
                .map_err(prefab_fallback)?;
        }
        return Ok(Frame::Delta {
            base_generation: delta.base_generation(),
            base_sequence: delta.base_sequence(),
            target_sequence: delta.target_sequence(),
        });
    }
    let snapshot: Snapshot = decode_archive(bytes, scene_budget, physics_budget)
        .map_err(physics_fallback)?
        .into_parts()
        .0;
    Ok(Frame::Snapshot {
        sequence: snapshot.sequence(),
    })
}

/// Maps a physics-segment decode failure onto the checkpoint fallback vocabulary.
fn physics_fallback(error: PhysicsSegmentError) -> CheckpointFallback {
    match error {
        PhysicsSegmentError::UnsupportedVersion(unsupported) => {
            let _ = unsupported;
            CheckpointFallback::InvalidEncoding
        }
        PhysicsSegmentError::Codec(_) => CheckpointFallback::InvalidEncoding,
        PhysicsSegmentError::Scene(error) => scene_fallback(error),
        PhysicsSegmentError::Prefab(error) => prefab_fallback(error),
        PhysicsSegmentError::SequenceMismatch { .. } => CheckpointFallback::PhysicsSequenceMismatch,
        _ => CheckpointFallback::InvalidPhysicsSegment,
    }
}

/// Maps a prefab-override-segment decode failure onto the fallback vocabulary.
fn prefab_fallback(error: PrefabSegmentError) -> CheckpointFallback {
    match error {
        PrefabSegmentError::Codec(_) => CheckpointFallback::InvalidEncoding,
        PrefabSegmentError::SequenceMismatch { .. } => CheckpointFallback::PrefabSequenceMismatch,
        _ => CheckpointFallback::InvalidPrefabSegment,
    }
}

/// Maps a scene-segment decode failure onto the checkpoint fallback vocabulary.
const fn scene_fallback(error: SceneSegmentError) -> CheckpointFallback {
    match error {
        SceneSegmentError::Codec(_) => CheckpointFallback::InvalidEncoding,
        SceneSegmentError::SequenceMismatch { .. } => CheckpointFallback::SceneSequenceMismatch,
        _ => CheckpointFallback::InvalidSceneSegment,
    }
}

/// Turns one probe into a public generation status.
fn classify_generation(probes: &[Probe], probe: &Probe) -> GenerationStatus {
    let mut status = GenerationStatus {
        generation: probe.generation,
        bytes: probe.bytes,
        crc32: probe.crc32,
        layout: None,
        sequence: None,
        delta_links: 0,
        verdict: GenerationVerdict::Damaged(
            probe
                .fault
                .unwrap_or(GenerationFault::Bytes(CheckpointFallback::InvalidEncoding)),
        ),
    };
    let Some(frame) = probe.frame.as_ref() else {
        return status;
    };
    match frame {
        Frame::Snapshot { sequence } => {
            status.layout = Some(GenerationLayout::Snapshot);
            status.sequence = Some(*sequence);
            status.verdict = GenerationVerdict::Complete;
        }
        Frame::Delta { .. } => {
            status.layout = Some(GenerationLayout::Delta);
            match resolve_chain(probes, probe.generation) {
                Ok((_, target, links)) => {
                    status.sequence = Some(target);
                    status.delta_links = links;
                    status.verdict = GenerationVerdict::Chained;
                }
                Err(fault) => status.verdict = GenerationVerdict::Damaged(fault),
            }
        }
    }
    status
}

/// Follows a delta chain down to the snapshot that anchors it.
///
/// Returns the base sequence, the target sequence, and how many links the
/// chain holds.
fn resolve_chain(probes: &[Probe], generation: u64) -> Result<(u64, u64, u64), GenerationFault> {
    let mut links: Vec<(u64, u64)> = Vec::new();
    let mut current = generation;
    let mut steps = 0_u64;
    loop {
        let probe = probes
            .iter()
            .find(|probe| probe.generation == current)
            .ok_or(GenerationFault::Chain(ChainFault::MissingBase {
                base: current,
            }))?;
        let Some(frame) = probe.frame.as_ref() else {
            return Err(probe
                .fault
                .unwrap_or(GenerationFault::Bytes(CheckpointFallback::InvalidEncoding)));
        };
        match frame {
            Frame::Snapshot { sequence } => {
                let mut walked = *sequence;
                for (base_sequence, target) in links.iter().rev() {
                    if *base_sequence != walked {
                        return Err(GenerationFault::Chain(ChainFault::Inconsistent));
                    }
                    walked = *target;
                }
                return Ok((*sequence, walked, steps));
            }
            Frame::Delta {
                base_generation,
                base_sequence,
                target_sequence,
            } => {
                steps = steps.saturating_add(1);
                if steps > MAX_DELTA_CHAIN {
                    return Err(GenerationFault::Chain(ChainFault::TooLong { links: steps }));
                }
                if *base_generation == 0 || *base_generation >= current {
                    return Err(GenerationFault::Chain(ChainFault::Inconsistent));
                }
                links.push((*base_sequence, *target_sequence));
                current = *base_generation;
            }
        }
    }
}

/// One parsed segment header.
struct SegmentHeader {
    version: u32,
    start_sequence: u64,
}

/// Parses a 32-byte segment header, independently of the journal loader.
fn parse_segment_header(bytes: &[u8], index: u64) -> Result<SegmentHeader, HeaderFault> {
    if (bytes.len() as u64) < SEGMENT_HEADER_LEN {
        return Err(HeaderFault::Truncated);
    }
    if bytes[..4] != SEGMENT_MAGIC {
        return Err(HeaderFault::InvalidMagic);
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != SEGMENT_VERSION_BATCH && version != SEGMENT_VERSION_BASE {
        return Err(HeaderFault::UnsupportedVersion { version });
    }
    let expected = u32::from_le_bytes([
        bytes[SEGMENT_HEADER_CRC_OFFSET],
        bytes[SEGMENT_HEADER_CRC_OFFSET + 1],
        bytes[SEGMENT_HEADER_CRC_OFFSET + 2],
        bytes[SEGMENT_HEADER_CRC_OFFSET + 3],
    ]);
    if checksum32(&bytes[..SEGMENT_HEADER_CRC_OFFSET]) != expected {
        return Err(HeaderFault::ChecksumMismatch);
    }
    let stored = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    if stored != index {
        return Err(HeaderFault::IndexMismatch {
            stored,
            expected: index,
        });
    }
    let start_sequence = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    Ok(SegmentHeader {
        version,
        start_sequence,
    })
}

/// Walks one segment file without touching it.
fn walk_segment(
    bytes: &[u8],
    index: u64,
    is_last: bool,
    meter: &mut Meter,
) -> Result<LogSegmentStatus, IntegrityError> {
    let file_len = bytes.len() as u64;
    let header = match parse_segment_header(bytes, index) {
        Ok(header) => header,
        Err(fault) => {
            return Ok(LogSegmentStatus {
                index: Some(index),
                version: 0,
                start_sequence: 0,
                end_sequence: 0,
                records: 0,
                bytes: file_len,
                valid_bytes: 0,
                verdict: LogVerdict::InvalidHeader { fault },
            });
        }
    };
    let walk = walk_records(
        bytes,
        SEGMENT_HEADER_LEN,
        header.start_sequence,
        WalkMode::Segmented,
        header.version,
        meter,
    )?;
    Ok(LogSegmentStatus {
        index: Some(index),
        version: header.version,
        start_sequence: header.start_sequence,
        end_sequence: header.start_sequence.saturating_add(walk.records),
        records: walk.records,
        bytes: file_len,
        valid_bytes: walk.valid_bytes,
        verdict: verdict_for(walk.defect, file_len, is_last),
    })
}

/// Walks the single-file journal without touching it.
fn walk_single_journal(
    bytes: &[u8],
    meter: &mut Meter,
) -> Result<LogSegmentStatus, IntegrityError> {
    let file_len = bytes.len() as u64;
    if file_len < JOURNAL_HEADER_LEN {
        return Ok(LogSegmentStatus {
            index: None,
            version: 0,
            start_sequence: 0,
            end_sequence: 0,
            records: 0,
            bytes: file_len,
            valid_bytes: 0,
            verdict: LogVerdict::InvalidHeader {
                fault: HeaderFault::Truncated,
            },
        });
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != SEGMENT_VERSION_BATCH {
        return Ok(LogSegmentStatus {
            index: None,
            version,
            start_sequence: 0,
            end_sequence: 0,
            records: 0,
            bytes: file_len,
            valid_bytes: 0,
            verdict: LogVerdict::InvalidHeader {
                fault: HeaderFault::UnsupportedVersion { version },
            },
        });
    }
    let walk = walk_records(
        bytes,
        JOURNAL_HEADER_LEN,
        0,
        WalkMode::Single,
        version,
        meter,
    )?;
    Ok(LogSegmentStatus {
        index: None,
        version,
        start_sequence: 0,
        end_sequence: walk.records,
        records: walk.records,
        bytes: file_len,
        valid_bytes: walk.valid_bytes,
        verdict: verdict_for(walk.defect, file_len, true),
    })
}

/// How the record walk reads batch framing.
#[derive(Clone, Copy, Eq, PartialEq)]
enum WalkMode {
    /// Segment layout: only flagged members wait for a commit frame.
    Segmented,
    /// Single-file layout: every record waits for a commit frame.
    Single,
}

/// One batch run whose commit frame has not been read yet.
struct OpenRun {
    start_sequence: u64,
    members: u64,
    members_start: u64,
}

/// The outcome of walking the framed records of one file.
struct Walk {
    records: u64,
    valid_bytes: u64,
    defect: Option<(u64, RecordFault)>,
}

/// Walks every framed record, reporting the first defect and where it starts.
fn walk_records(
    bytes: &[u8],
    start_offset: u64,
    start_sequence: u64,
    mode: WalkMode,
    version: u32,
    meter: &mut Meter,
) -> Result<Walk, IntegrityError> {
    let file_len = bytes.len() as u64;
    let framed = mode == WalkMode::Single || version >= SEGMENT_VERSION_BATCH;
    let mut offset = start_offset;
    let mut records = 0_u64;
    let mut scanned = 0_u64;
    let mut open: Option<OpenRun> = None;
    let mut defect = None;
    while offset < file_len {
        meter.charge_work(1)?;
        let remaining = file_len.saturating_sub(offset);
        if remaining < RECORD_HEADER_LEN.saturating_add(RECORD_TRAILER_LEN) {
            defect = Some((offset, RecordFault::Truncated));
            break;
        }
        let header_start = offset as usize;
        let length_word = u32::from_le_bytes([
            bytes[header_start],
            bytes[header_start + 1],
            bytes[header_start + 2],
            bytes[header_start + 3],
        ]);
        let payload_len = u64::from(length_word & !BATCH_MEMBER_FLAG);
        if payload_len > MAX_RECORD_PAYLOAD {
            defect = Some((offset, RecordFault::InvalidPayloadLength));
            break;
        }
        let total = RECORD_HEADER_LEN
            .saturating_add(payload_len)
            .saturating_add(RECORD_TRAILER_LEN);
        if total > remaining {
            defect = Some((offset, RecordFault::Truncated));
            break;
        }
        let payload_start = header_start + RECORD_HEADER_LEN as usize;
        let payload_end = payload_start + payload_len as usize;
        let expected = u32::from_le_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]);
        if checksum32(&bytes[header_start..payload_end]) != expected {
            defect = Some((offset, RecordFault::ChecksumMismatch));
            break;
        }
        let sequence = u64::from_le_bytes([
            bytes[header_start + 4],
            bytes[header_start + 5],
            bytes[header_start + 6],
            bytes[header_start + 7],
            bytes[header_start + 8],
            bytes[header_start + 9],
            bytes[header_start + 10],
            bytes[header_start + 11],
        ]);
        let payload = &bytes[payload_start..payload_end];
        let record_start = offset;
        offset = offset.saturating_add(total);
        if sequence == COMMIT_SEQUENCE {
            let Some(run) = open.take() else {
                defect = Some((record_start, RecordFault::CommitWithoutBatch));
                break;
            };
            let Some((count, start, hash)) = decode_commit(payload) else {
                defect = Some((run.members_start, RecordFault::BatchShapeMismatch));
                break;
            };
            let members_end = record_start as usize;
            if start != run.start_sequence
                || count as u64 != run.members
                || checksum32(&bytes[run.members_start as usize..members_end]) != hash
            {
                defect = Some((run.members_start, RecordFault::BatchShapeMismatch));
                break;
            }
            records = records.saturating_add(run.members);
            continue;
        }
        let expected_sequence = start_sequence.saturating_add(scanned);
        if sequence != expected_sequence {
            defect = Some((
                record_start,
                RecordFault::SequenceMismatch {
                    expected: expected_sequence,
                    actual: sequence,
                },
            ));
            break;
        }
        scanned = scanned.saturating_add(1);
        let member = framed && (mode == WalkMode::Single || length_word & BATCH_MEMBER_FLAG != 0);
        if member {
            match open.as_mut() {
                Some(run) => run.members = run.members.saturating_add(1),
                None => {
                    open = Some(OpenRun {
                        start_sequence: sequence,
                        members: 1,
                        members_start: record_start,
                    });
                }
            }
        } else {
            records = records.saturating_add(1);
        }
    }
    if defect.is_none()
        && let Some(run) = open
    {
        defect = Some((run.members_start, RecordFault::UnterminatedBatch));
    }
    Ok(Walk {
        records,
        valid_bytes: match defect {
            Some((cursor, _)) => cursor,
            None => file_len,
        },
        defect,
    })
}

/// Maps a record defect onto a log verdict, honouring the active-file rule.
fn verdict_for(defect: Option<(u64, RecordFault)>, file_len: u64, is_last: bool) -> LogVerdict {
    match defect {
        None => LogVerdict::Complete,
        Some((offset, RecordFault::Truncated)) if is_last => LogVerdict::TornTail {
            offset,
            bytes: file_len.saturating_sub(offset),
        },
        Some((offset, fault)) => LogVerdict::Corrupt { offset, fault },
    }
}

/// Returns the first sequence the journal still holds.
fn journal_start(journal: &JournalScan) -> u64 {
    match journal.status {
        JournalStatus::Segmented => journal
            .segments
            .first()
            .map_or(0, |segment| segment.start_sequence),
        JournalStatus::Single => journal.single.map_or(0, |single| single.start_sequence),
        JournalStatus::Absent => 0,
    }
}

/// Returns the sequence after the last committed journal record.
fn journal_end(journal: &JournalScan) -> u64 {
    match journal.status {
        JournalStatus::Segmented => journal
            .segments
            .iter()
            .map(|segment| segment.end_sequence)
            .max()
            .unwrap_or(0),
        JournalStatus::Single => journal.single.map_or(0, |single| single.end_sequence),
        JournalStatus::Absent => 0,
    }
}

/// Computes the recoverable point and the sequence losses.
/// Returns the generation a promotion would publish, when publishing it cannot
/// hide a sequence the directory already holds.
///
/// A promotion replaces the commit record, so it is only safe when the journal
/// still replays from the promoted generation and the old record does not cover
/// sequences beyond the journal: otherwise the promotion would publish a gap as
/// if the world were intact.
fn promotion_target(
    generations: &[GenerationStatus],
    journal_start: u64,
    manifest_sequence: Option<u64>,
    journal_end: u64,
    losses: &[SequenceLoss],
) -> Option<u64> {
    if let Some(covered) = manifest_sequence
        && covered > journal_end
    {
        // The old record covers sequences the journal lost; publishing a
        // promotion would present that gap as a clean world.
        return None;
    }
    generations
        .iter()
        .filter(|status| status.is_usable())
        .filter_map(|status| {
            let sequence = status.sequence()?;
            if sequence < journal_start {
                // The journal was pruned past the promoted state, so the
                // records between it and the journal floor are gone.
                return None;
            }
            if losses
                .iter()
                .any(|loss| loss.start() < journal_end && loss.end() > sequence)
            {
                return None;
            }
            Some((status.generation(), sequence))
        })
        .max_by(|left, right| left.1.cmp(&right.1).then(left.0.cmp(&right.0)))
        .map(|(generation, _)| generation)
}

/// Classifies a promotion: what it would publish, and whether it is safe.
fn promotion_class(
    generations: &[GenerationStatus],
    journal_start: u64,
    manifest: ManifestStatus,
    journal_end: u64,
    losses: &[SequenceLoss],
) -> (Option<u64>, IssueClass) {
    let target = promotion_target(
        generations,
        journal_start,
        manifest.sequence(),
        journal_end,
        losses,
    );
    if target.is_some() {
        return (target, IssueClass::Safe);
    }
    let usable = generations.iter().any(|status| status.is_usable());
    (
        None,
        if usable {
            // A generation could be promoted, but not without hiding a loss.
            IssueClass::NeedsHuman
        } else {
            IssueClass::Refused
        },
    )
}

/// Diagnoses the checkpoint artifacts against the journal they must cover.
fn diagnose_checkpoint(
    generations: &[GenerationStatus],
    manifest: ManifestStatus,
    journal_start: u64,
    journal_end: u64,
    losses: &[SequenceLoss],
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let (target, class) =
        promotion_class(generations, journal_start, manifest, journal_end, losses);
    match manifest {
        ManifestStatus::Valid(record) => {
            match generations
                .iter()
                .find(|status| status.generation() == record.generation())
            {
                None => diagnostics.push(Diagnostic::new(
                    ArtifactRef::Manifest,
                    DiagnosticKind::ManifestNamesMissingGeneration {
                        generation: record.generation(),
                        repairable_to: target,
                    },
                    class,
                )),
                Some(status) => {
                    if let GenerationVerdict::Damaged(fault) = status.verdict() {
                        diagnostics.push(Diagnostic::new(
                            ArtifactRef::Generation {
                                generation: status.generation(),
                            },
                            DiagnosticKind::CommittedGenerationDamaged { fault },
                            IssueClass::NeedsHuman,
                        ));
                    }
                }
            }
            if record.sequence() > journal_end {
                diagnostics.push(Diagnostic::new(
                    ArtifactRef::Manifest,
                    DiagnosticKind::ManifestAheadOfJournal {
                        covered: record.sequence(),
                        journal_end,
                    },
                    IssueClass::Refused,
                ));
            }
        }
        // Neither a commit record nor a generation: a world that was never
        // written is empty, not damaged.
        ManifestStatus::Missing if generations.is_empty() => {}
        ManifestStatus::Missing => diagnostics.push(Diagnostic::new(
            ArtifactRef::Manifest,
            DiagnosticKind::ManifestMissing {
                repairable_to: target,
            },
            class,
        )),
        ManifestStatus::Invalid { bytes } => diagnostics.push(Diagnostic::new(
            ArtifactRef::Manifest,
            DiagnosticKind::ManifestInvalid {
                bytes,
                repairable_to: target,
            },
            class,
        )),
    }

    // Generations the commit record does not vouch for.
    let authority = match manifest {
        ManifestStatus::Valid(record) => Some(record.generation()),
        ManifestStatus::Missing | ManifestStatus::Invalid { .. } => None,
    };
    for status in generations {
        if authority == Some(status.generation()) {
            continue;
        }
        let artifact = ArtifactRef::Generation {
            generation: status.generation(),
        };
        match status.verdict() {
            GenerationVerdict::Complete | GenerationVerdict::Chained => {
                if authority.is_some() {
                    diagnostics.push(Diagnostic::new(
                        artifact,
                        DiagnosticKind::GenerationUncommitted {
                            generation: status.generation(),
                        },
                        IssueClass::Refused,
                    ));
                }
            }
            GenerationVerdict::Damaged(fault) => {
                let superseded = target.is_some_and(|target| target >= status.generation());
                let kind = if superseded {
                    DiagnosticKind::GenerationSuperseded {
                        generation: status.generation(),
                    }
                } else {
                    DiagnosticKind::GenerationDamaged {
                        generation: status.generation(),
                        fault,
                    }
                };
                let class = if superseded {
                    IssueClass::Safe
                } else {
                    IssueClass::NeedsHuman
                };
                diagnostics.push(Diagnostic::new(artifact, kind, class));
            }
        }
    }
    diagnostics
}

/// Diagnoses the journal layout: per-file damage, then the joins between files.
fn diagnose_journal(
    journal: &JournalScan,
    manifest: ManifestStatus,
    journal_start: u64,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let floor = manifest.sequence().unwrap_or(0);
    let last_index = journal.segments.last().map(|segment| segment.index());

    for segment in &journal.segments {
        let index = segment.index().unwrap_or(0);
        let artifact = ArtifactRef::Segment { index };
        let fresh = || artifact.clone();
        let is_last = Some(segment.index()) == last_index;
        match segment.verdict() {
            LogVerdict::InvalidHeader { .. } => diagnostics.push(Diagnostic::new(
                fresh(),
                DiagnosticKind::SegmentInvalidHeader { index },
                IssueClass::NeedsHuman,
            )),
            LogVerdict::Corrupt { offset, .. } => diagnostics.push(Diagnostic::new(
                fresh(),
                DiagnosticKind::SegmentCorrupt { index, offset },
                IssueClass::NeedsHuman,
            )),
            LogVerdict::TornTail { offset, bytes } => diagnostics.push(Diagnostic::new(
                fresh(),
                DiagnosticKind::SegmentTornTail {
                    index,
                    offset,
                    bytes,
                },
                IssueClass::Safe,
            )),
            LogVerdict::Complete => {
                if segment.records() == 0 && !is_last {
                    diagnostics.push(Diagnostic::new(
                        fresh(),
                        DiagnosticKind::SegmentEmpty { index },
                        IssueClass::NeedsHuman,
                    ));
                }
                if floor > 0 && segment.end_sequence() <= floor && journal.segments.len() > 1 {
                    diagnostics.push(Diagnostic::new(
                        fresh(),
                        DiagnosticKind::SegmentCoveredByCheckpoint { index },
                        IssueClass::Safe,
                    ));
                }
            }
        }
    }

    for pair in journal.segments.windows(2) {
        let (Some(left), Some(right)) = (pair.first(), pair.last()) else {
            continue;
        };
        let (Some(left_index), Some(right_index)) = (left.index(), right.index()) else {
            continue;
        };
        let artifact = ArtifactRef::Segment { index: right_index };
        let expected = left_index.saturating_add(1);
        if right_index != expected {
            diagnostics.push(Diagnostic::new(
                artifact.clone(),
                DiagnosticKind::SegmentIndexGap {
                    expected,
                    actual: right_index,
                },
                IssueClass::NeedsHuman,
            ));
        }
        if right.start_sequence() > left.end_sequence() {
            diagnostics.push(Diagnostic::new(
                artifact.clone(),
                DiagnosticKind::SegmentSequenceGap {
                    previous_index: left_index,
                    previous_end: left.end_sequence(),
                    next_start: right.start_sequence(),
                },
                IssueClass::NeedsHuman,
            ));
        } else if right.start_sequence() < left.end_sequence() {
            diagnostics.push(Diagnostic::new(
                artifact,
                DiagnosticKind::SegmentOverlap {
                    previous_index: left_index,
                    previous_end: left.end_sequence(),
                    next_start: right.start_sequence(),
                },
                IssueClass::NeedsHuman,
            ));
        }
    }

    if floor > 0
        && journal_start > floor
        && let Some(first) = journal.segments.first()
    {
        diagnostics.push(Diagnostic::new(
            ArtifactRef::Segment {
                index: first.index().unwrap_or(0),
            },
            DiagnosticKind::SegmentCoverageGap {
                floor,
                first_retained: journal_start,
            },
            IssueClass::NeedsHuman,
        ));
    }

    if let Some(single) = &journal.single {
        match single.verdict() {
            LogVerdict::InvalidHeader { .. } => diagnostics.push(Diagnostic::new(
                ArtifactRef::Journal,
                DiagnosticKind::JournalHeaderInvalid,
                IssueClass::NeedsHuman,
            )),
            LogVerdict::TornTail { offset, bytes } => diagnostics.push(Diagnostic::new(
                ArtifactRef::Journal,
                DiagnosticKind::JournalTornTail { offset, bytes },
                IssueClass::Safe,
            )),
            LogVerdict::Corrupt { offset, .. } => diagnostics.push(Diagnostic::new(
                ArtifactRef::Journal,
                DiagnosticKind::JournalCorrupt { offset },
                IssueClass::NeedsHuman,
            )),
            LogVerdict::Complete => {}
        }
    }
    diagnostics
}

fn summarize(
    journal: &JournalScan,
    manifest: ManifestStatus,
    candidate: Option<RecoveryCandidate>,
) -> (RecoveryPoint, Vec<SequenceLoss>) {
    let checkpoint_sequence = candidate.map_or(0, |candidate| candidate.sequence);
    let journal_start = journal_start(journal);
    let journal_end = journal_end(journal);

    // Walk the journal once. `cursor` is the first sequence that a replay
    // cannot reach: every jump over it is a hole, and a segment that cannot be
    // read stops the walk.
    let mut cursor = checkpoint_sequence;
    let mut losses = Vec::new();
    if journal_start > cursor {
        losses.push(SequenceLoss::new(cursor, journal_start));
        cursor = journal_start;
    }
    let mut stopped = false;
    match journal.status {
        JournalStatus::Segmented => {
            for segment in &journal.segments {
                if segment.start_sequence() > cursor {
                    losses.push(SequenceLoss::new(cursor, segment.start_sequence()));
                    cursor = segment.start_sequence();
                }
                match segment.verdict() {
                    LogVerdict::Complete => cursor = cursor.max(segment.end_sequence()),
                    LogVerdict::TornTail { .. } => {
                        // The records before the tear were committed; the bytes
                        // after it were not, so nothing is lost here.
                        cursor = cursor.max(segment.end_sequence());
                        stopped = true;
                    }
                    LogVerdict::Corrupt { .. } | LogVerdict::InvalidHeader { .. } => {
                        stopped = true;
                    }
                }
                if stopped {
                    break;
                }
            }
        }
        JournalStatus::Single => {
            if let Some(single) = &journal.single {
                if single.start_sequence() > cursor {
                    losses.push(SequenceLoss::new(cursor, single.start_sequence()));
                    cursor = single.start_sequence();
                }
                match single.verdict() {
                    LogVerdict::Complete | LogVerdict::TornTail { .. } => {
                        cursor = cursor.max(single.end_sequence());
                    }
                    LogVerdict::Corrupt { .. } | LogVerdict::InvalidHeader { .. } => {
                        stopped = true;
                    }
                }
            }
        }
        JournalStatus::Absent => {}
    }
    if stopped && journal_end > cursor {
        // Nothing after an unreadable segment can be replayed.
        losses.push(SequenceLoss::new(cursor, journal_end));
        cursor = journal_end;
    }
    if let Some(covered) = manifest.sequence()
        && covered > cursor
    {
        // The commit record claims sequences the surviving bytes do not hold.
        losses.push(SequenceLoss::new(cursor, covered));
    }
    let losses = merge_losses(losses);
    let reachable = cursor;
    let source = if reachable > checkpoint_sequence {
        RecoverySource::JournalTail
    } else if candidate.is_some() {
        RecoverySource::Checkpoint
    } else {
        RecoverySource::Empty
    };
    let latest = RecoveryPoint::new(
        candidate.map(|candidate| candidate.generation),
        reachable,
        source,
    );
    (latest, losses)
}

fn merge_losses(mut losses: Vec<SequenceLoss>) -> Vec<SequenceLoss> {
    losses.retain(|loss| !loss.is_empty());
    losses.sort();
    let mut merged: Vec<SequenceLoss> = Vec::with_capacity(losses.len());
    for loss in losses {
        match merged.last_mut() {
            Some(tail) if loss.start() <= tail.end() => {
                *tail = SequenceLoss::new(tail.start(), tail.end().max(loss.end()));
            }
            _ => merged.push(loss),
        }
    }
    merged
}
