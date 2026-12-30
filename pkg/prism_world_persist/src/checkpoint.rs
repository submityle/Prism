//! Durable checkpoint generations composed with the append-only journal.
//!
//! A checkpoint is a materialized [`Snapshot`] written as a numbered generation
//! file beside a small manifest. The manifest is the commit point: it records
//! the generation number, the journal sequence the generation covers, the
//! generation's byte length, and the CRC-32 of its bytes, and carries its own
//! CRC-32. Saving never overwrites the previous generation, so a half-written,
//! truncated, or bit-flipped generation is detected by those checks and
//! recovery falls back to the newest complete generation instead of failing the
//! whole world.
//!
//! Recovery reads the newest trusted generation whose covered sequence is at or
//! before the journal end, then replays only journal records at or after that
//! sequence. The recovered state is a pure function of the two files: the
//! generation scan is ordered descending and every decision is derived from
//! bytes, so identical inputs produce byte-identical state.
//!
//! The journal file is deliberately not truncated here. Dropping the journal
//! prefix is a separate compaction concern; this module shortens *recovery
//! work* to the journal tail after the checkpoint.

use alloc::vec::Vec;
use core::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::hash::checksum32;
use crate::{
    decode_snapshot, encode_snapshot, CodecError, FileJournal, JournalError, JournalRecovery,
    Snapshot, Timeline, TimelineError, Transaction, WorldState,
};

const MANIFEST_MAGIC: [u8; 4] = *b"PWCM";
const MANIFEST_VERSION: u32 = 1;
const MANIFEST_LEN: u64 = 40;
/// Bytes of the manifest covered by its trailing CRC-32.
const MANIFEST_COVERED_LEN: usize = 36;
/// Generations retained on disk: the committed one and its rollback predecessor.
const RETAINED_GENERATIONS: u64 = 2;

/// Largest encoded checkpoint generation accepted by [`CheckpointStore`].
///
/// The bound is checked before any byte reaches the disk, so an oversized
/// snapshot is rejected with the previous generations untouched.
pub const MAX_CHECKPOINT_BYTES: u64 = 64 * 1024 * 1024;

/// Largest journal tail replayed by [`CheckpointedWorld::open`] by default.
///
/// Recovery stops before materializing state when the tail exceeds this bound,
/// so a pathological or corrupted journal cannot turn opening into unbounded
/// work. Callers that accept longer tails pass an explicit [`RecoveryBudget`].
pub const MAX_RECOVERY_TAIL_TRANSACTIONS: usize = 1_048_576;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Why recovery could not use the newest checkpoint generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckpointFallback {
    /// The generation named by the manifest was not present on disk.
    MissingSnapshot,
    /// The manifest file was absent, so the generation order was inferred.
    MissingManifest,
    /// The manifest was truncated, mis-framed, or failed its own CRC-32.
    InvalidManifest,
    /// The generation was larger than the configured checkpoint byte budget.
    Oversized,
    /// The generation length disagreed with the manifest.
    LengthMismatch,
    /// The generation checksum disagreed with the manifest or its own frame.
    ChecksumMismatch,
    /// The generation bytes were not one complete snapshot frame.
    InvalidEncoding,
    /// The generation covered a sequence the manifest did not claim.
    SequenceMismatch,
    /// The generation covered a sequence after the journal end.
    AheadOfJournal,
}

/// Details about a checkpoint generation that was skipped during recovery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointRollback {
    reason: CheckpointFallback,
    skipped_generations: u64,
}

impl CheckpointRollback {
    /// Returns why the newest candidate generation was rejected.
    pub const fn reason(self) -> CheckpointFallback {
        self.reason
    }

    /// Returns how many generation numbers were skipped to reach the used one.
    pub const fn skipped_generations(self) -> u64 {
        self.skipped_generations
    }
}

/// A validated checkpoint generation returned by [`CheckpointStore`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedCheckpoint {
    snapshot: Snapshot,
    generation: u64,
    rollback: Option<CheckpointRollback>,
}

impl LoadedCheckpoint {
    /// Returns the materialized state stored in this generation.
    pub const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Returns the generation number this checkpoint was read from.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns details about the skipped newer generation, when there was one.
    pub const fn rollback(&self) -> Option<CheckpointRollback> {
        self.rollback
    }
}

/// Errors from saving or recovering durable checkpoints.
#[derive(Debug)]
pub enum CheckpointError {
    /// The operating system rejected a file operation.
    Io(io::Error),
    /// A checkpoint base path has no usable file name.
    InvalidPath,
    /// The encoded generation exceeds the configured byte budget.
    SnapshotTooLarge {
        /// Encoded generation bytes.
        bytes: u64,
        /// Configured maximum.
        max: u64,
    },
    /// No further generation number can be represented.
    GenerationExhausted,
    /// The snapshot bytes failed the versioned codec.
    Codec(CodecError),
    /// The journal could not be opened or read.
    Journal(JournalError),
    /// Checkpoint artifacts exist but none of them is a complete generation.
    NoValidCheckpoint {
        /// Newest generation number that was attempted.
        generation: u64,
        /// Why that newest candidate was rejected.
        reason: CheckpointFallback,
    },
    /// The journal tail after the checkpoint exceeds the recovery budget.
    TailBudgetExceeded {
        /// Transactions in the tail.
        tail: usize,
        /// Configured maximum.
        max: usize,
    },
    /// Replaying journal records onto the checkpoint state was rejected.
    Replay(TimelineError),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "checkpoint I/O error: {error}"),
            Self::InvalidPath => formatter.write_str("checkpoint path has no usable file name"),
            Self::SnapshotTooLarge { bytes, max } => {
                write!(
                    formatter,
                    "checkpoint generation is {bytes} bytes, over the {max}-byte limit"
                )
            }
            Self::GenerationExhausted => formatter.write_str("checkpoint generation is exhausted"),
            Self::Codec(error) => write!(formatter, "checkpoint codec error: {error:?}"),
            Self::Journal(error) => write!(formatter, "checkpoint journal error: {error}"),
            Self::NoValidCheckpoint { generation, reason } => write!(
                formatter,
                "no valid checkpoint generation at or below {generation}: {reason:?}"
            ),
            Self::TailBudgetExceeded { tail, max } => write!(
                formatter,
                "journal tail of {tail} transactions exceeds the {max}-transaction recovery budget"
            ),
            Self::Replay(error) => write!(formatter, "checkpoint replay error: {error:?}"),
        }
    }
}

impl std::error::Error for CheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Journal(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for CheckpointError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<CodecError> for CheckpointError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

impl From<JournalError> for CheckpointError {
    fn from(error: JournalError) -> Self {
        Self::Journal(error)
    }
}

impl From<TimelineError> for CheckpointError {
    fn from(error: TimelineError) -> Self {
        Self::Replay(error)
    }
}

/// Fail-closed limits applied while recovering a checkpointed world.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecoveryBudget {
    max_tail_transactions: usize,
}

impl RecoveryBudget {
    /// Creates a budget that replays at most `max_tail_transactions` records.
    pub const fn new(max_tail_transactions: usize) -> Self {
        Self {
            max_tail_transactions,
        }
    }

    /// Returns the maximum number of journal records replayed after a checkpoint.
    pub const fn max_tail_transactions(self) -> usize {
        self.max_tail_transactions
    }
}

impl Default for RecoveryBudget {
    fn default() -> Self {
        Self::new(MAX_RECOVERY_TAIL_TRANSACTIONS)
    }
}

/// Writer and reader of rotating checkpoint generations under one base path.
///
/// The base path names a file that is never created itself: generations live at
/// `<base>.g<generation>` and the commit manifest at `<base>.manifest`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointStore {
    base: PathBuf,
    max_bytes: u64,
}

impl CheckpointStore {
    /// Creates a store with the default [`MAX_CHECKPOINT_BYTES`] budget.
    pub fn new(base: impl Into<PathBuf>) -> Self {
        Self {
            base: base.into(),
            max_bytes: MAX_CHECKPOINT_BYTES,
        }
    }

    /// Creates a store that rejects generations above `max_bytes`.
    pub fn with_max_bytes(base: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            base: base.into(),
            max_bytes,
        }
    }

    /// Returns the base path shared by the generations and the manifest.
    pub fn base_path(&self) -> &Path {
        &self.base
    }

    /// Returns the configured generation byte budget.
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Writes `snapshot` as a new generation and commits it through the manifest.
    ///
    /// The generation file is flushed, synced, and renamed before the manifest
    /// is replaced, so an interrupted save leaves the previously committed
    /// generation loadable. Generations older than the retained rollback
    /// window are pruned *before* the new generation is written; a prune
    /// failure therefore rejects the save while the current checkpoint stays
    /// valid. Returns the committed generation number.
    pub fn save(&self, snapshot: &Snapshot) -> Result<u64, CheckpointError> {
        let bytes = encode_snapshot(snapshot)?;
        let length = bytes.len() as u64;
        if length > self.max_bytes {
            return Err(CheckpointError::SnapshotTooLarge {
                bytes: length,
                max: self.max_bytes,
            });
        }
        fs::create_dir_all(self.parent_directory())?;
        let generation = self.next_generation()?;
        self.prune_before(generation)?;
        let manifest = CheckpointManifest {
            generation,
            sequence: snapshot.sequence(),
            snapshot_len: length,
            snapshot_crc32: checksum32(&bytes),
        };
        write_atomic(&self.generation_path(generation), &bytes)?;
        write_atomic(&self.manifest_path(), &manifest.encode())?;
        Ok(generation)
    }

    /// Loads the newest complete generation.
    ///
    /// Returns `Ok(None)` only when no checkpoint artifact exists at all, so a
    /// first run can start from an empty state. When artifacts exist but every
    /// generation is incomplete, returns [`CheckpointError::NoValidCheckpoint`]
    /// instead of silently discarding confirmed state.
    pub fn load(&self) -> Result<Option<LoadedCheckpoint>, CheckpointError> {
        self.load_at_most(u64::MAX)
    }

    /// Loads the newest complete generation covering at most `sequence_limit`.
    ///
    /// Candidates newer than the limit are skipped, which is how recovery
    /// rejects a checkpoint that is ahead of a rolled-back journal.
    pub fn load_at_most(
        &self,
        sequence_limit: u64,
    ) -> Result<Option<LoadedCheckpoint>, CheckpointError> {
        let existing = self.scan_generations()?;
        let manifest_read = self.read_manifest()?;
        let (start, mut reason) = match manifest_read {
            ManifestRead::Valid(manifest) => (manifest.generation, None),
            ManifestRead::Missing if existing.is_empty() => return Ok(None),
            ManifestRead::Missing => (
                existing.last().copied().unwrap_or(0),
                Some(CheckpointFallback::MissingManifest),
            ),
            ManifestRead::Invalid if existing.is_empty() => {
                return Err(CheckpointError::NoValidCheckpoint {
                    generation: 0,
                    reason: CheckpointFallback::InvalidManifest,
                });
            }
            ManifestRead::Invalid => (
                existing.last().copied().unwrap_or(0),
                Some(CheckpointFallback::InvalidManifest),
            ),
        };

        let mut candidates: Vec<u64> = existing
            .iter()
            .copied()
            .filter(|generation| *generation <= start)
            .collect();
        candidates.sort_unstable_by(|left, right| right.cmp(left));
        if let ManifestRead::Valid(manifest) = manifest_read
            && !candidates.contains(&manifest.generation)
        {
            reason = Some(CheckpointFallback::MissingSnapshot);
        }

        for generation in candidates {
            let expected = match manifest_read {
                ManifestRead::Valid(manifest) if manifest.generation == generation => {
                    Some(manifest)
                }
                _ => None,
            };
            match self.read_generation(generation, expected, sequence_limit)? {
                Ok(snapshot) => {
                    let skipped = start.saturating_sub(generation);
                    let rollback = reason.map(|reason| CheckpointRollback {
                        reason,
                        skipped_generations: skipped,
                    });
                    return Ok(Some(LoadedCheckpoint {
                        snapshot,
                        generation,
                        rollback,
                    }));
                }
                Err(failure) => {
                    if reason.is_none() {
                        reason = Some(failure);
                    }
                }
            }
        }

        Err(CheckpointError::NoValidCheckpoint {
            generation: start,
            reason: reason.unwrap_or(CheckpointFallback::MissingManifest),
        })
    }

    /// Returns the generation number the next [`Self::save`] will use.
    fn next_generation(&self) -> Result<u64, CheckpointError> {
        let mut highest = match self.read_manifest()? {
            ManifestRead::Valid(manifest) => manifest.generation,
            ManifestRead::Missing | ManifestRead::Invalid => 0,
        };
        if let Some(newest) = self.scan_generations()?.last() {
            highest = highest.max(*newest);
        }
        highest
            .checked_add(1)
            .ok_or(CheckpointError::GenerationExhausted)
    }

    /// Removes generations outside the retained rollback window.
    fn prune_before(&self, generation: u64) -> Result<(), CheckpointError> {
        for existing in self.scan_generations()? {
            let keep_from = generation.saturating_sub(RETAINED_GENERATIONS - 1);
            if existing >= keep_from {
                continue;
            }
            match fs::remove_file(self.generation_path(existing)) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(CheckpointError::Io(error)),
            }
        }
        Ok(())
    }

    /// Validates one generation against the optional manifest entry.
    fn read_generation(
        &self,
        generation: u64,
        expected: Option<CheckpointManifest>,
        sequence_limit: u64,
    ) -> Result<Result<Snapshot, CheckpointFallback>, CheckpointError> {
        let path = self.generation_path(generation);
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(Err(CheckpointFallback::MissingSnapshot));
            }
            Err(error) => return Err(CheckpointError::Io(error)),
        };
        if metadata.len() > self.max_bytes {
            return Ok(Err(CheckpointFallback::Oversized));
        }
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(Err(CheckpointFallback::MissingSnapshot));
            }
            Err(error) => return Err(CheckpointError::Io(error)),
        };
        if let Some(manifest) = expected {
            if bytes.len() as u64 != manifest.snapshot_len {
                return Ok(Err(CheckpointFallback::LengthMismatch));
            }
            if checksum32(&bytes) != manifest.snapshot_crc32 {
                return Ok(Err(CheckpointFallback::ChecksumMismatch));
            }
        }
        let snapshot = match decode_snapshot(&bytes) {
            Ok(snapshot) => snapshot,
            Err(_) => return Ok(Err(CheckpointFallback::InvalidEncoding)),
        };
        if let Some(manifest) = expected
            && snapshot.sequence() != manifest.sequence
        {
            return Ok(Err(CheckpointFallback::SequenceMismatch));
        }
        if snapshot.sequence() > sequence_limit {
            return Ok(Err(CheckpointFallback::AheadOfJournal));
        }
        Ok(Ok(snapshot))
    }

    /// Reads and validates the commit manifest.
    fn read_manifest(&self) -> Result<ManifestRead, CheckpointError> {
        let bytes = match fs::read(self.manifest_path()) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(ManifestRead::Missing),
            Err(error) => return Err(CheckpointError::Io(error)),
        };
        Ok(match CheckpointManifest::decode(&bytes) {
            Some(manifest) => ManifestRead::Valid(manifest),
            None => ManifestRead::Invalid,
        })
    }

    /// Lists existing generation numbers in ascending order.
    ///
    /// Only names of the exact shape `<base>.g<digits>` are accepted, so
    /// temporary files from an interrupted save are never treated as
    /// generations.
    fn scan_generations(&self) -> Result<Vec<u64>, CheckpointError> {
        let parent = self
            .base
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let prefix = self.generation_prefix()?;
        let mut generations = Vec::new();
        let entries = match fs::read_dir(parent) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(generations),
            Err(error) => return Err(CheckpointError::Io(error)),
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
            if let Ok(generation) = digits.parse::<u64>() {
                generations.push(generation);
            }
        }
        generations.sort_unstable();
        Ok(generations)
    }

    /// Returns the `<base>.g` stem shared by every generation file name.
    fn generation_prefix(&self) -> Result<String, CheckpointError> {
        let name = self.base.file_name().ok_or(CheckpointError::InvalidPath)?;
        Ok(std::format!("{}.g", name.to_string_lossy()))
    }

    /// Returns the file path of one generation.
    fn generation_path(&self, generation: u64) -> PathBuf {
        let name = self
            .base
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.parent_directory()
            .join(std::format!("{name}.g{generation}"))
    }

    /// Returns the manifest file path.
    fn manifest_path(&self) -> PathBuf {
        let name = self
            .base
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.parent_directory()
            .join(std::format!("{name}.manifest"))
    }

    fn parent_directory(&self) -> &Path {
        self.base
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    }
}

/// A recovered world: one checkpoint generation plus the journal tail after it.
///
/// Appends go through this type so the materialized state stays in step with
/// the journal; [`Self::checkpoint`] then commits that state as a new
/// generation. Recovery never state-resets silently: an unreadable checkpoint
/// that exists on disk is reported as an error, not as an empty world.
pub struct CheckpointedWorld {
    store: CheckpointStore,
    journal: FileJournal,
    state: WorldState,
    report: CheckpointReport,
}

impl CheckpointedWorld {
    /// Opens `journal` and recovers it on top of the newest usable checkpoint.
    pub fn open(
        checkpoint_base: impl AsRef<Path>,
        journal_path: impl AsRef<Path>,
    ) -> Result<Self, CheckpointError> {
        Self::open_with_budget(checkpoint_base, journal_path, RecoveryBudget::default())
    }

    /// Opens and recovers with an explicit replay budget.
    ///
    /// The budget is enforced before any state is materialized. Both the
    /// checkpoint load and the budget rejection are read-only, so a rejected
    /// recovery leaves the checkpoint and journal bytes unchanged.
    pub fn open_with_budget(
        checkpoint_base: impl AsRef<Path>,
        journal_path: impl AsRef<Path>,
        budget: RecoveryBudget,
    ) -> Result<Self, CheckpointError> {
        let store = CheckpointStore::new(checkpoint_base.as_ref().to_path_buf());
        let journal = FileJournal::open(journal_path)?;
        let journal_end = journal.cursor().next_sequence();
        let loaded = store.load_at_most(journal_end)?;
        let (snapshot, generation, rollback) = match loaded {
            Some(loaded) => {
                let generation = loaded.generation();
                let rollback = loaded.rollback();
                (loaded.snapshot().clone(), Some(generation), rollback)
            }
            None => (Snapshot::new(0, WorldState::new()), None, None),
        };
        let base_sequence = snapshot.sequence();
        let tail = journal
            .log()
            .as_slice()
            .iter()
            .filter(|transaction| transaction.sequence() >= base_sequence)
            .count();
        if tail > budget.max_tail_transactions {
            return Err(CheckpointError::TailBudgetExceeded {
                tail,
                max: budget.max_tail_transactions,
            });
        }
        let state = Timeline::replay(&snapshot, journal.log())?;
        let report = CheckpointReport {
            base_generation: generation,
            base_sequence,
            replayed_transactions: tail,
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
    pub fn append(&mut self, transaction: Transaction) -> Result<(), CheckpointError> {
        let applied = self.journal.log().len();
        self.journal.append(transaction)?;
        self.apply_from(applied);
        Ok(())
    }

    /// Appends a crash-atomic batch to the journal and the materialized state.
    pub fn append_batch(&mut self, transactions: &[Transaction]) -> Result<(), CheckpointError> {
        let applied = self.journal.log().len();
        self.journal.append_batch(transactions)?;
        self.apply_from(applied);
        Ok(())
    }

    /// Commits the current state as a new checkpoint generation.
    ///
    /// Returns the committed generation number. The journal is left untouched:
    /// only subsequent appends are "incremental" from the checkpoint's view.
    pub fn checkpoint(&self) -> Result<u64, CheckpointError> {
        let snapshot = Snapshot::new(self.journal.cursor().next_sequence(), self.state.clone());
        self.store.save(&snapshot)
    }

    /// Returns the materialized state covering every journal record.
    pub const fn state(&self) -> &WorldState {
        &self.state
    }

    /// Returns the journal this world appends to.
    pub const fn journal(&self) -> &FileJournal {
        &self.journal
    }

    /// Returns the checkpoint store used by [`Self::checkpoint`].
    pub const fn store(&self) -> &CheckpointStore {
        &self.store
    }

    /// Returns details about the recovery that produced this world.
    pub const fn report(&self) -> &CheckpointReport {
        &self.report
    }

    /// Applies journal records appended after `applied` to the state.
    fn apply_from(&mut self, applied: usize) {
        let slice = self.journal.log().as_slice();
        for transaction in &slice[applied.min(slice.len())..] {
            self.state
                .apply_delta(transaction.object(), transaction.delta());
        }
    }
}

/// What recovery did when opening a checkpointed world.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointReport {
    base_generation: Option<u64>,
    base_sequence: u64,
    replayed_transactions: usize,
    rollback: Option<CheckpointRollback>,
    journal_recovery: Option<JournalRecovery>,
}

impl CheckpointReport {
    /// Returns the generation recovery started from, or `None` without one.
    pub const fn base_generation(&self) -> Option<u64> {
        self.base_generation
    }

    /// Returns the first journal sequence not covered by the checkpoint.
    pub const fn base_sequence(&self) -> u64 {
        self.base_sequence
    }

    /// Returns how many journal records were replayed onto the checkpoint.
    pub const fn replayed_transactions(&self) -> usize {
        self.replayed_transactions
    }

    /// Returns the skipped-generation details, when recovery had to fall back.
    pub const fn rollback(&self) -> Option<CheckpointRollback> {
        self.rollback
    }

    /// Returns the journal tail repair performed while opening, if any.
    pub const fn journal_recovery(&self) -> Option<JournalRecovery> {
        self.journal_recovery
    }
}

/// Fixed-layout commit record that names the trusted generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CheckpointManifest {
    generation: u64,
    sequence: u64,
    snapshot_len: u64,
    snapshot_crc32: u32,
}

impl CheckpointManifest {
    /// Serializes the manifest with a CRC-32 over its first 36 bytes.
    fn encode(self) -> [u8; MANIFEST_LEN as usize] {
        let mut bytes = [0_u8; MANIFEST_LEN as usize];
        bytes[..4].copy_from_slice(&MANIFEST_MAGIC);
        bytes[4..8].copy_from_slice(&MANIFEST_VERSION.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.generation.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.sequence.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.snapshot_len.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.snapshot_crc32.to_le_bytes());
        let checksum = checksum32(&bytes[..MANIFEST_COVERED_LEN]);
        bytes[MANIFEST_COVERED_LEN..].copy_from_slice(&checksum.to_le_bytes());
        bytes
    }

    /// Parses a manifest, rejecting any length, magic, version, or CRC mismatch.
    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() as u64 != MANIFEST_LEN || bytes[..4] != MANIFEST_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        if version != MANIFEST_VERSION {
            return None;
        }
        let expected = u32::from_le_bytes(bytes[MANIFEST_COVERED_LEN..].try_into().ok()?);
        if checksum32(&bytes[..MANIFEST_COVERED_LEN]) != expected {
            return None;
        }
        Some(Self {
            generation: u64::from_le_bytes(bytes[8..16].try_into().ok()?),
            sequence: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
            snapshot_len: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
            snapshot_crc32: u32::from_le_bytes(bytes[32..36].try_into().ok()?),
        })
    }
}

/// Outcome of reading the manifest file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ManifestRead {
    Valid(CheckpointManifest),
    Missing,
    Invalid,
}

/// Writes `bytes` through a synced sibling temporary file and an atomic rename.
fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let temporary = temporary_path(path)?;
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;
        sync_directory(parent_directory(path))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn temporary_path(path: &Path) -> io::Result<PathBuf> {
    let name = path.file_name().ok_or_else(|| {
        io::Error::new(
            ErrorKind::InvalidInput,
            "temporary path target has no file name",
        )
    })?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(parent_directory(path).join(std::format!(
        ".{}.tmp-{}-{}",
        name.to_string_lossy(),
        std::process::id(),
        counter
    )))
}

fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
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
#[path = "../text/unit/checkpoint_tests.rs"]
mod checkpoint_tests;
