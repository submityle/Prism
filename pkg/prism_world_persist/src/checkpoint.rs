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
//!
//! A generation may also carry a [`SceneResidencySnapshot`] after the snapshot
//! frame: the resident sectors, scene trees, entity mappings, and variant
//! values that must survive a restart. Both halves share one sequence, one
//! manifest byte length, and one CRC-32, so a scene segment can never be
//! accepted without the snapshot it belongs to, and a generation with no
//! segment is still a valid pre-scene checkpoint that reads as "no scene".

use alloc::vec::Vec;
use core::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::format::{FormatError, FormatTag, FormatVersion};
use crate::hash::checksum32;
use crate::migration::{
    ArchiveShape, ArchiveState, ArchiveVersions, CommittedArchive, MigrationBudget, MigrationError,
    MigrationLimit, MigrationOutcome, MigrationPlan, MigrationRegistry,
};
use crate::physics::{
    PhysicsResidencySnapshot, PhysicsSegmentBudget, PhysicsSegmentError, RestoredPhysicsResidency,
};
use crate::physics_codec::{
    decode_archive_complete, decode_physics_frame_versioned, encode_physics_frame,
    split_tail_frames,
};
use crate::prefab::{PrefabOverrideSet, PrefabSegmentBudget, PrefabSegmentError};
use crate::prefab_codec::{decode_prefab_frame_versioned, encode_prefab_frame};
use crate::scene::{
    RestoredSceneResidency, SceneGenerationExpectation, SceneResidencySnapshot, SceneSegmentBudget,
    SceneSegmentError, SceneTemplatePresence,
};
use crate::scene_codec::{decode_scene_frame_versioned, encode_scene_frame};
use crate::snapshot_delta::{SnapshotDelta, SnapshotDeltaError, DELTA_MAGIC};
use crate::{
    encode_snapshot, CodecError, DeltaBudget, FileJournal, JournalError, JournalRecovery, Snapshot,
    Timeline, TimelineError, Transaction, WorldState,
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
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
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
    /// The scene segment after the snapshot frame failed its own validation.
    InvalidSceneSegment,
    /// The scene segment covered a sequence the snapshot frame did not claim.
    SceneSequenceMismatch,
    /// A generation in the delta chain was damaged or inconsistent.
    DeltaCorrupt,
    /// The physics segment after the snapshot and scene frames failed its own
    /// validation, or was not bound to the scene's entity mapping.
    InvalidPhysicsSegment,
    /// The physics segment covered a sequence the snapshot frame did not claim.
    PhysicsSequenceMismatch,
    /// The prefab-override segment after the snapshot, scene, and physics frames
    /// failed its own validation, or was not bound to the scene's entity
    /// mapping.
    InvalidPrefabSegment,
    /// The prefab-override segment covered a sequence the snapshot frame did not
    /// claim.
    PrefabSequenceMismatch,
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
    snapshot_version: FormatVersion,
    scene: Option<SceneResidencySnapshot>,
    scene_version: Option<FormatVersion>,
    physics: Option<PhysicsResidencySnapshot>,
    physics_version: Option<FormatVersion>,
    prefab: Option<PrefabOverrideSet>,
    prefab_version: Option<FormatVersion>,
    generation: u64,
    rollback: Option<CheckpointRollback>,
}

impl LoadedCheckpoint {
    /// Returns the materialized state stored in this generation.
    pub const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Returns the scene segment stored beside the snapshot, when present.
    ///
    /// `None` means the generation predates scene segments or was committed
    /// without one; it is a valid legacy checkpoint, not a failure.
    pub const fn scene(&self) -> Option<&SceneResidencySnapshot> {
        self.scene.as_ref()
    }

    /// Returns the format version of the snapshot frame.
    ///
    /// A generation written before explicit format versions reports
    /// [`FormatVersion::FIRST`]; a generation this build wrote reports the
    /// current version. The value is the one the frame declared, so a caller can
    /// decide whether the archive needs a migration without re-reading the file.
    pub const fn snapshot_version(&self) -> FormatVersion {
        self.snapshot_version
    }

    /// Returns the format version of the scene segment, when present.
    pub const fn scene_version(&self) -> Option<FormatVersion> {
        self.scene_version
    }

    /// Returns the physics segment stored beside the snapshot, when present.
    ///
    /// `None` means the generation predates physics segments or was committed
    /// without one; it is a valid checkpoint whose bodies restart from their
    /// authored pose, not a failure.
    pub const fn physics(&self) -> Option<&PhysicsResidencySnapshot> {
        self.physics.as_ref()
    }

    /// Returns the format version of the physics segment, when present.
    pub const fn physics_version(&self) -> Option<FormatVersion> {
        self.physics_version
    }

    /// Returns the prefab-override segment stored beside the snapshot, when
    /// present.
    ///
    /// `None` means the generation predates override segments or was committed
    /// without one; it is a valid checkpoint whose instances restart from their
    /// template defaults, not a failure.
    pub const fn prefab(&self) -> Option<&PrefabOverrideSet> {
        self.prefab.as_ref()
    }

    /// Returns the format version of the prefab-override segment, when present.
    pub const fn prefab_version(&self) -> Option<FormatVersion> {
        self.prefab_version
    }

    /// Returns the versions of both halves of this generation.
    pub const fn versions(&self) -> ArchiveVersions {
        ArchiveVersions::new(self.snapshot_version, self.scene_version)
    }

    /// Returns the generation number this checkpoint was read from.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns details about the skipped newer generation, when there was one.
    pub const fn rollback(&self) -> Option<CheckpointRollback> {
        self.rollback
    }

    /// Consumes the checkpoint and returns the snapshot and its scene segment.
    pub fn into_parts(self) -> (Snapshot, Option<SceneResidencySnapshot>) {
        (self.snapshot, self.scene)
    }

    /// Consumes the checkpoint and returns all three parts.
    pub fn into_all(
        self,
    ) -> (
        Snapshot,
        Option<SceneResidencySnapshot>,
        Option<PhysicsResidencySnapshot>,
    ) {
        (self.snapshot, self.scene, self.physics)
    }

    /// Consumes the checkpoint and returns all four parts.
    ///
    /// [`Self::into_all`] keeps the three-part shape its callers rely on; this
    /// method is the one that also yields the override segment.
    pub fn into_complete(
        self,
    ) -> (
        Snapshot,
        Option<SceneResidencySnapshot>,
        Option<PhysicsResidencySnapshot>,
        Option<PrefabOverrideSet>,
    ) {
        (self.snapshot, self.scene, self.physics, self.prefab)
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
    /// The scene segment could not be encoded, validated, or restored.
    Scene(SceneSegmentError),
    /// The physics segment could not be encoded, validated, or bound to the scene.
    Physics(PhysicsSegmentError),
    /// The prefab-override segment could not be encoded, validated, or bound to
    /// the scene.
    Prefab(PrefabSegmentError),
    /// An incremental generation or its chain was rejected.
    Delta(SnapshotDeltaError),
    /// A generation file declares a format version this build cannot read.
    ///
    /// This is never downgraded to a fallback: a checkpoint written by a newer
    /// Prism build is refused outright instead of being replaced by an older
    /// generation that happens to be readable.
    Format(FormatError),
    /// A format migration was refused or failed before anything was written.
    Migration(MigrationError),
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
            Self::Scene(error) => write!(formatter, "checkpoint scene error: {error}"),
            Self::Physics(error) => write!(formatter, "checkpoint physics error: {error}"),
            Self::Prefab(error) => write!(formatter, "checkpoint prefab error: {error}"),
            Self::Delta(error) => write!(formatter, "checkpoint delta error: {error}"),
            Self::Format(error) => write!(formatter, "checkpoint format error: {error}"),
            Self::Migration(error) => write!(formatter, "checkpoint migration error: {error}"),
        }
    }
}

impl std::error::Error for CheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Journal(error) => Some(error),
            Self::Physics(error) => Some(error),
            Self::Prefab(error) => Some(error),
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

impl From<SceneSegmentError> for CheckpointError {
    fn from(error: SceneSegmentError) -> Self {
        Self::Scene(error)
    }
}

impl From<PhysicsSegmentError> for CheckpointError {
    fn from(error: PhysicsSegmentError) -> Self {
        Self::Physics(error)
    }
}

impl From<PrefabSegmentError> for CheckpointError {
    fn from(error: PrefabSegmentError) -> Self {
        Self::Prefab(error)
    }
}

impl From<SnapshotDeltaError> for CheckpointError {
    fn from(error: SnapshotDeltaError) -> Self {
        Self::Delta(error)
    }
}

impl From<FormatError> for CheckpointError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<MigrationError> for CheckpointError {
    fn from(error: MigrationError) -> Self {
        Self::Migration(error)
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
    scene_budget: SceneSegmentBudget,
    physics_budget: PhysicsSegmentBudget,
    prefab_budget: PrefabSegmentBudget,
    delta_budget: DeltaBudget,
}

impl CheckpointStore {
    /// Creates a store with the default [`MAX_CHECKPOINT_BYTES`] budget.
    pub fn new(base: impl Into<PathBuf>) -> Self {
        Self {
            base: base.into(),
            max_bytes: MAX_CHECKPOINT_BYTES,
            scene_budget: SceneSegmentBudget::DEFAULT,
            physics_budget: PhysicsSegmentBudget::DEFAULT,
            prefab_budget: PrefabSegmentBudget::DEFAULT,
            delta_budget: DeltaBudget::default_limits(),
        }
    }

    /// Creates a store that rejects generations above `max_bytes`.
    pub fn with_max_bytes(base: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            base: base.into(),
            max_bytes,
            scene_budget: SceneSegmentBudget::DEFAULT,
            physics_budget: PhysicsSegmentBudget::DEFAULT,
            prefab_budget: PrefabSegmentBudget::DEFAULT,
            delta_budget: DeltaBudget::default_limits(),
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

    /// Returns the scene-segment budget applied to saves and loads.
    pub const fn scene_budget(&self) -> SceneSegmentBudget {
        self.scene_budget
    }

    /// Returns a store with a different scene-segment budget.
    pub fn with_scene_budget(mut self, budget: SceneSegmentBudget) -> Self {
        self.scene_budget = budget;
        self
    }

    /// Returns the physics-segment budget applied to saves and loads.
    pub const fn physics_budget(&self) -> PhysicsSegmentBudget {
        self.physics_budget
    }

    /// Returns a store with a different physics-segment budget.
    pub const fn with_physics_budget(mut self, budget: PhysicsSegmentBudget) -> Self {
        self.physics_budget = budget;
        self
    }

    /// Returns the prefab-override-segment budget applied to saves and loads.
    pub const fn prefab_budget(&self) -> PrefabSegmentBudget {
        self.prefab_budget
    }

    /// Returns a store with a different prefab-override-segment budget.
    pub const fn with_prefab_budget(mut self, budget: PrefabSegmentBudget) -> Self {
        self.prefab_budget = budget;
        self
    }

    /// Returns the incremental-encoding budget applied to saves and loads.
    pub const fn delta_budget(&self) -> DeltaBudget {
        self.delta_budget
    }

    /// Returns a store with a different incremental-encoding budget.
    pub const fn with_delta_budget(mut self, budget: DeltaBudget) -> Self {
        self.delta_budget = budget;
        self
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
        self.commit(snapshot, None, None, None)
    }

    /// Writes `snapshot` plus `scene` as one generation and commits it.
    ///
    /// The snapshot frame and the scene segment share one sequence, one
    /// manifest length, and one CRC-32, so recovery accepts both or neither.
    /// The sequence agreement and both budgets are checked before the
    /// directory is created, so a rejected save performs no I/O at all and
    /// leaves the checkpoint directory untouched.
    pub fn save_with_scene(
        &self,
        snapshot: &Snapshot,
        scene: &SceneResidencySnapshot,
    ) -> Result<u64, CheckpointError> {
        self.commit(snapshot, Some(scene), None, None)
    }

    /// Writes `snapshot` plus the residency segments it belongs to.
    ///
    /// Passing a physics segment requires a scene segment: a body's identity is
    /// only provable against the scene's entity mapping, so a generation that
    /// carries bodies without a mapping is refused before anything is written
    /// with [`PhysicsSegmentError::SceneRequired`]. Every segment must share the
    /// snapshot's sequence, and all three budgets plus the physics identity
    /// cross-check run before the checkpoint directory is created, so a
    /// rejected save performs no I/O at all.
    pub fn save_complete(
        &self,
        snapshot: &Snapshot,
        scene: Option<&SceneResidencySnapshot>,
        physics: Option<&PhysicsResidencySnapshot>,
    ) -> Result<u64, CheckpointError> {
        self.commit(snapshot, scene, physics, None)
    }

    /// Writes `snapshot`, the residency segments it belongs to, and the authored
    /// prefab overrides.
    ///
    /// Passing a prefab-override segment requires a scene segment: an
    /// override's identity is only provable against the scene's entity mapping,
    /// so a generation that carries overrides without a mapping is refused
    /// before anything is written with
    /// [`PrefabSegmentError::SceneRequired`]. Every segment must share the
    /// snapshot's sequence, the override's instances must be ones the scene
    /// maps, and all four budgets run before the checkpoint directory is
    /// created, so a rejected save performs no I/O at all and leaves the
    /// directory untouched.
    pub fn save_complete_with_prefab(
        &self,
        snapshot: &Snapshot,
        scene: Option<&SceneResidencySnapshot>,
        physics: Option<&PhysicsResidencySnapshot>,
        prefab: Option<&PrefabOverrideSet>,
    ) -> Result<u64, CheckpointError> {
        self.commit(snapshot, scene, physics, prefab)
    }

    /// Encodes, validates, and commits one generation.
    ///
    /// The generation is incremental when the previously committed generation
    /// can still be reconstructed and its chain has room for one more link;
    /// otherwise it is a complete snapshot, which is also what a first save and
    /// every `max_chain` overflow produces. Every budget is checked before the
    /// checkpoint directory is touched, and pruning runs before the write with a
    /// keep set that includes everything the new file depends on, so a rejected
    /// save leaves the committed checkpoint and its chain exactly as they were.
    fn commit(
        &self,
        snapshot: &Snapshot,
        scene: Option<&SceneResidencySnapshot>,
        physics: Option<&PhysicsResidencySnapshot>,
        prefab: Option<&PrefabOverrideSet>,
    ) -> Result<u64, CheckpointError> {
        // The complete encoding is only built when this generation needs it: an
        // incremental generation never materializes the whole world, which is the
        // point of the write-amplification change.
        let existing = self.scan_generations()?;
        let committed = match self.read_manifest()? {
            ManifestRead::Valid(manifest) if existing.contains(&manifest.generation) => {
                Some(manifest)
            }
            _ => None,
        };
        let generation = self.next_generation()?;
        let previous = committed.map(|manifest| manifest.generation);
        let (bytes, keep) =
            match self.incremental_plan(generation, committed, snapshot, scene, physics, prefab)? {
                Some(plan) => plan.into_parts(),
                None => (
                    self.encode_generation(snapshot, scene, physics, prefab)?,
                    self.full_keep(generation, previous),
                ),
            };
        fs::create_dir_all(self.parent_directory())?;
        self.prune_keep(&keep)?;
        let manifest = CheckpointManifest {
            generation,
            sequence: snapshot.sequence(),
            bytes_len: bytes.len() as u64,
            bytes_crc32: checksum32(&bytes),
        };
        write_atomic(&self.generation_path(generation), &bytes)?;
        write_atomic(&self.manifest_path(), &manifest.encode())?;
        Ok(generation)
    }

    /// Encodes one complete generation: the snapshot frame plus its segments.
    ///
    /// The frame order is snapshot, scene, physics, prefab. Every segment must
    /// share the snapshot sequence, the physics bodies and the override
    /// instances must be bound by the scene's entity mapping, and the whole file
    /// must fit the generation byte budget, so an unacceptable generation is
    /// refused before anything is written.
    fn encode_generation(
        &self,
        snapshot: &Snapshot,
        scene: Option<&SceneResidencySnapshot>,
        physics: Option<&PhysicsResidencySnapshot>,
        prefab: Option<&PrefabOverrideSet>,
    ) -> Result<Vec<u8>, CheckpointError> {
        let mut bytes = encode_snapshot(snapshot)?;
        if let Some(scene) = scene {
            if scene.sequence() != snapshot.sequence() {
                return Err(CheckpointError::Scene(
                    SceneSegmentError::SequenceMismatch {
                        scene: scene.sequence(),
                        checkpoint: snapshot.sequence(),
                    },
                ));
            }
            bytes.extend_from_slice(&encode_scene_frame(scene, self.scene_budget)?);
        }
        if let Some(physics) = physics {
            // A physics segment is only meaningful next to the mapping that gives
            // its body keys meaning, so the pair is required before a byte is built.
            let Some(scene) = scene else {
                return Err(CheckpointError::Physics(PhysicsSegmentError::SceneRequired));
            };
            if physics.sequence() != snapshot.sequence() {
                return Err(CheckpointError::Physics(
                    PhysicsSegmentError::SequenceMismatch {
                        physics: physics.sequence(),
                        checkpoint: snapshot.sequence(),
                    },
                ));
            }
            physics.validate_against_scene(scene)?;
            bytes.extend_from_slice(&encode_physics_frame(physics, self.physics_budget)?);
        }
        if let Some(prefab) = prefab {
            // An override names an instance by entity, and only the scene's
            // mapping can confirm that entity hosts the instance the override
            // was authored for, so the pair is required before a byte is built.
            let Some(scene) = scene else {
                return Err(CheckpointError::Prefab(PrefabSegmentError::SceneRequired));
            };
            if prefab.sequence() != snapshot.sequence() {
                return Err(CheckpointError::Prefab(
                    PrefabSegmentError::SequenceMismatch {
                        prefab: prefab.sequence(),
                        checkpoint: snapshot.sequence(),
                    },
                ));
            }
            prefab.validate_against_scene(scene)?;
            bytes.extend_from_slice(&encode_prefab_frame(prefab, self.prefab_budget)?);
        }
        let length = bytes.len() as u64;
        if length > self.max_bytes {
            return Err(CheckpointError::SnapshotTooLarge {
                bytes: length,
                max: self.max_bytes,
            });
        }
        Ok(bytes)
    }

    /// Builds an incremental generation when the delta budgets allow one.
    ///
    /// Returns `None` when a complete snapshot is required: there is no
    /// committed generation to diff against, the committed generation cannot be
    /// reconstructed, or its chain is already at `max_chain` links. A chain
    /// overflow is therefore a normal full generation, never a failed save.
    fn incremental_plan(
        &self,
        generation: u64,
        committed: Option<CheckpointManifest>,
        snapshot: &Snapshot,
        scene: Option<&SceneResidencySnapshot>,
        physics: Option<&PhysicsResidencySnapshot>,
        prefab: Option<&PrefabOverrideSet>,
    ) -> Result<Option<IncrementalPlan>, CheckpointError> {
        let Some(committed) = committed else {
            return Ok(None);
        };
        let base_generation = committed.generation;
        if base_generation >= generation {
            return Ok(None);
        }
        let reconstruction = match self.reconstruct(base_generation, Some(committed), u64::MAX) {
            Ok(Ok(reconstruction)) => reconstruction,
            // A damaged or truncated chain, or one that lost its base, is
            // repaired by writing a complete generation instead of failing the
            // save: the new file does not depend on the old bytes at all.
            Ok(Err(_)) | Err(CheckpointError::Delta(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let links = reconstruction.delta_links();
        if links >= self.delta_budget.max_chain() {
            return Ok(None);
        }
        // A base written by an older format version must not be extended with a
        // delta: the delta would carry the old payload layout under the new
        // marker and the migration path would then never run. Writing a full
        // generation upgrades the chain instead.
        if !reconstruction.versions().is_current() {
            return Ok(None);
        }
        let delta = SnapshotDelta::between(base_generation, reconstruction.snapshot(), snapshot)?;
        let mut bytes = delta.encode()?;
        if let Some(scene) = scene {
            if scene.sequence() != delta.target_sequence() {
                return Err(CheckpointError::Scene(
                    SceneSegmentError::SequenceMismatch {
                        scene: scene.sequence(),
                        checkpoint: delta.target_sequence(),
                    },
                ));
            }
            bytes.extend_from_slice(&encode_scene_frame(scene, self.scene_budget)?);
        }
        if let Some(physics) = physics {
            // The physics runtime is always stored as a complete frame, even
            // inside an incremental generation: velocities and quiet ticks are
            // not field-level state, so a delta cannot describe them.
            let Some(scene) = scene else {
                return Err(CheckpointError::Physics(PhysicsSegmentError::SceneRequired));
            };
            if physics.sequence() != delta.target_sequence() {
                return Err(CheckpointError::Physics(
                    PhysicsSegmentError::SequenceMismatch {
                        physics: physics.sequence(),
                        checkpoint: delta.target_sequence(),
                    },
                ));
            }
            physics.validate_against_scene(scene)?;
            bytes.extend_from_slice(&encode_physics_frame(physics, self.physics_budget)?);
        }
        if let Some(prefab) = prefab {
            // Overrides are stored as one complete frame inside an incremental
            // generation too: a field path names authored content rather than
            // world state, so a snapshot delta cannot describe an edit to it.
            let Some(scene) = scene else {
                return Err(CheckpointError::Prefab(PrefabSegmentError::SceneRequired));
            };
            if prefab.sequence() != delta.target_sequence() {
                return Err(CheckpointError::Prefab(
                    PrefabSegmentError::SequenceMismatch {
                        prefab: prefab.sequence(),
                        checkpoint: delta.target_sequence(),
                    },
                ));
            }
            prefab.validate_against_scene(scene)?;
            bytes.extend_from_slice(&encode_prefab_frame(prefab, self.prefab_budget)?);
        }
        let length = bytes.len() as u64;
        if length > self.delta_budget.max_bytes() {
            return Err(CheckpointError::Delta(SnapshotDeltaError::DeltaTooLarge {
                bytes: length,
                max: self.delta_budget.max_bytes(),
            }));
        }
        if length > self.max_bytes {
            return Err(CheckpointError::SnapshotTooLarge {
                bytes: length,
                max: self.max_bytes,
            });
        }
        let mut keep = reconstruction.chain().to_vec();
        keep.push(generation);
        keep.sort_unstable();
        keep.dedup();
        Ok(Some(IncrementalPlan { bytes, keep }))
    }

    /// Returns the generations to keep when `generation` is written in full.
    ///
    /// The window is the committed generation plus its rollback predecessor, so
    /// a torn or bit-flipped newest generation still has a complete fallback.
    fn full_keep(&self, generation: u64, previous: Option<u64>) -> Vec<u64> {
        let mut keep = Vec::with_capacity(RETAINED_GENERATIONS as usize);
        if RETAINED_GENERATIONS > 1
            && let Some(previous) = previous
        {
            keep.push(previous);
        }
        keep.push(generation);
        keep.sort_unstable();
        keep.dedup();
        keep
    }

    /// Folds the committed delta chain into a single complete generation.
    ///
    /// The rewritten file is exactly the bytes [`Self::save`] would write for the
    /// recovered state, so a compacted checkpoint and a directly written one are
    /// byte-identical for the same state. Returns `None` when no checkpoint
    /// exists yet, and the new generation number otherwise.
    pub fn compact(&self) -> Result<Option<u64>, CheckpointError> {
        let Some(loaded) = self.load()? else {
            return Ok(None);
        };
        let snapshot = loaded.snapshot().clone();
        let scene = loaded.scene().cloned();
        let physics = loaded.physics().cloned();
        let prefab = loaded.prefab().cloned();
        let bytes =
            self.encode_generation(&snapshot, scene.as_ref(), physics.as_ref(), prefab.as_ref())?;
        let generation = self.next_generation()?;
        fs::create_dir_all(self.parent_directory())?;
        self.prune_keep(&[generation])?;
        let manifest = CheckpointManifest {
            generation,
            sequence: snapshot.sequence(),
            bytes_len: bytes.len() as u64,
            bytes_crc32: checksum32(&bytes),
        };
        write_atomic(&self.generation_path(generation), &bytes)?;
        write_atomic(&self.manifest_path(), &manifest.encode())?;
        Ok(Some(generation))
    }

    /// Compacts the chain and reloads the world from the single full generation.
    ///
    /// This is the path a maintenance task takes: after it returns, the
    /// checkpoint directory holds one complete generation and no delta links, so
    /// recovery needs no reconstruction. Returns `None` when no checkpoint
    /// exists yet.
    pub fn rebuild(&self) -> Result<Option<LoadedCheckpoint>, CheckpointError> {
        let Some(generation) = self.compact()? else {
            return Ok(None);
        };
        match self.reconstruct(generation, None, u64::MAX)? {
            Ok(reconstruction) => {
                let versions = reconstruction.versions();
                let physics_version = reconstruction.physics_version();
                let prefab_version = reconstruction.prefab_version();
                let (snapshot, scene, physics, prefab) = reconstruction.into_complete();
                Ok(Some(LoadedCheckpoint {
                    snapshot,
                    snapshot_version: versions.snapshot(),
                    scene,
                    scene_version: versions.scene(),
                    physics_version,
                    physics,
                    prefab,
                    prefab_version,
                    generation,
                    rollback: None,
                }))
            }
            Err(reason) => Err(CheckpointError::NoValidCheckpoint { generation, reason }),
        }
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
            match self.reconstruct(generation, expected, sequence_limit)? {
                Ok(reconstruction) => {
                    let skipped = start.saturating_sub(generation);
                    let rollback = reason.map(|reason| CheckpointRollback {
                        reason,
                        skipped_generations: skipped,
                    });
                    let versions = reconstruction.versions();
                    let physics_version = reconstruction.physics_version();
                    let prefab_version = reconstruction.prefab_version();
                    let (snapshot, scene, physics, prefab) = reconstruction.into_complete();
                    return Ok(Some(LoadedCheckpoint {
                        snapshot,
                        snapshot_version: versions.snapshot(),
                        scene,
                        scene_version: versions.scene(),
                        physics_version,
                        physics,
                        prefab,
                        prefab_version,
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

    /// Plans a format migration without touching the disk.
    ///
    /// The plan names every adjacent step the committed generation needs, the
    /// versions it starts and ends at, and the estimated usage. Nothing is
    /// written and no generation is created, so a dry run can be used to report
    /// what a real migration would do before it is allowed to run.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Migration`] with
    /// [`MigrationError::NoCheckpoint`] when nothing is committed, when the
    /// chain has a gap, when the archive comes from a newer build, or when the
    /// plan is over `budget`.
    pub fn migrate_dry_run(
        &self,
        budget: MigrationBudget,
    ) -> Result<MigrationPlan, CheckpointError> {
        let registry = MigrationRegistry::with_standard_steps();
        let prepared = self.prepare_migration(&registry, budget)?;
        Ok(prepared.plan)
    }

    /// Migrates the committed checkpoint to the current format versions.
    ///
    /// The migrated archive is written as a new *complete* generation after the
    /// previous one, together with a fresh manifest; the old generation and its
    /// manifest are never rewritten in place. The previous generation and the
    /// chain it needs stay on disk as the rollback fallback, so a torn new file
    /// is repaired by recovery exactly like any other incomplete save.
    ///
    /// Every failure — an unreadable version, a missing step, a broken
    /// invariant, or an exceeded budget — happens before the first write, so a
    /// rejected migration leaves the directory byte-identical.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Migration`] or [`CheckpointError::Format`] for
    /// a refused migration, and the usual I/O and encoding errors otherwise.
    pub fn migrate(&self, budget: MigrationBudget) -> Result<MigrationOutcome, CheckpointError> {
        let registry = MigrationRegistry::with_standard_steps();
        self.migrate_with(&registry, budget)
    }

    /// Migrates the committed checkpoint with an explicit step registry.
    ///
    /// A caller-supplied registry is how a test injects a failing step: the
    /// chain then aborts before the store writes anything.
    ///
    /// # Errors
    ///
    /// See [`Self::migrate`].
    pub fn migrate_with(
        &self,
        registry: &MigrationRegistry,
        budget: MigrationBudget,
    ) -> Result<MigrationOutcome, CheckpointError> {
        let prepared = self.prepare_migration(registry, budget)?;
        if prepared.plan.is_empty() {
            return Ok(MigrationOutcome::AlreadyCurrent {
                versions: prepared.plan.targets(),
            });
        }
        let staged = registry.execute(&prepared.state, &prepared.plan, prepared.shape, budget)?;
        let versions = staged.versions();
        let usage = staged.usage();
        let (snapshot, scene) = staged.into_archive().into_parts();
        let physics = prepared.physics;
        let prefab = prepared.prefab;
        let bytes =
            self.encode_generation(&snapshot, scene.as_ref(), physics.as_ref(), prefab.as_ref())?;
        let length = bytes.len() as u64;
        if length > budget.max_bytes() {
            return Err(CheckpointError::Migration(MigrationError::BudgetExceeded {
                limit: MigrationLimit::Bytes,
                used: length,
                allowed: budget.max_bytes(),
            }));
        }
        let generation = self.next_generation()?;
        let mut keep = prepared.chain;
        keep.push(generation);
        keep.sort_unstable();
        keep.dedup();
        fs::create_dir_all(self.parent_directory())?;
        self.prune_keep(&keep)?;
        let manifest = CheckpointManifest {
            generation,
            sequence: snapshot.sequence(),
            bytes_len: length,
            bytes_crc32: checksum32(&bytes),
        };
        write_atomic(&self.generation_path(generation), &bytes)?;
        write_atomic(&self.manifest_path(), &manifest.encode())?;
        Ok(MigrationOutcome::Migrated(CommittedArchive::new(
            generation,
            snapshot.sequence(),
            length,
            versions,
            usage,
        )))
    }

    /// Loads the committed generation and plans its migration.
    ///
    /// Pure with respect to the filesystem: only reads happen here, so both the
    /// dry run and the real migration reuse it and neither can write before the
    /// plan is accepted.
    fn prepare_migration(
        &self,
        registry: &MigrationRegistry,
        budget: MigrationBudget,
    ) -> Result<PreparedMigration, CheckpointError> {
        let Some(loaded) = self.load()? else {
            return Err(CheckpointError::Migration(MigrationError::NoCheckpoint));
        };
        let source = ArchiveVersions::new(loaded.snapshot_version(), loaded.scene_version());
        let generation = loaded.generation();
        // The physics segment is re-encoded as-is: it has no versioned migration
        // edge, and dropping it would silently reset the simulation on upgrade.
        let physics = loaded.physics().cloned();
        // The override segment is re-encoded as-is for the same reason: it is the
        // authored state a restart must not lose, and it has no migration edge.
        let prefab = loaded.prefab().cloned();
        let state = ArchiveState::new(loaded.snapshot().clone(), loaded.scene().cloned());
        let chain = self.committed_chain(generation)?;
        let shape = ArchiveShape::of(&state);
        let targets = ArchiveVersions::new(
            FormatTag::Snapshot.current(),
            source.scene().map(|_| FormatTag::Scene.current()),
        );
        let plan = registry.plan_to(source, targets, shape, budget)?;
        Ok(PreparedMigration {
            state,
            chain,
            shape,
            plan,
            physics,
            prefab,
        })
    }

    /// Returns the generations that back up `generation`, oldest first.
    ///
    /// The migration keeps this chain beside the new generation, so the
    /// rollback fallback stays reconstructable exactly like it does for an
    /// incremental save.
    fn committed_chain(&self, generation: u64) -> Result<Vec<u64>, CheckpointError> {
        let expected = match self.read_manifest()? {
            ManifestRead::Valid(manifest) if manifest.generation == generation => Some(manifest),
            _ => None,
        };
        match self.reconstruct(generation, expected, u64::MAX)? {
            Ok(reconstruction) => Ok(reconstruction.chain().to_vec()),
            Err(_) => Ok(vec![generation]),
        }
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

    /// Removes every generation outside `keep`.
    ///
    /// The keep set always contains the committed generation and the whole
    /// chain it needs, so pruning can never delete a file a load would require:
    /// a delta generation keeps its base, its base keeps its own base, and the
    /// rollback predecessor keeps its chain as well.
    fn prune_keep(&self, keep: &[u64]) -> Result<(), CheckpointError> {
        for existing in self.scan_generations()? {
            if keep.contains(&existing) {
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

    /// Reads one generation file, enforcing the generation byte budget first.
    fn read_generation_bytes(
        &self,
        generation: u64,
    ) -> Result<Result<Vec<u8>, CheckpointFallback>, CheckpointError> {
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
        match fs::read(&path) {
            Ok(bytes) => Ok(Ok(bytes)),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                Ok(Err(CheckpointFallback::MissingSnapshot))
            }
            Err(error) => Err(CheckpointError::Io(error)),
        }
    }

    /// Classifies one generation file as a complete snapshot or a delta.
    ///
    /// The marker decides the layout, so an older directory that holds only
    /// `PWP1` generations keeps decoding through the unchanged bundle path and
    /// an incremental generation is never guessed at from its length.
    ///
    /// A format version this build cannot read is a [`GenerationParse::Fatal`]
    /// error rather than a fallback: falling back would let an older, readable
    /// generation mask the fact that a newer build already committed newer
    /// data.
    fn parse_generation(&self, bytes: &[u8]) -> Result<GenerationFrame, GenerationParse> {
        if bytes.starts_with(&DELTA_MAGIC) {
            let (delta, consumed) = SnapshotDelta::decode_prefix(bytes)
                .map_err(|_| CheckpointFallback::DeltaCorrupt)?;
            let frames = split_tail_frames(&bytes[consumed..])?;
            let (scene, scene_version) = match frames.scene {
                Some(frame) => match decode_scene_frame_versioned(frame, self.scene_budget) {
                    Ok((scene, version)) => (Some(scene), Some(version)),
                    Err(error) => return Err(classify_scene_failure(error)),
                },
                None => (None, None),
            };
            let (physics, physics_version) = match frames.physics {
                Some(frame) => match decode_physics_frame_versioned(frame, self.physics_budget) {
                    Ok((physics, version)) => (Some(physics), Some(version)),
                    Err(error) => return Err(classify_physics_failure(error)),
                },
                None => (None, None),
            };
            if physics.is_some() && scene.is_none() {
                return Err(GenerationParse::Fallback(
                    CheckpointFallback::InvalidPhysicsSegment,
                ));
            }
            let (prefab, prefab_version) = match frames.prefab {
                Some(frame) => match decode_prefab_frame_versioned(frame, self.prefab_budget) {
                    Ok((prefab, version)) => (Some(prefab), Some(version)),
                    Err(error) => return Err(classify_prefab_failure(error)),
                },
                None => (None, None),
            };
            if prefab.is_some() && scene.is_none() {
                return Err(GenerationParse::Fallback(
                    CheckpointFallback::InvalidPrefabSegment,
                ));
            }
            return Ok(GenerationFrame::Delta {
                delta,
                scene,
                scene_version,
                physics,
                physics_version,
                prefab,
                prefab_version,
            });
        }
        let bundle = match decode_archive_complete(
            bytes,
            self.scene_budget,
            self.physics_budget,
            self.prefab_budget,
        ) {
            Ok(bundle) => bundle,
            Err(error) => return Err(classify_physics_failure(error)),
        };
        let versions = ArchiveVersions::new(bundle.snapshot_version(), bundle.scene_version());
        let physics_version = bundle.physics_version();
        let prefab_version = bundle.prefab_version();
        let (snapshot, scene, physics, prefab) = bundle.into_complete();
        Ok(GenerationFrame::Full(LoadedGeneration {
            snapshot,
            scene,
            physics,
            physics_version,
            prefab,
            prefab_version,
            versions,
        }))
    }

    /// Reconstructs generation `generation` from disk, following its chain.
    ///
    /// A complete generation decodes directly. An incremental generation is
    /// replayed from the nearest complete generation behind it, so the returned
    /// state is the state the writer hashed, verified by the delta's own base
    /// and target hashes. Damage inside the chain is a fallback (recovery should
    /// try the previous complete generation), while a missing base is a hard
    /// error: silently returning older data would hide real loss of committed
    /// state.
    fn reconstruct(
        &self,
        generation: u64,
        expected: Option<CheckpointManifest>,
        sequence_limit: u64,
    ) -> Result<Result<Reconstruction, CheckpointFallback>, CheckpointError> {
        let bytes = match self.read_generation_bytes(generation)? {
            Ok(bytes) => bytes,
            Err(fallback) => return Ok(Err(fallback)),
        };
        if let Some(manifest) = expected {
            if bytes.len() as u64 != manifest.bytes_len {
                return Ok(Err(CheckpointFallback::LengthMismatch));
            }
            if checksum32(&bytes) != manifest.bytes_crc32 {
                return Ok(Err(CheckpointFallback::ChecksumMismatch));
            }
        }
        let frame = match self.parse_generation(&bytes) {
            Ok(frame) => frame,
            Err(GenerationParse::Fallback(fallback)) => return Ok(Err(fallback)),
            Err(GenerationParse::Fatal(error)) => return Err(error),
        };
        match frame {
            GenerationFrame::Full(loaded) => {
                if let Some(manifest) = expected
                    && loaded.snapshot.sequence() != manifest.sequence
                {
                    return Ok(Err(CheckpointFallback::SequenceMismatch));
                }
                if loaded.snapshot.sequence() > sequence_limit {
                    return Ok(Err(CheckpointFallback::AheadOfJournal));
                }
                Ok(Ok(Reconstruction {
                    snapshot: loaded.snapshot,
                    scene: loaded.scene,
                    physics: loaded.physics,
                    physics_version: loaded.physics_version,
                    prefab: loaded.prefab,
                    prefab_version: loaded.prefab_version,
                    versions: loaded.versions,
                    chain: vec![generation],
                }))
            }
            GenerationFrame::Delta {
                delta,
                scene,
                scene_version,
                physics,
                physics_version,
                prefab,
                prefab_version,
            } => {
                let tail = SegmentTail {
                    scene,
                    scene_version,
                    physics,
                    physics_version,
                    prefab,
                    prefab_version,
                };
                Ok(self.reconstruct_delta(
                    generation,
                    bytes.len() as u64,
                    delta,
                    tail,
                    sequence_limit,
                )?)
            }
        }
    }

    /// Replays one delta generation from the nearest complete generation behind it.
    ///
    /// The chain is read oldest-last: each link must name the generation before
    /// it, so a link that points forward, repeats, or skips is treated as
    /// corruption rather than followed. The four incremental budgets are
    /// enforced while the chain is read and before any state is materialized.
    fn reconstruct_delta(
        &self,
        generation: u64,
        newest_len: u64,
        newest: SnapshotDelta,
        tail: SegmentTail,
        sequence_limit: u64,
    ) -> Result<Result<Reconstruction, CheckpointFallback>, CheckpointError> {
        let SegmentTail {
            scene,
            scene_version,
            physics,
            physics_version,
            prefab,
            prefab_version,
        } = tail;
        let budget = self.delta_budget;
        let mut stack: Vec<(u64, SnapshotDelta)> = vec![(generation, newest)];
        let mut bytes_read = newest_len;
        let mut work = 1 + stack[0].1.change_count() as u64;
        let mut base = None;
        while base.is_none() {
            if stack.len() as u64 > budget.max_chain() {
                return Err(CheckpointError::Delta(SnapshotDeltaError::ChainTooLong {
                    generations: stack.len() as u64,
                    max: budget.max_chain(),
                }));
            }
            let index = stack.len() - 1;
            let current = stack[index].0;
            let base_generation = stack[index].1.base_generation();
            let base_sequence = stack[index].1.base_sequence();
            if base_generation == 0 || base_generation >= current {
                return Ok(Err(CheckpointFallback::DeltaCorrupt));
            }
            if stack.iter().any(|(linked, _)| *linked == base_generation) {
                return Ok(Err(CheckpointFallback::DeltaCorrupt));
            }
            let base_bytes = match self.read_generation_bytes(base_generation)? {
                Ok(bytes) => bytes,
                Err(CheckpointFallback::MissingSnapshot) => {
                    return Err(CheckpointError::Delta(SnapshotDeltaError::MissingBase {
                        generation: base_generation,
                    }));
                }
                Err(fallback) => return Ok(Err(fallback)),
            };
            bytes_read = bytes_read.saturating_add(base_bytes.len() as u64);
            if bytes_read > budget.max_recovery_bytes() {
                return Err(CheckpointError::Delta(
                    SnapshotDeltaError::RecoveryBytesExceeded {
                        bytes: bytes_read,
                        max: budget.max_recovery_bytes(),
                    },
                ));
            }
            let base_frame = match self.parse_generation(&base_bytes) {
                Ok(frame) => frame,
                Err(GenerationParse::Fallback(fallback)) => return Ok(Err(fallback)),
                Err(GenerationParse::Fatal(error)) => return Err(error),
            };
            match base_frame {
                GenerationFrame::Full(loaded) => {
                    if loaded.snapshot.sequence() != base_sequence {
                        return Ok(Err(CheckpointFallback::DeltaCorrupt));
                    }
                    if work > budget.max_decode_work() {
                        return Err(CheckpointError::Delta(
                            SnapshotDeltaError::DecodeWorkExceeded {
                                work,
                                max: budget.max_decode_work(),
                            },
                        ));
                    }
                    base = Some((base_generation, loaded));
                }
                GenerationFrame::Delta { delta, .. } => {
                    work = work.saturating_add(1 + delta.change_count() as u64);
                    if work > budget.max_decode_work() {
                        return Err(CheckpointError::Delta(
                            SnapshotDeltaError::DecodeWorkExceeded {
                                work,
                                max: budget.max_decode_work(),
                            },
                        ));
                    }
                    stack.push((base_generation, delta));
                }
            }
        }
        let Some((base_generation, loaded)) = base else {
            return Ok(Err(CheckpointFallback::DeltaCorrupt));
        };
        let base_versions = loaded.versions;
        let mut chain = vec![base_generation];
        let mut state = loaded.snapshot.state().clone();
        let mut sequence = loaded.snapshot.sequence();
        for (delta_generation, delta) in stack.iter().rev() {
            if delta.base_generation() != chain[chain.len() - 1]
                || delta.base_sequence() != sequence
            {
                return Ok(Err(CheckpointFallback::DeltaCorrupt));
            }
            state = match delta.replay(&state) {
                Ok(state) => state,
                Err(_) => return Ok(Err(CheckpointFallback::DeltaCorrupt)),
            };
            sequence = delta.target_sequence();
            chain.push(*delta_generation);
        }
        let snapshot = Snapshot::new(sequence, state);
        if snapshot.sequence() > sequence_limit {
            return Ok(Err(CheckpointFallback::AheadOfJournal));
        }
        if let Some(scene) = scene.as_ref()
            && scene.sequence() != snapshot.sequence()
        {
            return Ok(Err(CheckpointFallback::SceneSequenceMismatch));
        }
        if let Some(physics) = physics.as_ref() {
            if physics.sequence() != snapshot.sequence() {
                return Ok(Err(CheckpointFallback::PhysicsSequenceMismatch));
            }
            let Some(scene) = scene.as_ref() else {
                return Ok(Err(CheckpointFallback::InvalidPhysicsSegment));
            };
            if physics.validate_against_scene(scene).is_err() {
                return Ok(Err(CheckpointFallback::InvalidPhysicsSegment));
            }
        }
        if let Some(prefab) = prefab.as_ref() {
            if prefab.sequence() != snapshot.sequence() {
                return Ok(Err(CheckpointFallback::PrefabSequenceMismatch));
            }
            let Some(scene) = scene.as_ref() else {
                return Ok(Err(CheckpointFallback::InvalidPrefabSegment));
            };
            // The scene frame is the authority on which entity hosts which
            // instance, so an override segment that disagrees is refused rather
            // than restored onto the wrong instance.
            if prefab.validate_against_scene(scene).is_err() {
                return Ok(Err(CheckpointFallback::InvalidPrefabSegment));
            }
        }
        Ok(Ok(Reconstruction {
            snapshot,
            scene,
            physics,
            physics_version,
            prefab,
            prefab_version,
            versions: ArchiveVersions::new(base_versions.snapshot(), scene_version),
            chain,
        }))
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
    scene: Option<SceneResidencySnapshot>,
    physics: Option<PhysicsResidencySnapshot>,
    prefab: Option<PrefabOverrideSet>,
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
        let (snapshot, scene, physics, prefab, generation, rollback) = match loaded {
            Some(loaded) => {
                let generation = loaded.generation();
                let rollback = loaded.rollback();
                let (snapshot, scene, physics, prefab) = loaded.into_complete();
                (snapshot, scene, physics, prefab, Some(generation), rollback)
            }
            None => (
                Snapshot::new(0, WorldState::new()),
                None,
                None,
                None,
                None,
                None,
            ),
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
            scene,
            physics,
            prefab,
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

    /// Commits the current state and `scene` as one generation.
    ///
    /// `scene.sequence()` must equal the journal sequence the checkpoint
    /// covers, so the segment and the snapshot frame keep one sequence.
    pub fn checkpoint_with_scene(
        &self,
        scene: &SceneResidencySnapshot,
    ) -> Result<u64, CheckpointError> {
        let snapshot = Snapshot::new(self.journal.cursor().next_sequence(), self.state.clone());
        self.store.save_with_scene(&snapshot, scene)
    }

    /// Commits the current state, `scene`, and the physics runtime as one
    /// generation.
    ///
    /// `physics.sequence()` must equal the journal sequence the checkpoint
    /// covers, and every body must be bound by `scene`'s entity mapping, so the
    /// three frames can never be committed while disagreeing about identity.
    pub fn checkpoint_complete(
        &self,
        scene: &SceneResidencySnapshot,
        physics: &PhysicsResidencySnapshot,
    ) -> Result<u64, CheckpointError> {
        let snapshot = Snapshot::new(self.journal.cursor().next_sequence(), self.state.clone());
        self.store
            .save_complete(&snapshot, Some(scene), Some(physics))
    }

    /// Commits the current state, `scene`, the physics runtime, and the authored
    /// prefab overrides as one generation.
    ///
    /// Every segment must share the journal sequence the checkpoint covers, and
    /// every override instance must be one `scene` maps, so the four frames can
    /// never be committed while disagreeing about identity.
    pub fn checkpoint_complete_with_prefab(
        &self,
        scene: &SceneResidencySnapshot,
        physics: Option<&PhysicsResidencySnapshot>,
        prefab: &PrefabOverrideSet,
    ) -> Result<u64, CheckpointError> {
        let snapshot = Snapshot::new(self.journal.cursor().next_sequence(), self.state.clone());
        self.store
            .save_complete_with_prefab(&snapshot, Some(scene), physics, Some(prefab))
    }

    /// Returns the scene segment recovered with this world.
    pub const fn scene(&self) -> Option<&SceneResidencySnapshot> {
        self.scene.as_ref()
    }

    /// Returns the physics runtime recovered with this world.
    pub const fn physics(&self) -> Option<&PhysicsResidencySnapshot> {
        self.physics.as_ref()
    }

    /// Returns the prefab-override segment recovered with this world.
    pub const fn prefab(&self) -> Option<&PrefabOverrideSet> {
        self.prefab.as_ref()
    }

    /// Returns the restored scene structure, without needing a template provider.
    ///
    /// `Ok(None)` means the recovered generation has no scene segment, which is
    /// a valid older checkpoint: the world state was restored and the caller
    /// rebuilds residency from scratch. An inconsistent segment is an error,
    /// never a silently dropped scene.
    pub fn restore_scene(&self) -> Result<Option<RestoredSceneResidency>, SceneSegmentError> {
        let Some(scene) = self.scene.as_ref() else {
            return Ok(None);
        };
        scene.restore(self.report.base_sequence()).map(Some)
    }

    /// Returns the restored physics runtime, ready to resume the simulation.
    ///
    /// `Ok(None)` means the recovered generation has no physics segment, which
    /// is a valid older checkpoint: bodies restart from their authored pose. An
    /// inconsistent segment is an error, never a silently dropped runtime.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::StaleSequence`] when the segment is older
    /// than the sequence this world replays from, and
    /// [`PhysicsSegmentError::SequenceMismatch`] when it is newer.
    pub fn restore_physics(&self) -> Result<Option<RestoredPhysicsResidency>, PhysicsSegmentError> {
        let Some(physics) = self.physics.as_ref() else {
            return Ok(None);
        };
        physics.restore(self.report.base_sequence()).map(Some)
    }

    /// Returns the restored authored overrides, keyed by instance entity.
    ///
    /// `Ok(None)` means the recovered generation has no override segment, which
    /// is a valid older checkpoint: instances restart from their template
    /// defaults. An inconsistent segment is an error, never a silently dropped
    /// override set.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::StaleSequence`] when the segment is older
    /// than the sequence this world replays from, and
    /// [`PrefabSegmentError::SequenceMismatch`] when it is newer.
    pub fn restore_prefab(&self) -> Result<Option<PrefabOverrideSet>, PrefabSegmentError> {
        let Some(prefab) = self.prefab.as_ref() else {
            return Ok(None);
        };
        prefab.restore(self.report.base_sequence())?;
        Ok(Some(prefab.clone()))
    }

    /// Restores the scene structure and optionally requires templates and generations.
    ///
    /// The structure is validated first, so a missing template or a stale
    /// generation is reported only after the scene segment matched its
    /// checkpoint. The provider is consulted for geometry only.
    pub fn resume_world(
        &self,
        provider: &dyn SceneTemplatePresence,
        expectation: Option<&SceneGenerationExpectation>,
    ) -> Result<Option<RestoredSceneResidency>, SceneSegmentError> {
        let Some(restored) = self.restore_scene()? else {
            return Ok(None);
        };
        restored.require_templates(provider)?;
        if let Some(expectation) = expectation {
            restored.validate_generations(expectation)?;
        }
        Ok(Some(restored))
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
    bytes_len: u64,
    bytes_crc32: u32,
}

impl CheckpointManifest {
    /// Serializes the manifest with a CRC-32 over its first 36 bytes.
    fn encode(self) -> [u8; MANIFEST_LEN as usize] {
        let mut bytes = [0_u8; MANIFEST_LEN as usize];
        bytes[..4].copy_from_slice(&MANIFEST_MAGIC);
        bytes[4..8].copy_from_slice(&MANIFEST_VERSION.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.generation.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.sequence.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.bytes_len.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.bytes_crc32.to_le_bytes());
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
            bytes_len: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
            bytes_crc32: u32::from_le_bytes(bytes[32..36].try_into().ok()?),
        })
    }
}

/// The optional segments stored after a delta frame.
///
/// The segments travel together because none has meaning alone: a physics
/// segment or an override segment without the scene mapping cannot prove which
/// entity each body or instance is. The versions are kept beside the payloads so
/// recovery can reject a readable payload that came from a layout this build no
/// longer runs.
#[derive(Clone, Debug, Eq, PartialEq)]
struct SegmentTail {
    scene: Option<SceneResidencySnapshot>,
    scene_version: Option<FormatVersion>,
    physics: Option<PhysicsResidencySnapshot>,
    physics_version: Option<FormatVersion>,
    prefab: Option<PrefabOverrideSet>,
    prefab_version: Option<FormatVersion>,
}

/// One decoded generation: the snapshot frame and its optional tail segments.
#[derive(Clone, Debug, Eq, PartialEq)]
struct LoadedGeneration {
    snapshot: Snapshot,
    scene: Option<SceneResidencySnapshot>,
    physics: Option<PhysicsResidencySnapshot>,
    physics_version: Option<FormatVersion>,
    prefab: Option<PrefabOverrideSet>,
    prefab_version: Option<FormatVersion>,
    versions: ArchiveVersions,
}

/// Raw fields of one commit record, as read back by the integrity scanner.
///
/// The scanner parses manifests itself so that a damaged manifest is reported
/// as a diagnostic rather than hidden behind a private type, and so that a
/// repaired manifest is byte-identical to the one [`CheckpointStore`] writes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ManifestFields {
    /// Generation file the record names.
    pub(crate) generation: u64,
    /// Highest sequence the named generation covers.
    pub(crate) sequence: u64,
    /// Byte length of the named generation file.
    pub(crate) bytes_len: u64,
    /// CRC-32 of the named generation file.
    pub(crate) bytes_crc32: u32,
}

/// Parses a commit record, returning `None` for any length, magic, version, or
/// CRC mismatch.
pub(crate) fn decode_manifest(bytes: &[u8]) -> Option<ManifestFields> {
    CheckpointManifest::decode(bytes).map(|manifest| ManifestFields {
        generation: manifest.generation,
        sequence: manifest.sequence,
        bytes_len: manifest.bytes_len,
        bytes_crc32: manifest.bytes_crc32,
    })
}

/// Serializes a commit record exactly as the commit path does.
pub(crate) fn encode_manifest(fields: ManifestFields) -> [u8; MANIFEST_LEN as usize] {
    CheckpointManifest {
        generation: fields.generation,
        sequence: fields.sequence,
        bytes_len: fields.bytes_len,
        bytes_crc32: fields.bytes_crc32,
    }
    .encode()
}

/// Returns the file path of one generation.
///
/// Stays byte-identical to [`CheckpointStore::generation_path`] so a repair
/// rewrites the file the store will read.
pub(crate) fn generation_path(base: &Path, generation: u64) -> PathBuf {
    sibling_path(base, &std::format!(".g{generation}"))
}

/// Returns the manifest file path, matching [`CheckpointStore::manifest_path`].
pub(crate) fn manifest_path(base: &Path) -> PathBuf {
    sibling_path(base, ".manifest")
}

/// Joins `suffix` onto the file name of `base`, inside its directory.
fn sibling_path(base: &Path, suffix: &str) -> PathBuf {
    let name = base
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let parent = base
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    parent.join(std::format!("{name}{suffix}"))
}

/// One parsed generation file: a complete snapshot or one delta link.
#[derive(Clone, Debug, Eq, PartialEq)]
enum GenerationFrame {
    /// A `PWP1` generation that decodes to a complete state on its own.
    Full(LoadedGeneration),
    /// A `PWDF` generation that only decodes relative to its base generation.
    Delta {
        /// The field-level changes against the base generation.
        delta: SnapshotDelta,
        /// The scene segment stored after the delta frame, when present.
        scene: Option<SceneResidencySnapshot>,
        /// The format version of that scene segment, when present.
        scene_version: Option<FormatVersion>,
        /// The physics segment stored after the scene segment, when present.
        physics: Option<PhysicsResidencySnapshot>,
        /// The format version of that physics segment, when present.
        physics_version: Option<FormatVersion>,
        /// The prefab-override segment stored after the physics segment, when
        /// present.
        prefab: Option<PrefabOverrideSet>,
        /// The format version of that override segment, when present.
        prefab_version: Option<FormatVersion>,
    },
}

/// Why one generation file could not be parsed.
///
/// Damage that recovery may repair by falling back to an older generation is a
/// [`Self::Fallback`]. A file this build cannot read at all is [`Self::Fatal`]:
/// silently loading an older generation would hide that a newer build already
/// committed newer data, so the load fails instead of downgrading.
#[derive(Debug)]
enum GenerationParse {
    /// The file is damaged; recovery may try an older generation.
    Fallback(CheckpointFallback),
    /// The file declares a version this build cannot read.
    Fatal(CheckpointError),
}

impl From<CheckpointFallback> for GenerationParse {
    fn from(fallback: CheckpointFallback) -> Self {
        Self::Fallback(fallback)
    }
}

impl From<PhysicsSegmentError> for GenerationParse {
    fn from(error: PhysicsSegmentError) -> Self {
        classify_physics_failure(error)
    }
}

/// Classifies a physics-segment decoding failure.
///
/// The rules are the scene rules plus the physics-specific fallbacks: a version
/// this build cannot read is fatal because the archive is intact and merely
/// newer, while a mis-sequenced or unbound segment is damage an older complete
/// generation may repair.
fn classify_physics_failure(error: PhysicsSegmentError) -> GenerationParse {
    match error {
        PhysicsSegmentError::UnsupportedVersion(unsupported) => GenerationParse::Fatal(
            CheckpointError::Format(FormatError::Unsupported(unsupported)),
        ),
        PhysicsSegmentError::Codec(CodecError::UnsupportedVersion(unsupported)) => {
            GenerationParse::Fatal(CheckpointError::Format(FormatError::Unsupported(
                unsupported,
            )))
        }
        PhysicsSegmentError::Codec(_) => {
            GenerationParse::Fallback(CheckpointFallback::InvalidEncoding)
        }
        PhysicsSegmentError::Scene(error) => classify_scene_failure(error),
        PhysicsSegmentError::SequenceMismatch { .. } => {
            GenerationParse::Fallback(CheckpointFallback::PhysicsSequenceMismatch)
        }
        _ => GenerationParse::Fallback(CheckpointFallback::InvalidPhysicsSegment),
    }
}

/// Classifies a bundle-decoding failure.
///
/// Only damage that an older generation may repair is a fallback. An
/// unreadable format version — the snapshot's or the scene segment's — is fatal,
/// because the archive is intact and merely newer than this build.
fn classify_scene_failure(error: SceneSegmentError) -> GenerationParse {
    match error {
        SceneSegmentError::UnsupportedVersion(unsupported) => GenerationParse::Fatal(
            CheckpointError::Format(FormatError::Unsupported(unsupported)),
        ),
        SceneSegmentError::Codec(CodecError::UnsupportedVersion(unsupported)) => {
            GenerationParse::Fatal(CheckpointError::Format(FormatError::Unsupported(
                unsupported,
            )))
        }
        SceneSegmentError::Codec(_) => {
            GenerationParse::Fallback(CheckpointFallback::InvalidEncoding)
        }
        SceneSegmentError::SequenceMismatch { .. } => {
            GenerationParse::Fallback(CheckpointFallback::SceneSequenceMismatch)
        }
        _ => GenerationParse::Fallback(CheckpointFallback::InvalidSceneSegment),
    }
}

/// Classifies a prefab-override-segment decoding failure.
///
/// A version this build cannot read is fatal, exactly as it is for the other
/// segments: refusing to downgrade is what keeps a newer build's authored
/// overrides from being silently replaced by an older generation. Everything
/// else is damage an older complete generation may repair.
fn classify_prefab_failure(error: PrefabSegmentError) -> GenerationParse {
    match error {
        PrefabSegmentError::UnsupportedVersion(unsupported) => GenerationParse::Fatal(
            CheckpointError::Format(FormatError::Unsupported(unsupported)),
        ),
        PrefabSegmentError::Codec(CodecError::UnsupportedVersion(unsupported)) => {
            GenerationParse::Fatal(CheckpointError::Format(FormatError::Unsupported(
                unsupported,
            )))
        }
        PrefabSegmentError::Codec(_) => {
            GenerationParse::Fallback(CheckpointFallback::InvalidEncoding)
        }
        PrefabSegmentError::Scene(error) => classify_scene_failure(error),
        PrefabSegmentError::SequenceMismatch { .. } => {
            GenerationParse::Fallback(CheckpointFallback::PrefabSequenceMismatch)
        }
        _ => GenerationParse::Fallback(CheckpointFallback::InvalidPrefabSegment),
    }
}

/// A committed generation decoded and planned for migration.
///
/// Holds the in-memory state, the chain that backs it up, and the plan. Nothing
/// in it has been written, which is why the dry run can return just the plan.
struct PreparedMigration {
    state: ArchiveState,
    chain: Vec<u64>,
    shape: ArchiveShape,
    plan: MigrationPlan,
    /// Physics segment carried forward unchanged by the migration.
    physics: Option<PhysicsResidencySnapshot>,
    /// Prefab-override segment carried forward unchanged by the migration.
    prefab: Option<PrefabOverrideSet>,
}

/// A generation reconstructed from disk together with the chain it came from.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Reconstruction {
    snapshot: Snapshot,
    scene: Option<SceneResidencySnapshot>,
    physics: Option<PhysicsResidencySnapshot>,
    physics_version: Option<FormatVersion>,
    prefab: Option<PrefabOverrideSet>,
    prefab_version: Option<FormatVersion>,
    versions: ArchiveVersions,
    chain: Vec<u64>,
}

impl Reconstruction {
    /// Returns the reconstructed snapshot.
    const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Returns the generations read to produce it, oldest first.
    fn chain(&self) -> &[u64] {
        &self.chain
    }

    /// Returns how many delta links the chain holds.
    fn delta_links(&self) -> u64 {
        self.chain.len().saturating_sub(1) as u64
    }

    /// Returns the format versions the reconstructed archive declared.
    const fn versions(&self) -> ArchiveVersions {
        self.versions
    }

    /// Returns the physics segment version the reconstructed archive declared.
    const fn physics_version(&self) -> Option<FormatVersion> {
        self.physics_version
    }

    /// Returns the override segment version the reconstructed archive declared.
    const fn prefab_version(&self) -> Option<FormatVersion> {
        self.prefab_version
    }

    /// Splits the reconstruction into all four of its parts.
    fn into_complete(
        self,
    ) -> (
        Snapshot,
        Option<SceneResidencySnapshot>,
        Option<PhysicsResidencySnapshot>,
        Option<PrefabOverrideSet>,
    ) {
        (self.snapshot, self.scene, self.physics, self.prefab)
    }
}

/// One planned incremental write: its encoded bytes and the generations it needs.
struct IncrementalPlan {
    bytes: Vec<u8>,
    keep: Vec<u64>,
}

impl IncrementalPlan {
    /// Splits the plan into the bytes to write and the generations to keep.
    fn into_parts(self) -> (Vec<u8>, Vec<u64>) {
        (self.bytes, self.keep)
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
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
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
