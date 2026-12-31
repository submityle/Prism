//! Deterministic persistence primitives for Prism world overrides.
//!
//! The crate is the M5/M8 persistence core described by
//! `docs/prism_world_system_design_zh.md`. It deliberately owns no scene,
//! ECS, filesystem, network, or GPU policy. Its input and output are stable
//! identifiers, field-level override deltas, immutable transactions, and
//! replayable state.
//!
//! The binary codec is self-contained and uses little-endian integers. It
//! does not depend on `serde`, `std`, or any external hashing implementation.
//! The crate is suitable for embedded builds because its only allocation
//! dependency is `alloc`.
//!
//! Beside the world-state snapshot the crate can persist a *scene residency*
//! segment: the resident sectors and scene trees with their entity mappings
//! and variant values. See [`SceneResidencySnapshot`] and
//! [`CheckpointedWorld::restore_scene`].
//!
//! Both segments live in the same generation file as the snapshot frame. A
//! third, optional *physics residency* segment carries the runtime state of
//! every simulated rigid body — pose, linear and angular velocity, the sleep
//! flag, and the accumulated quiet ticks — so a restarted process resumes the
//! simulation instead of falling back to the authored initial pose. See
//! [`PhysicsResidencySnapshot`] and [`CheckpointedWorld::restore_physics`].
//!
//! A fourth, optional *prefab-override* segment records which instance carries
//! which authored field override, and which structural edits add or remove an
//! entity or component inside an instance. Without it a restart kept the scene's
//! instance mapping but reverted every authored value to its template default.
//! See [`PrefabOverrideSet`] and [`CheckpointedWorld::restore_prefab`].
#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(feature = "std")]
mod checkpoint;
mod codec;
mod crdt;
#[cfg(feature = "std")]
mod durable;
#[cfg(feature = "std")]
mod edit_journal;
mod format;
mod hash;
#[cfg(feature = "std")]
mod integrity;
#[cfg(feature = "std")]
mod journal_segments;
mod log;
mod migration;
#[cfg(feature = "std")]
mod persistent;
mod physics;
mod physics_codec;
mod prefab;
mod prefab_codec;
#[cfg(feature = "std")]
mod repair;
mod scene;
mod scene_codec;
mod snapshot_delta;
mod timeline;
mod types;

#[cfg(feature = "std")]
pub use checkpoint::{
    CheckpointError, CheckpointFallback, CheckpointReport, CheckpointRollback, CheckpointStore,
    CheckpointedWorld, LoadedCheckpoint, RecoveryBudget, MAX_CHECKPOINT_BYTES,
    MAX_RECOVERY_TAIL_TRANSACTIONS,
};
pub use codec::{
    decode_delta, decode_log, decode_snapshot, decode_snapshot_frame, decode_transaction,
    encode_delta, encode_log, encode_snapshot, encode_transaction, CodecError, SnapshotFrame,
};
pub use crdt::{CrdtError, CrdtState, LwwRegister, MergeKey};
#[cfg(feature = "std")]
pub use durable::{
    DefaultEventLogBackend, EventCursor, EventLogBackend, FileEventLogBackend, FileJournal,
    JournalError, JournalRecovery, RecoveryReason, ReplayBatch, SnapshotError, SnapshotStore,
    MAX_REPLAY_BATCH,
};
#[cfg(feature = "std")]
pub use edit_journal::{
    EditBudgetKind, EditEntry, EditJournal, EditJournalBudget, EditJournalError, EditRecovery,
    EditRecoveryReason, EditSegmentMeta, EDIT_MAGIC, EDIT_SEGMENT_HEADER_LEN, EDIT_VERSION,
    EDIT_VERSION_BASE, MAX_EDIT_ENTRIES_PER_BATCH, MAX_EDIT_ENTRY_BYTES, MAX_EDIT_SEGMENTS,
};
pub use format::{
    FormatError, FormatTag, FormatVersion, UnsupportedVersion, VersionPolicy, VersionRange,
    VersionRejection, VersionVerdict,
};
pub use hash::{checksum32, hash64};
#[cfg(feature = "std")]
pub use integrity::{
    ArtifactRef, ArtifactRole, BudgetKind, BudgetUsage, ChainFault, Diagnostic, DiagnosticKind,
    GenerationFault, GenerationLayout, GenerationStatus, GenerationVerdict, HeaderFault,
    IntegrityBudget, IntegrityError, IntegrityReport, IntegrityScanner, IssueClass, JournalStatus,
    LogSegmentStatus, LogVerdict, ManifestRecord, ManifestStatus, RecordFault, RecoveryCandidate,
    RecoveryPoint, RecoverySource, SequenceLoss, TemporaryArtifact, DEFAULT_MAX_REPAIR_OPS,
    DEFAULT_MAX_SCAN_BYTES, DEFAULT_MAX_SCAN_FILES, DEFAULT_MAX_SCAN_WORK,
};
#[cfg(feature = "std")]
pub use journal_segments::{
    PruneOutcome, ReplayPlan, SegmentError, SegmentLimits, SegmentMeta, SegmentRecovery,
    SegmentRecoveryReason, SegmentWorldReport, SegmentedJournal, SegmentedWorld,
    DEFAULT_SEGMENT_LIMITS, SEGMENT_HEADER_LEN,
};
pub use log::{AppendOnlyLog, LogError, ObjectLogIter};
pub use migration::{
    ArchivePhase, ArchiveShape, ArchiveState, ArchiveVersions, CommittedArchive, InvariantKind,
    MigrationBudget, MigrationError, MigrationLimit, MigrationOutcome, MigrationPlan,
    MigrationRegistry, MigrationStep, MigrationUsage, PlannedStep, StagedArchive,
};
#[cfg(feature = "std")]
pub use persistent::{
    JournalLayout, PersistError, PersistentFault, PersistentReport, PersistentWorld,
};
pub use physics::{
    BodyKey, BodyMotion, BodySleep, PhysicsBody, PhysicsBudgetKind, PhysicsResidencySnapshot,
    PhysicsSegmentBudget, PhysicsSegmentError, RecoveryContinuity, RestoredPhysicsResidency,
    VelocityKind, MAX_ANGULAR_SPEED_RAD_S, MAX_LINEAR_SPEED_M_S, MAX_PHYSICS_BODIES,
    MAX_PHYSICS_CHECK_WORK, MAX_PHYSICS_SEGMENT_BYTES, PHYSICS_WORK_PER_BODY,
    QUATERNION_NORM_SQUARED_TOLERANCE, SLEEP_ANGULAR_SPEED_RAD_S, SLEEP_LINEAR_SPEED_M_S,
};
pub use physics_codec::{
    decode_archive, decode_archive_complete, decode_physics_frame, decode_physics_frame_versioned,
    encode_physics_frame, physics_frame_len, ArchiveBundle,
};
pub use prefab::{
    PrefabBudgetKind, PrefabFieldPath, PrefabFieldSegment, PrefabOverrideEntry, PrefabOverrideSet,
    PrefabPropertyOverride, PrefabSegmentBudget, PrefabSegmentError, PrefabStructuralOp,
    PrefabValue, MAX_PREFAB_CHECK_WORK, MAX_PREFAB_INSTANCES, MAX_PREFAB_SEGMENT_BYTES,
    PREFAB_WORK_PER_INSTANCE, PREFAB_WORK_PER_PROPERTY, PREFAB_WORK_PER_STRUCTURAL,
    RESERVED_LOCAL_BASE,
};
pub use prefab_codec::{decode_prefab_frame, decode_prefab_frame_versioned, encode_prefab_frame};
#[cfg(feature = "std")]
pub use repair::{plan_repair, RepairAction, RepairError, RepairItem, RepairPlan, RepairReceipt};
pub use scene::{
    EntityBinding, InstanceVariant, LocalInstanceId, RestoredSceneResidency, SceneBudgetKind,
    SceneGenerationExpectation, SceneResidencySnapshot, SceneSegmentBudget, SceneSegmentError,
    SceneTemplatePresence, SceneTreeKey, SceneTreeSnapshot, SectorKey, SectorResidency, TemplateId,
    MAX_INSTANCE_TIER, MAX_SCENE_ENTITY_BINDINGS, MAX_SCENE_SECTORS, MAX_SCENE_SEGMENT_BYTES,
    MAX_SCENE_TREES,
};
pub use scene_codec::{
    decode_checkpoint_bundle, decode_scene_frame, decode_scene_frame_versioned, encode_scene_frame,
    scene_frame_len, CheckpointBundle,
};
pub use snapshot_delta::{
    state_hash, DeltaBudget, ObjectDelta, SnapshotDelta, SnapshotDeltaError, DELTA_MAGIC,
    DELTA_VERSION, MAX_DELTA_BYTES, MAX_DELTA_CHAIN, MAX_DELTA_DECODE_WORK,
    MAX_DELTA_RECOVERY_BYTES,
};
pub use timeline::{Snapshot, Timeline, TimelineError};
pub use types::{
    ActorId, DeltaError, FieldId, FieldOverride, LogicalClock, ObjectState, OverrideDelta,
    OverrideValue, PersistentId, Transaction, TransactionId, ValueError, WorldState,
};

#[cfg(test)]
#[path = "../text/unit/tests.rs"]
mod tests;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/durable_tests.rs"]
mod durable_tests;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/integrity_repair_tests.rs"]
mod integrity_repair_tests;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/scene_tests.rs"]
mod scene_tests;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/snapshot_delta_tests.rs"]
mod snapshot_delta_tests;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/physics_tests.rs"]
mod physics_tests;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/archive_fixtures.rs"]
mod archive_fixtures;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/migration_tests.rs"]
mod migration_tests;

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/prefab_tests.rs"]
mod prefab_tests;
