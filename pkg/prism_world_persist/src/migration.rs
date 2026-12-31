//! Format-version migration for checkpoint archives.
//!
//! Every persisted artifact carries an explicit [`FormatVersion`]. When a build
//! raises the current version of an artifact it must still be able to read the
//! archives the previous builds wrote. This module owns that upgrade path:
//!
//! * [`MigrationStep`] is one pure `from → to` rewrite of an in-memory
//!   [`ArchiveState`]. A step never touches the filesystem and never panics; it
//!   either returns a migrated state or an error.
//! * [`MigrationRegistry`] holds the steps, plans a chain of *adjacent* upward
//!   steps for a set of versions, and executes that chain.
//! * [`StagedArchive`] and [`CommittedArchive`] are two distinct types. A
//!   staged archive is the in-memory result of a migration chain and carries no
//!   generation number, so it cannot be mistaken for a durable commit; only
//!   [`crate::CheckpointStore`] produces a [`CommittedArchive`], and it does so
//!   after the new generation file and manifest are on disk.
//!
//! # Ordering rules
//!
//! A registry accepts only steps that move exactly one version up
//! (`to == from + 1`). A step that would move sideways or down is rejected with
//! [`MigrationError::Downgrade`], a skipped version with
//! [`MigrationError::NonAdjacent`], and a second definition of the same edge
//! with [`MigrationError::DuplicateStep`]. Planning a chain that has no step for
//! the next version fails with [`MigrationError::MissingStep`] naming the step
//! that would have to exist, so a jump such as v1 → v3 is refused instead of
//! being approximated.
//!
//! # Invariants
//!
//! After every applied step the archive is re-checked with
//! [`MigrationRegistry::validate`]: the snapshot and the scene segment must
//! agree on their sequence, the scene structure must rebuild from its own
//! entries, and both frames must survive an encode/decode round trip at their
//! new version. Any failure aborts the whole chain, so a partially migrated
//! archive is never staged and the caller's state is left untouched.
//!
//! # Budgets
//!
//! [`MigrationBudget`] bounds the number of steps, the estimated work, and the
//! estimated bytes of a chain. The plan is rejected before any step runs, and
//! the running totals are re-checked after every applied step.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use crate::codec::{decode_snapshot_frame, encode_snapshot};
use crate::format::{FormatError, FormatTag, FormatVersion, UnsupportedVersion, VersionRange};
use crate::scene::{SceneResidencySnapshot, SceneSegmentBudget};
use crate::scene_codec::{decode_scene_frame_versioned, encode_scene_frame};
use crate::timeline::Snapshot;

/// Why a migration chain was rejected or failed.
///
/// The variants are exhaustive on purpose: a caller can tell a version problem
/// (too old, from a newer build, missing step) from a resource problem (budget)
/// and from a corruption problem (invariant) without parsing a message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MigrationError {
    /// No committed checkpoint exists, so there is nothing to migrate.
    NoCheckpoint,
    /// The target version is not above the source version.
    Downgrade {
        /// Artifact family the step belongs to.
        tag: FormatTag,
        /// Version the archive currently has.
        from: FormatVersion,
        /// Requested target version.
        to: FormatVersion,
    },
    /// The step does not advance exactly one version.
    NonAdjacent {
        /// Artifact family the step belongs to.
        tag: FormatTag,
        /// Version the step starts at.
        from: FormatVersion,
        /// Version the step claims to produce.
        to: FormatVersion,
    },
    /// Two steps claim the same `from → to` edge.
    DuplicateStep {
        /// Artifact family the step belongs to.
        tag: FormatTag,
        /// Version the step starts at.
        from: FormatVersion,
        /// Version the step produces.
        to: FormatVersion,
    },
    /// The chain needs a step that the registry does not define.
    MissingStep {
        /// Artifact family that is missing a step.
        tag: FormatTag,
        /// Version the chain reached.
        from: FormatVersion,
        /// Version the chain has to reach.
        to: FormatVersion,
        /// The step that would have been applied next.
        expected_next: FormatVersion,
    },
    /// The archive has a scene segment but the target does not, or the reverse.
    SceneTargetMismatch {
        /// Whether the source archive carries a scene segment.
        source_has_scene: bool,
        /// Whether the target versions describe a scene segment.
        target_has_scene: bool,
    },
    /// The source or target version is not readable, or not writable, here.
    Version(FormatError),
    /// One budget was exceeded.
    BudgetExceeded {
        /// Which budget was exceeded.
        limit: MigrationLimit,
        /// Usage reported by the plan.
        used: u64,
        /// Limit of that budget.
        allowed: u64,
    },
    /// The snapshot and the scene segment disagree on the sequence.
    SequenceMismatch {
        /// Sequence of the snapshot frame.
        snapshot: u64,
        /// Sequence of the scene segment.
        scene: u64,
    },
    /// An invariant failed after a step was applied.
    InvariantFailed {
        /// Invariant that failed.
        kind: InvariantKind,
        /// Artifact family that failed the check.
        tag: FormatTag,
    },
}

impl fmt::Display for MigrationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCheckpoint => formatter.write_str("no committed checkpoint to migrate"),
            Self::Downgrade { tag, from, to } => write!(
                formatter,
                "{tag} migration from {from} to {to} is not an upgrade"
            ),
            Self::NonAdjacent { tag, from, to } => write!(
                formatter,
                "{tag} migration from {from} to {to} skips a version"
            ),
            Self::DuplicateStep { tag, from, to } => write!(
                formatter,
                "{tag} migration from {from} to {to} is registered twice"
            ),
            Self::MissingStep {
                tag,
                from,
                to,
                expected_next,
            } => write!(
                formatter,
                "{tag} migration from {from} to {to} has no step from {from} to {expected_next}"
            ),
            Self::SceneTargetMismatch {
                source_has_scene,
                target_has_scene,
            } => write!(
                formatter,
                "scene segment cannot be migrated: source has scene {source_has_scene}, target {target_has_scene}"
            ),
            Self::Version(error) => fmt::Display::fmt(error, formatter),
            Self::BudgetExceeded {
                limit,
                used,
                allowed,
            } => write!(
                formatter,
                "migration exceeded the {limit} budget ({used} > {allowed})"
            ),
            Self::SequenceMismatch { snapshot, scene } => write!(
                formatter,
                "migrated scene sequence {scene} does not match snapshot sequence {snapshot}"
            ),
            Self::InvariantFailed { kind, tag } => {
                write!(formatter, "{tag} failed the {kind} invariant after migration")
            }
        }
    }
}

impl From<FormatError> for MigrationError {
    fn from(error: FormatError) -> Self {
        Self::Version(error)
    }
}

impl From<UnsupportedVersion> for MigrationError {
    fn from(unsupported: UnsupportedVersion) -> Self {
        Self::Version(FormatError::Unsupported(unsupported))
    }
}

/// One bounded resource of a migration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MigrationLimit {
    /// Number of applied steps.
    Steps,
    /// Estimated work units.
    Work,
    /// Estimated encoded bytes.
    Bytes,
}

impl MigrationLimit {
    /// Returns the stable label used in diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Steps => "steps",
            Self::Work => "work",
            Self::Bytes => "bytes",
        }
    }
}

impl fmt::Display for MigrationLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// One structural property every archive must satisfy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InvariantKind {
    /// The snapshot and the scene segment must carry the same sequence.
    SequenceAgreement,
    /// The scene structure must rebuild from its own sectors and trees.
    SceneReferences,
    /// Both frames must survive an encode/decode round trip.
    FrameRoundTrip,
}

impl InvariantKind {
    /// Returns the stable label used in diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SequenceAgreement => "sequence agreement",
            Self::SceneReferences => "scene references",
            Self::FrameRoundTrip => "frame round trip",
        }
    }
}

impl fmt::Display for InvariantKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// Versions of the two artifacts that make up one checkpoint generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArchiveVersions {
    snapshot: FormatVersion,
    scene: Option<FormatVersion>,
}

impl ArchiveVersions {
    /// Creates a version pair.
    pub const fn new(snapshot: FormatVersion, scene: Option<FormatVersion>) -> Self {
        Self { snapshot, scene }
    }

    /// Returns the versions the current build writes.
    pub const fn current() -> Self {
        Self {
            snapshot: FormatTag::Snapshot.current(),
            scene: Some(FormatTag::Scene.current()),
        }
    }

    /// Returns the snapshot frame version.
    pub const fn snapshot(self) -> FormatVersion {
        self.snapshot
    }

    /// Returns the scene segment version, when the archive has one.
    pub const fn scene(self) -> Option<FormatVersion> {
        self.scene
    }

    /// Returns the version of `tag`.
    pub const fn version_of(self, tag: FormatTag) -> Option<FormatVersion> {
        match tag {
            FormatTag::Snapshot => Some(self.snapshot),
            FormatTag::Scene => self.scene,
            // Physics and Prefab are not part of the versioned archive pair:
            // their `v1` is the first layout that has ever existed, so there is
            // no version to report and no migration edge to plan.
            FormatTag::Physics | FormatTag::Prefab => None,
        }
    }

    /// Returns whether every artifact present is already at its current version.
    ///
    /// An archive without a scene segment is current as soon as its snapshot is:
    /// no scene was written, so no scene version is missing.
    pub fn is_current(self) -> bool {
        self.snapshot == FormatTag::Snapshot.current()
            && self
                .scene
                .is_none_or(|scene| scene == FormatTag::Scene.current())
    }

    /// Classifies every version against the readable range of its family.
    ///
    /// # Errors
    ///
    /// Returns [`MigrationError::Version`] naming the first version this build
    /// cannot read.
    pub fn check_readable(self) -> Result<Self, MigrationError> {
        FormatTag::Snapshot.policy().check(self.snapshot)?;
        if let Some(scene) = self.scene {
            FormatTag::Scene.policy().check(scene)?;
        }
        Ok(self)
    }
}

impl fmt::Display for ArchiveVersions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.scene {
            Some(scene) => write!(formatter, "snapshot {} / scene {scene}", self.snapshot),
            None => write!(formatter, "snapshot {}", self.snapshot),
        }
    }
}

/// The in-memory artifacts of one checkpoint generation.
///
/// The state is exactly what the frames encode, so a migration step can be a
/// pure function of it. It carries no version: versions travel beside it in
/// [`ArchiveVersions`] so the same state can be described as v1 or v2 while the
/// chain is running.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArchiveState {
    snapshot: Snapshot,
    scene: Option<SceneResidencySnapshot>,
}

impl ArchiveState {
    /// Creates an archive state from the decoded halves.
    pub const fn new(snapshot: Snapshot, scene: Option<SceneResidencySnapshot>) -> Self {
        Self { snapshot, scene }
    }

    /// Returns the world snapshot.
    pub const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Returns the scene segment, when present.
    pub const fn scene(&self) -> Option<&SceneResidencySnapshot> {
        self.scene.as_ref()
    }

    /// Returns the sequence both halves must agree on.
    pub const fn sequence(&self) -> u64 {
        self.snapshot.sequence()
    }

    /// Consumes the state and returns both halves.
    pub fn into_parts(self) -> (Snapshot, Option<SceneResidencySnapshot>) {
        (self.snapshot, self.scene)
    }
}

/// Counts of the entries a migration has to walk.
///
/// The shape is derived from a decoded archive and drives the work and byte
/// estimate of a plan. It exists so the budget is a function of the archive, not
/// of a guess about the machine.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ArchiveShape {
    objects: u64,
    fields: u64,
    sectors: u64,
    trees: u64,
    bindings: u64,
}

impl ArchiveShape {
    /// Creates a shape from explicit counts.
    pub const fn new(objects: u64, fields: u64, sectors: u64, trees: u64, bindings: u64) -> Self {
        Self {
            objects,
            fields,
            sectors,
            trees,
            bindings,
        }
    }

    /// Counts the entries of a decoded archive.
    pub fn of(state: &ArchiveState) -> Self {
        let mut objects = 0_u64;
        let mut fields = 0_u64;
        for (_object, object_state) in state.snapshot().state().iter() {
            objects = objects.saturating_add(1);
            fields = fields.saturating_add(u64::try_from(object_state.len()).unwrap_or(u64::MAX));
        }
        let (sectors, trees, bindings) = match state.scene() {
            Some(scene) => (
                u64::try_from(scene.sectors().len()).unwrap_or(u64::MAX),
                u64::try_from(scene.trees().len()).unwrap_or(u64::MAX),
                scene.binding_count(),
            ),
            None => (0, 0, 0),
        };
        Self {
            objects,
            fields,
            sectors,
            trees,
            bindings,
        }
    }

    /// Returns the object count.
    pub const fn objects(self) -> u64 {
        self.objects
    }

    /// Returns the field-override count.
    pub const fn fields(self) -> u64 {
        self.fields
    }

    /// Returns the sector count.
    pub const fn sectors(self) -> u64 {
        self.sectors
    }

    /// Returns the tree count.
    pub const fn trees(self) -> u64 {
        self.trees
    }

    /// Returns the entity-binding count.
    pub const fn bindings(self) -> u64 {
        self.bindings
    }

    /// Returns the estimated work of one pass over the archive.
    ///
    /// One object costs two units, one field three, one sector one, one tree
    /// four, and one binding two: these weights follow the number of checks a
    /// step performs per entry, not the encoded size.
    pub const fn work(self) -> u64 {
        let objects = self.objects.saturating_mul(2);
        let fields = self.fields.saturating_mul(3);
        let trees = self.trees.saturating_mul(4);
        let bindings = self.bindings.saturating_mul(2);
        objects
            .saturating_add(fields)
            .saturating_add(self.sectors)
            .saturating_add(trees)
            .saturating_add(bindings)
    }

    /// Returns a conservative estimate of the encoded archive size.
    ///
    /// The estimate is the sum of the fixed payload bytes the codecs write for
    /// every entry plus the frame headers, rounded down. It is used only for
    /// budget accounting; the store re-checks the real encoded length before it
    /// writes anything.
    pub const fn bytes(self) -> u64 {
        let headers: u64 = 2 * (4 + 2 + 4 + 4);
        let objects = self.objects.saturating_mul(20);
        let fields = self.fields.saturating_mul(9);
        let sectors = self.sectors.saturating_mul(33);
        let trees = self.trees.saturating_mul(49);
        let bindings = self.bindings.saturating_mul(16);
        headers
            .saturating_add(objects)
            .saturating_add(fields)
            .saturating_add(sectors)
            .saturating_add(trees)
            .saturating_add(bindings)
    }
}

/// Resource usage of a planned or applied chain.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MigrationUsage {
    steps: u64,
    work: u64,
    bytes: u64,
}

impl MigrationUsage {
    /// Creates a usage record.
    pub const fn new(steps: u64, work: u64, bytes: u64) -> Self {
        Self { steps, work, bytes }
    }

    /// Returns the applied step count.
    pub const fn steps(self) -> u64 {
        self.steps
    }

    /// Returns the consumed work units.
    pub const fn work(self) -> u64 {
        self.work
    }

    /// Returns the estimated encoded bytes.
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    /// Adds one step worth of usage.
    fn plus_step(self, shape: ArchiveShape) -> Self {
        Self {
            steps: self.steps.saturating_add(1),
            work: self.work.saturating_add(shape.work()),
            bytes: self.bytes.saturating_add(shape.bytes()),
        }
    }
}

/// Upper bounds of one migration run.
///
/// The comparison is strict: a usage equal to the limit is accepted, one unit
/// above it is rejected. A budget of zero therefore forbids migration entirely
/// while a budget that matches the plan exactly still succeeds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MigrationBudget {
    max_steps: u64,
    max_work: u64,
    max_bytes: u64,
}

impl MigrationBudget {
    /// Creates an explicit budget.
    pub const fn new(max_steps: u64, max_work: u64, max_bytes: u64) -> Self {
        Self {
            max_steps,
            max_work,
            max_bytes,
        }
    }

    /// Returns the default budget for one checkpoint generation.
    ///
    /// Two artifacts times four adjacent versions, the work of a generation
    /// with a hundred thousand objects, and twice the largest generation the
    /// store accepts (`2 * MAX_CHECKPOINT_BYTES`, 128 MiB).
    pub const fn default_limits() -> Self {
        Self {
            max_steps: 8,
            max_work: 4_000_000,
            max_bytes: 128 * 1024 * 1024,
        }
    }

    /// Returns the step limit.
    pub const fn max_steps(self) -> u64 {
        self.max_steps
    }

    /// Returns the work limit.
    pub const fn max_work(self) -> u64 {
        self.max_work
    }

    /// Returns the byte limit.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }

    /// Rejects a usage that exceeds the step or work limit.
    ///
    /// The byte limit is deliberately not compared against
    /// [`MigrationUsage::bytes`]: that value is an estimate of the encoded
    /// archive, and variable-width values make any estimate either loose (it
    /// rejects a migration that would fit) or wrong. The store compares the
    /// limit against the real encoded generation length instead, still before
    /// the first write, and reports [`MigrationLimit::Bytes`] from there.
    ///
    /// # Errors
    ///
    /// Returns [`MigrationError::BudgetExceeded`] for the first exceeded limit
    /// in `steps`, `work` order.
    pub fn check(self, usage: MigrationUsage) -> Result<(), MigrationError> {
        if usage.steps() > self.max_steps {
            return Err(MigrationError::BudgetExceeded {
                limit: MigrationLimit::Steps,
                used: usage.steps(),
                allowed: self.max_steps,
            });
        }
        if usage.work() > self.max_work {
            return Err(MigrationError::BudgetExceeded {
                limit: MigrationLimit::Work,
                used: usage.work(),
                allowed: self.max_work,
            });
        }
        Ok(())
    }
}

impl Default for MigrationBudget {
    fn default() -> Self {
        Self::default_limits()
    }
}

/// One pure `from → to` rewrite of an artifact.
///
/// Implementations must be deterministic, allocation-bounded, and free of I/O:
/// the same state must always produce the same migrated state, and a failure
/// must leave the input untouched. The registry only calls a step whose
/// `target_version` is exactly one above its `source_version`.
pub trait MigrationStep {
    /// Returns the artifact family this step rewrites.
    fn artifact(&self) -> FormatTag;

    /// Returns the version the step reads.
    fn source_version(&self) -> FormatVersion;

    /// Returns the version the step produces.
    fn target_version(&self) -> FormatVersion;

    /// Rewrites the state from [`Self::source_version`] to [`Self::target_version`].
    ///
    /// # Errors
    ///
    /// Returns [`MigrationError`] when the state cannot be rewritten; the
    /// caller then keeps the original state and writes nothing.
    fn migrate(&self, state: &ArchiveState) -> Result<ArchiveState, MigrationError>;
}

/// One step of a planned chain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedStep {
    tag: FormatTag,
    from: FormatVersion,
    to: FormatVersion,
}

impl PlannedStep {
    /// Creates a planned step.
    pub const fn new(tag: FormatTag, from: FormatVersion, to: FormatVersion) -> Self {
        Self { tag, from, to }
    }

    /// Returns the artifact family.
    pub const fn tag(self) -> FormatTag {
        self.tag
    }

    /// Returns the version the step reads.
    pub const fn from(self) -> FormatVersion {
        self.from
    }

    /// Returns the version the step produces.
    pub const fn to(self) -> FormatVersion {
        self.to
    }
}

impl fmt::Display for PlannedStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {} -> {}", self.tag, self.from, self.to)
    }
}

/// The steps a migration has to apply, with the versions they start and end at.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MigrationPlan {
    source: ArchiveVersions,
    targets: ArchiveVersions,
    steps: Vec<PlannedStep>,
    usage: MigrationUsage,
}

impl MigrationPlan {
    /// Returns the versions the archive has now.
    pub const fn source(&self) -> ArchiveVersions {
        self.source
    }

    /// Returns the versions the chain produces.
    pub const fn targets(&self) -> ArchiveVersions {
        self.targets
    }

    /// Returns the planned steps in application order.
    pub fn steps(&self) -> &[PlannedStep] {
        &self.steps
    }

    /// Returns the estimated usage of the chain.
    pub const fn usage(&self) -> MigrationUsage {
        self.usage
    }

    /// Returns whether the archive is already at the target versions.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Returns how many steps the chain has.
    pub fn len(&self) -> usize {
        self.steps.len()
    }
}

impl fmt::Display for MigrationPlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} -> {} in {} step(s)",
            self.source,
            self.targets,
            self.steps.len()
        )
    }
}

/// The in-memory result of a migration chain.
///
/// A staged archive has no generation number and no path: it is only a decoded
/// state plus the versions it is described by. It therefore cannot be handed to
/// a recovery path as if it were durable. [`ArchivePhase`] reports
/// `COMMITTED == false` for this type, so the compiler enforces the difference
/// between staging and committing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StagedArchive {
    archive: ArchiveState,
    source: ArchiveVersions,
    versions: ArchiveVersions,
    usage: MigrationUsage,
}

impl StagedArchive {
    /// Creates a staged archive; only the registry calls this.
    fn new(
        archive: ArchiveState,
        source: ArchiveVersions,
        versions: ArchiveVersions,
        usage: MigrationUsage,
    ) -> Self {
        Self {
            archive,
            source,
            versions,
            usage,
        }
    }

    /// Returns the migrated state.
    pub const fn archive(&self) -> &ArchiveState {
        &self.archive
    }

    /// Returns the versions the chain started at.
    pub const fn source(&self) -> ArchiveVersions {
        self.source
    }

    /// Returns the versions the staged state is described by.
    pub const fn versions(&self) -> ArchiveVersions {
        self.versions
    }

    /// Returns the usage the chain consumed.
    pub const fn usage(&self) -> MigrationUsage {
        self.usage
    }

    /// Returns the world snapshot of the staged state.
    pub const fn snapshot(&self) -> &Snapshot {
        self.archive.snapshot()
    }

    /// Returns the scene segment of the staged state.
    pub const fn scene(&self) -> Option<&SceneResidencySnapshot> {
        self.archive.scene()
    }

    /// Consumes the staged archive and returns the state it carries.
    ///
    /// The store uses this to encode the new generation; the returned value is
    /// still uncommitted.
    pub fn into_archive(self) -> ArchiveState {
        self.archive
    }
}

impl ArchivePhase for StagedArchive {
    const COMMITTED: bool = false;
}

/// The durable result of a migration: a new committed generation.
///
/// The fields are only settable inside this crate and the constructor is
/// private, so the only way to obtain a `CommittedArchive` is
/// [`crate::CheckpointStore::migrate`] after it wrote and synced the new
/// generation and the manifest. Recovery therefore never sees a migrated state
/// that is not on disk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommittedArchive {
    generation: u64,
    sequence: u64,
    bytes_written: u64,
    versions: ArchiveVersions,
    usage: MigrationUsage,
}

impl CommittedArchive {
    /// Creates a committed archive record; only the checkpoint store calls this.
    #[cfg(feature = "std")]
    pub(crate) const fn new(
        generation: u64,
        sequence: u64,
        bytes_written: u64,
        versions: ArchiveVersions,
        usage: MigrationUsage,
    ) -> Self {
        Self {
            generation,
            sequence,
            bytes_written,
            versions,
            usage,
        }
    }

    /// Returns the generation number that now holds the migrated archive.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the sequence the committed generation covers.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns how many bytes the new generation file holds.
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Returns the versions the committed generation declares.
    pub const fn versions(&self) -> ArchiveVersions {
        self.versions
    }

    /// Returns the usage the chain consumed.
    pub const fn usage(&self) -> MigrationUsage {
        self.usage
    }
}

impl ArchivePhase for CommittedArchive {
    const COMMITTED: bool = true;
}

/// Distinguishes a staged archive from a committed one at the type level.
///
/// The associated constant is a compile-time answer to "is this on disk?"; the
/// store only reports [`CommittedArchive`] after the rename of the manifest,
/// and [`StagedArchive`] never implements it as `true`.
pub trait ArchivePhase {
    /// Whether values of this type describe a durable commit.
    const COMMITTED: bool;
}

/// The result of [`crate::CheckpointStore::migrate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MigrationOutcome {
    /// The archive was already at the current versions; nothing was written.
    AlreadyCurrent {
        /// Versions of the existing generation.
        versions: ArchiveVersions,
    },
    /// A new generation was committed with the migrated archive.
    Migrated(CommittedArchive),
}

impl MigrationOutcome {
    /// Returns the versions the archive had before the call.
    pub const fn versions(&self) -> ArchiveVersions {
        match self {
            Self::AlreadyCurrent { versions } => *versions,
            Self::Migrated(committed) => committed.versions(),
        }
    }

    /// Returns the committed generation, when one was written.
    pub const fn committed(&self) -> Option<&CommittedArchive> {
        match self {
            Self::AlreadyCurrent { .. } => None,
            Self::Migrated(committed) => Some(committed),
        }
    }

    /// Returns whether the call wrote nothing.
    pub const fn is_noop(&self) -> bool {
        matches!(self, Self::AlreadyCurrent { .. })
    }
}

impl fmt::Display for MigrationOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyCurrent { versions } => {
                write!(formatter, "archive already at {versions}")
            }
            Self::Migrated(committed) => write!(
                formatter,
                "migrated to generation {} at {}",
                committed.generation(),
                committed.versions()
            ),
        }
    }
}

/// The step table of one build.
///
/// A registry is built once per process and then used for planning and
/// execution. Steps are keyed by artifact family and source version, so a chain
/// is unambiguous: at most one step can follow a given version.
pub struct MigrationRegistry {
    steps: Vec<Box<dyn MigrationStep>>,
}

impl MigrationRegistry {
    /// Creates an empty registry.
    pub const fn new() -> Self {
        Self { steps: Vec::new() }
    }

    /// Creates the registry of the steps this build ships.
    pub fn with_standard_steps() -> Self {
        let mut registry = Self::new();
        let _ = registry.register(Box::new(SnapshotV1ToV2));
        let _ = registry.register(Box::new(SceneV1ToV2));
        registry
    }

    /// Registers one step.
    ///
    /// # Errors
    ///
    /// Returns [`MigrationError::Downgrade`] when the step does not move up,
    /// [`MigrationError::NonAdjacent`] when it skips a version, and
    /// [`MigrationError::DuplicateStep`] when the edge is already registered.
    pub fn register(&mut self, step: Box<dyn MigrationStep>) -> Result<(), MigrationError> {
        let tag = step.artifact();
        let from = step.source_version();
        let to = step.target_version();
        if to <= from {
            return Err(MigrationError::Downgrade { tag, from, to });
        }
        let Some(next) = from.next() else {
            return Err(MigrationError::NonAdjacent { tag, from, to });
        };
        if to != next {
            return Err(MigrationError::NonAdjacent { tag, from, to });
        }
        if self.lookup(tag, from).is_some() {
            return Err(MigrationError::DuplicateStep { tag, from, to });
        }
        self.steps.push(step);
        Ok(())
    }

    /// Returns the step that reads `from`, when one is registered.
    pub fn lookup(&self, tag: FormatTag, from: FormatVersion) -> Option<&dyn MigrationStep> {
        self.steps
            .iter()
            .find(|step| step.artifact() == tag && step.source_version() == from)
            .map(|step| step.as_ref())
    }

    /// Returns how many steps are registered.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Returns whether no step is registered.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Plans a chain from `source` to the current versions.
    ///
    /// # Errors
    ///
    /// Returns the first [`MigrationError`] hit while planning.
    pub fn plan(
        &self,
        source: ArchiveVersions,
        shape: ArchiveShape,
        budget: MigrationBudget,
    ) -> Result<MigrationPlan, MigrationError> {
        let targets = ArchiveVersions::new(
            FormatTag::Snapshot.current(),
            source.scene.map(|_| FormatTag::Scene.current()),
        );
        self.plan_to(source, targets, shape, budget)
    }

    /// Plans a chain from `source` to explicit `targets`.
    ///
    /// # Errors
    ///
    /// Returns [`MigrationError::Version`] when a version is unreadable,
    /// [`MigrationError::Downgrade`] when a target is below its source,
    /// [`MigrationError::MissingStep`] when the chain has a gap,
    /// [`MigrationError::SceneTargetMismatch`] when the scene presence differs,
    /// and [`MigrationError::BudgetExceeded`] when the plan is over budget.
    pub fn plan_to(
        &self,
        source: ArchiveVersions,
        targets: ArchiveVersions,
        shape: ArchiveShape,
        budget: MigrationBudget,
    ) -> Result<MigrationPlan, MigrationError> {
        source.check_readable()?;
        if source.scene.is_some() != targets.scene.is_some() {
            return Err(MigrationError::SceneTargetMismatch {
                source_has_scene: source.scene.is_some(),
                target_has_scene: targets.scene.is_some(),
            });
        }
        let mut steps = Vec::new();
        let mut usage = MigrationUsage::default();
        let mut current = source;
        for tag in [FormatTag::Snapshot, FormatTag::Scene] {
            let Some(mut from) = current.version_of(tag) else {
                continue;
            };
            let target = targets
                .version_of(tag)
                .ok_or(MigrationError::SceneTargetMismatch {
                    source_has_scene: source.scene.is_some(),
                    target_has_scene: targets.scene.is_some(),
                })?;
            if from == target {
                continue;
            }
            if from > target {
                return Err(MigrationError::Downgrade {
                    tag,
                    from,
                    to: target,
                });
            }
            while from < target {
                let Some(next) = from.next() else {
                    return Err(MigrationError::MissingStep {
                        tag,
                        from,
                        to: target,
                        expected_next: from,
                    });
                };
                if self.lookup(tag, from).is_none() {
                    return Err(MigrationError::MissingStep {
                        tag,
                        from,
                        to: target,
                        expected_next: next,
                    });
                }
                steps.push(PlannedStep::new(tag, from, next));
                usage = usage.plus_step(shape);
                from = next;
            }
            current = match tag {
                FormatTag::Snapshot => ArchiveVersions::new(target, current.scene()),
                FormatTag::Scene => ArchiveVersions::new(current.snapshot(), Some(target)),
                // Never planned: `plan_to` iterates the archive's own tags only.
                FormatTag::Physics | FormatTag::Prefab => current,
            };
        }
        budget.check(usage)?;
        Ok(MigrationPlan {
            source,
            targets,
            steps,
            usage,
        })
    }

    /// Applies a plan to a decoded archive and returns the staged result.
    ///
    /// Every step is validated as it is applied: the state must keep the
    /// sequence agreement, the scene must rebuild from its own entries, and both
    /// frames must round-trip at their new versions. The function is pure, so a
    /// failure leaves the input archive and the disk untouched.
    ///
    /// # Errors
    ///
    /// Returns [`MigrationError::MissingStep`] when a planned edge is gone,
    /// [`MigrationError::InvariantFailed`] when a check fails, and
    /// [`MigrationError::BudgetExceeded`] when the running usage exceeds
    /// `budget`.
    pub fn execute(
        &self,
        state: &ArchiveState,
        plan: &MigrationPlan,
        shape: ArchiveShape,
        budget: MigrationBudget,
    ) -> Result<StagedArchive, MigrationError> {
        let mut archive = state.clone();
        let mut versions = plan.source();
        let mut usage = MigrationUsage::default();
        for planned in plan.steps() {
            let tag = planned.tag();
            let step = self
                .lookup(tag, planned.from())
                .ok_or(MigrationError::MissingStep {
                    tag,
                    from: planned.from(),
                    to: planned.to(),
                    expected_next: planned.to(),
                })?;
            archive = step.migrate(&archive)?;
            versions = match tag {
                FormatTag::Snapshot => ArchiveVersions::new(planned.to(), versions.scene()),
                FormatTag::Scene => ArchiveVersions::new(versions.snapshot(), Some(planned.to())),
                // Never executed: no physics or prefab step is registered.
                FormatTag::Physics | FormatTag::Prefab => versions,
            };
            self.validate(&archive, versions)?;
            usage = usage.plus_step(shape);
            budget.check(usage)?;
        }
        if versions != plan.targets() {
            return Err(MigrationError::InvariantFailed {
                kind: InvariantKind::SequenceAgreement,
                tag: FormatTag::Snapshot,
            });
        }
        Ok(StagedArchive::new(archive, plan.source(), versions, usage))
    }

    /// Checks every structural invariant of an archive at `versions`.
    ///
    /// # Errors
    ///
    /// Returns [`MigrationError::SequenceMismatch`] when the halves disagree,
    /// [`MigrationError::InvariantFailed`] when the scene does not rebuild or a
    /// frame does not round-trip, and [`MigrationError::Version`] when the
    /// declared versions are not readable.
    pub fn validate(
        &self,
        state: &ArchiveState,
        versions: ArchiveVersions,
    ) -> Result<(), MigrationError> {
        versions.check_readable()?;
        if let Some(scene) = state.scene() {
            if scene.sequence() != state.sequence() {
                return Err(MigrationError::SequenceMismatch {
                    snapshot: state.sequence(),
                    scene: scene.sequence(),
                });
            }
            let rebuilt = SceneResidencySnapshot::new(
                scene.sequence(),
                scene.sectors().to_vec(),
                scene.trees().to_vec(),
            )
            .map_err(|_| MigrationError::InvariantFailed {
                kind: InvariantKind::SceneReferences,
                tag: FormatTag::Scene,
            })?;
            if &rebuilt != scene {
                return Err(MigrationError::InvariantFailed {
                    kind: InvariantKind::SceneReferences,
                    tag: FormatTag::Scene,
                });
            }
        }
        let encoded =
            encode_snapshot(state.snapshot()).map_err(|_| MigrationError::InvariantFailed {
                kind: InvariantKind::FrameRoundTrip,
                tag: FormatTag::Snapshot,
            })?;
        let decoded =
            decode_snapshot_frame(&encoded).map_err(|_| MigrationError::InvariantFailed {
                kind: InvariantKind::FrameRoundTrip,
                tag: FormatTag::Snapshot,
            })?;
        // The encoders write the current version, so the declared version can
        // only be compared once the chain has actually reached it; before that
        // the content round-trip is the invariant that must hold.
        let snapshot_version_ok = versions.snapshot() != FormatTag::Snapshot.current()
            || decoded.version() == versions.snapshot();
        if decoded.snapshot() != state.snapshot() || !snapshot_version_ok {
            return Err(MigrationError::InvariantFailed {
                kind: InvariantKind::FrameRoundTrip,
                tag: FormatTag::Snapshot,
            });
        }
        if let (Some(scene), Some(expected)) = (state.scene(), versions.scene()) {
            let encoded = encode_scene_frame(scene, SceneSegmentBudget::DEFAULT).map_err(|_| {
                MigrationError::InvariantFailed {
                    kind: InvariantKind::FrameRoundTrip,
                    tag: FormatTag::Scene,
                }
            })?;
            let (decoded, version) =
                decode_scene_frame_versioned(&encoded, SceneSegmentBudget::DEFAULT).map_err(
                    |_| MigrationError::InvariantFailed {
                        kind: InvariantKind::FrameRoundTrip,
                        tag: FormatTag::Scene,
                    },
                )?;
            let scene_version_ok = expected != FormatTag::Scene.current() || version == expected;
            if &decoded != scene || !scene_version_ok {
                return Err(MigrationError::InvariantFailed {
                    kind: InvariantKind::FrameRoundTrip,
                    tag: FormatTag::Scene,
                });
            }
        }
        Ok(())
    }

    /// Returns the readable range of `tag`.
    pub fn readable_range(tag: FormatTag) -> VersionRange {
        tag.policy().readable()
    }
}

impl Default for MigrationRegistry {
    fn default() -> Self {
        Self::with_standard_steps()
    }
}

impl fmt::Debug for MigrationRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MigrationRegistry")
            .field("steps", &self.steps.len())
            .finish()
    }
}

/// Snapshot version 1 → version 2: the header gains the explicit version.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SnapshotV1ToV2;

impl MigrationStep for SnapshotV1ToV2 {
    fn artifact(&self) -> FormatTag {
        FormatTag::Snapshot
    }

    fn source_version(&self) -> FormatVersion {
        FormatVersion::FIRST
    }

    fn target_version(&self) -> FormatVersion {
        FormatVersion::new(2)
    }

    fn migrate(&self, state: &ArchiveState) -> Result<ArchiveState, MigrationError> {
        Ok(state.clone())
    }
}

/// Scene version 1 → version 2: the frame marker moves from `PWS1` to `PWS2`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SceneV1ToV2;

impl MigrationStep for SceneV1ToV2 {
    fn artifact(&self) -> FormatTag {
        FormatTag::Scene
    }

    fn source_version(&self) -> FormatVersion {
        FormatVersion::FIRST
    }

    fn target_version(&self) -> FormatVersion {
        FormatVersion::new(2)
    }

    fn migrate(&self, state: &ArchiveState) -> Result<ArchiveState, MigrationError> {
        Ok(state.clone())
    }
}
