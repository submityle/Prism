//! Capacity management and crash-safe garbage collection for a build output
//! directory.
//!
//! The store never removes anything on its own: content-addressed blobs,
//! revision metadata and packaged runtime containers accumulate until a caller
//! asks for collection. This module turns a deterministic [`AssetInventory`]
//! into a deterministic [`GcPlan`], then executes that plan so that an
//! interruption can never leave the content-addressed store half deleted.
//!
//! # What is protected
//!
//! A revision is *retained*, and therefore never collected, when any of these
//! holds:
//!
//! * it is the revision named by `CURRENT`;
//! * an in-progress build marker covers it ([`BuildInProgressGuard`]);
//! * it is one of the newest [`GcPolicy::retain_revisions`] revisions.
//!
//! Only a revision outside that set is evicted, and only once its metadata is
//! gone does its exclusive blob set become unreachable. A blob referenced by a
//! retained revision is never collected, so the invariant
//! [`AssetInventory::missing_references`] stays empty across any interruption.
//!
//! # Crash safety
//!
//! Collection has three phases and never deletes in place:
//!
//! 1. revision metadata is renamed into `gc/quarantine/<fingerprint>/`,
//! 2. packaged runtime containers are renamed into the same subtree,
//! 3. unreachable blobs are renamed into the same subtree.
//!
//! A rename within one file system either happens or does not, so every file is
//! always fully at its old or its new location. Only after the whole move
//! succeeds are the quarantined files unlinked, and [`recover`] removes an
//! interrupted quarantine subtree on the next run. Because blobs move last, an
//! interruption leaves at worst an evicted revision whose blobs are still
//! present — never a retained revision with a missing blob.
//!
//! # Budgets
//!
//! Four budgets bound one run, and all four are fail-closed: a plan whose
//! requirements exceed any configured budget is rejected before the first
//! write, so a rejected run leaves the directory byte-for-byte unchanged.
//!
//! | Budget | Requirement |
//! | --- | --- |
//! | file count | managed files observed by the scan |
//! | total bytes | bytes the plan would delete |
//! | deletions | files the plan would delete |
//! | work | scanned entries + twice the deletions + leftover quarantined files |

use crate::inventory::{
    AssetInventory, BlobRecord, InventoryError, InventoryPolicy, RevisionRecord,
};
use crate::types::{BuildRevision, ContentHash};
use alloc::collections::{BTreeMap, BTreeSet};
use fs4::fs_std::FileExt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Directory, below the cache root, holding cache-maintenance state.
const GC_DIRECTORY: &str = "gc";
/// Directory, below [`GC_DIRECTORY`], holding quarantined deletions.
const QUARANTINE_DIRECTORY: &str = "quarantine";
/// Directory, below [`GC_DIRECTORY`], holding in-progress build markers.
const MARKER_DIRECTORY: &str = "markers";
/// Suffix of an in-progress build marker file.
const MARKER_SUFFIX: &str = ".in-progress";
/// Magic prefix of the canonical plan encoding.
const PLAN_MAGIC: &[u8] = b"PRISM-CACHE-GC-PLAN\0\x01";
/// Number of hexadecimal characters of a plan fingerprint used as a
/// quarantine directory name.
const QUARANTINE_NAME_LEN: usize = 16;

/// The four independent budgets that bound one collection run.
///
/// Every field is an upper bound. A requirement above its budget rejects the
/// run before any write, so a budget can never be silently exceeded by a
/// partial execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GcBudget {
    /// Maximum managed files the scan may observe.
    pub max_files: u64,
    /// Maximum bytes the plan may delete.
    pub max_bytes: u64,
    /// Maximum files the plan may delete.
    pub max_deletions: u64,
    /// Maximum work units the run may spend.
    pub max_work: u64,
}

impl Default for GcBudget {
    fn default() -> Self {
        Self {
            max_files: u64::MAX,
            max_bytes: u64::MAX,
            max_deletions: u64::MAX,
            max_work: u64::MAX,
        }
    }
}

impl GcBudget {
    /// A budget that admits any requirement.
    #[must_use]
    pub fn unbounded() -> Self {
        Self::default()
    }

    /// The configured value of one budgeted field.
    #[must_use]
    pub fn configured(&self, field: GcBudgetField) -> u64 {
        match field {
            GcBudgetField::Files => self.max_files,
            GcBudgetField::Bytes => self.max_bytes,
            GcBudgetField::Deletions => self.max_deletions,
            GcBudgetField::Work => self.max_work,
        }
    }
}

/// One of the four budgets, named so a rejection says which one failed.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum GcBudgetField {
    /// Managed file count.
    Files,
    /// Deleted bytes.
    Bytes,
    /// Deleted file count.
    Deletions,
    /// Work units.
    Work,
}

impl GcBudgetField {
    /// Stable identifier used in error messages and reports.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Files => "files",
            Self::Bytes => "bytes",
            Self::Deletions => "deletions",
            Self::Work => "work",
        }
    }
}

/// What one collection run would need from the four budgets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GcRequirements {
    /// Managed files observed by the scan.
    pub files: u64,
    /// Bytes the plan would delete.
    pub bytes: u64,
    /// Files the plan would delete.
    pub deletions: u64,
    /// Work units the run would spend.
    pub work: u64,
}

impl GcRequirements {
    /// The requirement of one budgeted field.
    #[must_use]
    pub fn required(&self, field: GcBudgetField) -> u64 {
        match field {
            GcBudgetField::Files => self.files,
            GcBudgetField::Bytes => self.bytes,
            GcBudgetField::Deletions => self.deletions,
            GcBudgetField::Work => self.work,
        }
    }
}

/// Tuning input for [`plan`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GcPolicy {
    /// Newest committed revisions to keep in addition to `CURRENT` and any
    /// marker-protected revision.
    pub retain_revisions: u64,
    /// Minimum age of an unreachable blob before it may be collected. Guards
    /// against a blob staged by a build that has not published yet.
    pub min_blob_age: Duration,
    /// Target size of the retained set. When set, the newest revisions of the
    /// retain window are evicted oldest-first until the retained bytes fit, but
    /// `CURRENT` and marker-protected revisions are never evicted.
    pub max_total_bytes: Option<u64>,
    /// Whether a marker whose process is gone may be ignored. Defaults to
    /// `false`: an abandoned marker keeps protecting its revision until a
    /// caller asks otherwise, which is the safe direction across a crash.
    pub reclaim_stale_markers: bool,
    /// Budgets bounding this run.
    pub budget: GcBudget,
}

impl Default for GcPolicy {
    fn default() -> Self {
        Self {
            retain_revisions: 1,
            min_blob_age: Duration::ZERO,
            max_total_bytes: None,
            reclaim_stale_markers: false,
            budget: GcBudget::unbounded(),
        }
    }
}

/// Why a plan proposes no deletions at all.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GcDeferral {
    /// A manifest exists that the journal does not bind to a committed
    /// transaction. Its references are unknown, so nothing is collected.
    PendingPublication,
}

impl GcDeferral {
    /// Stable identifier used in reports.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PendingPublication => "pending-publication",
        }
    }
}

/// A rejection or failure raised while planning or executing a collection.
#[derive(Debug)]
pub enum GcError {
    /// The cache directory could not be read.
    Inventory(InventoryError),
    /// A requirement exceeded its configured budget; nothing was written.
    BudgetExceeded {
        /// Which budget rejected the run.
        field: GcBudgetField,
        /// Configured limit.
        configured: u64,
        /// Required value.
        required: u64,
    },
    /// A committed revision references a blob that is not on disk.
    Inconsistent {
        /// Number of missing references.
        missing: usize,
    },
    /// The directory changed between planning and execution; nothing was
    /// written.
    Changed,
    /// A planned file could not be moved into quarantine.
    DeletionFailed {
        /// Files moved successfully before the failure.
        moved: u64,
        /// Underlying cause.
        cause: io::Error,
    },
    /// Quarantined files could not be unlinked. They remain recoverable.
    Incomplete {
        /// Files still quarantined.
        remaining: u64,
        /// Underlying cause.
        cause: io::Error,
    },
    /// A marker could not be created or locked.
    Marker(io::Error),
    /// A directory operation failed.
    Io(io::Error),
}

impl std::fmt::Display for GcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inventory(error) => write!(f, "cache collection could not scan: {error}"),
            Self::BudgetExceeded {
                field,
                configured,
                required,
            } => write!(
                f,
                "cache collection requires {} {required}, above the configured budget {configured}",
                field.as_str()
            ),
            Self::Inconsistent { missing } => write!(
                f,
                "cache collection refused: {missing} committed references have no blob on disk"
            ),
            Self::Changed => write!(
                f,
                "cache collection refused: the directory changed after the plan was made"
            ),
            Self::DeletionFailed { moved, cause } => write!(
                f,
                "cache collection moved {moved} files into quarantine before failing: {cause}"
            ),
            Self::Incomplete { remaining, cause } => write!(
                f,
                "cache collection left {remaining} files quarantined: {cause}"
            ),
            Self::Marker(error) => {
                write!(f, "cache collection could not take a build marker: {error}")
            }
            Self::Io(error) => write!(f, "cache collection I/O error: {error}"),
        }
    }
}

impl std::error::Error for GcError {}

impl From<InventoryError> for GcError {
    fn from(value: InventoryError) -> Self {
        Self::Inventory(value)
    }
}

impl From<io::Error> for GcError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// One planned relocation into the quarantine directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GcDeletion {
    /// One regular file, named relative to the cache root.
    File {
        /// Path relative to the cache root.
        relative: PathBuf,
        /// Exact byte length.
        byte_len: u64,
    },
    /// A whole directory tree, named relative to the cache root.
    Tree {
        /// Path relative to the cache root.
        relative: PathBuf,
        /// Files below the tree.
        files: u64,
        /// Bytes below the tree.
        byte_len: u64,
    },
}

impl GcDeletion {
    /// Path of this deletion relative to the cache root.
    #[must_use]
    pub fn relative(&self) -> &Path {
        match self {
            Self::File { relative, .. } | Self::Tree { relative, .. } => relative,
        }
    }

    /// Files removed by this deletion.
    #[must_use]
    pub fn files(&self) -> u64 {
        match self {
            Self::File { .. } => 1,
            Self::Tree { files, .. } => *files,
        }
    }

    /// Bytes removed by this deletion.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        match self {
            Self::File { byte_len, .. } | Self::Tree { byte_len, .. } => *byte_len,
        }
    }

    /// Ordering phase: metadata, then runtime trees, then blobs.
    fn phase(&self) -> u8 {
        match self {
            Self::File { relative, .. } if relative.starts_with("revisions") => 0,
            Self::Tree { .. } => 1,
            Self::File { .. } => 2,
        }
    }
}

/// A deterministic collection plan.
///
/// A plan is a value: it records what would be deleted, what would be kept, and
/// what the run would cost. [`apply`] re-derives the plan and refuses to run
/// unless the fingerprint still matches, so a dry run and a real run over the
/// same state delete the same set.
#[derive(Clone, Debug)]
pub struct GcPlan {
    policy: GcPolicy,
    inventory_fingerprint: ContentHash,
    retained: Vec<BuildRevision>,
    evicted: Vec<BuildRevision>,
    deletions: Vec<GcDeletion>,
    requirements: GcRequirements,
    retained_bytes: u64,
    capacity_unmet: bool,
    deferred: Option<GcDeferral>,
    fingerprint: ContentHash,
}

impl GcPlan {
    /// Policy this plan was derived from.
    #[must_use]
    pub fn policy(&self) -> &GcPolicy {
        &self.policy
    }

    /// Identity fingerprint of the directory this plan describes.
    #[must_use]
    pub fn inventory_fingerprint(&self) -> ContentHash {
        self.inventory_fingerprint
    }

    /// Revisions this plan keeps, ascending.
    #[must_use]
    pub fn retained(&self) -> &[BuildRevision] {
        &self.retained
    }

    /// Revisions this plan collects, ascending.
    #[must_use]
    pub fn evicted(&self) -> &[BuildRevision] {
        &self.evicted
    }

    /// Planned relocations, in execution order.
    #[must_use]
    pub fn deletions(&self) -> &[GcDeletion] {
        &self.deletions
    }

    /// Bytes of the retained set after this plan runs.
    #[must_use]
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    /// What this run needs from the four budgets.
    #[must_use]
    pub fn requirements(&self) -> GcRequirements {
        self.requirements
    }

    /// True when `CURRENT` alone already exceeds [`GcPolicy::max_total_bytes`].
    ///
    /// The plan still runs — it collects everything it is allowed to — and the
    /// caller learns that the target cannot be reached without deleting the
    /// visible revision, which this module never does.
    #[must_use]
    pub fn capacity_unmet(&self) -> bool {
        self.capacity_unmet
    }

    /// Set when the directory cannot be collected safely right now.
    #[must_use]
    pub fn deferred(&self) -> Option<GcDeferral> {
        self.deferred
    }

    /// True when the plan would write nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.deletions.is_empty()
    }

    /// Stable digest of this plan.
    ///
    /// Two plans over the same directory state and policy share it, which is
    /// what makes a dry run verifiable against the run that followed it.
    #[must_use]
    pub fn fingerprint(&self) -> ContentHash {
        self.fingerprint
    }
}

/// The result of an executed plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GcReport {
    /// Fingerprint of the plan that ran.
    pub fingerprint: ContentHash,
    /// Revisions kept.
    pub retained: Vec<BuildRevision>,
    /// Revisions collected.
    pub evicted: Vec<BuildRevision>,
    /// Blobs collected.
    pub deleted_blobs: Vec<ContentHash>,
    /// Files deleted.
    pub deleted_files: u64,
    /// Bytes deleted.
    pub deleted_bytes: u64,
    /// Leftover quarantined files cleaned up before the run.
    pub recovered_files: u64,
    /// Bytes of the leftovers cleaned up before the run.
    pub recovered_bytes: u64,
    /// True when `CURRENT` alone still exceeds the target size.
    pub capacity_unmet: bool,
}

impl GcReport {
    /// True when the run removed nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.deleted_files == 0 && self.recovered_files == 0
    }
}

/// Derives a collection plan without writing anything.
///
/// # Errors
///
/// Returns [`GcError::Inventory`] when the directory cannot be read,
/// [`GcError::Inconsistent`] when a committed reference has no blob on disk, and
/// [`GcError::BudgetExceeded`] when the plan does not fit the configured
/// budgets.
pub fn plan(root: impl AsRef<Path>, policy: &GcPolicy) -> Result<GcPlan, GcError> {
    let inventory = AssetInventory::scan(root.as_ref(), &InventoryPolicy::default())?;
    build_plan(&inventory, policy)
}

fn build_plan(inventory: &AssetInventory, policy: &GcPolicy) -> Result<GcPlan, GcError> {
    let missing = inventory.missing_references();
    if !missing.is_empty() {
        return Err(GcError::Inconsistent {
            missing: missing.len(),
        });
    }

    let mut base = BTreeSet::new();
    if let Some(current) = inventory.current() {
        base.insert(current);
    }
    for marker in inventory.markers() {
        if marker.live || !policy.reclaim_stale_markers {
            base.insert(marker.revision);
        }
    }

    let mut retained = base.clone();
    for record in inventory
        .revisions()
        .iter()
        .rev()
        .take(usize::try_from(policy.retain_revisions).unwrap_or(usize::MAX))
    {
        retained.insert(record.revision);
    }

    // The retain window is advisory: it is the only part of the retained set a
    // size target may shrink.
    let mut window = retained.difference(&base).copied().collect::<Vec<_>>();
    let mut capacity_unmet = false;
    if let Some(target) = policy.max_total_bytes {
        while inventory.retained_bytes(&retained) > target {
            let Some(oldest) = window.first().copied() else {
                capacity_unmet = true;
                break;
            };
            window.remove(0);
            retained.remove(&oldest);
        }
    }

    let mut evicted = Vec::new();
    for record in inventory.revisions() {
        if !retained.contains(&record.revision) {
            evicted.push(record.revision);
        }
    }

    let mut deletions = Vec::new();
    for revision in &evicted {
        if let Some(record) = inventory.revision(*revision) {
            collect_revision_files(record, &mut deletions);
        }
    }
    for revision in inventory.orphan_runtime() {
        // A runtime tree without metadata cannot be reached by any revision.
        deletions.push(GcDeletion::Tree {
            relative: runtime_relative(*revision),
            files: 0,
            byte_len: 0,
        });
    }
    let now = now_nanos();
    for blob in inventory.blobs() {
        if blob
            .referenced_by
            .iter()
            .any(|owner| retained.contains(owner))
        {
            continue;
        }
        if !is_collectable(blob, now, policy.min_blob_age) {
            continue;
        }
        deletions.push(GcDeletion::File {
            relative: blob_relative(blob.hash),
            byte_len: blob.byte_len,
        });
    }
    deletions.sort_by(|left, right| {
        left.phase()
            .cmp(&right.phase())
            .then_with(|| left.relative().cmp(right.relative()))
    });

    let mut files = 0_u64;
    let mut bytes = 0_u64;
    for deletion in &deletions {
        files = files.saturating_add(deletion.files());
        bytes = bytes.saturating_add(deletion.byte_len());
    }
    let (quarantined_files, _) = inventory.quarantined();
    let totals = inventory.totals();
    let requirements = GcRequirements {
        files: totals.managed_files(),
        bytes,
        deletions: files,
        work: totals
            .scanned_entries
            .saturating_add(files.saturating_mul(2))
            .saturating_add(quarantined_files),
    };
    check_budget(requirements, &policy.budget)?;

    let deferred = if inventory.pending_publications().is_empty() {
        None
    } else {
        Some(GcDeferral::PendingPublication)
    };
    let mut plan = GcPlan {
        policy: policy.clone(),
        inventory_fingerprint: inventory.identity_fingerprint(),
        retained: retained.iter().copied().collect(),
        evicted,
        deletions,
        requirements,
        retained_bytes: inventory.retained_bytes(&retained),
        capacity_unmet,
        deferred,
        fingerprint: ContentHash::digest(b""),
    };
    if deferred.is_some() {
        // A deferred plan must not propose work of any kind.
        plan.deletions.clear();
        plan.evicted.clear();
        plan.requirements.deletions = 0;
        plan.requirements.bytes = 0;
    }
    plan.fingerprint = ContentHash::digest(&plan.canonical_bytes());
    Ok(plan)
}

fn collect_revision_files(record: &RevisionRecord, deletions: &mut Vec<GcDeletion>) {
    deletions.push(GcDeletion::File {
        relative: manifest_relative(record.revision),
        byte_len: record.manifest_bytes,
    });
    if let Some(bytes) = record.publication_bytes {
        deletions.push(GcDeletion::File {
            relative: publication_relative(record.revision),
            byte_len: bytes,
        });
    }
    if record.runtime_files > 0 {
        deletions.push(GcDeletion::Tree {
            relative: runtime_relative(record.revision),
            files: record.runtime_files,
            byte_len: record.runtime_bytes,
        });
    }
}

fn is_collectable(blob: &BlobRecord, now: u64, min_age: Duration) -> bool {
    let age = now.saturating_sub(u64::try_from(blob.last_access.as_nanos()).unwrap_or(u64::MAX));
    age >= u64::try_from(min_age.as_nanos()).unwrap_or(u64::MAX)
}

fn check_budget(requirements: GcRequirements, budget: &GcBudget) -> Result<(), GcError> {
    for field in [
        GcBudgetField::Files,
        GcBudgetField::Bytes,
        GcBudgetField::Deletions,
        GcBudgetField::Work,
    ] {
        let required = requirements.required(field);
        let configured = budget.configured(field);
        if required > configured {
            return Err(GcError::BudgetExceeded {
                field,
                configured,
                required,
            });
        }
    }
    Ok(())
}

impl GcPlan {
    fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(PLAN_MAGIC);
        out.extend_from_slice(&self.inventory_fingerprint.0);
        out.extend_from_slice(&self.policy.retain_revisions.to_le_bytes());
        out.extend_from_slice(
            &u64::try_from(self.policy.min_blob_age.as_nanos())
                .unwrap_or(u64::MAX)
                .to_le_bytes(),
        );
        match self.policy.max_total_bytes {
            Some(target) => {
                out.push(1);
                out.extend_from_slice(&target.to_le_bytes());
            }
            None => out.push(0),
        }
        out.push(u8::from(self.policy.reclaim_stale_markers));
        out.push(u8::from(self.capacity_unmet));
        out.extend_from_slice(&self.retained_bytes.to_le_bytes());
        out.extend_from_slice(&count(self.retained.len()).to_le_bytes());
        for revision in &self.retained {
            out.extend_from_slice(&revision.0.to_le_bytes());
        }
        out.extend_from_slice(&count(self.evicted.len()).to_le_bytes());
        for revision in &self.evicted {
            out.extend_from_slice(&revision.0.to_le_bytes());
        }
        out.extend_from_slice(&count(self.deletions.len()).to_le_bytes());
        for deletion in &self.deletions {
            out.push(deletion.phase());
            out.push(match deletion {
                GcDeletion::File { .. } => 0,
                GcDeletion::Tree { .. } => 1,
            });
            let text = deletion.relative().to_string_lossy();
            out.extend_from_slice(&count(text.len()).to_le_bytes());
            out.extend_from_slice(text.as_bytes());
            out.extend_from_slice(&deletion.files().to_le_bytes());
            out.extend_from_slice(&deletion.byte_len().to_le_bytes());
        }
        out.extend_from_slice(&self.requirements.files.to_le_bytes());
        out.extend_from_slice(&self.requirements.bytes.to_le_bytes());
        out.extend_from_slice(&self.requirements.deletions.to_le_bytes());
        out.extend_from_slice(&self.requirements.work.to_le_bytes());
        match self.deferred {
            Some(deferral) => {
                out.push(1);
                out.push(match deferral {
                    GcDeferral::PendingPublication => 0,
                });
            }
            None => out.push(0),
        }
        out
    }
}

/// Executes a plan, moving every planned entry into quarantine before deleting.
///
/// The plan is re-derived from the current directory first; a mismatch in the
/// identity fingerprint or in the plan fingerprint returns [`GcError::Changed`]
/// with nothing written, which is what makes a dry run trustworthy.
///
/// # Errors
///
/// Returns [`GcError::Changed`] when the directory no longer matches the plan,
/// [`GcError::DeletionFailed`] when a relocation fails, and
/// [`GcError::Incomplete`] when quarantined files cannot be unlinked.
pub fn apply(root: impl AsRef<Path>, plan: &GcPlan) -> Result<GcReport, GcError> {
    let root = root.as_ref();
    let inventory = AssetInventory::scan(root, &InventoryPolicy::default())?;
    if inventory.identity_fingerprint() != plan.inventory_fingerprint {
        return Err(GcError::Changed);
    }
    let current = build_plan(&inventory, &plan.policy)?;
    if current.fingerprint != plan.fingerprint {
        return Err(GcError::Changed);
    }

    let (recovered_files, recovered_bytes) = empty_quarantine(root)?;

    let mut report = GcReport {
        fingerprint: plan.fingerprint,
        retained: plan.retained.clone(),
        evicted: plan.evicted.clone(),
        deleted_blobs: Vec::new(),
        deleted_files: 0,
        deleted_bytes: 0,
        recovered_files,
        recovered_bytes,
        capacity_unmet: plan.capacity_unmet,
    };
    if plan.deletions.is_empty() {
        return Ok(report);
    }

    let quarantine = root
        .join(GC_DIRECTORY)
        .join(QUARANTINE_DIRECTORY)
        .join(quarantine_name(plan.fingerprint));
    let mut moved = 0_u64;
    for deletion in &plan.deletions {
        let source = root.join(deletion.relative());
        let destination = quarantine.join(deletion.relative());
        if let Some(parent) = destination.parent()
            && let Err(cause) = fs::create_dir_all(parent)
        {
            return Err(GcError::DeletionFailed { moved, cause });
        }
        if let Err(cause) = fs::rename(&source, &destination) {
            return Err(GcError::DeletionFailed { moved, cause });
        }
        moved = moved.saturating_add(deletion.files());
        report.deleted_files = report.deleted_files.saturating_add(deletion.files());
        report.deleted_bytes = report.deleted_bytes.saturating_add(deletion.byte_len());
        if let GcDeletion::File { relative, .. } = deletion
            && relative.starts_with("cas")
            && let Some(hash) = hash_from_relative(relative)
        {
            report.deleted_blobs.push(hash);
        }
    }
    sync_directories(&quarantine);
    prune_empty_directories(root, &plan.deletions);
    report.deleted_blobs.sort();

    // Every moved file is unlinked here; a failure inside keeps the rest
    // recoverable by the next run instead of hiding the problem.
    let _ = empty_quarantine(root)?;
    Ok(report)
}

/// Removes every leftover file in the quarantine directory.
///
/// Only files this module moved there are ever present, so anything found is by
/// definition garbage from an interrupted run.
///
/// # Errors
///
/// Returns [`GcError::Incomplete`] when a quarantined file cannot be removed.
pub fn recover(root: impl AsRef<Path>) -> Result<(u64, u64), GcError> {
    let root = root.as_ref();
    let (files, _) = count_quarantined(root)?;
    let (removed, removed_bytes) = empty_quarantine(root)?;
    if removed != files {
        return Err(GcError::Incomplete {
            remaining: files.saturating_sub(removed),
            cause: io::Error::other("quarantine could not be emptied"),
        });
    }
    Ok((removed, removed_bytes))
}

fn count_quarantined(root: &Path) -> Result<(u64, u64), GcError> {
    let mut files = 0_u64;
    let mut bytes = 0_u64;
    stack_files(
        &root.join(GC_DIRECTORY).join(QUARANTINE_DIRECTORY),
        &mut files,
        &mut bytes,
    )?;
    Ok((files, bytes))
}

fn stack_files(path: &Path, files: &mut u64, bytes: &mut u64) -> Result<(), GcError> {
    let entries = match fs::read_dir(path) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(GcError::Io(error)),
    };
    for entry in entries {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            stack_files(&entry.path(), files, bytes)?;
        } else if file_type.is_file() {
            *files = files.saturating_add(1);
            *bytes = bytes.saturating_add(entry.metadata()?.len());
        }
    }
    Ok(())
}

fn empty_quarantine(root: &Path) -> Result<(u64, u64), GcError> {
    let directory = root.join(GC_DIRECTORY).join(QUARANTINE_DIRECTORY);
    let mut files = 0_u64;
    let mut bytes = 0_u64;
    let mut stack = vec![directory.clone()];
    while let Some(path) = stack.pop() {
        let entries = match fs::read_dir(&path) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(GcError::Io(error)),
        };
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(entry.path());
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            let length = entry.metadata()?.len();
            if let Err(cause) = fs::remove_file(entry.path()) {
                return Err(GcError::Incomplete {
                    remaining: files.saturating_add(1),
                    cause,
                });
            }
            files = files.saturating_add(1);
            bytes = bytes.saturating_add(length);
        }
    }
    let _ = fs::remove_dir_all(&directory);
    Ok((files, bytes))
}

fn sync_directories(quarantine: &Path) {
    let mut current = Some(quarantine);
    let mut depth = 0_u8;
    while let Some(directory) = current {
        if let Ok(handle) = fs::File::open(directory) {
            let _ = handle.sync_all();
        }
        depth = depth.saturating_add(1);
        if depth > 8 {
            break;
        }
        current = directory.parent();
    }
}

fn prune_empty_directories(root: &Path, deletions: &[GcDeletion]) {
    for deletion in deletions {
        if !matches!(deletion, GcDeletion::Tree { .. }) {
            continue;
        }
        let path = root.join(deletion.relative());
        let mut guard = 0_u8;
        while guard < 8 {
            guard = guard.saturating_add(1);
            if fs::remove_dir(&path).is_err() {
                break;
            }
            match path.parent() {
                Some(parent) if parent != root => {
                    if fs::remove_dir(parent).is_err() {
                        break;
                    }
                }
                _ => break,
            }
        }
    }
}

fn quarantine_name(fingerprint: ContentHash) -> String {
    let hex = fingerprint.to_hex();
    hex.get(..QUARANTINE_NAME_LEN).unwrap_or(&hex).to_string()
}

fn count(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn now_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
        })
}

fn manifest_relative(revision: BuildRevision) -> PathBuf {
    PathBuf::from("revisions").join(format!("{}.manifest", revision.0))
}

fn publication_relative(revision: BuildRevision) -> PathBuf {
    PathBuf::from("revisions").join(format!("{}.publication", revision.0))
}

fn runtime_relative(revision: BuildRevision) -> PathBuf {
    PathBuf::from("runtime").join(revision.0.to_string())
}

fn blob_relative(hash: ContentHash) -> PathBuf {
    let hex = hash.to_hex();
    let shard = hex.get(..2).unwrap_or("00");
    let name = hex.get(2..).unwrap_or("");
    PathBuf::from("cas").join(shard).join(name)
}

fn hash_from_relative(relative: &Path) -> Option<ContentHash> {
    let mut components = relative.components();
    if components.next()?.as_os_str() != "cas" {
        return None;
    }
    let shard = components.next()?.as_os_str().to_str()?;
    let name = components.next()?.as_os_str().to_str()?;
    if components.next().is_some() || shard.len() != 2 || name.len() != 62 {
        return None;
    }
    let mut hex = String::with_capacity(64);
    hex.push_str(shard);
    hex.push_str(name);
    let mut bytes = [0_u8; 32];
    for (index, pair) in hex.as_bytes().chunks_exact(2).enumerate() {
        let high = hex_digit(*pair.first()?)?;
        let low = hex_digit(*pair.get(1)?)?;
        bytes[index] = (high << 4) | low;
    }
    Some(ContentHash(bytes))
}

fn hex_digit(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        b'A'..=b'F' => Some(digit - b'A' + 10),
        _ => None,
    }
}

/// Marker file a running build holds so a collection leaves its revision alone.
///
/// The marker is a real file, not a process-local flag: a build in another
/// process is visible, and a marker left behind by a crashed build keeps
/// protecting its revision until [`GcPolicy::reclaim_stale_markers`] is set.
pub struct BuildInProgressGuard {
    file: fs::File,
    path: PathBuf,
    revision: BuildRevision,
    armed: bool,
}

impl BuildInProgressGuard {
    /// Creates the marker and takes its exclusive advisory lock.
    ///
    /// # Errors
    ///
    /// Returns [`GcError::Marker`] when the marker cannot be created or locked
    /// by this process, which means another build already owns it.
    pub fn acquire(root: impl AsRef<Path>, revision: BuildRevision) -> Result<Self, GcError> {
        let path = marker_path(root.as_ref(), revision);
        if let Some(parent) = path.parent()
            && let Err(error) = fs::create_dir_all(parent)
        {
            return Err(GcError::Marker(error));
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(GcError::Marker)?;
        match FileExt::try_lock_exclusive(&file) {
            Ok(true) => Ok(Self {
                file,
                path,
                revision,
                armed: false,
            }),
            Ok(false) => Err(GcError::Marker(io::Error::new(
                io::ErrorKind::WouldBlock,
                "another build already holds this revision marker",
            ))),
            Err(error) => Err(GcError::Marker(error)),
        }
    }

    /// Revision this marker protects.
    #[must_use]
    pub fn revision(&self) -> BuildRevision {
        self.revision
    }

    /// Path of the marker file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Releases the lock and removes the marker.
    ///
    /// Dropping the guard without calling this leaves the marker behind, which
    /// is exactly what a build that is interrupted by a crash does.
    ///
    /// # Errors
    ///
    /// Returns [`GcError::Marker`] when the marker file cannot be removed.
    pub fn release(self) -> Result<(), GcError> {
        let path = self.path.clone();
        // Ownership of the lock ends with the guard's drop; the file removal is
        // an explicit second step so an interrupted run leaves a stale marker.
        drop(self);
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(GcError::Marker(error)),
        }
    }
}

impl Drop for BuildInProgressGuard {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.file);
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Path of the in-progress marker for one revision.
#[must_use]
pub fn marker_path(root: impl AsRef<Path>, revision: BuildRevision) -> PathBuf {
    root.as_ref()
        .join(GC_DIRECTORY)
        .join(MARKER_DIRECTORY)
        .join(format!("{}{}", revision.0, MARKER_SUFFIX))
}

/// Path of the quarantine directory.
#[must_use]
pub fn quarantine_path(root: impl AsRef<Path>) -> PathBuf {
    root.as_ref().join(GC_DIRECTORY).join(QUARANTINE_DIRECTORY)
}

/// Per-revision bytes owned exclusively by that revision, for reporting.
///
/// Shared blobs are attributed to no revision, so the values never overlap.
///
/// # Errors
///
/// Returns [`GcError::Inventory`] when the directory cannot be read.
pub fn exclusive_usage(root: impl AsRef<Path>) -> Result<BTreeMap<BuildRevision, u64>, GcError> {
    let inventory = AssetInventory::scan(root.as_ref(), &InventoryPolicy::default())?;
    let mut usage = BTreeMap::new();
    for record in inventory.revisions() {
        usage.insert(record.revision, inventory.exclusive_bytes(record.revision));
    }
    Ok(usage)
}
