//! Acceptance evidence for capacity management and cache garbage collection.
//!
//! The contract under test:
//!
//! * an inventory of a build-output directory is deterministic and independent
//!   of where that directory is mounted: two scans of one state produce the same
//!   report bytes and the same fingerprint, and a copy of the tree at another
//!   path produces the same content identity,
//! * a plan keeps `CURRENT` and marker-protected revisions, and the blobs they
//!   reference are never collected,
//! * a capacity target that admits exactly one revision keeps the newest and
//!   collects the rest, and a dry run names exactly the set the real run deletes,
//! * each of the four budgets rejects a plan one unit below its demand while
//!   leaving the directory byte-for-byte unchanged,
//! * a revision with an in-progress build marker is never collected, and the
//!   marker is visible across independent opens of the same directory.
//!
//! All helpers return `Result` so the file needs no `unwrap`/`expect`/`panic!`.

extern crate alloc;

use alloc::collections::BTreeMap;

use prism_asset_build_core::{
    apply, blob_digests, blob_path, marker_path, plan, AccessSource, ArtifactDescriptor,
    ArtifactKey, ArtifactStorageClass, AssetId, AssetInventory, BuildInProgressGuard,
    BuildRevision, ContentHash, GcBudget, GcBudgetField, GcError, GcPolicy, InventoryPolicy,
    RevisionStore,
};
use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

type Test<T> = Result<T, Box<dyn std::error::Error>>;

/// Payload used by the small-directory fixture for the first revision only.
const ALPHA: &[u8] = b"alpha-only-in-revision-zero";
/// Payload referenced by two revisions, so it must survive either collection.
const SHARED: &[u8] = b"shared-by-both-revisions";
/// Payload used by the small-directory fixture for the second revision only.
const BETA: &[u8] = b"beta-only-in-revision-one";

struct Fixture {
    root: tempfile::TempDir,
    store: RevisionStore,
}

impl Fixture {
    fn new() -> Test<Self> {
        let root = tempfile::tempdir()?;
        let store = RevisionStore::open(root.path())?;
        Ok(Self { root, store })
    }

    fn root(&self) -> &Path {
        self.root.path()
    }

    /// Publishes one revision whose manifest holds exactly `payloads`.
    fn publish(&mut self, revision: u64, payloads: &[(u128, &[u8])]) -> Test<()> {
        let expected = if revision == 0 {
            None
        } else {
            Some(BuildRevision(revision - 1))
        };
        let mut transaction = self.store.begin(BuildRevision(revision), expected);
        for (asset, bytes) in payloads {
            transaction.stage(AssetId(*asset), descriptor(*bytes), bytes.to_vec())?;
        }
        transaction.commit()?;
        Ok(())
    }

    fn has_blob(&self, bytes: &[u8]) -> Test<bool> {
        let path = blob_path(self.root(), ContentHash::digest(bytes))
            .ok_or_else(|| io::Error::other("digest has no canonical path"))?;
        Ok(path.exists())
    }

    fn relative(&self, relative: &str) -> PathBuf {
        self.root().join(relative)
    }
}

fn descriptor(bytes: &[u8]) -> ArtifactDescriptor {
    ArtifactDescriptor {
        key: ArtifactKey(ContentHash::digest(bytes).0),
        kind: 4,
        schema: 1,
        storage_class: ArtifactStorageClass::Shared,
        content_hash: ContentHash::digest(bytes),
        byte_len: bytes.len() as u64,
        alignment: 16,
        dependencies: Vec::new(),
    }
}

/// Every regular file below `root`, as `(relative path, byte length)`, sorted.
fn snapshot(root: &Path) -> Test<Vec<(String, u64)>> {
    let mut files = Vec::new();
    collect(root, root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect(root: &Path, path: &Path, files: &mut Vec<(String, u64)>) -> Test<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect(root, &entry.path(), files)?;
        } else if file_type.is_file() {
            let relative = entry
                .path()
                .strip_prefix(root)
                .map_err(|_| io::Error::other("entry outside the fixture root"))?
                .to_string_lossy()
                .to_string();
            files.push((relative, entry.metadata()?.len()));
        }
    }
    Ok(())
}

fn error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(io::Error::other(message.into()))
}

fn deleting_relative(plan: &prism_asset_build_core::GcPlan) -> BTreeSet<String> {
    plan.deletions()
        .iter()
        .map(|deletion| deletion.relative().to_string_lossy().to_string())
        .collect()
}

#[test]
fn small_directory_collects_only_the_evicted_revisions_orphans() -> Test<()> {
    let mut fixture = Fixture::new()?;
    fixture.publish(0, &[(1, ALPHA), (2, SHARED)])?;
    fixture.publish(1, &[(1, BETA), (2, SHARED)])?;
    assert_eq!(
        blob_digests(fixture.root())?.len(),
        3,
        "three distinct blobs"
    );

    let policy = GcPolicy::default();
    let inventory = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert_eq!(inventory.current(), Some(BuildRevision(1)));
    assert_eq!(inventory.revisions().len(), 2);
    assert!(inventory.missing_references().is_empty());

    let before = snapshot(fixture.root())?;
    let dry = plan(fixture.root(), &policy)?;
    assert_eq!(snapshot(fixture.root())?, before, "planning writes nothing");

    assert_eq!(dry.retained(), [BuildRevision(1)]);
    assert_eq!(dry.evicted(), [BuildRevision(0)]);
    assert!(dry.deferred().is_none());
    assert!(!dry.capacity_unmet());

    let planned = deleting_relative(&dry);
    assert!(planned.contains("revisions/0.manifest"));
    assert!(!planned.contains("revisions/1.manifest"));
    let alpha = blob_path(fixture.root(), ContentHash::digest(ALPHA))
        .ok_or_else(|| error("digest has no canonical path"))?;
    let shared = blob_path(fixture.root(), ContentHash::digest(SHARED))
        .ok_or_else(|| error("digest has no canonical path"))?;
    let beta = blob_path(fixture.root(), ContentHash::digest(BETA))
        .ok_or_else(|| error("digest has no canonical path"))?;
    let cas_root = fixture.relative("cas");
    let alpha_relative = alpha
        .strip_prefix(fixture.root())
        .map_err(|_| error("blob outside the fixture root"))?
        .to_string_lossy()
        .to_string();
    let shared_relative = shared
        .strip_prefix(fixture.root())
        .map_err(|_| error("blob outside the fixture root"))?
        .to_string_lossy()
        .to_string();
    let beta_relative = beta
        .strip_prefix(fixture.root())
        .map_err(|_| error("blob outside the fixture root"))?
        .to_string_lossy()
        .to_string();
    assert!(planned.contains(&alpha_relative), "alpha is unreachable");
    assert!(
        !planned.contains(&shared_relative),
        "shared is still referenced"
    );
    assert!(!planned.contains(&beta_relative), "beta belongs to CURRENT");
    assert_eq!(dry.requirements().deletions, 2, "one manifest and one blob");

    let report = apply(fixture.root(), &dry)?;
    assert_eq!(report.fingerprint, dry.fingerprint());
    assert_eq!(report.deleted_files, dry.requirements().deletions);
    assert_eq!(report.deleted_bytes, dry.requirements().bytes);
    assert_eq!(report.deleted_blobs, [ContentHash::digest(ALPHA)]);

    // Per-file assertions: exactly the orphan left, everything referenced stays.
    assert!(!alpha.exists(), "the evicted revision's orphan is gone");
    assert!(!fixture.relative("revisions/0.manifest").exists());
    assert!(shared.exists(), "a shared blob survives");
    assert!(beta.exists(), "a CURRENT blob survives");
    assert!(fixture.relative("revisions/1.manifest").exists());
    assert!(cas_root.is_dir());

    let after = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert!(after.missing_references().is_empty());
    assert_eq!(after.revisions().len(), 1);
    assert_eq!(after.blobs().len(), 2);
    let reopened = RevisionStore::open(fixture.root())?;
    assert_eq!(reopened.current_revision()?, Some(BuildRevision(1)));
    assert_eq!(reopened.cas().read(ContentHash::digest(SHARED))?, SHARED);
    assert_eq!(reopened.cas().read(ContentHash::digest(BETA))?, BETA);
    assert!(after.blobs().iter().all(|blob| !blob.is_orphan()));
    Ok(())
}

#[test]
fn capacity_target_admits_one_revision_and_the_dry_run_matches_the_run() -> Test<()> {
    let mut fixture = Fixture::new()?;
    let first = vec![b'a'; 1024];
    let second = vec![b'b'; 1024];
    let third = vec![b'c'; 1024];
    fixture.publish(0, &[(1, &first)])?;
    fixture.publish(1, &[(1, &second)])?;
    fixture.publish(2, &[(1, &third)])?;

    let inventory = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    let newest = BTreeSet::from([BuildRevision(2)]);
    let one_revision_bytes = inventory.retained_bytes(&newest);
    assert!(one_revision_bytes >= 1024);

    let policy = GcPolicy {
        max_total_bytes: Some(one_revision_bytes),
        ..GcPolicy::default()
    };
    let dry = plan(fixture.root(), &policy)?;
    assert_eq!(
        dry.retained(),
        [BuildRevision(2)],
        "only the newest survives"
    );
    assert_eq!(dry.evicted(), [BuildRevision(0), BuildRevision(1)]);
    assert_eq!(dry.retained_bytes(), one_revision_bytes);
    assert!(!dry.capacity_unmet(), "the target is reachable");

    // Same state, two queries: the plan is a value, not a sequence of guesses.
    let again = plan(fixture.root(), &policy)?;
    assert_eq!(again.fingerprint(), dry.fingerprint());
    assert_eq!(again.deletions(), dry.deletions());

    let planned_relative = deleting_relative(&dry);
    assert_eq!(
        planned_relative.len(),
        4,
        "two manifests and two unreferenced blobs"
    );
    let report = apply(fixture.root(), &dry)?;
    assert_eq!(report.deleted_files, dry.requirements().deletions);
    assert_eq!(report.evicted, [BuildRevision(0), BuildRevision(1)]);

    for deletion in dry.deletions() {
        assert!(
            !fixture.root().join(deletion.relative()).exists(),
            "planned path {} still exists",
            deletion.relative().display()
        );
    }
    assert!(!fixture.has_blob(&first)?);
    assert!(!fixture.has_blob(&second)?);
    assert!(fixture.has_blob(&third)?);

    let after = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert!(after.missing_references().is_empty());
    assert_eq!(after.revisions().len(), 1);
    assert_eq!(after.blobs().len(), 1);
    assert!(after.blobs()[0].referenced_by.contains(&BuildRevision(2)));

    // A target below what CURRENT alone costs cannot be reached by deleting
    // anything else, and the plan says so instead of touching the newest.
    let impossible = GcPolicy {
        max_total_bytes: Some(1),
        ..GcPolicy::default()
    };
    let unmet = plan(fixture.root(), &impossible)?;
    assert!(unmet.capacity_unmet());
    assert_eq!(unmet.retained(), [BuildRevision(2)]);
    assert!(unmet.evicted().is_empty());
    Ok(())
}

#[test]
fn two_scans_of_one_state_are_byte_identical_and_path_independent() -> Test<()> {
    let mut fixture = Fixture::new()?;
    fixture.publish(0, &[(1, b"deterministic one")])?;
    fixture.publish(1, &[(1, b"deterministic two")])?;

    let first = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    let second = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert_eq!(first.canonical_bytes(), second.canonical_bytes());
    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(first.identity_fingerprint(), second.identity_fingerprint());
    let report = String::from_utf8_lossy(&first.canonical_bytes()).to_string();
    assert!(
        !report.contains(&fixture.root().display().to_string()),
        "the report never carries an absolute path"
    );

    let dry = plan(fixture.root(), &GcPolicy::default())?;
    let again = plan(fixture.root(), &GcPolicy::default())?;
    assert_eq!(dry.fingerprint(), again.fingerprint());
    assert_eq!(dry.deletions(), again.deletions());

    // The same tree at another path has the same content identity, so a plan
    // made on one machine names the same relative deletions on another.
    let copy = tempfile::tempdir()?;
    copy_tree(fixture.root(), copy.path())?;
    let elsewhere = AssetInventory::scan(copy.path(), &InventoryPolicy::default())?;
    assert_eq!(
        elsewhere.identity_fingerprint(),
        first.identity_fingerprint()
    );
    assert_eq!(elsewhere.revisions(), first.revisions());
    assert_eq!(elsewhere.blobs().len(), first.blobs().len());
    let copied_plan = plan(copy.path(), &GcPolicy::default())?;
    assert_eq!(deleting_relative(&copied_plan), deleting_relative(&dry));
    Ok(())
}

fn copy_tree(from: &Path, to: &Path) -> Test<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

#[test]
fn each_budget_rejects_one_unit_below_demand_without_writing() -> Test<()> {
    let mut fixture = Fixture::new()?;
    fixture.publish(0, &[(1, b"budget zero")])?;
    fixture.publish(1, &[(1, b"budget one")])?;
    fixture.publish(2, &[(1, b"budget two")])?;

    let base = plan(fixture.root(), &GcPolicy::default())?;
    let requirements = base.requirements();
    assert!(requirements.files > 0);
    assert!(requirements.bytes > 0);
    assert!(requirements.deletions > 0);
    assert!(requirements.work > 0);
    let before_files = snapshot(fixture.root())?;
    let before = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    let before_fingerprint = before.fingerprint();

    for field in [
        GcBudgetField::Files,
        GcBudgetField::Bytes,
        GcBudgetField::Deletions,
        GcBudgetField::Work,
    ] {
        let required = requirements.required(field);
        let mut budget = GcBudget::unbounded();
        match field {
            GcBudgetField::Files => budget.max_files = required - 1,
            GcBudgetField::Bytes => budget.max_bytes = required - 1,
            GcBudgetField::Deletions => budget.max_deletions = required - 1,
            GcBudgetField::Work => budget.max_work = required - 1,
        }
        let rejected = plan(
            fixture.root(),
            &GcPolicy {
                budget,
                ..GcPolicy::default()
            },
        );
        match rejected {
            Err(GcError::BudgetExceeded {
                field: reported,
                configured,
                required: demand,
            }) => {
                assert_eq!(reported, field, "the rejection names the budget");
                assert_eq!(configured, required - 1);
                assert_eq!(demand, required);
            }
            Err(other) => {
                return Err(error(format!(
                    "expected a {} rejection, observed {other}",
                    field.as_str()
                )));
            }
            Ok(plan) => {
                return Err(error(format!(
                    "expected a {} rejection, observed plan {}",
                    field.as_str(),
                    plan.fingerprint().to_hex()
                )));
            }
        }
        // Fail-closed means the directory is untouched, not merely "mostly".
        assert_eq!(snapshot(fixture.root())?, before_files);
        let after = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
        assert_eq!(after.fingerprint(), before_fingerprint);
    }
    Ok(())
}

#[test]
fn a_build_marker_protects_its_revision_across_independent_opens() -> Test<()> {
    let mut fixture = Fixture::new()?;
    let zero = b"marker revision zero";
    let one = b"marker revision one";
    let two = b"marker revision two";
    fixture.publish(0, &[(1, zero)])?;
    fixture.publish(1, &[(1, one)])?;
    fixture.publish(2, &[(1, two)])?;

    let guard = BuildInProgressGuard::acquire(fixture.root(), BuildRevision(1))?;
    assert_eq!(guard.revision(), BuildRevision(1));
    assert!(marker_path(fixture.root(), BuildRevision(1)).is_file());
    assert!(
        BuildInProgressGuard::acquire(fixture.root(), BuildRevision(1)).is_err(),
        "a second build cannot own the same marker"
    );

    let protected = plan(fixture.root(), &GcPolicy::default())?;
    assert!(protected.retained().contains(&BuildRevision(1)));
    assert_eq!(protected.evicted(), [BuildRevision(0)]);
    let planned = deleting_relative(&protected);
    assert!(planned.contains("revisions/0.manifest"));
    assert!(!planned.contains("revisions/1.manifest"));
    let one_path = blob_path(fixture.root(), ContentHash::digest(one))
        .ok_or_else(|| error("digest has no canonical path"))?;
    assert!(!planned.contains(
        one_path
            .strip_prefix(fixture.root())
            .map_err(|_| error("blob outside the fixture root"))?
            .to_string_lossy()
            .as_ref()
    ));

    let report = apply(fixture.root(), &protected)?;
    assert!(!fixture.has_blob(zero)?);
    assert!(fixture.has_blob(one)?, "the marked revision keeps its blob");
    assert!(fixture.relative("revisions/1.manifest").exists());
    assert!(report.deleted_blobs.contains(&ContentHash::digest(zero)));

    guard.release()?;
    assert!(!marker_path(fixture.root(), BuildRevision(1)).is_file());

    let released = plan(fixture.root(), &GcPolicy::default())?;
    assert_eq!(released.evicted(), [BuildRevision(1)]);
    assert!(deleting_relative(&released).contains("revisions/1.manifest"));

    // A marker whose process is gone still protects its revision by default;
    // only an explicit policy may reclaim it.
    let stale = marker_path(fixture.root(), BuildRevision(1));
    fs::write(&stale, b"")?;
    let conservative = plan(fixture.root(), &GcPolicy::default())?;
    assert!(conservative.evicted().is_empty());
    let reclaimed = plan(
        fixture.root(),
        &GcPolicy {
            reclaim_stale_markers: true,
            ..GcPolicy::default()
        },
    )?;
    assert_eq!(reclaimed.evicted(), [BuildRevision(1)]);
    fs::remove_file(&stale)?;
    Ok(())
}

#[test]
fn access_records_raise_the_reported_last_access() -> Test<()> {
    let mut fixture = Fixture::new()?;
    fixture.publish(0, &[(1, b"access payload")])?;
    let hash = ContentHash::digest(b"access payload");
    let before = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    let blob = before
        .blob(hash)
        .ok_or_else(|| error("blob missing from the inventory"))?;
    assert_eq!(blob.access_source, AccessSource::Modified);
    let unrecorded = blob.last_access;

    prism_asset_build_core::record_access(fixture.root(), [hash])?;
    let after = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    let blob = after
        .blob(hash)
        .ok_or_else(|| error("blob missing from the inventory"))?;
    assert_eq!(blob.access_source, AccessSource::Recorded);
    assert!(blob.last_access >= unrecorded);
    assert_eq!(blob.referenced_by, [BuildRevision(0)]);

    // A recorded access also drives the age gate: a blob younger than the grace
    // period is not collectable even when nothing references it.
    fixture.publish(1, &[(1, b"second payload")])?;
    let policy = GcPolicy {
        min_blob_age: Duration::from_secs(3600),
        ..GcPolicy::default()
    };
    let guarded = plan(fixture.root(), &policy)?;
    assert_eq!(guarded.evicted(), [BuildRevision(0)]);
    assert!(
        guarded
            .deletions()
            .iter()
            .all(|deletion| !deletion.relative().to_string_lossy().starts_with("cas")),
        "young blobs are below the age gate"
    );
    Ok(())
}

#[test]
fn inventory_totals_account_for_every_managed_byte() -> Test<()> {
    let mut fixture = Fixture::new()?;
    fixture.publish(0, &[(1, ALPHA), (2, SHARED)])?;
    let inventory = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    let totals = inventory.totals();
    assert_eq!(totals.blob_files, 2);
    assert_eq!(
        totals.blob_bytes,
        u64::try_from(ALPHA.len() + SHARED.len())?
    );
    assert_eq!(totals.referenced_blobs, 2);
    assert_eq!(totals.orphan_blobs, 0);
    assert_eq!(totals.revision_files, 1);
    assert_eq!(totals.pending_publications, 0);
    assert_eq!(totals.missing_references, 0);
    assert_eq!(
        totals.managed_bytes(),
        totals.blob_bytes + totals.revision_bytes
    );
    assert_eq!(totals, inventory.totals());

    let usage: BTreeMap<BuildRevision, u64> =
        prism_asset_build_core::exclusive_usage(fixture.root())?;
    assert_eq!(usage.len(), 1);
    assert!(usage.get(&BuildRevision(0)).copied().unwrap_or(0) > 0);
    Ok(())
}
