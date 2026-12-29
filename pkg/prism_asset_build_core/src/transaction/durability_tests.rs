//! Faults execute at the actual file-write, sync and rename boundaries. These
//! tests check protocol recovery; they do not emulate power loss or filesystem
//! guarantees that the host operating system does not provide.

use super::faults::{FaultGuard, Point};
use super::*;
use crate::package::{package_runtime, AssetPackageMapping, PackageRequest};
use crate::types::ContentHash;
use prism_asset::StableGuid;

const BASE: &[u8] = b"previous durable publication";
const NEXT: &[u8] = b"candidate durable publication";

struct Fixture {
    store: RevisionStore,
    root: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let store = RevisionStore::open(root.path()).unwrap();
        let mut baseline = store.begin(BuildRevision(0), None);
        baseline
            .stage(AssetId(1), descriptor(BASE), BASE.to_vec())
            .unwrap();
        baseline.commit().unwrap();
        Self { store, root }
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.root.path().join(relative)
    }

    fn journal(&self) -> PathBuf {
        self.path("transactions/journal.bin")
    }

    fn candidate(&self, packaged: bool) -> PublishTransaction {
        let mut tx = self.store.begin(BuildRevision(1), Some(BuildRevision(0)));
        tx.stage(AssetId(1), descriptor(NEXT), NEXT.to_vec())
            .unwrap();
        if packaged {
            self.store.cas.put(NEXT).unwrap();
            let manifest = Manifest::new(
                BuildRevision(1),
                [ManifestEntry {
                    asset: AssetId(1),
                    descriptor: descriptor(NEXT),
                }],
            )
            .unwrap();
            tx.stage_runtime_package(
                package_runtime(PackageRequest {
                    manifest: &manifest,
                    cas: &self.store.cas,
                    mappings: vec![AssetPackageMapping {
                        asset: AssetId(1),
                        guid: StableGuid::from_u128(1),
                        container_name: "base.container".into(),
                        priority: 0,
                        chunk_priority: 0,
                    }],
                })
                .unwrap(),
            )
            .unwrap();
        }
        tx
    }

    fn assert_current(&self, revision: u64, payload: &[u8]) {
        assert_eq!(
            self.store.current_revision().unwrap(),
            Some(BuildRevision(revision))
        );
        let manifest = self.store.manifest(BuildRevision(revision)).unwrap();
        assert_eq!(manifest.entries[&AssetId(1)], descriptor(payload));
        assert_eq!(
            self.store.cas.read(ContentHash::digest(payload)).unwrap(),
            payload
        );
    }
}

fn descriptor(bytes: &[u8]) -> ArtifactDescriptor {
    ArtifactDescriptor::for_bytes(ArtifactKey([7; 32]), 4, 1, 16, vec![], bytes)
}

fn assert_unknown(error: PublishError, id: TransactionId, packaged: bool) {
    let PublishError::UnknownCommit {
        transaction_id,
        revision,
        manifest_hash,
        publication_hash,
        ..
    } = error
    else {
        panic!("expected ambiguous commit, got {error:?}");
    };
    assert_eq!(transaction_id, id);
    assert_eq!(revision, BuildRevision(1));
    let manifest = Manifest::new(
        revision,
        [ManifestEntry {
            asset: AssetId(1),
            descriptor: descriptor(NEXT),
        }],
    )
    .unwrap();
    assert_eq!(
        manifest_hash,
        ContentHash::digest(&manifest.canonical_bytes())
    );
    assert_eq!(publication_hash.is_some(), packaged);
}

#[derive(Clone, Copy)]
enum PublicationPhase {
    Prepare,
    AfterPointerReplace,
}

// Derive skips from the actual successful protocol, rather than assuming that
// publication has no recovery sync before Prepare. The probe has the same
// baseline and package shape as the publication that will receive the fault.
fn publication_fault_skip(
    packaged: bool,
    relative: &str,
    point: Point,
    phase: PublicationPhase,
) -> usize {
    let probe = Fixture::new();
    let tx = probe.candidate(packaged);
    let trace = FaultGuard::trace();
    tx.commit().unwrap();
    let events = trace.events();
    drop(trace);
    let start = match phase {
        PublicationPhase::Prepare => events
            .iter()
            .position(|(path, point)| *path == probe.journal() && *point == Point::JournalWrite)
            .expect("publication must append Prepare"),
        PublicationPhase::AfterPointerReplace => {
            events
                .iter()
                .position(|(path, point)| {
                    *path == probe.path("CURRENT") && *point == Point::PointerReplace
                })
                .expect("publication must replace CURRENT")
                + 1
        }
    };
    let target = probe.path(relative);
    let index = events
        .iter()
        .enumerate()
        .find(|(index, (path, observed))| *index >= start && *path == target && *observed == point)
        .map(|(index, _)| index)
        .expect("requested fault must occur in the selected publication phase");
    events[..index]
        .iter()
        .filter(|(path, observed)| *path == target && *observed == point)
        .count()
}

fn prepare_orphan(f: &Fixture, packaged: bool) -> TransactionId {
    let tx = f.candidate(packaged);
    let id = tx.transaction_id();
    let fault = FaultGuard::fail(f.path("CURRENT"), Point::PointerReplace, 0);
    assert!(matches!(tx.commit(), Err(PublishError::Io(_))));
    fault.assert_triggered();
    drop(fault);
    f.assert_current(0, BASE);
    id
}

fn abort_directory_sync_skip(packaged: bool, relative: &str) -> usize {
    let probe = Fixture::new();
    let id = prepare_orphan(&probe, packaged);
    let trace = FaultGuard::trace();
    assert_eq!(
        probe.store.reconcile_transaction(id).unwrap(),
        TransactionState::Aborted
    );
    let events = trace.events();
    drop(trace);
    let target = probe.path(relative);
    // Fail the last sync for this directory, after all of its candidate
    // entries have been removed, even if cleanup syncs each unlink separately.
    events
        .iter()
        .filter(|(path, point)| *path == target && *point == Point::DirectorySync)
        .count()
        .checked_sub(1)
        .expect("orphan cleanup must sync the directory containing its removed entries")
}

#[test]
fn pointer_write_sync_and_replace_failures_leave_baseline_and_abort_orphans() {
    for point in [
        Point::PointerWrite,
        Point::PointerSync,
        Point::PointerReplace,
    ] {
        for packaged in [false, true] {
            let f = Fixture::new();
            let tx = f.candidate(packaged);
            let id = tx.transaction_id();
            let fault = FaultGuard::fail(f.path("CURRENT"), point, 0);
            assert!(matches!(tx.commit(), Err(PublishError::Io(_))), "{point:?}");
            fault.assert_triggered();
            drop(fault);
            f.assert_current(0, BASE);
            assert_eq!(
                f.store.transaction_state(BuildRevision(1)).unwrap(),
                TransactionState::Prepared
            );
            assert_eq!(
                f.store.reconcile_transaction(id).unwrap(),
                TransactionState::Aborted
            );
            f.assert_current(0, BASE);
            assert!(!f.path("revisions/1.manifest").exists());
            assert!(!f.path("revisions/1.publication").exists());
            assert!(!f.path("runtime/1").exists());
            let reopened = RevisionStore::open(f.root.path()).unwrap();
            assert_eq!(reopened.current_revision().unwrap(), Some(BuildRevision(0)));
        }
    }
}

#[test]
fn immutable_manifest_publication_and_runtime_file_failures_never_replace_current() {
    for relative in [
        "revisions/1.manifest",
        "revisions/1.publication",
        "runtime/1/manifest.bin",
        "runtime/1/containers/base.container",
    ] {
        for point in [
            Point::ImmutableWrite,
            Point::ImmutableSync,
            Point::ImmutableReplace,
        ] {
            let f = Fixture::new();
            let tx = f.candidate(true);
            let id = tx.transaction_id();
            let fault = FaultGuard::fail(f.path(relative), point, 0);
            assert!(
                matches!(tx.commit(), Err(PublishError::Io(_))),
                "{relative} {point:?}"
            );
            fault.assert_triggered();
            drop(fault);
            f.assert_current(0, BASE);
            assert_eq!(
                f.store.reconcile_transaction(id).unwrap(),
                TransactionState::Aborted
            );
            assert!(!f.path("revisions/1.manifest").exists());
            assert!(!f.path("revisions/1.publication").exists());
            assert!(!f.path("runtime/1").exists());
        }
    }
}

#[test]
fn immutable_directory_sync_failure_is_prepublication_not_unknown_commit() {
    let f = Fixture::new();
    let tx = f.candidate(false);
    let id = tx.transaction_id();
    let fault = FaultGuard::fail(f.path("revisions"), Point::DirectorySync, 0);
    assert!(matches!(tx.commit(), Err(PublishError::Io(_))));
    fault.assert_triggered();
    drop(fault);
    f.assert_current(0, BASE);
    assert_eq!(
        f.store.reconcile_transaction(id).unwrap(),
        TransactionState::Aborted
    );
}

#[test]
fn current_directory_sync_failure_is_ambiguous_and_recovery_stabilizes_before_marker() {
    for packaged in [false, true] {
        let skip = publication_fault_skip(
            packaged,
            "",
            Point::DirectorySync,
            PublicationPhase::AfterPointerReplace,
        );
        let f = Fixture::new();
        let tx = f.candidate(packaged);
        let id = tx.transaction_id();
        let fault = FaultGuard::fail(f.root.path(), Point::DirectorySync, skip);
        assert_unknown(tx.commit().unwrap_err(), id, packaged);
        fault.assert_triggered();
        drop(fault);
        f.assert_current(1, NEXT);
        assert_eq!(
            f.store.transaction_state(BuildRevision(1)).unwrap(),
            TransactionState::UnknownCommit
        );
        let trace = FaultGuard::trace();
        assert_eq!(
            f.store.reconcile_transaction(id).unwrap(),
            TransactionState::Committed
        );
        let events = trace.events();
        let root_sync = events
            .iter()
            .position(|(path, point)| path == f.root.path() && *point == Point::DirectorySync)
            .unwrap();
        let journal_sync = events
            .iter()
            .position(|(path, point)| *path == f.journal() && *point == Point::JournalSync)
            .unwrap();
        let marker = events
            .iter()
            .position(|(path, point)| *path == f.journal() && *point == Point::JournalWrite)
            .unwrap();
        assert!(root_sync < journal_sync && journal_sync < marker);
        drop(trace);
        let journal = fs::read(f.journal()).unwrap();
        assert_eq!(
            f.store.reconcile_transaction(id).unwrap(),
            TransactionState::Committed
        );
        assert_eq!(
            fs::read(f.journal()).unwrap(),
            journal,
            "recovery must not duplicate markers"
        );
    }
}

#[test]
fn prepare_write_partial_write_and_sync_failures_do_not_publish() {
    for point in [
        Point::JournalWrite,
        Point::JournalPartialWrite,
        Point::JournalSync,
    ] {
        let skip = publication_fault_skip(
            false,
            "transactions/journal.bin",
            point,
            PublicationPhase::Prepare,
        );
        let f = Fixture::new();
        let tx = f.candidate(false);
        let id = tx.transaction_id();
        let fault = FaultGuard::fail(f.journal(), point, skip);
        assert!(matches!(tx.commit(), Err(PublishError::Io(_))));
        fault.assert_triggered();
        drop(fault);
        f.assert_current(0, BASE);
        assert!(!f.path("revisions/1.manifest").exists());
        let reopened = RevisionStore::open(f.root.path()).unwrap();
        let expected = if point == Point::JournalSync {
            TransactionState::Aborted
        } else {
            TransactionState::Unknown
        };
        assert_eq!(reopened.reconcile_transaction(id).unwrap(), expected);
        assert_eq!(reopened.current_revision().unwrap(), Some(BuildRevision(0)));
    }
}

#[test]
fn commit_write_partial_write_and_sync_failures_preserve_visible_candidate() {
    for point in [
        Point::JournalWrite,
        Point::JournalPartialWrite,
        Point::JournalSync,
    ] {
        for packaged in [false, true] {
            let skip = publication_fault_skip(
                packaged,
                "transactions/journal.bin",
                point,
                PublicationPhase::AfterPointerReplace,
            );
            let f = Fixture::new();
            let tx = f.candidate(packaged);
            let id = tx.transaction_id();
            let fault = FaultGuard::fail(f.journal(), point, skip);
            assert_unknown(tx.commit().unwrap_err(), id, packaged);
            fault.assert_triggered();
            drop(fault);
            f.assert_current(1, NEXT);
            let before_query = fs::read(f.journal()).unwrap();
            let state = f.store.transaction_state(BuildRevision(1)).unwrap();
            assert_eq!(
                state,
                if point == Point::JournalSync {
                    TransactionState::Committed
                } else {
                    TransactionState::UnknownCommit
                }
            );
            f.store.committed_revisions_since(None).unwrap();
            assert_eq!(
                fs::read(f.journal()).unwrap(),
                before_query,
                "queries must not repair a potentially live append"
            );
            assert_eq!(
                f.store.reconcile_transaction(id).unwrap(),
                TransactionState::Committed
            );
            let reopened = RevisionStore::open(f.root.path()).unwrap();
            assert_eq!(reopened.current_revision().unwrap(), Some(BuildRevision(1)));
            assert_eq!(
                reopened.committed_revisions_since(None).unwrap(),
                vec![BuildRevision(0), BuildRevision(1)]
            );
            assert_eq!(reopened.journal.scan().unwrap().len(), 4);
        }
    }
}

#[test]
fn readable_commit_marker_is_not_a_recovery_durability_barrier() {
    let skip = publication_fault_skip(
        false,
        "transactions/journal.bin",
        Point::JournalSync,
        PublicationPhase::AfterPointerReplace,
    );
    for (target, point) in [
        ("", Point::DirectorySync),
        ("transactions/journal.bin", Point::JournalSync),
        ("transactions", Point::DirectorySync),
    ] {
        let f = Fixture::new();
        let tx = f.candidate(false);
        let id = tx.transaction_id();
        let fault = FaultGuard::fail(f.journal(), Point::JournalSync, skip);
        assert_unknown(tx.commit().unwrap_err(), id, false);
        fault.assert_triggered();
        drop(fault);
        assert_eq!(
            f.store.transaction_state(BuildRevision(1)).unwrap(),
            TransactionState::Committed
        );
        let fault = FaultGuard::fail(f.path(target), point, 0);
        assert!(
            f.store.reconcile_transaction(id).is_err(),
            "{target} {point:?}"
        );
        fault.assert_triggered();
        drop(fault);
        assert_eq!(
            f.store.reconcile_transaction(id).unwrap(),
            TransactionState::Committed
        );
        f.assert_current(1, NEXT);
    }
}

#[test]
fn preopened_writer_preserves_uncertain_predecessor_history_and_package() {
    const LATEST: &[u8] = b"superseding durable publication";
    for point in [
        Point::JournalWrite,
        Point::JournalPartialWrite,
        Point::JournalSync,
    ] {
        for packaged in [false, true] {
            let skip = publication_fault_skip(
                packaged,
                "transactions/journal.bin",
                point,
                PublicationPhase::AfterPointerReplace,
            );
            let f = Fixture::new();
            // Opening after the failure would run recovery and conceal the
            // bug: an already-open writer must stabilize its predecessor too.
            let second = RevisionStore::open(f.root.path()).unwrap();
            let tx = f.candidate(packaged);
            let old_id = tx.transaction_id();
            let fault = FaultGuard::fail(f.journal(), point, skip);
            assert_unknown(tx.commit().unwrap_err(), old_id, packaged);
            fault.assert_triggered();
            drop(fault);
            f.assert_current(1, NEXT);
            assert_eq!(
                f.store.transaction_state(BuildRevision(1)).unwrap(),
                if point == Point::JournalSync {
                    TransactionState::Committed
                } else {
                    TransactionState::UnknownCommit
                }
            );
            let mut paths = vec!["revisions/1.manifest"];
            if packaged {
                paths.extend([
                    "revisions/1.publication",
                    "runtime/1/manifest.bin",
                    "runtime/1/containers/base.container",
                ]);
            }
            let preserved: Vec<_> = paths
                .into_iter()
                .map(|path| (path, fs::read(f.path(path)).unwrap()))
                .collect();

            let mut successor = second.begin(BuildRevision(2), Some(BuildRevision(1)));
            successor
                .stage(AssetId(1), descriptor(LATEST), LATEST.to_vec())
                .unwrap();
            let new_id = successor.transaction_id();
            assert_ne!(old_id, new_id);
            let trace = FaultGuard::trace();
            successor.commit().unwrap();
            let events = trace.events();
            drop(trace);
            // Even a fully readable Commit from the failed JournalSync must
            // be stabilized before accepting a subsequent transaction. A
            // Prepare's own sync is too late to satisfy this barrier.
            let root_sync = events
                .iter()
                .position(|(path, point)| path == f.root.path() && *point == Point::DirectorySync)
                .expect("the second handle must stabilize CURRENT");
            let journal_sync = events
                .iter()
                .position(|(path, point)| *path == f.journal() && *point == Point::JournalSync)
                .expect("the second handle must stabilize the predecessor journal");
            let first_write = events
                .iter()
                .position(|(path, point)| *path == f.journal() && *point == Point::JournalWrite)
                .unwrap();
            assert!(root_sync < journal_sync && journal_sync < first_write);
            f.assert_current(2, LATEST);

            let records = f.store.journal.scan().unwrap();
            let old_commit = records
                .iter()
                .position(|record| matches!(record, JournalRecord::Commit { transaction_id, .. } if *transaction_id == old_id))
                .expect("the predecessor must be committed, not orphaned by CURRENT advancing");
            let next_prepare = records
                .iter()
                .position(|record| matches!(record, JournalRecord::Prepare { transaction_id, .. } if *transaction_id == new_id))
                .unwrap();
            assert!(old_commit < next_prepare);
            assert!(!records.iter().any(|record| matches!(record,
                JournalRecord::Abort { transaction_id, .. } if *transaction_id == old_id
            )));
            for store in [&f.store, &second] {
                assert_eq!(
                    store.reconcile_transaction(old_id).unwrap(),
                    TransactionState::Committed
                );
                assert_eq!(
                    store.reconcile_transaction(new_id).unwrap(),
                    TransactionState::Committed
                );
                store.validate_current_manifest(BuildRevision(0)).unwrap();
                store.validate_current_manifest(BuildRevision(1)).unwrap();
                store.validate_current_manifest(BuildRevision(2)).unwrap();
            }
            let journal = fs::read(f.journal()).unwrap();
            let reopened = RevisionStore::open(f.root.path()).unwrap();
            for _ in 0..2 {
                assert_eq!(
                    reopened.reconcile_transaction(old_id).unwrap(),
                    TransactionState::Committed
                );
                assert_eq!(
                    reopened.reconcile_transaction(new_id).unwrap(),
                    TransactionState::Committed
                );
            }
            assert_eq!(
                reopened.committed_revisions_since(None).unwrap(),
                vec![BuildRevision(0), BuildRevision(1), BuildRevision(2)]
            );
            assert_eq!(reopened.journal.scan().unwrap().len(), 6);
            assert_eq!(fs::read(f.journal()).unwrap(), journal);
            for (path, bytes) in preserved {
                assert_eq!(fs::read(f.path(path)).unwrap(), bytes, "{path}");
            }
            reopened
                .validate_current_manifest(BuildRevision(1))
                .unwrap();
            for payload in [BASE, NEXT, LATEST] {
                assert_eq!(
                    reopened.cas.read(ContentHash::digest(payload)).unwrap(),
                    payload
                );
            }
        }
    }
}

#[test]
fn abort_retry_resyncs_parents_of_already_removed_outputs_before_marker() {
    for (target, packaged) in [("revisions", false), ("revisions", true), ("runtime", true)] {
        let skip = abort_directory_sync_skip(packaged, target);
        let f = Fixture::new();
        let id = prepare_orphan(&f, packaged);
        assert!(f.path("revisions/1.manifest").exists());
        if packaged {
            assert!(f.path("revisions/1.publication").exists());
            assert!(f.path("runtime/1").exists());
        }
        let journal = fs::read(f.journal()).unwrap();
        let fault = FaultGuard::fail(f.path(target), Point::DirectorySync, skip);
        assert!(matches!(
            f.store.reconcile_transaction(id),
            Err(PublishError::Io(_))
        ));
        fault.assert_triggered();
        assert!(!fault
            .events()
            .iter()
            .any(|(path, point)| { *path == f.journal() && *point == Point::JournalWrite }));
        drop(fault);
        // Select the last sync for this parent so all of its corresponding
        // child paths are already absent on the next recovery attempt.
        if target == "revisions" {
            assert!(!f.path("revisions/1.manifest").exists());
            assert!(!f.path("revisions/1.publication").exists());
        } else {
            assert!(!f.path("runtime/1").exists());
        }
        assert_eq!(fs::read(f.journal()).unwrap(), journal);

        // No child remains to unlink in the target directory, but its sync
        // failure must still prevent an Abort from being certified.
        let fault = FaultGuard::fail(f.path(target), Point::DirectorySync, 0);
        assert!(matches!(
            f.store.reconcile_transaction(id),
            Err(PublishError::Io(_))
        ));
        fault.assert_triggered();
        let events = fault.events();
        drop(fault);
        let root_sync = events
            .iter()
            .position(|(path, point)| path == f.root.path() && *point == Point::DirectorySync)
            .unwrap();
        let journal_sync = events
            .iter()
            .position(|(path, point)| *path == f.journal() && *point == Point::JournalSync)
            .unwrap();
        let retry_sync = events
            .iter()
            .position(|(path, point)| *path == f.path(target) && *point == Point::DirectorySync)
            .expect("retry must sync the parent even when its candidate child is absent");
        assert!(root_sync < journal_sync && journal_sync < retry_sync);
        assert!(!events
            .iter()
            .any(|(path, point)| { *path == f.journal() && *point == Point::JournalWrite }));
        assert_eq!(fs::read(f.journal()).unwrap(), journal);
        assert_eq!(
            f.store.transaction_state(BuildRevision(1)).unwrap(),
            TransactionState::Prepared
        );
        f.assert_current(0, BASE);

        let trace = FaultGuard::trace();
        assert_eq!(
            f.store.reconcile_transaction(id).unwrap(),
            TransactionState::Aborted
        );
        let events = trace.events();
        drop(trace);
        let abort_write = events
            .iter()
            .position(|(path, point)| *path == f.journal() && *point == Point::JournalWrite)
            .unwrap();
        for parent in if packaged {
            &["revisions", "runtime"][..]
        } else {
            &["revisions"][..]
        } {
            assert!(
                events[..abort_write].iter().any(|(path, point)| {
                    *path == f.path(parent) && *point == Point::DirectorySync
                }),
                "{parent} must be synced before the Abort append"
            );
        }
        assert!(!f.path("revisions/1.manifest").exists());
        assert!(!f.path("revisions/1.publication").exists());
        assert!(!f.path("runtime/1").exists());
        let records = f.store.journal.scan().unwrap();
        assert_eq!(
            records
                .iter()
                .filter(|record| matches!(record,
                    JournalRecord::Abort { transaction_id, .. } if *transaction_id == id
                ))
                .count(),
            1
        );
        let journal = fs::read(f.journal()).unwrap();
        let reopened = RevisionStore::open(f.root.path()).unwrap();
        for store in [&f.store, &reopened] {
            assert_eq!(
                store.reconcile_transaction(id).unwrap(),
                TransactionState::Aborted
            );
            assert_eq!(store.current_revision().unwrap(), Some(BuildRevision(0)));
        }
        assert_eq!(fs::read(f.journal()).unwrap(), journal);
        f.assert_current(0, BASE);
    }
}

#[test]
fn aborted_attempt_can_retry_revision_with_new_id_without_reclassifying_old_attempt() {
    let f = Fixture::new();
    let tx = f.candidate(true);
    let old_id = tx.transaction_id();
    let fault = FaultGuard::fail(f.path("CURRENT"), Point::PointerReplace, 0);
    assert!(tx.commit().is_err());
    fault.assert_triggered();
    drop(fault);
    assert_eq!(
        f.store.reconcile_transaction(old_id).unwrap(),
        TransactionState::Aborted
    );
    let retry = f.candidate(true);
    let new_id = retry.transaction_id();
    assert_ne!(new_id, old_id);
    retry.commit().unwrap();
    assert_eq!(
        f.store.reconcile_transaction(old_id).unwrap(),
        TransactionState::Aborted
    );
    assert_eq!(
        f.store.reconcile_transaction(new_id).unwrap(),
        TransactionState::Committed
    );
    assert_eq!(
        f.store.transaction_state(BuildRevision(1)).unwrap(),
        TransactionState::Committed
    );
    let (manifest, _) =
        RevisionStore::read_committed_manifest(f.root.path(), BuildRevision(1)).unwrap();
    assert_eq!(manifest.entries[&AssetId(1)], descriptor(NEXT));
}

#[test]
fn next_publication_repairs_incomplete_prepare_before_appending() {
    let f = Fixture::new();
    let fault = FaultGuard::fail(f.journal(), Point::JournalPartialWrite, 0);
    assert!(f.candidate(false).commit().is_err());
    fault.assert_triggered();
    drop(fault);
    let partial = fs::read(f.journal()).unwrap();
    assert_eq!(
        f.store.transaction_state(BuildRevision(1)).unwrap(),
        TransactionState::Unknown
    );
    assert_eq!(fs::read(f.journal()).unwrap(), partial);
    f.candidate(false).commit().unwrap();
    assert_eq!(f.store.journal.scan().unwrap().len(), 4);
    f.assert_current(1, NEXT);
    assert_eq!(
        RevisionStore::open(f.root.path())
            .unwrap()
            .current_revision()
            .unwrap(),
        Some(BuildRevision(1))
    );
}

#[test]
fn recovery_refuses_corrupt_candidate_instead_of_certifying_commit() {
    let skip = publication_fault_skip(
        false,
        "transactions/journal.bin",
        Point::JournalWrite,
        PublicationPhase::AfterPointerReplace,
    );
    let f = Fixture::new();
    let tx = f.candidate(false);
    let id = tx.transaction_id();
    let fault = FaultGuard::fail(f.journal(), Point::JournalWrite, skip);
    assert_unknown(tx.commit().unwrap_err(), id, false);
    fault.assert_triggered();
    drop(fault);
    let blob = f.store.cas.blob_path(ContentHash::digest(NEXT));
    fs::write(&blob, b"corrupt candidate").unwrap();
    assert!(f.store.reconcile_transaction(id).is_err());
    assert_eq!(
        f.store.transaction_state(BuildRevision(1)).unwrap(),
        TransactionState::UnknownCommit
    );
    fs::write(&blob, NEXT).unwrap();
    assert_eq!(
        f.store.reconcile_transaction(id).unwrap(),
        TransactionState::Committed
    );
    f.assert_current(1, NEXT);
}

#[test]
fn observed_build_never_claims_publication_when_commit_is_uncertain() {
    let root = tempfile::tempdir().unwrap();
    let store = RevisionStore::open(root.path()).unwrap();
    let mut ddc = crate::DerivedDataCache::open(root.path().join("ddc")).unwrap();
    let mut graph = crate::BuildGraph::new();
    graph
        .add_job(crate::BuildJob::new(
            crate::JobId(1),
            [],
            |_: &[&[u8]]| Ok(NEXT.to_vec()),
        ))
        .unwrap();
    let specs = BTreeMap::from([(
        crate::JobId(1),
        crate::ArtifactSpec {
            asset: AssetId(1),
            processor_id: 7,
            processor_version: 1,
            canonical_settings: vec![],
            profile_hash: [1; 32],
            toolchain_fingerprint: vec![],
            environment_fingerprint: vec![],
            kind: 4,
            schema: 1,
            alignment: 16,
        },
    )]);
    struct Events(Vec<crate::BuildEvent>);
    impl crate::BuildObserver for Events {
        fn on_event(&mut self, event: &crate::BuildEvent) -> Result<(), String> {
            self.0.push(event.clone());
            Ok(())
        }
    }
    let mut events = Events(vec![]);
    let fault = FaultGuard::fail(root.path(), Point::DirectorySync, 0);
    let observed = crate::BuildExecutor {
        protocol_version: 1,
    }
    .execute_observed(
        &graph,
        &specs,
        &store,
        &mut ddc,
        BuildRevision(0),
        crate::BuildObservationOptions::default(),
        &mut events,
    );
    let Err(crate::BuildExecutionError::Publish(PublishError::UnknownCommit {
        transaction_id,
        revision,
        manifest_hash,
        publication_hash,
        ..
    })) = observed.result
    else {
        panic!("expected uncertain publication");
    };
    fault.assert_triggered();
    drop(fault);
    assert!(events.0.iter().all(|event| !matches!(
        event.kind,
        crate::BuildEventKind::PublicationCommitted { .. }
    )));
    let crate::BuildEventKind::BuildFinished {
        outcome,
        failure: Some(failure),
    } = &events.0.last().unwrap().kind
    else {
        panic!("expected structured uncertain completion");
    };
    assert_eq!(*outcome, crate::BuildOutcome::CommitUncertain);
    assert_eq!(failure.phase, crate::NodePhase::Publication);
    assert_eq!(failure.kind, crate::NodeFailureKind::CommitUncertain);
    assert_eq!(
        failure.commit_uncertainty,
        Some(crate::CommitUncertainty {
            transaction_id,
            revision,
            manifest_hash,
            publication_hash,
        })
    );
    assert!(matches!(
        events.0.last().unwrap().kind,
        crate::BuildEventKind::BuildFinished {
            outcome: crate::BuildOutcome::CommitUncertain,
            ..
        }
    ));
    assert_eq!(
        store.reconcile_transaction(transaction_id).unwrap(),
        TransactionState::Committed
    );
}
