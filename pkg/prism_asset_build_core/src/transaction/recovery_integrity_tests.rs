use super::faults::{FaultGuard, Point};
use super::*;
use crate::types::{ArtifactKey, ContentHash};

fn descriptor(payload: &[u8]) -> ArtifactDescriptor {
    ArtifactDescriptor::for_bytes(ArtifactKey([0x31; 32]), 7, 1, 16, vec![], payload)
}

fn commit(
    store: &RevisionStore,
    revision: u64,
    previous: Option<u64>,
    payload: &[u8],
) -> TransactionId {
    let mut transaction = store.begin(BuildRevision(revision), previous.map(BuildRevision));
    transaction
        .stage(AssetId(1), descriptor(payload), payload.to_vec())
        .unwrap();
    let id = transaction.transaction_id();
    transaction.commit().unwrap();
    id
}

fn manifest_path(root: &Path, revision: u64) -> PathBuf {
    root.join("revisions").join(format!("{revision}.manifest"))
}

fn set_current(root: &Path, revision: Option<u64>) {
    match revision {
        Some(revision) => fs::write(root.join("CURRENT"), revision.to_le_bytes()).unwrap(),
        None => fs::remove_file(root.join("CURRENT")).unwrap(),
    }
}

#[test]
fn committed_manifest_bytes_must_match_journal_even_when_commit_is_readable() {
    let root = tempfile::tempdir().unwrap();
    let store = RevisionStore::open(root.path()).unwrap();
    let id = commit(&store, 0, None, b"manifest-bound payload");
    let journal_before = fs::read(root.path().join("transactions/journal.bin")).unwrap();

    let path = manifest_path(root.path(), 0);
    let mut manifest = fs::read(&path).unwrap();
    // Schema is deliberately opaque to manifest validation; changing it keeps
    // the file canonical and its CAS closure intact while changing its digest.
    let schema_offset = MANIFEST_MAGIC.len() + 8 + 4 + 16 + 32 + 16;
    manifest[schema_offset] ^= 1;
    fs::write(path, manifest).unwrap();

    assert!(matches!(
        RevisionStore::open(root.path()),
        Err(PublishError::Invalid(
            "CURRENT manifest differs from transaction journal"
        ))
    ));
    assert_eq!(
        fs::read(root.path().join("transactions/journal.bin")).unwrap(),
        journal_before,
        "failed validation must not append or repair a terminal marker"
    );
    assert!(matches!(
        store.reconcile_transaction(id),
        Err(PublishError::Invalid(
            "CURRENT manifest differs from transaction journal"
        ))
    ));
}

#[test]
fn readable_commit_after_sync_failure_still_rechecks_manifest_binding() {
    let root = tempfile::tempdir().unwrap();
    let store = RevisionStore::open(root.path()).unwrap();
    let transaction_id = TransactionId([0xA4; 16]);
    let mut transaction = store.begin_with_id(BuildRevision(0), None, transaction_id);
    transaction
        .stage(
            AssetId(1),
            descriptor(b"readable commit payload"),
            b"readable commit payload".to_vec(),
        )
        .unwrap();
    let journal = root.path().join("transactions/journal.bin");
    let fault = FaultGuard::fail(journal, Point::JournalSync, 2);
    assert!(matches!(
        transaction.commit(),
        Err(PublishError::UnknownCommit { .. })
    ));
    fault.assert_triggered();
    drop(fault);
    assert_eq!(
        store.transaction_state(BuildRevision(0)).unwrap(),
        TransactionState::Committed,
        "the complete marker remains observable despite its failed sync"
    );

    let path = manifest_path(root.path(), 0);
    let mut manifest = fs::read(&path).unwrap();
    let schema_offset = MANIFEST_MAGIC.len() + 8 + 4 + 16 + 32 + 16;
    manifest[schema_offset] ^= 1;
    fs::write(path, manifest).unwrap();
    assert!(matches!(
        store.reconcile_transaction(transaction_id),
        Err(PublishError::Invalid(
            "CURRENT manifest differs from transaction journal"
        ))
    ));
}

#[test]
fn missing_or_rewound_current_with_committed_history_fails_without_journal_mutation() {
    for damaged_current in [None, Some(0)] {
        let root = tempfile::tempdir().unwrap();
        let store = RevisionStore::open(root.path()).unwrap();
        commit(&store, 0, None, b"revision zero");
        commit(&store, 1, Some(0), b"revision one");
        let journal_path = root.path().join("transactions/journal.bin");
        let journal_before = fs::read(&journal_path).unwrap();

        set_current(root.path(), damaged_current);
        let error = RevisionStore::open(root.path()).unwrap_err();
        assert!(matches!(
            error,
            PublishError::Invalid("CURRENT is missing despite committed journal history")
                | PublishError::Invalid("CURRENT precedes committed journal history")
        ));
        assert_eq!(fs::read(journal_path).unwrap(), journal_before);

        // Restoring the authoritative pointer permits recovery and the next
        // monotonic publication, proving the rejection itself did not poison
        // the journal with an Abort or duplicate Prepare.
        set_current(root.path(), Some(1));
        let reopened = RevisionStore::open(root.path()).unwrap();
        commit(&reopened, 2, Some(1), b"revision two");
        assert_eq!(reopened.current_revision().unwrap(), Some(BuildRevision(2)));
    }
}

#[test]
fn prepared_next_revision_remains_recoverable_and_pre_pointer_prepare_aborts() {
    // A completed baseline plus the renamed candidate pointer but a missing
    // Commit marker is the legitimate uncertain-commit recovery path.
    let root = tempfile::tempdir().unwrap();
    let store = RevisionStore::open(root.path()).unwrap();
    commit(&store, 0, None, b"baseline");
    let mut candidate = store.begin(BuildRevision(1), Some(BuildRevision(0)));
    candidate
        .stage(AssetId(1), descriptor(b"candidate"), b"candidate".to_vec())
        .unwrap();
    let candidate_id = candidate.transaction_id();
    candidate.commit().unwrap();
    let journal_path = root.path().join("transactions/journal.bin");
    let length = fs::metadata(&journal_path).unwrap().len();
    OpenOptions::new()
        .write(true)
        .open(&journal_path)
        .unwrap()
        .set_len(length - crate::journal::FRAME_SIZE as u64)
        .unwrap();
    assert_eq!(
        store.reconcile_transaction(candidate_id).unwrap(),
        TransactionState::Committed
    );
    assert_eq!(store.current_revision().unwrap(), Some(BuildRevision(1)));

    // At a later revision, Prepare without pointer replacement is a legitimate
    // orphan and must Abort while preserving the committed CURRENT baseline.
    let mut orphan = store.begin(BuildRevision(2), Some(BuildRevision(1)));
    orphan
        .stage(AssetId(1), descriptor(b"orphan"), b"orphan".to_vec())
        .unwrap();
    let orphan_id = orphan.transaction_id();
    let fault = FaultGuard::fail(root.path().join("CURRENT"), Point::PointerReplace, 0);
    assert!(matches!(orphan.commit(), Err(PublishError::Io(_))));
    fault.assert_triggered();
    drop(fault);
    assert_eq!(
        store.reconcile_transaction(orphan_id).unwrap(),
        TransactionState::Aborted
    );
    assert_eq!(store.current_revision().unwrap(), Some(BuildRevision(1)));
}

#[test]
fn committed_revision_cannot_be_reused_after_current_is_repaired() {
    let root = tempfile::tempdir().unwrap();
    let store = RevisionStore::open(root.path()).unwrap();
    commit(&store, 0, None, b"committed immutable output");
    set_current(root.path(), None);
    assert!(RevisionStore::open(root.path()).is_err());

    // The open handle also enforces journal revision uniqueness if the pointer
    // is repaired externally before a caller attempts a stale retry.
    set_current(root.path(), Some(0));
    let mut retry = store.begin(BuildRevision(0), None);
    retry
        .stage(
            AssetId(1),
            descriptor(b"different bytes"),
            b"different bytes".to_vec(),
        )
        .unwrap();
    assert!(matches!(
        retry.commit(),
        Err(PublishError::Conflict {
            expected: None,
            actual: Some(BuildRevision(0)),
        })
    ));
    assert_eq!(
        store.manifest(BuildRevision(0)).unwrap().entries[&AssetId(1)].content_hash,
        ContentHash::digest(b"committed immutable output")
    );
}
