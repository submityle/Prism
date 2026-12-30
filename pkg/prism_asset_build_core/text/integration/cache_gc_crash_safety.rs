//! Acceptance evidence for crash-safe cache collection.
//!
//! The contract under test:
//!
//! * every deletion is a rename into `gc/quarantine/`, so an interruption leaves
//!   each file either fully at its old location or fully quarantined,
//! * blobs move last, so interrupting a run can never leave a retained revision
//!   with a missing blob, and the store still opens on the interrupted state,
//! * `recover` empties an interrupted quarantine and a follow-up run finishes the
//!   work, which makes the interrupted state self-healing rather than corrupt,
//! * a plan made before the directory changed is refused instead of being
//!   applied to a state it no longer describes.

extern crate alloc;

use prism_asset_build_core::{
    apply, blob_digests, blob_path, plan, quarantine_path, recover, ArtifactDescriptor,
    ArtifactKey, ArtifactStorageClass, AssetId, AssetInventory, BuildRevision, ContentHash,
    GcError, GcPolicy, InventoryPolicy, RevisionStore,
};
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

type Test<T> = Result<T, Box<dyn std::error::Error>>;

/// Directory mode used to make a rename fail with a permission error.
const READ_ONLY_DIRECTORY: u32 = 0o500;
/// Directory mode restored after the injected failure.
const WRITABLE_DIRECTORY: u32 = 0o755;

fn error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(io::Error::other(message.into()))
}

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

    fn publish(&mut self, revision: u64, bytes: &[u8]) -> Test<()> {
        let expected = if revision == 0 {
            None
        } else {
            Some(BuildRevision(revision - 1))
        };
        let mut transaction = self.store.begin(BuildRevision(revision), expected);
        transaction.stage(AssetId(1), descriptor(bytes), bytes.to_vec())?;
        transaction.commit()?;
        Ok(())
    }

    fn blob(&self, bytes: &[u8]) -> Test<PathBuf> {
        blob_path(self.root(), ContentHash::digest(bytes))
            .ok_or_else(|| error("digest has no canonical path"))
    }
}

fn descriptor(bytes: &[u8]) -> ArtifactDescriptor {
    ArtifactDescriptor {
        key: ArtifactKey([7; 32]),
        kind: 4,
        schema: 1,
        storage_class: ArtifactStorageClass::Shared,
        content_hash: ContentHash::digest(bytes),
        byte_len: bytes.len() as u64,
        alignment: 16,
        dependencies: Vec::new(),
    }
}

fn set_mode(path: &Path, mode: u32) -> Test<()> {
    let mut permissions = fs::metadata(path)?.permissions();
    permissions.set_mode(mode);
    fs::set_permissions(path, permissions)?;
    Ok(())
}

/// Every regular file below `root`, as sorted relative paths.
fn snapshot(root: &Path) -> Test<Vec<String>> {
    let mut files = Vec::new();
    collect(root, root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect(root: &Path, path: &Path, files: &mut Vec<String>) -> Test<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect(root, &entry.path(), files)?;
        } else if file_type.is_file() {
            files.push(
                entry
                    .path()
                    .strip_prefix(root)
                    .map_err(|_| error("entry outside the fixture root"))?
                    .to_string_lossy()
                    .to_string(),
            );
        }
    }
    Ok(())
}

#[test]
fn an_interrupted_collection_leaves_a_consistent_directory() -> Test<()> {
    let mut fixture = Fixture::new()?;
    let zero = b"crash revision zero";
    let one = b"crash revision one";
    let two = b"crash revision two";
    fixture.publish(0, zero)?;
    fixture.publish(1, one)?;
    fixture.publish(2, two)?;

    let policy = GcPolicy::default();
    let dry = plan(fixture.root(), &policy)?;
    assert_eq!(dry.evicted(), [BuildRevision(0), BuildRevision(1)]);

    // The blobs move after the metadata, so making the block's own CAS shard
    // read-only interrupts the run in the phase that matters most.
    let zero_blob = fixture.blob(zero)?;
    let shard = zero_blob
        .parent()
        .ok_or_else(|| error("blob has no shard directory"))?
        .to_path_buf();
    set_mode(&shard, READ_ONLY_DIRECTORY)?;
    let interrupted = apply(fixture.root(), &dry);
    set_mode(&shard, WRITABLE_DIRECTORY)?;

    match interrupted {
        Err(GcError::DeletionFailed { moved, cause }) => {
            assert!(moved >= 2, "the metadata phase finished before the failure");
            assert_eq!(cause.kind(), io::ErrorKind::PermissionDenied);
        }
        Err(other) => return Err(error(format!("expected a deletion failure, got {other}"))),
        Ok(report) => {
            return Err(error(format!(
                "expected a deletion failure, completed {} files instead",
                report.deleted_files
            )));
        }
    }

    // Everything a retained revision needs is still there, and the store opens.
    assert!(fixture.blob(two)?.exists(), "the CURRENT blob survives");
    let reopened = RevisionStore::open(fixture.root())?;
    assert_eq!(reopened.current_revision()?, Some(BuildRevision(2)));
    assert_eq!(reopened.cas().read(ContentHash::digest(two))?, two);

    let interrupted_inventory = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert!(
        interrupted_inventory.missing_references().is_empty(),
        "no retained revision lost a blob"
    );
    let (quarantined, quarantined_bytes) = interrupted_inventory.quarantined();
    assert!(quarantined >= 2, "the moved metadata waits in quarantine");
    assert!(quarantined_bytes > 0);
    assert!(quarantine_path(fixture.root()).is_dir());

    // Recovery empties the quarantine; the follow-up plan then finishes the job.
    let (recovered_files, _) = recover(fixture.root())?;
    assert_eq!(recovered_files, quarantined);
    let after_recovery = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert_eq!(after_recovery.quarantined(), (0, 0));
    assert!(after_recovery.missing_references().is_empty());
    assert_eq!(after_recovery.revisions().len(), 1, "only CURRENT is left");

    let follow_up = plan(fixture.root(), &policy)?;
    assert!(follow_up.evicted().is_empty(), "the old revisions are gone");
    assert_eq!(follow_up.retained(), [BuildRevision(2)]);
    let report = apply(fixture.root(), &follow_up)?;
    assert!(report.deleted_bytes > 0);
    assert!(!fixture.blob(zero)?.exists());
    assert!(!fixture.blob(one)?.exists());
    assert!(fixture.blob(two)?.exists());
    assert_eq!(blob_digests(fixture.root())?, [ContentHash::digest(two)]);

    let final_state = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert!(final_state.missing_references().is_empty());
    assert_eq!(final_state.totals().orphan_blobs, 0);
    Ok(())
}

#[test]
fn recovery_removes_only_quarantined_leftovers() -> Test<()> {
    let mut fixture = Fixture::new()?;
    fixture.publish(0, b"recovery payload")?;
    let before = snapshot(fixture.root())?;

    // Nothing to recover in a clean directory.
    assert_eq!(recover(fixture.root())?, (0, 0));
    assert_eq!(snapshot(fixture.root())?, before);

    let junk = quarantine_path(fixture.root())
        .join("interrupted")
        .join("stale.bin");
    if let Some(parent) = junk.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&junk, b"leftover bytes")?;
    assert!(junk.exists());

    let (files, bytes) = recover(fixture.root())?;
    assert_eq!(files, 1);
    assert_eq!(bytes, u64::try_from(b"leftover bytes".len())?);
    assert!(!junk.exists());
    // The live store is untouched by recovery.
    assert_eq!(
        snapshot(fixture.root())?.len(),
        before.len(),
        "recovery only removes quarantined files"
    );
    let reopened = RevisionStore::open(fixture.root())?;
    assert_eq!(
        reopened
            .cas()
            .read(ContentHash::digest(b"recovery payload"))?,
        b"recovery payload"
    );
    Ok(())
}

#[test]
fn a_plan_is_refused_once_the_directory_changed() -> Test<()> {
    let mut fixture = Fixture::new()?;
    let zero = b"stale plan zero";
    fixture.publish(0, zero)?;
    fixture.publish(1, b"stale plan one")?;
    let stale = plan(fixture.root(), &GcPolicy::default())?;
    assert_eq!(stale.evicted(), [BuildRevision(0)]);

    fixture.publish(2, b"stale plan two")?;
    match apply(fixture.root(), &stale) {
        Err(GcError::Changed) => {}
        Err(other) => return Err(error(format!("expected a staleness refusal, got {other}"))),
        Ok(report) => {
            return Err(error(format!(
                "a stale plan deleted {} files",
                report.deleted_files
            )));
        }
    }
    assert!(
        fixture.blob(zero)?.exists(),
        "a refused plan writes nothing"
    );
    assert!(fixture.root().join("revisions/0.manifest").exists());
    let inventory = AssetInventory::scan(fixture.root(), &InventoryPolicy::default())?;
    assert_eq!(inventory.revisions().len(), 3);
    assert!(inventory.missing_references().is_empty());
    Ok(())
}
