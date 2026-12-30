//! Crash, corruption, and budget tests for [`super::CheckpointStore`].
//!
//! Every test drives the real filesystem: it appends records through
//! [`super::CheckpointedWorld`], commits generations, then damages the
//! on-disk artifacts at a precise byte and asserts that recovery lands on
//! the newest state that is still provably complete. The invariant shared by
//! all of them is: a confirmed write is either recovered or reported as an
//! error, never silently dropped.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{
    CheckpointError, CheckpointFallback, CheckpointStore, CheckpointedWorld, RecoveryBudget,
};
use crate::durable_tests::transaction;
use crate::{
    encode_snapshot, AppendOnlyLog, FileJournal, JournalError, Snapshot, Timeline, Transaction,
    WorldState,
};

/// A uniquely named directory removed when the test finishes.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after the Unix epoch")
            .as_nanos();
        let count = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = std::format!(
            "prism-checkpoint-{label}-{}-{nanos}-{count}",
            std::process::id()
        );
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path).expect("create scratch directory");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Best effort: a leftover scratch directory never fails a test.
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Returns the checkpoint base path inside `scratch`.
fn base(scratch: &Scratch) -> PathBuf {
    scratch.join("world.ckpt")
}

/// Returns the journal path inside `scratch`.
fn journal(scratch: &Scratch) -> PathBuf {
    scratch.join("world.journal")
}

/// Returns the journal sequence covering `count` committed records.
fn tail_at(count: usize) -> u64 {
    count as u64
}

/// Builds `count` valid transactions with sequences `0..count`.
fn transactions(count: usize) -> Vec<Transaction> {
    (0..count)
        .map(|index| {
            transaction(
                index as u128 + 1,
                index as u64 + 1,
                index as u64,
                index as i64,
            )
        })
        .collect()
}

/// Returns the state produced by replaying `count` committed transactions.
fn state_at(count: usize) -> WorldState {
    let mut state = WorldState::new();
    for transaction in transactions(count) {
        state.apply_delta(transaction.object(), transaction.delta());
    }
    state
}

/// Opens the checkpointed world of `scratch` with the default budget.
fn open(scratch: &Scratch) -> CheckpointedWorld {
    CheckpointedWorld::open(base(scratch), journal(scratch)).expect("open checkpointed world")
}

/// Returns the generation file path for `generation`.
fn generation_path(scratch: &Scratch, generation: u64) -> PathBuf {
    scratch.join(&std::format!("world.ckpt.g{generation}"))
}

/// Returns the manifest file path.
fn manifest_path(scratch: &Scratch) -> PathBuf {
    scratch.join("world.ckpt.manifest")
}

/// Returns the sorted file names inside `scratch`.
fn entries(scratch: &Scratch) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(&scratch.path)
        .expect("read scratch directory")
        .map(|entry| {
            entry
                .expect("directory entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

/// Appends every transaction in `slice` to `world`.
fn append_all(world: &mut CheckpointedWorld, slice: &[Transaction]) {
    for item in slice {
        world.append(item.clone()).expect("append transaction");
    }
}

/// Returns a one-bit-mutated copy of `bytes`.
fn flipped(bytes: &[u8], offset: usize, bit: u32) -> Vec<u8> {
    let mut copy = bytes.to_vec();
    copy[offset] ^= 1_u8 << bit;
    copy
}

/// Projects the "no complete generation is left" error into a comparable pair.
///
/// Keeping the projection in one place lets the tests assert on the variant and
/// its payload without panicking on an unexpected error.
fn no_valid_checkpoint(error: CheckpointError) -> Option<(u64, CheckpointFallback)> {
    match error {
        CheckpointError::NoValidCheckpoint { generation, reason } => Some((generation, reason)),
        _ => None,
    }
}

/// Projects a rejected save into its `(bytes, max)` payload.
fn oversized_snapshot(error: CheckpointError) -> Option<(u64, u64)> {
    match error {
        CheckpointError::SnapshotTooLarge { bytes, max } => Some((bytes, max)),
        _ => None,
    }
}

/// Projects a rejected recovery into its `(tail, max)` payload.
fn tail_exceeded(error: CheckpointError) -> Option<(usize, usize)> {
    match error {
        CheckpointError::TailBudgetExceeded { tail, max } => Some((tail, max)),
        _ => None,
    }
}

/// Replays the journal of `scratch` into a validated log without a checkpoint.
fn reopen_log(scratch: &Scratch) -> AppendOnlyLog {
    FileJournal::open(journal(scratch))
        .expect("open journal")
        .log()
        .clone()
}

/// Invariant: a checkpoint shortens replay only, it never edits the journal and
/// never changes the recovered state.
#[test]
fn checkpoint_replays_only_the_journal_tail_after_reopen() {
    let scratch = Scratch::new("tail");
    let all = transactions(5);
    let mut world = open(&scratch);
    assert_eq!(world.report().base_generation(), None);
    assert_eq!(world.report().base_sequence(), 0);
    assert_eq!(
        world.report().replayed_transactions(),
        0,
        "a fresh journal holds no record to replay"
    );

    append_all(&mut world, &all[..3]);
    let journal_len = fs::metadata(journal(&scratch))
        .expect("journal metadata")
        .len();
    let generation = world.checkpoint().expect("commit checkpoint");
    assert_eq!(generation, 1);
    assert_eq!(
        fs::metadata(journal(&scratch))
            .expect("journal metadata")
            .len(),
        journal_len,
        "a checkpoint must not rewrite the journal"
    );

    append_all(&mut world, &all[3..]);
    assert_eq!(world.state(), &state_at(5));
    drop(world);

    let reopened = open(&scratch);
    assert_eq!(reopened.report().base_generation(), Some(1));
    assert_eq!(reopened.report().base_sequence(), tail_at(3));
    assert_eq!(
        reopened.report().replayed_transactions(),
        2,
        "only the records after the checkpoint are replayed"
    );
    assert_eq!(reopened.report().rollback(), None);
    assert_eq!(reopened.state(), &state_at(5));
    let full = Timeline::replay(
        &Snapshot::new(0, WorldState::new()),
        reopened.journal().log(),
    )
    .expect("full replay without the checkpoint");
    assert_eq!(reopened.state(), &full);
}

/// Invariant: saving prunes every generation the committed chain cannot use,
/// leaves no temporary file behind, and the newest generation wins on load.
#[test]
fn checkpoint_saves_rotate_generations_and_retain_the_previous_one() {
    let scratch = Scratch::new("rotate");
    let all = transactions(3);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..1]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    append_all(&mut world, &all[1..2]);
    assert_eq!(world.checkpoint().expect("second checkpoint"), 2);
    append_all(&mut world, &all[2..]);
    assert_eq!(world.checkpoint().expect("third checkpoint"), 3);
    drop(world);

    let names = entries(&scratch);
    // g2 is written as a delta of g1 and g3 as a delta of g2, so g1 is the only
    // complete state the chain can be replayed from and must survive pruning.
    assert!(
        names.iter().any(|name| name == "world.ckpt.g1"),
        "the complete generation the chain is replayed from is retained: {names:?}"
    );
    assert!(names.iter().any(|name| name == "world.ckpt.g2"));
    assert!(names.iter().any(|name| name == "world.ckpt.g3"));
    assert!(
        !names.iter().any(|name| name.contains("tmp")),
        "atomic writes leave no temporary file behind: {names:?}"
    );

    let store = CheckpointStore::new(base(&scratch));
    let loaded = store.load().expect("load").expect("some checkpoint");
    assert_eq!(loaded.generation(), 3);
    assert_eq!(loaded.snapshot().sequence(), tail_at(3));
    assert_eq!(loaded.snapshot().state(), &state_at(3));
    assert_eq!(loaded.rollback(), None);
}

/// Invariant: a generation truncated at any byte falls back to the previous
/// complete generation with exactly its state, and the cut is reported.
#[test]
fn every_truncation_of_the_current_generation_falls_back_to_the_previous_one() {
    let scratch = Scratch::new("gen-truncate");
    let all = transactions(4);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..2]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    append_all(&mut world, &all[2..]);
    assert_eq!(world.checkpoint().expect("second checkpoint"), 2);
    drop(world);

    let path = generation_path(&scratch, 2);
    let pristine = fs::read(&path).expect("read generation");
    let store = CheckpointStore::new(base(&scratch));
    for cut in 0..pristine.len() {
        fs::write(&path, &pristine[..cut]).expect("truncate generation");
        let loaded = store.load().expect("load").expect("rollback checkpoint");
        assert_eq!(
            loaded.generation(),
            1,
            "cut at byte {cut} of {} must fall back",
            pristine.len()
        );
        assert_eq!(
            loaded.rollback().map(|rollback| rollback.reason()),
            Some(CheckpointFallback::LengthMismatch),
            "cut at byte {cut}"
        );
        assert_eq!(
            loaded
                .rollback()
                .map(|rollback| rollback.skipped_generations()),
            Some(1)
        );
        assert_eq!(loaded.snapshot().sequence(), tail_at(2));
        assert_eq!(loaded.snapshot().state(), &state_at(2));
    }
    fs::write(&path, &pristine).expect("restore generation");
    let loaded = store.load().expect("load").expect("restored checkpoint");
    assert_eq!(loaded.generation(), 2);
    assert_eq!(loaded.snapshot().state(), &state_at(4));
}

/// Invariant: every single-bit corruption of a committed generation is caught by
/// the manifest checksum and never reaches a decoder.
#[test]
fn every_single_bit_flip_in_the_current_generation_falls_back_to_the_previous_one() {
    let scratch = Scratch::new("gen-flip");
    let all = transactions(4);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..2]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    append_all(&mut world, &all[2..]);
    assert_eq!(world.checkpoint().expect("second checkpoint"), 2);
    drop(world);

    let path = generation_path(&scratch, 2);
    let pristine = fs::read(&path).expect("read generation");
    let store = CheckpointStore::new(base(&scratch));
    for offset in 0..pristine.len() {
        for bit in 0..8 {
            fs::write(&path, flipped(&pristine, offset, bit)).expect("write flipped generation");
            let loaded = store.load().expect("load").expect("rollback checkpoint");
            assert_eq!(
                loaded.generation(),
                1,
                "flip of bit {bit} at byte {offset} must fall back"
            );
            assert_eq!(
                loaded.rollback().map(|rollback| rollback.reason()),
                Some(CheckpointFallback::ChecksumMismatch),
                "flip of bit {bit} at byte {offset}"
            );
            assert_eq!(loaded.snapshot().state(), &state_at(2));
        }
    }
    fs::write(&path, &pristine).expect("restore generation");
    assert_eq!(
        store
            .load()
            .expect("load")
            .expect("restored checkpoint")
            .generation(),
        2
    );
}

/// Invariant: a damaged manifest is never trusted, yet recovery still finds the
/// newest complete generation by scanning and reports the rollback.
#[test]
fn every_truncation_and_flip_of_the_manifest_falls_back_to_the_newest_generation() {
    let scratch = Scratch::new("manifest");
    let all = transactions(4);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..2]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    append_all(&mut world, &all[2..]);
    assert_eq!(world.checkpoint().expect("second checkpoint"), 2);
    drop(world);

    let path = manifest_path(&scratch);
    let pristine = fs::read(&path).expect("read manifest");
    assert_eq!(pristine.len(), 40, "the manifest is fixed size");
    let store = CheckpointStore::new(base(&scratch));
    for cut in 0..pristine.len() {
        fs::write(&path, &pristine[..cut]).expect("truncate manifest");
        let loaded = store.load().expect("load").expect("scanned checkpoint");
        assert_eq!(
            loaded.generation(),
            2,
            "manifest cut at byte {cut} keeps the newest complete generation"
        );
        assert_eq!(
            loaded.rollback().map(|rollback| rollback.reason()),
            Some(CheckpointFallback::InvalidManifest)
        );
        assert_eq!(loaded.snapshot().state(), &state_at(4));
    }
    for offset in 0..pristine.len() {
        for bit in 0..8 {
            fs::write(&path, flipped(&pristine, offset, bit)).expect("write flipped manifest");
            let loaded = store.load().expect("load").expect("scanned checkpoint");
            assert_eq!(
                loaded.generation(),
                2,
                "manifest flip of bit {bit} at byte {offset} keeps the newest generation"
            );
            assert_eq!(
                loaded.rollback().map(|rollback| rollback.reason()),
                Some(CheckpointFallback::InvalidManifest)
            );
            assert_eq!(loaded.snapshot().sequence(), tail_at(4));
        }
    }
    fs::write(&path, &pristine).expect("restore manifest");
    let loaded = store.load().expect("load").expect("restored checkpoint");
    assert_eq!(loaded.generation(), 2);
    assert_eq!(loaded.rollback(), None);
}

/// Invariant: a committed manifest that names a lost generation falls back
/// instead of failing the whole store.
#[test]
fn a_manifest_pointing_at_a_missing_generation_falls_back_to_the_previous_one() {
    let scratch = Scratch::new("missing-generation");
    let all = transactions(4);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..2]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    append_all(&mut world, &all[2..]);
    assert_eq!(world.checkpoint().expect("second checkpoint"), 2);
    drop(world);

    fs::remove_file(generation_path(&scratch, 2)).expect("remove newest generation");
    let store = CheckpointStore::new(base(&scratch));
    let loaded = store.load().expect("load").expect("fallback checkpoint");
    assert_eq!(loaded.generation(), 1);
    assert_eq!(
        loaded.rollback().map(|rollback| rollback.reason()),
        Some(CheckpointFallback::MissingSnapshot)
    );
    assert_eq!(loaded.snapshot().sequence(), tail_at(2));
    assert_eq!(loaded.snapshot().state(), &state_at(2));
}

/// Invariant: a save interrupted after the generation rename but before the
/// manifest rename is invisible to `load`, and the journal tail still restores
/// every confirmed record.
#[test]
fn an_interrupted_save_between_generation_and_manifest_keeps_the_previous_commit() {
    let scratch = Scratch::new("interrupted-save");
    let all = transactions(4);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..2]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    append_all(&mut world, &all[2..]);
    drop(world);

    // A crash after the generation rename but before the manifest rename leaves
    // a complete generation that was never committed. The manifest still names
    // generation 1, so this file must be ignored.
    let uncommitted = Snapshot::new(tail_at(4), state_at(4));
    fs::write(
        generation_path(&scratch, 2),
        encode_snapshot(&uncommitted).expect("encode uncommitted snapshot"),
    )
    .expect("write uncommitted generation");
    fs::write(
        scratch.join("world.ckpt.g9.tmp-1042"),
        b"half written temporary file",
    )
    .expect("write orphan temporary file");

    let store = CheckpointStore::new(base(&scratch));
    let loaded = store.load().expect("load").expect("committed checkpoint");
    assert_eq!(loaded.generation(), 1);
    assert_eq!(loaded.rollback(), None);
    assert_eq!(loaded.snapshot().sequence(), tail_at(2));

    // Recovering the whole world still reaches every confirmed record because
    // the journal tail after the committed checkpoint is replayed.
    let reopened = open(&scratch);
    assert_eq!(reopened.report().base_generation(), Some(1));
    assert_eq!(reopened.report().base_sequence(), tail_at(2));
    assert_eq!(reopened.report().replayed_transactions(), 2);
    assert_eq!(reopened.state(), &state_at(4));
    assert_eq!(reopened.report().journal_recovery(), None);
}

/// Invariant: a checkpoint newer than the recovered journal end is rejected in
/// favor of an older generation, so the recovered state never claims records the
/// journal no longer has.
#[test]
fn a_checkpoint_ahead_of_a_rolled_back_journal_falls_back_to_an_older_generation() {
    let scratch = Scratch::new("ahead-of-journal");
    let all = transactions(4);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..2]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    let committed_tail = fs::metadata(journal(&scratch))
        .expect("journal metadata")
        .len();
    append_all(&mut world, &all[2..]);
    assert_eq!(world.checkpoint().expect("second checkpoint"), 2);
    drop(world);

    // Simulate a journal that lost its tail while the checkpoint advanced.
    let file = fs::OpenOptions::new()
        .write(true)
        .open(journal(&scratch))
        .expect("open journal for truncation");
    file.set_len(committed_tail).expect("truncate journal tail");
    file.sync_all().expect("sync truncated journal");
    drop(file);

    let reopened = open(&scratch);
    assert_eq!(
        reopened.report().base_generation(),
        Some(1),
        "a checkpoint ahead of the journal is rejected"
    );
    assert_eq!(reopened.report().base_sequence(), tail_at(2));
    assert_eq!(
        reopened
            .report()
            .rollback()
            .map(|rollback| rollback.reason()),
        Some(CheckpointFallback::AheadOfJournal)
    );
    assert_eq!(reopened.report().replayed_transactions(), 0);
    assert_eq!(reopened.state(), &state_at(2));
    assert_eq!(
        reopened.report().journal_recovery(),
        None,
        "the journal prefix ends exactly at a record boundary, so no tail recovery is needed"
    );
}

/// Invariant: when artifacts exist but none is usable, load fails closed instead
/// of reporting an empty world, and it does not touch the artifacts.
#[test]
fn unreadable_checkpoint_artifacts_are_reported_instead_of_a_silent_empty_world() {
    let scratch = Scratch::new("unreadable");
    let all = transactions(2);
    let mut world = open(&scratch);
    append_all(&mut world, &all);
    assert_eq!(world.checkpoint().expect("checkpoint"), 1);
    drop(world);

    let path = generation_path(&scratch, 1);
    fs::write(&path, &fs::read(&path).expect("read generation")[..5])
        .expect("truncate the only generation");
    let before = fs::read(&path).expect("read damaged generation");
    let store = CheckpointStore::new(base(&scratch));
    assert_eq!(
        no_valid_checkpoint(store.load().expect_err("a damaged checkpoint must fail")),
        Some((1, CheckpointFallback::LengthMismatch))
    );
    assert_eq!(
        fs::read(&path).expect("read damaged generation"),
        before,
        "a rejected load must not modify the artifacts"
    );
    assert!(
        CheckpointedWorld::open(base(&scratch), journal(&scratch)).is_err(),
        "recovery must not silently start from an empty world"
    );

    // Losing the manifest as well must still fail closed, never report an empty
    // world just because no committed generation can be named.
    fs::remove_file(manifest_path(&scratch)).expect("remove manifest");
    assert_eq!(
        no_valid_checkpoint(
            store
                .load()
                .expect_err("an unnamed damaged generation must fail")
        ),
        Some((1, CheckpointFallback::MissingManifest))
    );
}

/// Invariant: the byte budget is inclusive (`len` is accepted) and a rejected
/// save creates no artifact at all.
#[test]
fn generation_byte_budget_accepts_exactly_and_rejects_one_byte_less_without_writing() {
    let snapshot = Snapshot::new(tail_at(2), state_at(2));
    let length = encode_snapshot(&snapshot).expect("encode snapshot").len() as u64;

    let accepting = Scratch::new("budget-accept");
    let store = CheckpointStore::with_max_bytes(base(&accepting), length);
    assert_eq!(store.save(&snapshot).expect("save at the budget"), 1);

    let rejecting = Scratch::new("budget-reject");
    let store = CheckpointStore::with_max_bytes(base(&rejecting), length - 1);
    assert_eq!(
        store.save(&snapshot).err().and_then(oversized_snapshot),
        Some((length, length - 1)),
        "one byte less than the encoded snapshot must be rejected"
    );
    assert!(
        entries(&rejecting).is_empty(),
        "a rejected save writes nothing: {:?}",
        entries(&rejecting)
    );
}

/// Invariant: the recovery tail budget is inclusive, and a rejected recovery
/// leaves the journal and the checkpoint bytes byte-identical.
#[test]
fn recovery_tail_budget_accepts_exactly_and_rejects_one_less_without_touching_disk() {
    let scratch = Scratch::new("tail-budget");
    let all = transactions(6);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..3]);
    assert_eq!(world.checkpoint().expect("checkpoint"), 1);
    append_all(&mut world, &all[3..]);
    drop(world);
    let baseline_journal = fs::read(journal(&scratch)).expect("read journal");
    let baseline_manifest = fs::read(manifest_path(&scratch)).expect("read manifest");
    let baseline_generation = fs::read(generation_path(&scratch, 1)).expect("read generation");

    let accepted = CheckpointedWorld::open_with_budget(
        base(&scratch),
        journal(&scratch),
        RecoveryBudget::new(3),
    )
    .expect("recover exactly at the budget");
    assert_eq!(accepted.report().replayed_transactions(), 3);
    assert_eq!(accepted.state(), &state_at(6));
    drop(accepted);

    let rejected = CheckpointedWorld::open_with_budget(
        base(&scratch),
        journal(&scratch),
        RecoveryBudget::new(2),
    )
    .err()
    .and_then(tail_exceeded);
    assert_eq!(
        rejected,
        Some((3, 2)),
        "one record less than the tail must be rejected"
    );
    assert_eq!(
        fs::read(journal(&scratch)).expect("read journal"),
        baseline_journal,
        "a rejected recovery must not rewrite the journal"
    );
    assert_eq!(
        fs::read(manifest_path(&scratch)).expect("read manifest"),
        baseline_manifest
    );
    assert_eq!(
        fs::read(generation_path(&scratch, 1)).expect("read generation"),
        baseline_generation
    );
}

/// Invariant: the same on-disk state recovers byte-identically on every run and
/// equals a full replay from an empty snapshot.
#[test]
fn recovery_is_deterministic_across_repeated_opens_and_matches_full_replay() {
    let scratch = Scratch::new("deterministic");
    let all = transactions(6);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..3]);
    assert_eq!(world.checkpoint().expect("checkpoint"), 1);
    append_all(&mut world, &all[3..]);
    let expected = encode_snapshot(&Snapshot::new(tail_at(6), world.state().clone()))
        .expect("encode expected state");
    drop(world);

    for _ in 0..2 {
        let reopened = open(&scratch);
        let encoded = encode_snapshot(&Snapshot::new(
            reopened.journal().cursor().next_sequence(),
            reopened.state().clone(),
        ))
        .expect("encode recovered state");
        assert_eq!(encoded, expected, "recovery is byte-identical on repeat");
        assert_eq!(reopened.state(), &state_at(6));
    }

    let full = Timeline::replay(&Snapshot::new(0, WorldState::new()), &reopen_log(&scratch))
        .expect("full replay without the checkpoint");
    assert_eq!(&full, &state_at(6));
}

/// Invariant: cutting the journal at any byte either recovers exactly the
/// records the journal still holds or fails closed; it never yields a state that
/// misses a record the journal kept.
#[test]
fn journal_truncation_never_silently_drops_confirmed_writes() {
    let scratch = Scratch::new("journal-cut");
    let all = transactions(4);
    let mut world = open(&scratch);
    append_all(&mut world, &all[..2]);
    assert_eq!(world.checkpoint().expect("first checkpoint"), 1);
    append_all(&mut world, &all[2..]);
    assert_eq!(world.checkpoint().expect("second checkpoint"), 2);
    drop(world);

    let pristine = fs::read(journal(&scratch)).expect("read journal");
    let mut recovered = 0_usize;
    let mut rejected = 0_usize;
    let mut unexpected: Vec<String> = Vec::new();
    for cut in 0..pristine.len() {
        fs::write(journal(&scratch), &pristine[..cut]).expect("truncate journal");
        match CheckpointedWorld::open(base(&scratch), journal(&scratch)) {
            Ok(opened) => {
                recovered += 1;
                let replayed =
                    Timeline::replay(&Snapshot::new(0, WorldState::new()), opened.journal().log())
                        .expect("replay recovered log");
                assert_eq!(
                    opened.state(),
                    &replayed,
                    "cut at byte {cut} keeps exactly the records the journal still holds"
                );
            }
            // Fail closed: either no generation is provably complete, or the
            // journal lost even its header. Both are reported, never dropped.
            Err(CheckpointError::NoValidCheckpoint { .. }) => rejected += 1,
            Err(CheckpointError::Journal(JournalError::TruncatedHeader)) => rejected += 1,
            Err(other) => unexpected.push(std::format!("cut {cut}: {other:?}")),
        }
    }
    assert!(
        unexpected.is_empty(),
        "only fail-closed errors are acceptable: {unexpected:?}"
    );
    assert!(
        recovered > 0 && rejected > 0,
        "the sweep must cover both outcomes: recovered={recovered} rejected={rejected}"
    );
}

/// Invariant: a checkpoint over an empty journal is valid at sequence zero and
/// recovers an empty world without replaying anything.
#[test]
fn checkpoint_of_an_empty_journal_round_trips_at_sequence_zero() {
    let scratch = Scratch::new("empty");
    let world = open(&scratch);
    assert_eq!(world.report().base_generation(), None);
    assert_eq!(world.report().replayed_transactions(), 0);
    assert_eq!(world.checkpoint().expect("checkpoint"), 1);
    drop(world);

    let reopened = open(&scratch);
    assert_eq!(reopened.report().base_generation(), Some(1));
    assert_eq!(reopened.report().base_sequence(), 0);
    assert_eq!(reopened.report().replayed_transactions(), 0);
    assert_eq!(reopened.state(), &WorldState::new());
}

/// Invariant: saving creates a missing parent directory so a first-run
/// checkpoint does not depend on the caller having prepared the tree.
#[test]
fn checkpoint_creates_a_missing_parent_directory() {
    let scratch = Scratch::new("missing-parent");
    let nested = scratch.join("nested");
    let store = CheckpointStore::new(nested.join("world.ckpt"));
    assert_eq!(
        store
            .save(&Snapshot::new(tail_at(1), state_at(1)))
            .expect("save into a missing directory"),
        1
    );
    assert!(nested.is_dir());
    assert_eq!(
        store
            .load()
            .expect("load")
            .expect("checkpoint")
            .generation(),
        1
    );
}
