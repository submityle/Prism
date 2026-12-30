//! End-to-end recovery tests that consume only the crate's public API.
//!
//! The unit tests under `text/unit/` drive the crate from the inside. These
//! tests instead behave like an embedding application: they open a world,
//! append confirmed writes, commit checkpoints, simulate process death by
//! dropping the writer, damage the on-disk artifacts, and then assert that a
//! fresh `CheckpointedWorld::open` recovers exactly the newest provably
//! complete state — never a panic, never a silently truncated world.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use prism_world_persist::{
    ActorId, CheckpointFallback, CheckpointedWorld, FieldId, FileJournal, LogicalClock,
    OverrideDelta, OverrideValue, PersistentId, Snapshot, Timeline, Transaction, TransactionId,
    WorldState,
};

/// The single object every transaction in these tests mutates.
const OBJECT: PersistentId = PersistentId(7);
/// The single field every transaction in these tests mutates.
const FIELD: FieldId = FieldId(1);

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
            "prism-persist-e2e-{label}-{}-{nanos}-{count}",
            std::process::id()
        );
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path).expect("create scratch directory");
        Self { path }
    }

    fn base(&self) -> PathBuf {
        self.path.join("world.ckpt")
    }

    fn journal(&self) -> PathBuf {
        self.path.join("world.journal")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Best effort: a leftover scratch directory never fails a test.
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Builds a transaction that sets [`FIELD`] on [`OBJECT`] to `value`.
fn transaction(sequence: u64, value: i64) -> Transaction {
    let delta = OverrideDelta::single(FIELD, OverrideValue::Integer(value))
        .expect("single-field delta is valid");
    // The inverse must cover exactly the same fields as the delta.
    let inverse =
        OverrideDelta::single(FIELD, OverrideValue::Delete).expect("single-field inverse is valid");
    Transaction::new(
        TransactionId(sequence as u128 + 1),
        ActorId(1),
        LogicalClock(sequence + 1),
        sequence,
        OBJECT,
        delta,
        inverse,
    )
    .expect("transaction is valid")
}

/// Builds `count` transactions with sequences `0..count`.
fn transactions(count: usize) -> Vec<Transaction> {
    (0..count)
        .map(|index| transaction(index as u64, index as i64))
        .collect()
}

/// Replays a journal from an empty snapshot, independently of any checkpoint.
fn replay_journal(path: PathBuf) -> WorldState {
    let journal = FileJournal::open(&path).expect("open journal for independent replay");
    Timeline::replay(&Snapshot::new(0, WorldState::new()), journal.log())
        .expect("journal replay succeeds")
}

/// Returns every checkpoint generation file whose name equals `base.g<digits>`.
fn generation_files(base: &std::path::Path) -> Vec<PathBuf> {
    let parent = base.parent().expect("checkpoint base has a parent");
    let prefix = std::format!(
        "{}.g",
        base.file_name()
            .expect("checkpoint base has a file name")
            .to_string_lossy()
    );
    let mut found: Vec<PathBuf> = fs::read_dir(parent)
        .expect("read checkpoint directory")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.strip_prefix(&prefix).is_some_and(|suffix| {
                        !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
                    })
                })
        })
        .collect();
    found.sort();
    found
}

/// Asserts that `state` carries the last confirmed write and the expected object count.
fn assert_settled(state: &WorldState, expected_value: i64) {
    assert_eq!(
        state.get(OBJECT, FIELD),
        Some(&OverrideValue::Integer(expected_value))
    );
    assert_eq!(state.len(), 1);
}

/// An application resumes from a checkpoint plus only the journal tail.
#[test]
fn an_external_consumer_resumes_from_a_checkpoint_plus_the_journal_tail() {
    let scratch = Scratch::new("resume");
    let generation = {
        let mut world =
            CheckpointedWorld::open(scratch.base(), scratch.journal()).expect("first open");
        for write in transactions(3) {
            world.append(write).expect("append confirmed write");
        }
        let generation = world.checkpoint().expect("commit first checkpoint");
        for write in transactions(5).into_iter().skip(3) {
            world.append(write).expect("append tail write");
        }
        assert_settled(world.state(), 4);
        // A fresh journal has no tail to replay on the very first open.
        assert_eq!(world.report().replayed_transactions(), 0);
        generation
    };

    let world = CheckpointedWorld::open(scratch.base(), scratch.journal()).expect("reopen");
    assert_eq!(world.report().base_generation(), Some(generation));
    assert_eq!(world.report().base_sequence(), 3);
    assert_eq!(world.report().replayed_transactions(), 2);
    assert_eq!(world.report().rollback(), None);
    assert_settled(world.state(), 4);
    let recovered = world.state().clone();
    // The writer holds an exclusive journal lock, so release it before replaying.
    drop(world);
    assert_eq!(&recovered, &replay_journal(scratch.journal()));
}

/// A damaged newest generation rolls back one generation, from outside the crate.
#[test]
fn a_damaged_newest_generation_falls_back_from_outside_the_crate() {
    let scratch = Scratch::new("damaged");
    {
        let mut world =
            CheckpointedWorld::open(scratch.base(), scratch.journal()).expect("first open");
        for write in transactions(3) {
            world.append(write).expect("append confirmed write");
        }
        world.checkpoint().expect("commit first checkpoint");
        for write in transactions(5).into_iter().skip(3) {
            world.append(write).expect("append tail write");
        }
        world.checkpoint().expect("commit second checkpoint");
    }

    let generations = generation_files(&scratch.base());
    assert_eq!(generations.len(), 2, "two generations are retained");
    let newest = generations.last().expect("newest generation exists");
    let len = fs::metadata(newest).expect("stat newest generation").len();
    fs::OpenOptions::new()
        .write(true)
        .open(newest)
        .expect("open newest generation for damage")
        .set_len(len - 8)
        .expect("truncate newest generation");

    let world = CheckpointedWorld::open(scratch.base(), scratch.journal()).expect("fallback open");
    assert_eq!(world.report().base_generation(), Some(1));
    assert_eq!(world.report().base_sequence(), 3);
    assert_eq!(world.report().replayed_transactions(), 2);
    let rollback = world.report().rollback().expect("rollback is reported");
    assert_eq!(rollback.reason(), CheckpointFallback::LengthMismatch);
    assert_eq!(rollback.skipped_generations(), 1);
    assert_settled(world.state(), 4);
    let recovered = world.state().clone();
    // The writer holds an exclusive journal lock, so release it before replaying.
    drop(world);
    assert_eq!(&recovered, &replay_journal(scratch.journal()));
}
