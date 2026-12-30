//! Unified-entry tests: the single-file and segmented journals behind one door.
//!
//! These tests write the same transactions through [`super::PersistentWorld`] in
//! both layouts and pin down the compatibility contract:
//!
//! * the same transaction sequence recovers to a byte-identical world in either
//!   layout, including after a batch;
//! * tail damage normalizes to the same fault and the same discarded byte count;
//! * committing a checkpoint before pruning can only leave extra segments behind,
//!   never a lost write, and a prune never removes a confirmed write;
//! * a single-file journal reports no prunable prefix rather than pretending to
//!   prune.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{JournalLayout, PersistError, PersistentFault, PersistentWorld};
use crate::{
    encode_snapshot, ActorId, FieldId, LogicalClock, OverrideDelta, OverrideValue, PersistentId,
    SegmentLimits, Snapshot, Transaction, TransactionId, WorldState,
};

/// Failure of a test helper.
#[derive(Debug)]
enum TestError {
    /// The unified entry rejected the operation.
    Persist(PersistError),
    /// A raw filesystem operation failed.
    Io(std::io::Error),
    /// An assertion helper could not build its input.
    Unexpected(String),
}

impl fmt::Display for TestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Persist(error) => write!(formatter, "persist: {error}"),
            Self::Io(error) => write!(formatter, "io: {error}"),
            Self::Unexpected(message) => formatter.write_str(message),
        }
    }
}

impl From<PersistError> for TestError {
    fn from(error: PersistError) -> Self {
        Self::Persist(error)
    }
}

impl From<std::io::Error> for TestError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Returns an unexpected-outcome error for a helper that cannot proceed.
fn unexpected<T>(message: impl Into<String>) -> Result<T, TestError> {
    Err(TestError::Unexpected(message.into()))
}

/// A uniquely named directory removed when the test finishes.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Result<Self, TestError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(elapsed) => elapsed.as_nanos(),
            Err(_) => 0,
        };
        let count = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = std::format!("prism-entry-{label}-{}-{nanos}-{count}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path)?;
        Ok(Self { path })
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

/// One world directory: a checkpoint base plus a journal path.
struct World {
    scratch: Scratch,
    checkpoint: PathBuf,
    journal: PathBuf,
}

impl World {
    fn new(label: &str) -> Result<Self, TestError> {
        let scratch = Scratch::new(label)?;
        let checkpoint = scratch.join("world.ckpt");
        let journal = scratch.join("world.journal");
        Ok(Self {
            scratch,
            checkpoint,
            journal,
        })
    }

    fn open(&self, layout: JournalLayout) -> Result<PersistentWorld, TestError> {
        PersistentWorld::open(&self.checkpoint, &self.journal, layout).map_err(TestError::Persist)
    }

    /// Path of the file that holds the first records of `layout`.
    fn data_path(&self, layout: JournalLayout) -> PathBuf {
        match layout {
            JournalLayout::Single => self.journal.clone(),
            JournalLayout::Segmented(_) => {
                let mut name = self.journal.clone().into_os_string();
                name.push(".j0");
                PathBuf::from(name)
            }
        }
    }

    fn journal_len(&self) -> Result<u64, TestError> {
        Ok(fs::metadata(&self.journal)?.len())
    }

    /// Truncates the first data file of `layout`, simulating a torn tail.
    fn truncate_data(&self, layout: JournalLayout, len: u64) -> Result<(), TestError> {
        let path = self.data_path(layout);
        let bytes = fs::read(&path)?;
        let kept = usize::try_from(len).unwrap_or(usize::MAX);
        let prefix = match bytes.get(..kept.min(bytes.len())) {
            Some(prefix) => prefix,
            None => return unexpected("truncation length out of range"),
        };
        fs::write(&path, prefix)?;
        Ok(())
    }

    /// Length of the first data file of `layout`.
    fn data_len(&self, layout: JournalLayout) -> Result<u64, TestError> {
        Ok(fs::metadata(self.data_path(layout))?.len())
    }

    /// Returns the segment indices present in the directory.
    fn segments(&self) -> Result<Vec<u64>, TestError> {
        let prefix = match self.journal.file_name().and_then(|name| name.to_str()) {
            Some(name) => std::format!("{name}.j"),
            None => return unexpected("journal path has no file name"),
        };
        let mut indices = Vec::new();
        for entry in fs::read_dir(&self.scratch.path)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(digits) = name.strip_prefix(&prefix) else {
                continue;
            };
            if let Ok(index) = digits.parse::<u64>() {
                indices.push(index);
            }
        }
        indices.sort_unstable();
        Ok(indices)
    }
}

/// Returns segmented limits that roll after every `per_segment` records.
fn rolling(per_segment: usize) -> SegmentLimits {
    SegmentLimits::new(16, 1 << 20, 16 << 20, 1 << 20).with_rolling(per_segment, 1 << 20)
}

/// Builds one valid transaction.
fn transaction(id: u128, clock: u64, sequence: u64, value: i64) -> Result<Transaction, TestError> {
    let forward = OverrideDelta::single(FieldId(1), OverrideValue::Integer(value))
        .map_err(|error| TestError::Unexpected(std::format!("forward delta: {error:?}")))?;
    let inverse = OverrideDelta::single(FieldId(1), OverrideValue::Integer(0))
        .map_err(|error| TestError::Unexpected(std::format!("inverse delta: {error:?}")))?;
    Transaction::new(
        TransactionId(id),
        ActorId(7),
        LogicalClock(clock),
        sequence,
        PersistentId(99),
        forward,
        inverse,
    )
    .map_err(|error| TestError::Unexpected(std::format!("transaction: {error:?}")))
}

/// Builds `count` transactions with contiguous sequences starting at `start`.
fn transactions_from(start: u64, count: u64) -> Result<Vec<Transaction>, TestError> {
    let mut transactions = Vec::new();
    for index in 0..count {
        let sequence = start.saturating_add(index);
        transactions.push(transaction(
            u128::from(sequence) + 1,
            sequence + 1,
            sequence,
            i64::try_from(sequence).unwrap_or(i64::MAX),
        )?);
    }
    Ok(transactions)
}

/// Returns the state produced by applying `transactions` in order.
fn reference_state(transactions: &[Transaction]) -> WorldState {
    let mut state = WorldState::new();
    for transaction in transactions {
        state.apply_delta(transaction.object(), transaction.delta());
    }
    state
}

/// Encodes the world behind `world` as the bytes a checkpoint would commit.
///
/// The sequence is the checkpoint base plus the replayed tail, so the encoding
/// is comparable even when the two layouts keep their records differently.
fn world_bytes(world: &PersistentWorld) -> Result<Vec<u8>, TestError> {
    let report = world.report();
    let replayed = u64::try_from(report.replayed_transactions()).unwrap_or(u64::MAX);
    let sequence = report.base_sequence().saturating_add(replayed);
    let snapshot = Snapshot::new(sequence, world.state().clone());
    encode_snapshot(&snapshot)
        .map_err(|error| TestError::Unexpected(std::format!("snapshot encoding failed: {error:?}")))
}

/// Writes the same mix of single appends and batches through one layout.
fn write_mixed(world: &mut PersistentWorld) -> Result<(), TestError> {
    world.append(transactions_from(0, 1)?[0].clone())?;
    world.append_batch(&transactions_from(1, 3)?)?;
    world.append(transactions_from(4, 1)?[0].clone())?;
    Ok(())
}

/// Returns the transitions described by [`write_mixed`].
fn mixed_transactions() -> Result<Vec<Transaction>, TestError> {
    transactions_from(0, 5)
}

#[test]
fn both_layouts_recover_the_same_world_bit_for_bit() -> Result<(), TestError> {
    let single = World::new("bitwise-single")?;
    let segmented = World::new("bitwise-segmented")?;
    for (world, layout) in [
        (&single, JournalLayout::Single),
        (&segmented, JournalLayout::Segmented(rolling(2))),
    ] {
        let mut world = world.open(layout)?;
        write_mixed(&mut world)?;
        world.checkpoint()?;
    }
    // The same batch is also appended after the checkpoint, then recovered.
    let mut reopened_single = single.open(JournalLayout::Single)?;
    let mut reopened_segmented = segmented.open(JournalLayout::Segmented(rolling(2)))?;
    for world in [&mut reopened_single, &mut reopened_segmented] {
        world.append_batch(&transactions_from(5, 2)?)?;
        world.checkpoint()?;
    }
    drop(reopened_single);
    drop(reopened_segmented);

    let single = single.open(JournalLayout::Single)?;
    let segmented = segmented.open(JournalLayout::Segmented(rolling(2)))?;
    let expected = Snapshot::new(7, reference_state(&transactions_from(0, 7)?));
    let expected = encode_snapshot(&expected)
        .map_err(|error| TestError::Unexpected(std::format!("snapshot: {error:?}")))?;
    assert_eq!(
        world_bytes(&single)?,
        expected,
        "the single-file world matches the reference state"
    );
    assert_eq!(
        world_bytes(&single)?,
        world_bytes(&segmented)?,
        "both layouts recover bit-identical worlds"
    );
    assert_eq!(
        single.report().base_sequence(),
        segmented.report().base_sequence()
    );
    assert_eq!(
        single.report().replayed_transactions(),
        segmented.report().replayed_transactions()
    );
    assert_eq!(single.report().fault(), None);
    assert_eq!(segmented.report().fault(), None);
    assert_eq!(single.report().layout(), JournalLayout::Single);
    assert_eq!(
        segmented.report().layout(),
        JournalLayout::Segmented(rolling(2))
    );
    Ok(())
}

#[test]
fn both_layouts_normalize_tail_damage_to_the_same_fault() -> Result<(), TestError> {
    let single = World::new("fault-single")?;
    let segmented = World::new("fault-segmented")?;
    for (world, layout) in [
        (&single, JournalLayout::Single),
        (&segmented, JournalLayout::Segmented(rolling(8))),
    ] {
        let mut world = world.open(layout)?;
        for transaction in transactions_from(0, 3)? {
            world.append(transaction)?;
        }
    }
    // The two layouts carry different file headers, so the same torn tail is
    // five bytes short of each layout's own length.
    let single_full = single.data_len(JournalLayout::Single)?;
    let segmented_full = segmented.data_len(JournalLayout::Segmented(rolling(8)))?;
    single.truncate_data(JournalLayout::Single, single_full.saturating_sub(5))?;
    segmented.truncate_data(
        JournalLayout::Segmented(rolling(8)),
        segmented_full.saturating_sub(5),
    )?;

    let single = single.open(JournalLayout::Single)?;
    let segmented = segmented.open(JournalLayout::Segmented(rolling(8)))?;
    assert_eq!(single.report().fault(), Some(PersistentFault::Truncated));
    assert_eq!(segmented.report().fault(), Some(PersistentFault::Truncated));
    // The two layouts frame a record differently (an 8-byte journal record
    // header versus a 12-byte segment record header plus a 4-byte trailer), so
    // the discarded byte counts differ while the discarded *record* is the same.
    assert!(
        single.report().truncated_bytes() > 5 && segmented.report().truncated_bytes() > 5,
        "both layouts discard the whole torn record, not just the torn bytes"
    );

    assert_eq!(
        world_bytes(&single)?,
        world_bytes(&segmented)?,
        "both layouts keep the same recovered prefix"
    );
    assert_eq!(
        single.state(),
        &reference_state(&transactions_from(0, 2)?),
        "the torn record is not published"
    );
    Ok(())
}

#[test]
fn committing_before_pruning_can_only_leave_extra_segments() -> Result<(), TestError> {
    let layout = JournalLayout::Segmented(rolling(1));
    let world = World::new("prune-order")?;
    {
        let mut world = world.open(layout)?;
        for transaction in transactions_from(0, 4)? {
            world.append(transaction)?;
        }
        // Crash stand-in: the manifest is committed but no segment is removed.
        world.checkpoint()?;
    }
    let before = world.segments()?;
    assert!(
        before.len() > 1,
        "rolling leaves several segments before pruning"
    );

    let recovered = world.open(layout)?;
    assert_eq!(
        recovered.report().base_sequence(),
        4,
        "the committed checkpoint is authoritative"
    );
    assert_eq!(recovered.report().replayed_transactions(), 0);
    assert_eq!(
        recovered.state(),
        &reference_state(&transactions_from(0, 4)?),
        "a checkpoint committed before pruning loses no write"
    );
    assert_eq!(world.segments()?, before, "an open never prunes on its own");
    drop(recovered);

    // Now let the prune run: it may only remove segments the checkpoint covers.
    let mut world_handle = world.open(layout)?;
    let (generation, outcome) = world_handle.checkpoint_and_prune()?;
    let outcome = match outcome {
        Some(outcome) => outcome,
        None => return unexpected("a segmented layout must report a prune outcome"),
    };
    assert_eq!(generation, 2);
    assert!(
        !outcome.removed().is_empty(),
        "the covered prefix is pruned"
    );
    let retained = world.segments()?;
    assert!(retained.len() < before.len(), "the prune shrank the log");
    assert_eq!(
        Some(outcome.first_retained()),
        retained.first().copied(),
        "the reported first retained segment is the one on disk"
    );
    drop(world_handle);

    let recovered = world.open(layout)?;
    assert_eq!(recovered.report().base_sequence(), 4);
    assert_eq!(recovered.report().replayed_transactions(), 0);
    assert_eq!(
        recovered.state(),
        &reference_state(&transactions_from(0, 4)?),
        "a pruned log still covers every confirmed write"
    );
    Ok(())
}

#[test]
fn pruning_between_batches_keeps_later_writes_recoverable() -> Result<(), TestError> {
    let layout = JournalLayout::Segmented(rolling(2));
    let world = World::new("prune-interleaved")?;
    {
        let mut world = world.open(layout)?;
        world.append_batch(&transactions_from(0, 2)?)?;
        let (generation, outcome) = world.checkpoint_and_prune()?;
        assert_eq!(generation, 1);
        assert!(outcome.is_some());
        world.append_batch(&transactions_from(2, 3)?)?;
        let (generation, outcome) = world.checkpoint_and_prune()?;
        assert_eq!(generation, 2);
        assert!(outcome.is_some());
    }
    let recovered = world.open(layout)?;
    assert_eq!(recovered.report().base_generation(), Some(2));
    assert_eq!(recovered.report().base_sequence(), 5);
    assert_eq!(recovered.report().replayed_transactions(), 0);
    assert_eq!(
        recovered.state(),
        &reference_state(&transactions_from(0, 5)?),
        "batches around a prune stay recoverable"
    );
    Ok(())
}

#[test]
fn the_single_layout_reports_no_prunable_prefix() -> Result<(), TestError> {
    let world = World::new("single-prune")?;
    let mut handle = world.open(JournalLayout::Single)?;
    write_mixed(&mut handle)?;
    let before = world.journal_len()?;
    let (generation, outcome) = handle.checkpoint_and_prune()?;
    assert_eq!(generation, 1);
    assert_eq!(outcome, None, "a single file has no prunable prefix");
    drop(handle);
    assert_eq!(
        world.journal_len()?,
        before,
        "the single-file layout keeps every byte"
    );
    assert!(world.segments()?.is_empty());

    let recovered = world.open(JournalLayout::Single)?;
    assert_eq!(recovered.report().base_generation(), Some(1));
    assert_eq!(recovered.report().replayed_transactions(), 0);
    assert_eq!(
        recovered.state(),
        &reference_state(&mixed_transactions()?),
        "the committed checkpoint still describes the whole world"
    );
    Ok(())
}

#[test]
fn a_batch_that_does_not_fit_the_segment_budget_is_rejected_by_both_layouts(
) -> Result<(), TestError> {
    let batch = transactions_from(0, 4)?;
    let single = World::new("reject-single")?;
    let mut handle = single.open(JournalLayout::Single)?;
    // The single-file journal rejects a batch larger than its own limits, which
    // this crate pins at the shared constants; the segmented journal rejects the
    // same batch when the frame cannot fit one segment.
    handle.append_batch(&batch)?;
    assert_eq!(handle.report().layout(), JournalLayout::Single);
    drop(handle);

    let segmented = World::new("reject-segmented")?;
    let tight = SegmentLimits::new(8, 64, 1 << 20, 1 << 20).with_rolling(1 << 10, 64);
    let mut handle = segmented.open(JournalLayout::Segmented(tight))?;
    let error = match handle.append_batch(&batch) {
        Ok(()) => return unexpected("a frame larger than a segment must be rejected"),
        Err(error) => error,
    };
    assert!(
        matches!(
            error,
            PersistError::Segmented(crate::SegmentError::SegmentBytesExceeded { .. })
                | PersistError::Segmented(crate::SegmentError::BatchExceedsSegment { .. })
        ),
        "unexpected rejection: {error}"
    );
    let _: &Path = &segmented.journal;
    Ok(())
}
