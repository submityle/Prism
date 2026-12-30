//! Rolling, replay-bound, truncation, and budget tests for the segmented journal.
//!
//! Every test drives the real filesystem: it appends records through
//! [`super::SegmentedJournal`], rolls them into `<base>.j<index>` files, damages
//! the on-disk bytes at a precise offset, and asserts what recovery does. The
//! invariants they pin down are:
//!
//! * rolling never breaks global sequence contiguity or materialized state;
//! * a hole between segment indices, a sequence gap, or an overlap is an error,
//!   never a silent skip;
//! * a damaged *last* segment recovers to its last complete record and reports
//!   the discarded byte count, while a damaged middle segment fails closed;
//! * recovery work is bounded by `end - floor`, so a checkpoint covering an old
//!   prefix removes that prefix from replay;
//! * each of the four budgets is inclusive, and one unit under a measured
//!   footprint rejects the open with the directory left byte-identical.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{
    segment_path, SegmentError, SegmentLimits, SegmentRecoveryReason, SegmentedJournal,
    SegmentedWorld, SEGMENT_HEADER_LEN,
};
use crate::{
    checksum32, encode_snapshot, ActorId, CheckpointError, CheckpointStore, FieldId, LogicalClock,
    OverrideDelta, OverrideValue, PersistentId, Snapshot, Timeline, Transaction, TransactionId,
    WorldState,
};

/// Segment header offset of the CRC-32 that covers the first 28 header bytes.
const HEADER_CRC: usize = 28;

/// Failure of a test helper.
#[derive(Debug)]
enum TestError {
    /// The journal rejected the operation.
    Segment(SegmentError),
    /// The checkpoint store rejected the operation.
    Checkpoint(CheckpointError),
    /// A raw filesystem operation failed.
    Io(std::io::Error),
    /// An assertion helper could not build its input.
    Unexpected(String),
}

impl fmt::Display for TestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Segment(error) => write!(formatter, "segment: {error}"),
            Self::Checkpoint(error) => write!(formatter, "checkpoint: {error}"),
            Self::Io(error) => write!(formatter, "io: {error}"),
            Self::Unexpected(message) => formatter.write_str(message),
        }
    }
}

impl From<SegmentError> for TestError {
    fn from(error: SegmentError) -> Self {
        Self::Segment(error)
    }
}

impl From<CheckpointError> for TestError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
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
        let name = std::format!(
            "prism-segments-{label}-{}-{nanos}-{count}",
            std::process::id()
        );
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

/// Returns the segmented-journal base path inside `scratch`.
fn base(scratch: &Scratch) -> PathBuf {
    scratch.join("world.journal")
}

/// Returns the checkpoint base path inside `scratch`.
fn checkpoints(scratch: &Scratch) -> PathBuf {
    scratch.join("world.ckpt")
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

/// Builds `count` transactions with contiguous sequences starting at zero.
fn batch(count: u64) -> Result<Vec<Transaction>, TestError> {
    let mut transactions = Vec::new();
    for index in 0..count {
        transactions.push(transaction(
            u128::from(index) + 1,
            index + 1,
            index,
            i64::try_from(index).unwrap_or(i64::MAX),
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

/// Replays a validated log into a fresh state.
fn state_of(log: &crate::AppendOnlyLog) -> Result<WorldState, TestError> {
    let first = log.iter().next().map(|entry| entry.sequence()).unwrap_or(0);
    let snapshot = Snapshot::new(first, WorldState::new());
    Timeline::replay(&snapshot, log)
        .map_err(|error| TestError::Unexpected(std::format!("replay: {error:?}")))
}

/// Returns limits that roll every `per_segment` records with ample byte budgets.
fn rolling_limits(per_segment: usize) -> SegmentLimits {
    SegmentLimits::new(8, 1 << 20, 8 << 20, 1 << 20).with_rolling(per_segment, 1 << 20)
}

/// Returns the byte offset of every record in one segment image.
fn record_starts(bytes: &[u8]) -> Result<Vec<usize>, TestError> {
    let mut starts = Vec::new();
    let mut offset = SEGMENT_HEADER_LEN as usize;
    while offset < bytes.len() {
        let header = match bytes.get(offset..offset + 12) {
            Some(header) => header,
            None => return unexpected("record header out of range"),
        };
        let payload_len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        starts.push(offset);
        offset += 12 + payload_len + 4;
    }
    Ok(starts)
}

/// Returns the exclusive end offset of record `index`.
fn record_end(starts: &[usize], total: usize, index: usize) -> usize {
    starts.get(index + 1).copied().unwrap_or(total)
}

/// Overwrites a segment header's start sequence and repairs its checksum.
fn rewrite_start_sequence(path: &Path, start_sequence: u64) -> Result<(), TestError> {
    let mut bytes = fs::read(path)?;
    let header = match bytes.get_mut(16..24) {
        Some(header) => header,
        None => return unexpected("segment is shorter than its header"),
    };
    header.copy_from_slice(&start_sequence.to_le_bytes());
    let checksum = checksum32(
        bytes
            .get(..HEADER_CRC)
            .ok_or_else(|| TestError::Unexpected(String::from("header prefix missing")))?,
    );
    match bytes.get_mut(HEADER_CRC..HEADER_CRC + 4) {
        Some(trailer) => trailer.copy_from_slice(&checksum.to_le_bytes()),
        None => return unexpected("segment header CRC missing"),
    }
    fs::write(path, bytes)?;
    Ok(())
}

/// Flips the low bit of one byte in place.
fn flip(bytes: &mut [u8], offset: usize) -> Result<(), TestError> {
    match bytes.get_mut(offset) {
        Some(byte) => {
            *byte ^= 0b1;
            Ok(())
        }
        None => unexpected("flip offset out of range"),
    }
}

/// Returns every file name and byte image under `dir`, sorted by name.
fn directory_state(dir: &Path) -> Result<Vec<(String, Vec<u8>)>, TestError> {
    let mut state = Vec::new();
    if !dir.exists() {
        return Ok(state);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        state.push((name, fs::read(entry.path())?));
    }
    state.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(state)
}

/// Appends `count` transactions through a fresh segmented journal.
fn seed(base: &Path, limits: SegmentLimits, count: u64) -> Result<(), TestError> {
    let mut journal = SegmentedJournal::open(base, limits)?;
    for transaction in batch(count)? {
        journal.append(transaction)?;
    }
    Ok(())
}

#[test]
fn rolling_keeps_sequences_contiguous_and_state_equal() -> Result<(), TestError> {
    let scratch = Scratch::new("roll")?;
    let base = base(&scratch);
    let limits = rolling_limits(3);
    let mut journal = SegmentedJournal::open(&base, limits)?;
    for transaction in batch(10)? {
        journal.append(transaction)?;
    }

    assert_eq!(journal.end_sequence(), 10);
    assert_eq!(journal.segments().len(), 4);
    let mut previous_end = 0;
    for meta in journal.segments() {
        assert_eq!(meta.start_sequence(), previous_end);
        assert!(meta.records() > 0);
        assert!(meta.bytes() > SEGMENT_HEADER_LEN);
        previous_end = meta.end_sequence();
    }
    assert_eq!(previous_end, 10);
    assert!(journal.recovery().is_none());
    let live = state_of(journal.log())?;
    drop(journal);

    let reopened = SegmentedJournal::open(&base, limits)?;
    assert!(reopened.recovery().is_none());
    assert_eq!(reopened.end_sequence(), 10);
    assert_eq!(reopened.segments().len(), 4);
    assert_eq!(state_of(reopened.log())?, live);
    let recovered = state_of(reopened.log())?;
    let reference = reference_state(&batch(10)?);
    assert_eq!(recovered, reference);
    // Byte identity against a flat log: the same transactions recovered through
    // four segments encode to exactly the same snapshot bytes.
    let encoded = encode_snapshot(&Snapshot::new(reopened.end_sequence(), recovered))
        .map_err(|error| TestError::Unexpected(std::format!("codec: {error:?}")))?;
    let expected = encode_snapshot(&Snapshot::new(10, reference))
        .map_err(|error| TestError::Unexpected(std::format!("codec: {error:?}")))?;
    assert_eq!(
        encoded, expected,
        "recovery is byte-identical to a flat log"
    );

    let header = fs::read(segment_path(&base, 0))?;
    assert_eq!(header.get(..4), Some(&b"PWJS"[..]));
    assert_eq!(header.get(4..8), Some(&1_u32.to_le_bytes()[..]));
    assert_eq!(header.get(8..16), Some(&0_u64.to_le_bytes()[..]));
    assert_eq!(header.get(16..24), Some(&0_u64.to_le_bytes()[..]));
    let prefix = header
        .get(..HEADER_CRC)
        .ok_or_else(|| TestError::Unexpected(String::from("segmented header prefix")))?;
    let checksum = checksum32(prefix);
    assert_eq!(
        header.get(HEADER_CRC..HEADER_CRC + 4),
        Some(&checksum.to_le_bytes()[..])
    );
    Ok(())
}

#[test]
fn missing_middle_segment_is_reported() -> Result<(), TestError> {
    let scratch = Scratch::new("missing")?;
    let base = base(&scratch);
    let limits = rolling_limits(3);
    seed(&base, limits, 9)?;
    fs::remove_file(segment_path(&base, 1))?;

    match SegmentedJournal::open(&base, limits) {
        Err(SegmentError::MissingSegment {
            expected: 1,
            actual: 2,
        }) => Ok(()),
        Err(other) => unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => unexpected("a missing middle segment was silently skipped"),
    }
}

#[test]
fn sequence_gap_between_segments_is_reported() -> Result<(), TestError> {
    let scratch = Scratch::new("gap")?;
    let base = base(&scratch);
    let limits = rolling_limits(3);
    seed(&base, limits, 6)?;
    rewrite_start_sequence(&segment_path(&base, 1), 7)?;

    match SegmentedJournal::open(&base, limits) {
        Err(SegmentError::SegmentGap {
            previous_index: 0,
            previous_end: 3,
            next_start: 7,
        }) => Ok(()),
        Err(other) => unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => unexpected("a sequence hole between segments was accepted"),
    }
}

#[test]
fn overlapping_segments_are_reported() -> Result<(), TestError> {
    let scratch = Scratch::new("overlap")?;
    let base = base(&scratch);
    let limits = rolling_limits(3);
    seed(&base, limits, 6)?;
    rewrite_start_sequence(&segment_path(&base, 1), 1)?;

    match SegmentedJournal::open(&base, limits) {
        Err(SegmentError::SegmentOverlap {
            previous_index: 0,
            previous_end: 3,
            next_start: 1,
        }) => Ok(()),
        Err(other) => unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => unexpected("overlapping segments were accepted"),
    }
}

#[test]
fn every_tail_prefix_recovers_the_last_complete_record() -> Result<(), TestError> {
    let scratch = Scratch::new("prefix")?;
    let base = base(&scratch);
    let limits = rolling_limits(3);
    seed(&base, limits, 3)?;
    let path = segment_path(&base, 0);
    let full = fs::read(&path)?;
    let starts = record_starts(&full)?;
    assert_eq!(starts.len(), 3);
    assert_eq!(starts.first().copied(), Some(SEGMENT_HEADER_LEN as usize));

    for cut in 0..=full.len() {
        let prefix = match full.get(..cut) {
            Some(prefix) => prefix,
            None => return unexpected("prefix out of range"),
        };
        fs::write(&path, prefix)?;
        let journal = SegmentedJournal::open(&base, limits)?;
        let mut complete = 0;
        while complete < starts.len() && record_end(&starts, full.len(), complete) <= cut {
            complete += 1;
        }
        let valid_end = if complete == 0 {
            SEGMENT_HEADER_LEN as usize
        } else {
            record_end(&starts, full.len(), complete - 1)
        };
        let expected_discarded = if cut < SEGMENT_HEADER_LEN as usize {
            cut as u64
        } else {
            (cut - valid_end) as u64
        };
        let expected_state = reference_state(&batch(complete as u64)?);

        assert_eq!(journal.segments().len(), 1, "cut {cut}");
        assert_eq!(journal.end_sequence(), complete as u64, "cut {cut}");
        assert_eq!(state_of(journal.log())?, expected_state, "cut {cut}");
        // A cut that ends on a record boundary leaves a clean segment and
        // discards nothing; every other cut must report the exact loss.
        let discarded = match journal.recovery() {
            None => 0,
            Some(recovery) => {
                assert_eq!(recovery.segment_index(), 0, "cut {cut}");
                let expected_reason = if cut < SEGMENT_HEADER_LEN as usize {
                    SegmentRecoveryReason::InvalidHeader
                } else {
                    SegmentRecoveryReason::TruncatedRecord
                };
                assert_eq!(recovery.reason(), expected_reason, "cut {cut}");
                recovery.truncated_bytes()
            }
        };
        assert_eq!(
            discarded, expected_discarded,
            "discarded bytes at cut {cut}"
        );
    }
    Ok(())
}

#[test]
fn damaged_tail_checksum_reports_discarded_bytes() -> Result<(), TestError> {
    let scratch = Scratch::new("tail-crc")?;
    let base = base(&scratch);
    let limits = rolling_limits(3);
    seed(&base, limits, 3)?;
    let path = segment_path(&base, 0);
    let mut bytes = fs::read(&path)?;
    let starts = record_starts(&bytes)?;
    let last_len = record_end(&starts, bytes.len(), 2) - starts[2];
    let trailer = bytes.len() - 1;
    flip(&mut bytes, trailer)?;
    fs::write(&path, &bytes)?;

    let journal = SegmentedJournal::open(&base, limits)?;
    let recovery = match journal.recovery() {
        Some(recovery) => recovery,
        None => return unexpected("a damaged record checksum was accepted"),
    };
    assert_eq!(recovery.reason(), SegmentRecoveryReason::ChecksumMismatch);
    assert_eq!(recovery.truncated_bytes(), last_len as u64);
    assert_eq!(journal.end_sequence(), 2);
    assert_eq!(state_of(journal.log())?, reference_state(&batch(2)?));
    Ok(())
}

#[test]
fn damaged_middle_segment_fails_closed_without_writes() -> Result<(), TestError> {
    let scratch = Scratch::new("middle")?;
    let base = base(&scratch);
    let limits = rolling_limits(3);
    seed(&base, limits, 6)?;
    let first = segment_path(&base, 0);
    let mut bytes = fs::read(&first)?;
    flip(&mut bytes, SEGMENT_HEADER_LEN as usize + 4)?;
    fs::write(&first, &bytes)?;

    let before = directory_state(&scratch.path)?;
    match SegmentedJournal::open(&base, limits) {
        Err(SegmentError::CorruptSegment {
            index: 0,
            offset,
            reason,
        }) => {
            assert_eq!(offset, SEGMENT_HEADER_LEN);
            assert_eq!(reason, SegmentRecoveryReason::ChecksumMismatch);
        }
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => return unexpected("a damaged middle segment was repaired or skipped"),
    }
    assert_eq!(directory_state(&scratch.path)?, before);
    Ok(())
}

#[test]
fn replay_bound_only_covers_segments_after_the_floor() -> Result<(), TestError> {
    let scratch = Scratch::new("bound")?;
    let base = base(&scratch);
    let limits = rolling_limits(2);
    let mut world = SegmentedWorld::open(checkpoints(&scratch), &base, limits)?;
    for transaction in batch(6)? {
        world.append(transaction)?;
    }
    assert_eq!(world.journal().segments().len(), 3);
    let store = CheckpointStore::new(checkpoints(&scratch));
    let covered = reference_state(&batch(4)?);
    store.save(&Snapshot::new(4, covered))?;
    drop(world);

    let reopened = SegmentedWorld::open(checkpoints(&scratch), &base, limits)?;
    let report = reopened.report();
    assert_eq!(report.base_sequence(), 4);
    assert_eq!(report.replayed_transactions(), 2);
    assert_eq!(report.replay_upper_bound(), 2);
    assert_eq!(report.covered_segments(), &[0, 1]);
    assert!(report.journal_recovery().is_none());
    assert_eq!(reopened.journal().floor(), 4);
    assert_eq!(reopened.journal().end_sequence(), 6);
    assert_eq!(reopened.journal().log().len(), 2);
    assert_eq!(reopened.state(), &reference_state(&batch(6)?));
    let plan = reopened.journal().replay_plan()?;
    assert_eq!(plan.floor(), 4);
    assert_eq!(plan.first_replayed_segment(), Some(2));
    assert_eq!(plan.covered_segments(), &[0, 1]);
    assert_eq!(plan.replay_upper_bound(), 2);
    Ok(())
}

/// Measured footprint of one seeded journal.
struct Footprint {
    segments: usize,
    segment_bytes: u64,
    total_bytes: u64,
    records: usize,
}

/// Seeds four records in two segments and returns their footprint.
fn footprint(scratch: &Scratch) -> Result<Footprint, TestError> {
    let base = base(scratch);
    seed(&base, rolling_limits(2), 4)?;
    let journal = SegmentedJournal::open(&base, rolling_limits(2))?;
    let first = match journal.segments().first() {
        Some(meta) => meta.bytes(),
        None => return unexpected("seeded journal has no segment"),
    };
    assert_eq!(journal.segments().len(), 2);
    Ok(Footprint {
        segments: journal.segments().len(),
        segment_bytes: first,
        total_bytes: journal.total_bytes(),
        records: usize::try_from(journal.end_sequence()).unwrap_or(usize::MAX),
    })
}

#[test]
fn segment_count_budget_is_inclusive_and_rejects_off_by_one() -> Result<(), TestError> {
    let scratch = Scratch::new("budget-segments")?;
    let shape = footprint(&scratch)?;
    let base = base(&scratch);
    let exact = SegmentLimits::new(
        shape.segments,
        shape.segment_bytes,
        shape.total_bytes,
        shape.records,
    )
    .with_rolling(2, shape.segment_bytes);
    SegmentedJournal::open(&base, exact)?;

    let tight = SegmentLimits::new(
        shape.segments - 1,
        shape.segment_bytes,
        shape.total_bytes,
        shape.records,
    )
    .with_rolling(2, shape.segment_bytes);
    let before = directory_state(&scratch.path)?;
    match SegmentedJournal::open(&base, tight) {
        Err(SegmentError::SegmentCountExceeded {
            segments: 2,
            max: 1,
        }) => {}
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => return unexpected("the segment-count budget accepted one segment too many"),
    }
    assert_eq!(directory_state(&scratch.path)?, before);
    Ok(())
}

#[test]
fn segment_bytes_budget_is_inclusive_and_rejects_off_by_one() -> Result<(), TestError> {
    let scratch = Scratch::new("budget-bytes")?;
    let shape = footprint(&scratch)?;
    let base = base(&scratch);
    let exact = SegmentLimits::new(
        shape.segments,
        shape.segment_bytes,
        shape.total_bytes,
        shape.records,
    )
    .with_rolling(2, shape.segment_bytes);
    SegmentedJournal::open(&base, exact)?;

    let tight = SegmentLimits::new(
        shape.segments,
        shape.segment_bytes - 1,
        shape.total_bytes,
        shape.records,
    )
    .with_rolling(2, shape.segment_bytes - 1);
    let before = directory_state(&scratch.path)?;
    match SegmentedJournal::open(&base, tight) {
        Err(SegmentError::SegmentBytesExceeded {
            segment: 0, max, ..
        }) => {
            assert_eq!(max, shape.segment_bytes - 1);
        }
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => return unexpected("the per-segment byte budget accepted one byte too many"),
    }
    assert_eq!(directory_state(&scratch.path)?, before);
    Ok(())
}

#[test]
fn total_bytes_budget_is_inclusive_and_rejects_off_by_one() -> Result<(), TestError> {
    let scratch = Scratch::new("budget-total")?;
    let shape = footprint(&scratch)?;
    let base = base(&scratch);
    let exact = SegmentLimits::new(
        shape.segments,
        shape.segment_bytes,
        shape.total_bytes,
        shape.records,
    )
    .with_rolling(2, shape.segment_bytes);
    SegmentedJournal::open(&base, exact)?;

    let tight = SegmentLimits::new(
        shape.segments,
        shape.segment_bytes,
        shape.total_bytes - 1,
        shape.records,
    )
    .with_rolling(2, shape.segment_bytes);
    let before = directory_state(&scratch.path)?;
    match SegmentedJournal::open(&base, tight) {
        Err(SegmentError::TotalBytesExceeded { bytes, max }) => {
            assert_eq!(bytes, shape.total_bytes);
            assert_eq!(max, shape.total_bytes - 1);
        }
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => return unexpected("the total byte budget accepted one byte too many"),
    }
    assert_eq!(directory_state(&scratch.path)?, before);
    Ok(())
}

#[test]
fn replay_budget_is_inclusive_and_rejects_off_by_one() -> Result<(), TestError> {
    let scratch = Scratch::new("budget-replay")?;
    let shape = footprint(&scratch)?;
    let base = base(&scratch);
    let exact = SegmentLimits::new(
        shape.segments,
        shape.segment_bytes,
        shape.total_bytes,
        shape.records,
    )
    .with_rolling(2, shape.segment_bytes);
    SegmentedJournal::open(&base, exact)?;

    let tight = SegmentLimits::new(
        shape.segments,
        shape.segment_bytes,
        shape.total_bytes,
        shape.records - 1,
    )
    .with_rolling(2, shape.segment_bytes);
    let before = directory_state(&scratch.path)?;
    match SegmentedJournal::open(&base, tight) {
        Err(SegmentError::ReplayBudgetExceeded { records: 4, max: 3 }) => {}
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => return unexpected("the replay budget accepted one record too many"),
    }
    assert_eq!(directory_state(&scratch.path)?, before);
    Ok(())
}

#[test]
fn append_rejected_by_budget_writes_nothing() -> Result<(), TestError> {
    let scratch = Scratch::new("append-budget")?;
    let base = base(&scratch);
    let limits = SegmentLimits::new(2, 1 << 20, 1 << 20, 1 << 20).with_rolling(1, 1 << 20);
    let mut journal = SegmentedJournal::open(&base, limits)?;
    for transaction in batch(2)? {
        journal.append(transaction)?;
    }
    assert_eq!(journal.segments().len(), 2);

    let before = directory_state(&scratch.path)?;
    let third = transaction(3, 3, 2, 2)?;
    match journal.append(third) {
        Err(SegmentError::SegmentCountExceeded {
            segments: 3,
            max: 2,
        }) => {}
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(()) => return unexpected("a rolling append exceeded the segment-count budget"),
    }
    assert_eq!(journal.end_sequence(), 2);
    assert_eq!(journal.segments().len(), 2);
    assert_eq!(directory_state(&scratch.path)?, before);
    Ok(())
}

#[test]
fn prune_requires_a_committed_checkpoint_and_is_idempotent() -> Result<(), TestError> {
    let scratch = Scratch::new("prune")?;
    let base = base(&scratch);
    let limits = rolling_limits(2);
    let mut world = SegmentedWorld::open(checkpoints(&scratch), &base, limits)?;
    for transaction in batch(4)? {
        world.append(transaction)?;
    }
    match world.prune_covered_segments() {
        Err(SegmentError::NoCommittedCheckpoint) => {}
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => return unexpected("pruning ran without a committed checkpoint"),
    }

    let generation = world.checkpoint()?;
    assert_eq!(generation, 1);
    let outcome = world.prune_covered_segments()?;
    assert_eq!(outcome.removed(), &[0]);
    assert_eq!(outcome.first_retained(), 1);
    assert!(outcome.bytes_reclaimed() > SEGMENT_HEADER_LEN);
    assert!(!segment_path(&base, 0).exists());
    assert!(segment_path(&base, 1).exists());

    let again = world.prune_covered_segments()?;
    assert!(again.removed().is_empty());
    assert_eq!(again.first_retained(), 1);
    assert_eq!(again.bytes_reclaimed(), 0);
    drop(world);

    let reopened = SegmentedWorld::open(checkpoints(&scratch), &base, limits)?;
    assert_eq!(reopened.report().base_sequence(), 4);
    assert_eq!(reopened.report().replayed_transactions(), 0);
    assert_eq!(reopened.report().replay_upper_bound(), 0);
    assert_eq!(reopened.journal().segments().len(), 1);
    assert_eq!(reopened.state(), &reference_state(&batch(4)?));
    Ok(())
}

#[test]
fn checkpoint_ahead_of_journal_rolls_back_to_an_older_generation() -> Result<(), TestError> {
    let scratch = Scratch::new("ahead")?;
    let base = base(&scratch);
    let limits = rolling_limits(2);
    let mut world = SegmentedWorld::open(checkpoints(&scratch), &base, limits)?;
    world.append(transaction(1, 1, 0, 0)?)?;
    let first_generation = world.checkpoint()?;
    world.append(transaction(2, 2, 1, 1)?)?;
    let second_generation = world.checkpoint()?;
    assert!(second_generation > first_generation);
    drop(world);

    let path = segment_path(&base, 0);
    let bytes = fs::read(&path)?;
    let starts = record_starts(&bytes)?;
    let keep = record_end(&starts, bytes.len(), 0);
    let prefix = match bytes.get(..keep) {
        Some(prefix) => prefix,
        None => return unexpected("first record out of range"),
    };
    fs::write(&path, prefix)?;

    let reopened = SegmentedWorld::open(checkpoints(&scratch), &base, limits)?;
    let report = reopened.report();
    assert_eq!(report.base_generation(), Some(first_generation));
    assert_eq!(report.base_sequence(), 1);
    assert!(report.rollback().is_some());
    assert_eq!(report.replayed_transactions(), 0);
    assert_eq!(reopened.journal().end_sequence(), 1);
    assert_eq!(reopened.state(), &reference_state(&batch(1)?));
    Ok(())
}

#[test]
fn journal_starting_after_the_floor_is_a_coverage_gap() -> Result<(), TestError> {
    let scratch = Scratch::new("coverage")?;
    let base = base(&scratch);
    let limits = rolling_limits(2);
    seed(&base, limits, 6)?;
    fs::remove_file(segment_path(&base, 0))?;

    let before = directory_state(&scratch.path)?;
    match SegmentedJournal::open(&base, limits) {
        Err(SegmentError::CoverageGap {
            floor: 0,
            first_retained: Some(2),
        }) => {}
        Err(other) => return unexpected(std::format!("unexpected error: {other}")),
        Ok(_) => return unexpected("a journal without its checkpointed prefix was accepted"),
    }
    assert_eq!(directory_state(&scratch.path)?, before);
    Ok(())
}
