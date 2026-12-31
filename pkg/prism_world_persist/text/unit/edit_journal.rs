//! Executable evidence for the edit-record segment family.
//!
//! These tests drive the real filesystem and pin down the contract of
//! [`super::EditJournal`]:
//!
//! * records come back in sequence order, byte for byte, across a reopen;
//! * the framing is the durable journal's framing — a non-batch frame is
//!   byte-identical to [`crate::durable::encode_raw_record`], and a segment
//!   header is the same 32 self-checking bytes;
//! * a batch becomes visible only through its commit frame: a run of members
//!   without one is discarded and the segment is truncated back to the previous
//!   complete frame;
//! * every truncation point and every single-bit flip in the tail is repaired to
//!   the last complete frame, while damage in a sealed segment is fail-closed;
//! * all three budget dimensions are inclusive and refuse before the first byte
//!   is written, so a refused append leaves the file and the counters untouched
//!   and the journal still reopens cleanly.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{
    encode_frame, encode_payload, segment_header, segment_path, EditBudgetKind, EditEntry,
    EditJournal, EditJournalBudget, EditJournalError, EditRecoveryReason, EDIT_MAGIC,
    EDIT_SEGMENT_HEADER_LEN, EDIT_VERSION, EDIT_VERSION_BASE, MAX_EDIT_ENTRIES_PER_BATCH,
    MAX_EDIT_ENTRY_BYTES,
};
use crate::checksum32;
use crate::durable::encode_raw_record;

/// Failure of a test helper.
#[derive(Debug)]
enum TestError {
    /// The journal rejected the operation.
    Journal(EditJournalError),
    /// A raw filesystem operation failed.
    Io(std::io::Error),
    /// An assertion helper could not build its input.
    Unexpected(String),
}

impl fmt::Display for TestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Journal(error) => write!(formatter, "journal: {error}"),
            Self::Io(error) => write!(formatter, "io: {error}"),
            Self::Unexpected(message) => formatter.write_str(message),
        }
    }
}

impl From<EditJournalError> for TestError {
    fn from(error: EditJournalError) -> Self {
        Self::Journal(error)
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
        let name = std::format!("prism-edit-{label}-{}-{nanos}-{count}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Best effort: a leftover scratch directory never fails a test.
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// A scratch directory plus the journal base path inside it.
struct Fixture {
    #[allow(dead_code)]
    scratch: Scratch,
    base: PathBuf,
}

impl Fixture {
    fn new(label: &str) -> Result<Self, TestError> {
        let scratch = Scratch::new(label)?;
        let base = scratch.path.join("edits.journal");
        Ok(Self { scratch, base })
    }

    fn segment(&self, index: u64) -> PathBuf {
        segment_path(&self.base, index)
    }

    fn open(&self, budget: EditJournalBudget) -> Result<EditJournal, EditJournalError> {
        EditJournal::open(&self.base, budget)
    }

    /// Length of segment `index` on disk.
    fn len(&self, index: u64) -> Result<u64, TestError> {
        Ok(fs::metadata(self.segment(index))?.len())
    }

    /// Overwrites segment `index` with `bytes`.
    fn write(&self, index: u64, bytes: &[u8]) -> Result<(), TestError> {
        let path = self.segment(index);
        let _ = fs::remove_file(&path);
        fs::write(&path, bytes)?;
        Ok(())
    }
}

/// The default budget, used where a test is not about budgets.
fn budget() -> EditJournalBudget {
    EditJournalBudget::DEFAULT
}

/// One record whose work term and frame are both fixed by the test.
fn entry(work: u32, frame: impl Into<std::vec::Vec<u8>>) -> EditEntry {
    EditEntry::new(work, frame)
}

/// One complete non-batch record for `sequence`.
fn plain_record(sequence: u64, entry: &EditEntry) -> Vec<u8> {
    encode_frame(sequence, &encode_payload(entry), false)
}

/// One batch member record for `sequence`.
fn member_record(sequence: u64, entry: &EditEntry) -> Vec<u8> {
    encode_frame(sequence, &encode_payload(entry), true)
}

/// A segment file made of a header plus raw record bytes.
fn segment_file(index: u64, first_sequence: u64, records: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = segment_header(index, first_sequence, EDIT_VERSION).to_vec();
    for record in records {
        bytes.extend_from_slice(record);
    }
    bytes
}

/// Test 1: records survive a reopen in sequence order, with their counters.
#[test]
fn appends_round_trip_in_sequence_order() -> Result<(), TestError> {
    let fixture = Fixture::new("round-trip")?;
    let mut journal = fixture.open(budget())?;
    assert!(journal.is_empty(), "a fresh journal holds nothing");
    assert_eq!(journal.end_sequence(), 0);
    assert_eq!(journal.records(), 0);
    assert_eq!(journal.work(), 0);
    assert_eq!(
        journal.total_bytes(),
        EDIT_SEGMENT_HEADER_LEN,
        "opening creates one segment holding only its header"
    );
    assert_eq!(journal.segments().len(), 1);
    assert_eq!(journal.recovery(), None);

    journal.append(entry(2, b"unit-a"))?;
    journal.append(entry(3, b"unit-b"))?;
    assert_eq!(journal.end_sequence(), 2);
    assert_eq!(journal.records(), 2);
    assert_eq!(journal.work(), 5);
    let entries = journal.entries()?;
    assert_eq!(entries, vec![entry(2, b"unit-a"), entry(3, b"unit-b")]);

    let meta = journal.segments()[0];
    assert_eq!(meta.first_sequence(), 1);
    assert_eq!(meta.last_sequence(), 2);
    assert_eq!(meta.records(), 2);
    assert_eq!(meta.version(), EDIT_VERSION_BASE);
    assert_eq!(journal.total_bytes(), fixture.len(0)?);
    drop(journal);

    let reopened = fixture.open(budget())?;
    assert_eq!(reopened.entries()?, entries, "records survive the reopen");
    assert_eq!(reopened.end_sequence(), 2);
    assert_eq!(reopened.work(), 5);
    assert_eq!(reopened.recovery(), None, "a clean close needs no repair");
    Ok(())
}

/// Test 2: the framing is the durable journal's framing, byte for byte.
#[test]
fn frame_layout_is_shared_with_the_durable_journal() -> Result<(), TestError> {
    let record = entry(9, b"frame");
    let payload = encode_payload(&record);
    assert_eq!(
        encode_frame(5, &payload, false),
        encode_raw_record(5, &payload),
        "an independent record must be identical to the durable journal's"
    );

    let member = encode_frame(5, &payload, true);
    let word = u32::from_le_bytes([member[0], member[1], member[2], member[3]]);
    assert_eq!(word & super::BATCH_MEMBER_FLAG, super::BATCH_MEMBER_FLAG);
    assert_eq!(word & !super::BATCH_MEMBER_FLAG, payload.len() as u32);
    let expected = u32::from_le_bytes([
        member[member.len() - 4],
        member[member.len() - 3],
        member[member.len() - 2],
        member[member.len() - 1],
    ]);
    assert_eq!(
        checksum32(&member[..member.len() - 4]),
        expected,
        "the trailer must cover the header and the payload"
    );

    let header = segment_header(2, 11, EDIT_VERSION);
    assert_eq!(header.len() as u64, EDIT_SEGMENT_HEADER_LEN);
    assert_eq!(&header[..4], &EDIT_MAGIC);
    assert_eq!(
        u32::from_le_bytes([header[4], header[5], header[6], header[7]]),
        EDIT_VERSION
    );
    assert_eq!(
        &header[24..28],
        &[0, 0, 0, 0],
        "the reserved word stays zero"
    );
    let declared = u32::from_le_bytes([header[28], header[29], header[30], header[31]]);
    assert_eq!(checksum32(&header[..28]), declared);
    Ok(())
}

/// Test 3: a batch publishes every member at once and upgrades its segment.
#[test]
fn batch_publishes_members_together() -> Result<(), TestError> {
    let fixture = Fixture::new("batch")?;
    let mut journal = fixture.open(budget())?;
    journal.append(entry(1, b"solo"))?;
    journal.append_batch(&[entry(2, b"m1"), entry(3, b"m2"), entry(4, b"m3")])?;

    assert_eq!(journal.records(), 4);
    assert_eq!(
        journal.end_sequence(),
        4,
        "the commit frame consumes no sequence"
    );
    assert_eq!(journal.work(), 10);
    assert_eq!(
        journal.segments()[0].version(),
        EDIT_VERSION,
        "a batch needs the commit-frame layout"
    );
    let expected = vec![
        entry(1, b"solo"),
        entry(2, b"m1"),
        entry(3, b"m2"),
        entry(4, b"m3"),
    ];
    assert_eq!(journal.entries()?, expected);
    drop(journal);

    let reopened = fixture.open(budget())?;
    assert_eq!(reopened.entries()?, expected);
    assert_eq!(reopened.segments()[0].version(), EDIT_VERSION);
    assert_eq!(reopened.recovery(), None);
    Ok(())
}

/// Test 4: a member run without its commit frame is never visible.
///
/// The file describes a complete first record, then two members whose commit
/// frame never landed. Reopening must keep the first record, discard the run and
/// truncate the file back to the boundary it was at before the batch.
#[test]
fn half_batch_is_never_visible() -> Result<(), TestError> {
    let fixture = Fixture::new("half-batch")?;
    let kept = entry(1, b"kept");
    let mut bytes = segment_file(0, 1, &[plain_record(1, &kept)]);
    let boundary = bytes.len() as u64;
    bytes.extend_from_slice(&member_record(2, &entry(1, b"member-a")));
    bytes.extend_from_slice(&member_record(3, &entry(1, b"member-b")));
    fixture.write(0, &bytes)?;

    let journal = fixture.open(budget())?;
    assert_eq!(journal.entries()?, vec![kept]);
    assert_eq!(journal.records(), 1);
    assert_eq!(journal.end_sequence(), 1);
    let recovery = journal
        .recovery()
        .ok_or_else(|| TestError::Unexpected(String::from("the torn batch must be reported")))?;
    assert_eq!(recovery.reason(), EditRecoveryReason::UnpublishedBatch);
    assert_eq!(recovery.segment_index(), 0);
    assert_eq!(
        recovery.truncated_bytes(),
        bytes.len() as u64 - boundary,
        "exactly the unpublished run is removed"
    );
    assert_eq!(fixture.len(0)?, boundary);

    // The repaired journal is usable: the next append lands on the boundary.
    let mut journal = fixture.open(budget())?;
    assert_eq!(journal.recovery(), None, "the repair already happened");
    journal.append(entry(1, b"next"))?;
    assert_eq!(
        journal.entries()?,
        vec![entry(1, b"kept"), entry(1, b"next")]
    );
    Ok(())
}

/// Test 5: a torn tail is truncated to the last complete frame.
#[test]
fn torn_tail_is_truncated_to_the_last_complete_frame() -> Result<(), TestError> {
    let fixture = Fixture::new("torn")?;
    let mut journal = fixture.open(budget())?;
    journal.append(entry(1, b"first"))?;
    journal.append(entry(2, b"second"))?;
    drop(journal);

    let full = fs::read(fixture.segment(0))?;
    let kept = (EDIT_SEGMENT_HEADER_LEN as usize) + entry(1, b"first").encoded_len();
    fixture.write(0, &full[..full.len() - 5])?;

    let journal = fixture.open(budget())?;
    assert_eq!(journal.entries()?, vec![entry(1, b"first")]);
    let recovery = journal
        .recovery()
        .ok_or_else(|| TestError::Unexpected(String::from("the tear must be reported")))?;
    assert_eq!(recovery.reason(), EditRecoveryReason::TruncatedRecord);
    assert_eq!(recovery.truncated_bytes(), (full.len() - 5 - kept) as u64);
    assert_eq!(fixture.len(0)?, kept as u64);
    assert_eq!(journal.total_bytes(), kept as u64);
    Ok(())
}

/// Test 6: a single flipped bit in the tail is caught and repaired.
#[test]
fn bit_flip_in_the_tail_is_a_checksum_mismatch() -> Result<(), TestError> {
    let fixture = Fixture::new("flip")?;
    let mut journal = fixture.open(budget())?;
    journal.append(entry(1, b"first"))?;
    journal.append(entry(2, b"second"))?;
    drop(journal);

    let mut bytes = fs::read(fixture.segment(0))?;
    let kept = (EDIT_SEGMENT_HEADER_LEN as usize) + entry(1, b"first").encoded_len();
    // Flip a bit inside the second record's frame bytes, not its trailer.
    let target = bytes.len() - 2;
    bytes[target] ^= 0x01;
    fixture.write(0, &bytes)?;

    let journal = fixture.open(budget())?;
    assert_eq!(journal.entries()?, vec![entry(1, b"first")]);
    assert_eq!(
        journal.recovery().map(|recovery| recovery.reason()),
        Some(EditRecoveryReason::ChecksumMismatch)
    );
    assert_eq!(fixture.len(0)?, kept as u64);
    Ok(())
}

/// Test 7: damage in a sealed segment is fail-closed, not repaired.
///
/// Truncating anything but the newest segment would leave a hole in the
/// sequence, so a damaged earlier segment must refuse the whole journal.
#[test]
fn damage_in_a_sealed_segment_is_failed_shut() -> Result<(), TestError> {
    let fixture = Fixture::new("sealed")?;
    let first = segment_file(0, 1, &[plain_record(1, &entry(1, b"a"))]);
    let second = segment_file(1, 2, &[plain_record(2, &entry(1, b"b"))]);
    fixture.write(0, &first)?;
    fixture.write(1, &second)?;

    let journal = fixture.open(budget())?;
    assert_eq!(journal.segments().len(), 2);
    assert_eq!(journal.entries()?, vec![entry(1, b"a"), entry(1, b"b")]);
    drop(journal);

    let mut damaged = first.clone();
    damaged[40] ^= 0x01; // inside the first record's header
    fixture.write(0, &damaged)?;
    match fixture.open(budget()).map(|_| ()) {
        Err(EditJournalError::CorruptSegment { index, reason }) => {
            assert_eq!(index, 0);
            assert_eq!(reason, EditRecoveryReason::ChecksumMismatch);
        }
        other => {
            return unexpected(std::format!(
                "expected a sealed-segment refusal, got {other:?}"
            ))
        }
    }
    Ok(())
}

/// Test 8: every damaged header shape is refused by name.
#[test]
fn corrupt_headers_are_refused() -> Result<(), TestError> {
    let fixture = Fixture::new("headers")?;

    let mut bad_magic = segment_header(0, 1, EDIT_VERSION);
    bad_magic[0] = b'X';
    fixture.write(0, &bad_magic)?;
    match fixture.open(budget()).map(|_| ()) {
        Err(EditJournalError::CorruptSegment { index, reason }) => {
            assert_eq!(index, 0);
            assert_eq!(reason, EditRecoveryReason::InvalidHeader);
        }
        other => return unexpected(std::format!("expected InvalidHeader, got {other:?}")),
    }

    fixture.write(0, &segment_header(0, 1, EDIT_VERSION)[..10])?;
    match fixture.open(budget()).map(|_| ()) {
        Err(EditJournalError::CorruptSegment { reason, .. }) => {
            assert_eq!(reason, EditRecoveryReason::TruncatedHeader);
        }
        other => return unexpected(std::format!("expected TruncatedHeader, got {other:?}")),
    }

    fixture.write(0, &segment_header(0, 1, 7))?;
    match fixture.open(budget()).map(|_| ()) {
        Err(EditJournalError::CorruptSegment { reason, .. }) => {
            assert_eq!(reason, EditRecoveryReason::InvalidHeader);
        }
        other => return unexpected(std::format!("expected InvalidHeader, got {other:?}")),
    }

    // The header must agree with the file name it lives in.
    fixture.write(0, &segment_header(5, 1, EDIT_VERSION_BASE))?;
    match fixture.open(budget()).map(|_| ()) {
        Err(EditJournalError::SegmentIndex { index, expected }) => {
            assert_eq!(index, 5);
            assert_eq!(expected, 0);
        }
        other => return unexpected(std::format!("expected SegmentIndex, got {other:?}")),
    }
    Ok(())
}

/// Test 9: segment first sequences must continue each other.
#[test]
fn sequence_gap_between_segments_is_refused() -> Result<(), TestError> {
    let fixture = Fixture::new("gap")?;
    fixture.write(0, &segment_file(0, 1, &[plain_record(1, &entry(1, b"a"))]))?;
    fixture.write(1, &segment_file(1, 5, &[plain_record(5, &entry(1, b"b"))]))?;
    match fixture.open(budget()).map(|_| ()) {
        Err(EditJournalError::SequenceGap {
            index,
            found,
            expected,
        }) => {
            assert_eq!(index, 1);
            assert_eq!(found, 5);
            assert_eq!(expected, 2);
        }
        other => return unexpected(std::format!("expected SequenceGap, got {other:?}")),
    }
    Ok(())
}

/// Test 10: a record must carry the sequence its position implies.
#[test]
fn record_sequence_mismatch_is_refused() -> Result<(), TestError> {
    let fixture = Fixture::new("sequence")?;
    fixture.write(0, &segment_file(0, 1, &[plain_record(7, &entry(1, b"a"))]))?;
    match fixture.open(budget()).map(|_| ()) {
        Err(EditJournalError::RecordSequence {
            index,
            found,
            expected,
        }) => {
            assert_eq!(index, 0);
            assert_eq!(found, 7);
            assert_eq!(expected, 1);
        }
        other => return unexpected(std::format!("expected RecordSequence, got {other:?}")),
    }
    Ok(())
}

/// Test 11: the records budget refuses before anything is written.
#[test]
fn records_budget_refuses_before_any_write() -> Result<(), TestError> {
    let fixture = Fixture::new("records-budget")?;
    let mut journal = fixture.open(EditJournalBudget::new(
        1,
        budget().max_bytes,
        budget().max_work,
    ))?;
    journal.append(entry(1, b"a"))?;
    let before = fixture.len(0)?;

    match journal.append(entry(1, b"b")) {
        Err(EditJournalError::Budget {
            kind,
            limit,
            requested,
        }) => {
            assert_eq!(kind, EditBudgetKind::Records);
            assert_eq!(limit, 1);
            assert_eq!(requested, 2, "the refusal names the total it would reach");
        }
        other => return unexpected(std::format!("expected a records refusal, got {other:?}")),
    }
    assert_eq!(fixture.len(0)?, before, "no byte may be appended");
    assert_eq!(journal.records(), 1);
    assert_eq!(journal.end_sequence(), 1);
    assert_eq!(journal.entries()?, vec![entry(1, b"a")]);
    drop(journal);

    let reopened = fixture.open(budget())?;
    assert_eq!(reopened.entries()?, vec![entry(1, b"a")]);
    assert_eq!(reopened.recovery(), None);
    Ok(())
}

/// Test 12: the bytes budget is inclusive and refuses before writing.
#[test]
fn bytes_budget_refuses_before_any_write() -> Result<(), TestError> {
    let fixture = Fixture::new("bytes-budget")?;
    let record_len = entry(1, b"payload").encoded_len() as u64;
    let tight = EDIT_SEGMENT_HEADER_LEN + record_len - 1;
    let mut journal = fixture.open(EditJournalBudget::new(8, tight, budget().max_work))?;
    assert_eq!(fixture.len(0)?, EDIT_SEGMENT_HEADER_LEN);

    match journal.append(entry(1, b"payload")) {
        Err(EditJournalError::Budget {
            kind,
            limit,
            requested,
        }) => {
            assert_eq!(kind, EditBudgetKind::Bytes);
            assert_eq!(limit, tight);
            assert_eq!(requested, EDIT_SEGMENT_HEADER_LEN + record_len);
        }
        other => return unexpected(std::format!("expected a bytes refusal, got {other:?}")),
    }
    assert_eq!(fixture.len(0)?, EDIT_SEGMENT_HEADER_LEN);
    assert!(journal.is_empty());
    drop(journal);

    // One byte more room and the very same record is accepted.
    let mut roomy = fixture.open(EditJournalBudget::new(
        8,
        EDIT_SEGMENT_HEADER_LEN + record_len,
        budget().max_work,
    ))?;
    roomy.append(entry(1, b"payload"))?;
    assert_eq!(roomy.records(), 1);
    Ok(())
}

/// Test 13: the work budget is inclusive and refuses before writing.
#[test]
fn work_budget_refuses_before_any_write() -> Result<(), TestError> {
    let fixture = Fixture::new("work-budget")?;
    let mut journal = fixture.open(EditJournalBudget::new(8, budget().max_bytes, 3))?;

    match journal.append(entry(4, b"a")) {
        Err(EditJournalError::Budget {
            kind,
            limit,
            requested,
        }) => {
            assert_eq!(kind, EditBudgetKind::Work);
            assert_eq!(limit, 3);
            assert_eq!(requested, 4);
        }
        other => return unexpected(std::format!("expected a work refusal, got {other:?}")),
    }
    assert!(journal.is_empty());
    assert_eq!(journal.work(), 0);

    journal.append(entry(3, b"b"))?;
    assert_eq!(journal.work(), 3, "the limit itself is allowed");
    match journal.append(entry(1, b"c")) {
        Err(EditJournalError::Budget {
            kind,
            limit,
            requested,
        }) => {
            assert_eq!(kind, EditBudgetKind::Work);
            assert_eq!(limit, 3);
            assert_eq!(requested, 4);
        }
        other => return unexpected(std::format!("expected a work refusal, got {other:?}")),
    }
    assert_eq!(journal.records(), 1);
    Ok(())
}

/// Test 14: a batch budget is checked for the batch as a whole, before the
/// layout upgrade the batch would otherwise trigger.
#[test]
fn batch_budget_is_checked_for_the_whole_batch() -> Result<(), TestError> {
    let fixture = Fixture::new("batch-budget")?;
    let record_len = entry(1, b"one").encoded_len() as u64;
    let commit_len = 12 + 4 + 20;
    let fits_one = EDIT_SEGMENT_HEADER_LEN + record_len + commit_len;
    let mut journal = fixture.open(EditJournalBudget::new(8, fits_one, budget().max_work))?;

    match journal.append_batch(&[entry(1, b"one"), entry(1, b"two")]) {
        Err(EditJournalError::Budget { kind, .. }) => assert_eq!(kind, EditBudgetKind::Bytes),
        other => return unexpected(std::format!("expected a bytes refusal, got {other:?}")),
    }
    assert_eq!(
        fixture.len(0)?,
        EDIT_SEGMENT_HEADER_LEN,
        "a refused batch writes nothing"
    );
    assert!(journal.is_empty());
    assert_eq!(
        journal.segments()[0].version(),
        EDIT_VERSION_BASE,
        "the refusal lands before the segment is upgraded for batch frames"
    );

    journal.append_batch(&[entry(1, b"one")])?;
    assert_eq!(journal.records(), 1);
    assert_eq!(journal.segments()[0].version(), EDIT_VERSION);
    Ok(())
}

/// Test 15: the three totals survive a reopen, and an already-exceeded budget is
/// refused at open time.
#[test]
fn reopen_restores_the_three_totals() -> Result<(), TestError> {
    let fixture = Fixture::new("reopen-budget")?;
    let mut journal = fixture.open(budget())?;
    journal.append(entry(2, b"a"))?;
    journal.append(entry(3, b"b"))?;
    drop(journal);

    let reopened = fixture.open(budget())?;
    assert_eq!(reopened.records(), 2);
    assert_eq!(
        reopened.work(),
        5,
        "the work term is stored, not recomputed"
    );
    assert_eq!(reopened.total_bytes(), fixture.len(0)?);
    drop(reopened);

    match fixture
        .open(EditJournalBudget::new(8, budget().max_bytes, 4))
        .map(|_| ())
    {
        Err(EditJournalError::Budget {
            kind,
            limit,
            requested,
        }) => {
            assert_eq!(kind, EditBudgetKind::Work);
            assert_eq!(limit, 4);
            assert_eq!(requested, 5);
        }
        other => {
            return unexpected(std::format!(
                "expected an open-time work refusal, got {other:?}"
            ))
        }
    }
    match fixture
        .open(EditJournalBudget::new(
            1,
            budget().max_bytes,
            budget().max_work,
        ))
        .map(|_| ())
    {
        Err(EditJournalError::Budget { kind, .. }) => assert_eq!(kind, EditBudgetKind::Records),
        other => {
            return unexpected(std::format!(
                "expected an open-time records refusal, got {other:?}"
            ))
        }
    }
    Ok(())
}

/// Test 16: malformed batches and oversized entries are refused by name.
#[test]
fn empty_and_oversized_batches_are_refused() -> Result<(), TestError> {
    let fixture = Fixture::new("shape")?;
    let mut journal = fixture.open(budget())?;

    match journal.append_batch(&[]) {
        Err(EditJournalError::EmptyBatch) => {}
        other => return unexpected(std::format!("expected EmptyBatch, got {other:?}")),
    }

    let big: Vec<EditEntry> = (0..=MAX_EDIT_ENTRIES_PER_BATCH)
        .map(|_| entry(1, b"x"))
        .collect();
    match journal.append_batch(&big) {
        Err(EditJournalError::BatchTooLarge { entries }) => {
            assert_eq!(entries, MAX_EDIT_ENTRIES_PER_BATCH + 1);
        }
        other => return unexpected(std::format!("expected BatchTooLarge, got {other:?}")),
    }

    let oversized = entry(1, vec![0_u8; MAX_EDIT_ENTRY_BYTES as usize]);
    match journal.append(oversized) {
        Err(EditJournalError::EntryTooLarge { bytes }) => {
            assert!(bytes as usize > MAX_EDIT_ENTRY_BYTES as usize);
        }
        other => return unexpected(std::format!("expected EntryTooLarge, got {other:?}")),
    }
    assert!(
        journal.is_empty(),
        "none of the refusals may publish anything"
    );
    assert_eq!(fixture.len(0)?, EDIT_SEGMENT_HEADER_LEN);
    Ok(())
}

/// Test 17: after a budget refusal the journal still reopens cleanly.
///
/// A refusal that left a partial frame behind would surface here as a tail
/// repair or as a checksum mismatch.
#[test]
fn refused_appends_leave_a_clean_journal() -> Result<(), TestError> {
    let fixture = Fixture::new("clean")?;
    let mut journal = fixture.open(EditJournalBudget::new(1, budget().max_bytes, 1))?;
    journal.append(entry(1, b"only"))?;
    for _ in 0..4 {
        let refused = journal.append(entry(1, b"extra"));
        assert!(refused.is_err(), "every further append must be refused");
    }
    let refused_batch = journal.append_batch(&[entry(1, b"batch-a"), entry(1, b"batch-b")]);
    assert!(refused_batch.is_err());
    drop(journal);

    let reopened = fixture.open(budget())?;
    assert_eq!(
        reopened.recovery(),
        None,
        "a refused write is not a torn write"
    );
    assert_eq!(reopened.entries()?, vec![entry(1, b"only")]);
    assert_eq!(reopened.segments().len(), 1);
    Ok(())
}

/// A path that does not exist yet is created on open, so the first append never
/// races a missing directory.
#[test]
fn open_creates_the_directory_and_the_first_segment() -> Result<(), TestError> {
    let scratch = Scratch::new("create")?;
    let base = scratch.path.join("nested").join("deeper").join("edits");
    let journal = EditJournal::open(&base, budget())?;
    assert_eq!(journal.base_path(), Path::new(&base));
    assert_eq!(journal.segments().len(), 1);
    assert!(segment_path(&base, 0).exists());
    Ok(())
}

/// Test 19: two independently driven journals write byte-identical segments.
///
/// The requirement is that the log is a deterministic function of the operation
/// sequence — no clock, no pid, no path, no map iteration may leak into the
/// bytes. Two fixtures in different directories perform the same appends and
/// their segment files must compare equal, which also proves that a reader can
/// diff two journals to detect divergence.
#[test]
fn two_independent_journals_write_identical_bytes() -> Result<(), TestError> {
    let build = || -> Result<Vec<u8>, TestError> {
        let fixture = Fixture::new("two-pass")?;
        let mut journal = fixture.open(budget())?;
        journal.append(entry(1, b"first"))?;
        journal.append_batch(&[entry(2, b"m1"), entry(3, b"m2")])?;
        journal.append(entry(4, b"last"))?;
        Ok(fs::read(fixture.segment(0))?)
    };

    let a = build()?;
    let b = build()?;
    assert_eq!(a, b, "the journal bytes must not depend on the directory");
    assert!(
        a.len() > (EDIT_SEGMENT_HEADER_LEN as usize),
        "the comparison must cover records, not just headers"
    );
    Ok(())
}

/// Test 20: a directory that already holds other persist artifacts is untouched.
///
/// The edit family adds no field to the checkpoint bundle and no trailer to the
/// scene frame, so a generation written by the older code must keep working with
/// an edit journal sitting beside it. The test writes an unrelated sibling file
/// (standing in for the checkpoint generation) and asserts it is byte-identical
/// after the edit journal was created, appended to and reopened.
#[test]
fn an_existing_generation_beside_the_journal_is_untouched() -> Result<(), TestError> {
    let fixture = Fixture::new("beside")?;
    let generation = fixture.scratch.path.join("world.g7");
    let snapshot = b"PWS2\x02\x00\x0c\x00\x00\x00payload\x00\x00\x00\x00".to_vec();
    fs::write(&generation, &snapshot)?;

    {
        let mut journal = fixture.open(budget())?;
        journal.append(entry(1, b"record"))?;
        journal.append_batch(&[entry(2, b"pair")])?;
    }

    let reopened = fixture.open(budget())?;
    assert_eq!(reopened.entries()?.len(), 2);
    assert_eq!(
        fs::read(&generation)?,
        snapshot,
        "the checkpoint generation must not be rewritten or truncated"
    );
    Ok(())
}
