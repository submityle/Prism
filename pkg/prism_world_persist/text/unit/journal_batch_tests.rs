//! Batch commit-frame tests for the segmented journal.
//!
//! These tests drive the real filesystem and pin down the atomicity contract of
//! [`super::SegmentedJournal::append_batch`]:
//!
//! * a batch is published completely or not at all, at *every* truncation point
//!   of its frame, including inside the first member record;
//! * a damaged commit frame (record CRC, batch hash, count, or start sequence)
//!   falls back to the previous complete frame and names the reason;
//! * the four batch budgets are inclusive, and a rejected batch leaves the
//!   directory byte-identical and the handle usable;
//! * a version-1 segment stays readable, keeps independent records in place,
//!   and upgrades to version 2 only when a batch needs a commit frame;
//! * a batch frame never spans two segments.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{
    encode_record, segment_header_at, segment_path, SegmentError, SegmentLimits,
    SegmentRecoveryReason, SegmentedJournal, SEGMENT_HEADER_LEN, SEGMENT_MAGIC, SEGMENT_VERSION,
};
use crate::durable::COMMIT_SEQUENCE;
use crate::{
    checksum32, ActorId, FieldId, LogicalClock, OverrideDelta, OverrideValue, PersistentId,
    Transaction, TransactionId, WorldState,
};

/// Failure of a test helper.
#[derive(Debug)]
enum TestError {
    /// The journal rejected the operation.
    Segment(SegmentError),
    /// A raw filesystem operation failed.
    Io(std::io::Error),
    /// An assertion helper could not build its input.
    Unexpected(String),
}

impl fmt::Display for TestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Segment(error) => write!(formatter, "segment: {error}"),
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
        let name = std::format!("prism-batch-{label}-{}-{nanos}-{count}", std::process::id());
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

/// A scratch directory plus the journal base path inside it.
struct Fixture {
    scratch: Scratch,
    base: PathBuf,
}

impl Fixture {
    fn new(label: &str) -> Result<Self, TestError> {
        let scratch = Scratch::new(label)?;
        let base = scratch.join("world.journal");
        Ok(Self { scratch, base })
    }

    fn segment(&self, index: u64) -> PathBuf {
        segment_path(&self.base, index)
    }

    fn open(&self, limits: SegmentLimits) -> Result<SegmentedJournal, TestError> {
        SegmentedJournal::open(&self.base, limits).map_err(TestError::Segment)
    }

    fn directory(&self) -> Result<Vec<(String, Vec<u8>)>, TestError> {
        directory_state(&self.scratch.path)
    }
}

/// Returns generous limits that never roll by themselves.
fn limits() -> SegmentLimits {
    SegmentLimits::new(8, 1 << 20, 8 << 20, 1 << 20).with_rolling(4096, 1 << 20)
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

/// Returns the byte length of `path`.
fn file_len(path: &Path) -> Result<u64, TestError> {
    Ok(fs::metadata(path)?.len())
}

/// Returns every file in `directory` sorted by name, with its bytes.
fn directory_state(directory: &Path) -> Result<Vec<(String, Vec<u8>)>, TestError> {
    let mut files = Vec::new();
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(files),
        Err(error) => return Err(TestError::Io(error)),
    };
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        files.push((name, fs::read(entry.path())?));
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(files)
}

/// One record as stored in a segment image.
struct Span {
    offset: usize,
    sequence: u64,
    member: bool,
    payload_len: usize,
}

/// Parses every record in a segment image, masking the batch-member flag.
fn spans(bytes: &[u8]) -> Result<Vec<Span>, TestError> {
    let mut spans = Vec::new();
    let mut offset = SEGMENT_HEADER_LEN as usize;
    while offset < bytes.len() {
        let header = match bytes.get(offset..offset + 12) {
            Some(header) => header,
            None => return unexpected("record header out of range"),
        };
        let length_word = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let member = length_word & (1 << 31) != 0;
        let payload_len = (length_word & !(1 << 31)) as usize;
        let total_len = 12 + payload_len + 4;
        let sequence = u64::from_le_bytes([
            header[4], header[5], header[6], header[7], header[8], header[9], header[10],
            header[11],
        ]);
        spans.push(Span {
            offset,
            sequence,
            member,
            payload_len,
        });
        offset += total_len;
    }
    Ok(spans)
}

/// Recomputes the CRC of the record at `span` so only the patched field is wrong.
fn reseal_record(bytes: &mut [u8], span: &Span) -> Result<(), TestError> {
    let covered_end = span.offset + 12 + span.payload_len;
    let covered = match bytes.get(span.offset..covered_end) {
        Some(covered) => covered,
        None => return unexpected("record body out of range"),
    };
    let checksum = checksum32(covered);
    let trailer = match bytes.get_mut(covered_end..covered_end + 4) {
        Some(trailer) => trailer,
        None => return unexpected("record trailer out of range"),
    };
    trailer.copy_from_slice(&checksum.to_le_bytes());
    Ok(())
}

/// Overwrites one `u32` field of a commit payload and reseals its record CRC.
fn patch_commit_u32(
    bytes: &mut [u8],
    span: &Span,
    field_offset: usize,
    value: u32,
) -> Result<(), TestError> {
    let start = span.offset + 12 + field_offset;
    let field = match bytes.get_mut(start..start + 4) {
        Some(field) => field,
        None => return unexpected("commit field out of range"),
    };
    field.copy_from_slice(&value.to_le_bytes());
    reseal_record(bytes, span)
}

/// Returns the index of the commit record in `spans`.
fn commit_index(spans: &[Span]) -> Result<usize, TestError> {
    spans
        .iter()
        .rposition(|span| span.sequence == COMMIT_SEQUENCE)
        .ok_or_else(|| TestError::Unexpected(String::from("batch frame has no commit record")))
}

/// Writes a version-1 segment image holding `records` independent records.
fn legacy_segment(
    index: u64,
    start_sequence: u64,
    records: &[Transaction],
) -> Result<Vec<u8>, TestError> {
    let mut header = [0_u8; SEGMENT_HEADER_LEN as usize];
    header[..4].copy_from_slice(&SEGMENT_MAGIC);
    header[4..8].copy_from_slice(&1_u32.to_le_bytes());
    header[8..16].copy_from_slice(&index.to_le_bytes());
    header[16..24].copy_from_slice(&start_sequence.to_le_bytes());
    let checksum = checksum32(
        header
            .get(..28)
            .ok_or_else(|| TestError::Unexpected(String::from("header prefix missing")))?,
    );
    header[28..].copy_from_slice(&checksum.to_le_bytes());
    let mut bytes = Vec::from(&header[..]);
    for record in records {
        bytes.extend_from_slice(&encode_record(record)?);
    }
    Ok(bytes)
}

/// Copies the whole directory to a fresh fixture and returns it.
fn copy_fixture(source: &Fixture, label: &str) -> Result<Fixture, TestError> {
    let target = Fixture::new(label)?;
    for (name, bytes) in directory_state(&source.scratch.path)? {
        fs::write(target.scratch.join(&name), bytes)?;
    }
    Ok(target)
}

#[test]
fn a_batch_is_all_or_nothing_at_every_truncation_point() -> Result<(), TestError> {
    let reference = Fixture::new("batch-ref")?;
    let batch = transactions_from(0, 4)?;
    let image = {
        let mut journal = reference.open(limits())?;
        journal.append_batch(&batch)?;
        fs::read(reference.segment(0))?
    };
    let header = segment_header_at(0, 0, SEGMENT_VERSION);
    if image.get(..SEGMENT_HEADER_LEN as usize) != Some(&header[..]) {
        return unexpected("batch segment must start with a version-2 header");
    }
    let frame = match image.get(SEGMENT_HEADER_LEN as usize..) {
        Some(frame) => frame,
        None => return unexpected("batch segment is shorter than its header"),
    };
    let expected_state = reference_state(&batch);

    for cut in 0..frame.len() {
        let fixture = Fixture::new("batch-cut")?;
        let mut bytes = Vec::from(&header[..]);
        bytes.extend_from_slice(&frame[..cut]);
        fs::write(fixture.segment(0), &bytes)?;

        let journal = fixture.open(limits())?;
        let published = journal.log().len();
        let recovery = journal.recovery();
        assert_eq!(
            published,
            0,
            "cut {cut} of {} must publish no part of the batch",
            frame.len()
        );
        if cut == 0 {
            assert_eq!(recovery, None, "an empty segment needs no repair");
        } else {
            let recovery = match recovery {
                Some(recovery) => recovery,
                None => return unexpected(std::format!("cut {cut} must report a repair")),
            };
            assert_eq!(recovery.segment_index(), 0, "cut {cut}");
            assert_eq!(recovery.truncated_bytes(), cut as u64, "cut {cut}");
            assert!(
                matches!(
                    recovery.reason(),
                    SegmentRecoveryReason::TruncatedRecord | SegmentRecoveryReason::BatchIncomplete
                ),
                "cut {cut} reported {:?}",
                recovery.reason()
            );
            assert_eq!(
                file_len(&fixture.segment(0))?,
                SEGMENT_HEADER_LEN,
                "cut {cut} must truncate the frame away"
            );
        }
        drop(journal);

        // The batch is still appendable in full and then recovers completely.
        let mut journal = fixture.open(limits())?;
        journal.append_batch(&batch)?;
        drop(journal);
        let journal = fixture.open(limits())?;
        assert_eq!(journal.log().len(), batch.len(), "cut {cut}");
        assert_eq!(journal.recovery(), None, "cut {cut}");
        let replay = journal.log().as_slice().to_vec();
        assert_eq!(reference_state(&replay), expected_state, "cut {cut}");
    }
    Ok(())
}

#[test]
fn a_missing_commit_frame_discards_the_whole_member_run() -> Result<(), TestError> {
    let reference = Fixture::new("batch-no-commit")?;
    let batch = transactions_from(0, 4)?;
    let image = {
        let mut journal = reference.open(limits())?;
        journal.append_batch(&batch)?;
        fs::read(reference.segment(0))?
    };
    let spans = spans(&image)?;
    let commit = commit_index(&spans)?;
    let commit_start = match spans.get(commit) {
        Some(span) => span.offset,
        None => return unexpected("commit span missing"),
    };
    let truncated = match image.get(..commit_start) {
        Some(prefix) => Vec::from(prefix),
        None => return unexpected("commit offset out of range"),
    };

    let fixture = Fixture::new("batch-no-commit-open")?;
    fs::write(fixture.segment(0), &truncated)?;
    let journal = fixture.open(limits())?;
    assert_eq!(
        journal.log().len(),
        0,
        "members without a commit are absent"
    );
    let recovery = match journal.recovery() {
        Some(recovery) => recovery,
        None => return unexpected("a member run without a commit must be repaired"),
    };
    assert_eq!(recovery.reason(), SegmentRecoveryReason::BatchIncomplete);
    assert_eq!(
        recovery.truncated_bytes(),
        u64::try_from(commit_start).unwrap_or(u64::MAX) - SEGMENT_HEADER_LEN
    );
    assert_eq!(file_len(&fixture.segment(0))?, SEGMENT_HEADER_LEN);
    Ok(())
}

#[test]
fn a_damaged_commit_frame_falls_back_to_the_previous_frame() -> Result<(), TestError> {
    let source = Fixture::new("batch-damage")?;
    let first = transactions_from(0, 2)?;
    let second = transactions_from(2, 3)?;
    let first_end = {
        let mut journal = source.open(limits())?;
        journal.append_batch(&first)?;
        file_len(&source.segment(0))?
    };
    {
        let mut journal = source.open(limits())?;
        journal.append_batch(&second)?;
    }
    let full_len = file_len(&source.segment(0))?;
    let expected_state = reference_state(&first);

    for case in [
        Damage::RecordChecksum,
        Damage::BatchHash,
        Damage::BatchCount,
        Damage::BatchStart,
    ] {
        let fixture = copy_fixture(&source, "batch-damage-case")?;
        let mut bytes = fs::read(fixture.segment(0))?;
        let spans = spans(&bytes)?;
        let commit = commit_index(&spans)?;
        let span = match spans.get(commit) {
            Some(span) => span,
            None => return unexpected("commit span missing"),
        };
        match case {
            Damage::RecordChecksum => {
                // Corrupt one member payload without resealing its record CRC.
                let member = match spans.get(first.len().saturating_add(1)) {
                    Some(span) => span,
                    None => return unexpected("member span missing"),
                };
                let target = member.offset + 12 + member.payload_len / 2;
                match bytes.get_mut(target) {
                    Some(byte) => *byte ^= 0xff,
                    None => return unexpected("member payload out of range"),
                }
            }
            Damage::BatchHash => patch_commit_u32(&mut bytes, span, 16, 0xdead_beef)?,
            Damage::BatchCount => patch_commit_u32(&mut bytes, span, 4, 9)?,
            Damage::BatchStart => patch_commit_u32(&mut bytes, span, 8, 0)?,
        }
        fs::write(fixture.segment(0), &bytes)?;

        let journal = fixture.open(limits())?;
        assert_eq!(
            journal.log().len(),
            first.len(),
            "{case:?} must keep the previous frame only"
        );
        let recovery = match journal.recovery() {
            Some(recovery) => recovery,
            None => return unexpected(std::format!("{case:?} must report a repair")),
        };
        assert_eq!(recovery.reason(), case.reason(), "{case:?}");
        assert_eq!(recovery.truncated_bytes(), full_len - first_end, "{case:?}");
        assert_eq!(file_len(&fixture.segment(0))?, first_end, "{case:?}");
        assert_eq!(
            reference_state(journal.log().as_slice()),
            expected_state,
            "{case:?}"
        );
        drop(journal);

        // The discarded frame is appendable again, so recovery lost nothing.
        let mut journal = fixture.open(limits())?;
        journal.append_batch(&second)?;
        drop(journal);
        let journal = fixture.open(limits())?;
        assert_eq!(journal.log().len(), first.len() + second.len(), "{case:?}");
        assert_eq!(journal.recovery(), None, "{case:?}");
    }
    Ok(())
}

/// How one commit frame is damaged before recovery.
#[derive(Clone, Copy, Debug)]
enum Damage {
    /// A member payload byte no longer matches its record CRC.
    RecordChecksum,
    /// The commit hash no longer matches the member bytes.
    BatchHash,
    /// The commit count disagrees with the member run.
    BatchCount,
    /// The commit start sequence disagrees with the member run.
    BatchStart,
}

impl Damage {
    /// Returns the recovery reason this damage must produce.
    const fn reason(self) -> SegmentRecoveryReason {
        match self {
            Self::RecordChecksum => SegmentRecoveryReason::ChecksumMismatch,
            Self::BatchHash => SegmentRecoveryReason::BatchChecksumMismatch,
            Self::BatchCount | Self::BatchStart => SegmentRecoveryReason::BatchShapeMismatch,
        }
    }
}

#[test]
fn a_batch_frame_never_spans_two_segments() -> Result<(), TestError> {
    let fixture = Fixture::new("batch-span")?;
    let single = transactions_from(0, 1)?;
    let batch = transactions_from(1, 3)?;
    let rolling = SegmentLimits::new(8, 1 << 20, 8 << 20, 1 << 20).with_rolling(1, 1 << 20);
    {
        let mut journal = fixture.open(rolling)?;
        journal.append(single[0].clone())?;
        journal.append_batch(&batch)?;
        assert_eq!(journal.segments().len(), 2);
        let first = match journal.segments().first() {
            Some(meta) => meta,
            None => return unexpected("first segment missing"),
        };
        let second = match journal.segments().last() {
            Some(meta) => meta,
            None => return unexpected("last segment missing"),
        };
        assert_eq!(first.records(), 1);
        assert_eq!(first.end_sequence(), 1);
        assert_eq!(second.records(), batch.len());
        assert_eq!(second.start_sequence(), 1);
    }
    let second_image = fs::read(fixture.segment(1))?;
    let spans = spans(&second_image)?;
    let members = spans.iter().filter(|span| span.member).count();
    assert_eq!(members, batch.len(), "every member lives in one segment");
    assert_eq!(
        spans.len(),
        batch.len() + 1,
        "the frame is members plus one commit"
    );
    let commit = commit_index(&spans)?;
    assert_eq!(commit, batch.len(), "the commit closes the run immediately");

    let journal = fixture.open(rolling)?;
    assert_eq!(journal.log().len(), 1 + batch.len());
    assert_eq!(journal.recovery(), None);
    let mut all = single.clone();
    all.extend_from_slice(&batch);
    assert_eq!(
        reference_state(journal.log().as_slice()),
        reference_state(&all)
    );
    Ok(())
}

#[test]
fn a_legacy_segment_stays_readable_and_upgrades_only_for_batches() -> Result<(), TestError> {
    let fixture = Fixture::new("batch-legacy")?;
    let legacy = transactions_from(0, 2)?;
    let added = transactions_from(2, 1)?;
    let batch = transactions_from(3, 2)?;
    fs::write(fixture.segment(0), legacy_segment(0, 0, &legacy)?)?;

    let after_append = {
        let mut journal = fixture.open(limits())?;
        assert_eq!(journal.log().len(), legacy.len());
        assert_eq!(journal.recovery(), None);
        let meta = match journal.segments().first() {
            Some(meta) => meta,
            None => return unexpected("legacy segment missing"),
        };
        assert_eq!(meta.version(), 1, "the version-1 header is preserved");
        let before = file_len(&fixture.segment(0))?;
        journal.append(added[0].clone())?;
        assert_eq!(
            journal.segments().len(),
            1,
            "a single append stays in the version-1 segment"
        );
        let record_bytes = {
            let record = encode_record(&added[0])?;
            record.len() as u64
        };
        assert_eq!(file_len(&fixture.segment(0))?, before + record_bytes);
        drop(journal);
        file_len(&fixture.segment(0))?
    };

    let mut journal = fixture.open(limits())?;
    assert_eq!(journal.log().len(), legacy.len() + added.len());
    assert_eq!(file_len(&fixture.segment(0))?, after_append);
    journal.append_batch(&batch)?;
    assert_eq!(journal.segments().len(), 2, "a batch rolls off version 1");
    let upgraded = match journal.segments().last() {
        Some(meta) => meta,
        None => return unexpected("upgraded segment missing"),
    };
    assert_eq!(upgraded.version(), 2);
    assert_eq!(upgraded.records(), batch.len());
    drop(journal);

    let journal = fixture.open(limits())?;
    assert_eq!(
        journal.log().len(),
        legacy.len() + added.len() + batch.len()
    );
    assert_eq!(journal.recovery(), None);
    let mut all = legacy.clone();
    all.extend_from_slice(&added);
    all.extend_from_slice(&batch);
    assert_eq!(
        reference_state(journal.log().as_slice()),
        reference_state(&all)
    );
    Ok(())
}

#[test]
fn batch_budgets_are_inclusive_and_reject_without_writing() -> Result<(), TestError> {
    // Measure one frame in the layout the budget cases use: a batch that lands
    // in segment zero, which is the segment the budget assertions read.
    let probe = Fixture::new("batch-budget-probe")?;
    let frame_len = {
        let mut journal = probe.open(limits())?;
        journal.append_batch(&transactions_from(0, 3)?)?;
        file_len(&probe.segment(0))?.saturating_sub(SEGMENT_HEADER_LEN)
    };
    let total_len = SEGMENT_HEADER_LEN.saturating_add(frame_len);

    // Record count: exactly three members are accepted, two are not.
    let accepted = Fixture::new("batch-budget-records-ok")?;
    {
        let mut journal = accepted.open(limits().with_batch_limits(3, 1 << 20))?;
        journal.append_batch(&transactions_from(0, 3)?)?;
    }
    assert_eq!(
        file_len(&accepted.segment(0))?,
        SEGMENT_HEADER_LEN + frame_len
    );
    let rejected = Fixture::new("batch-budget-records-no")?;
    let mut journal = rejected.open(limits().with_batch_limits(2, 1 << 20))?;
    let before = rejected.directory()?;
    let error = match journal.append_batch(&transactions_from(0, 3)?) {
        Ok(()) => return unexpected("a batch over the record budget must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        SegmentError::BatchRecordsExceeded {
            transactions: 3,
            max: 2
        }
    ));
    assert_eq!(
        rejected.directory()?,
        before,
        "a rejected batch writes nothing"
    );
    journal.append(transactions_from(0, 1)?[0].clone())?;
    assert_eq!(journal.log().len(), 1, "the handle stays usable");
    drop(journal);

    // Frame bytes: the measured frame is accepted, one byte less is not.
    let accepted = Fixture::new("batch-budget-bytes-ok")?;
    {
        let mut journal = accepted.open(limits().with_batch_limits(4096, frame_len))?;
        journal.append_batch(&transactions_from(0, 3)?)?;
    }
    let rejected = Fixture::new("batch-budget-bytes-no")?;
    let mut journal = rejected.open(limits().with_batch_limits(4096, frame_len - 1))?;
    let before = rejected.directory()?;
    let error = match journal.append_batch(&transactions_from(0, 3)?) {
        Ok(()) => return unexpected("a batch over the byte budget must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        SegmentError::BatchBytesExceeded { bytes, max }
            if bytes == frame_len && max == frame_len - 1
    ));
    assert_eq!(
        rejected.directory()?,
        before,
        "a rejected batch writes nothing"
    );
    drop(journal);

    // One segment must hold the whole frame: exactly fits, then one byte less.
    let exact = SEGMENT_HEADER_LEN + frame_len;
    let accepted = Fixture::new("batch-budget-segment-ok")?;
    {
        let fit = SegmentLimits::new(8, exact, 8 << 20, 1 << 20).with_rolling(4096, exact);
        let mut journal = accepted.open(fit)?;
        journal.append_batch(&transactions_from(0, 3)?)?;
    }
    let rejected = Fixture::new("batch-budget-segment-no")?;
    let tight = SegmentLimits::new(8, exact - 1, 8 << 20, 1 << 20).with_rolling(4096, exact);
    let mut journal = rejected.open(tight)?;
    let before = rejected.directory()?;
    let error = match journal.append_batch(&transactions_from(0, 3)?) {
        Ok(()) => return unexpected("a frame larger than a segment must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        SegmentError::BatchExceedsSegment { batch_bytes, max }
            if batch_bytes == frame_len && max == exact - 1
    ));
    assert_eq!(
        rejected.directory()?,
        before,
        "a rejected batch writes nothing"
    );
    drop(journal);

    // Segment count: a batch that must roll is rejected when no slot is free.
    let rejected = Fixture::new("batch-budget-segments-no")?;
    let mut journal =
        rejected.open(SegmentLimits::new(1, 1 << 20, 8 << 20, 1 << 20).with_rolling(1, 1 << 20))?;
    journal.append(transactions_from(0, 1)?[0].clone())?;
    let before = rejected.directory()?;
    let error = match journal.append_batch(&transactions_from(1, 2)?) {
        Ok(()) => return unexpected("a roll past the segment budget must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        SegmentError::SegmentCountExceeded {
            segments: 2,
            max: 1
        }
    ));
    assert_eq!(
        rejected.directory()?,
        before,
        "a rejected batch writes nothing"
    );
    drop(journal);

    // Replay bound: the batch may not push the tail past the replay budget.
    // Replay records: three members fit, two do not.
    let accepted = Fixture::new("batch-budget-replay-ok")?;
    {
        let mut journal = accepted
            .open(SegmentLimits::new(8, 1 << 20, 8 << 20, 3).with_rolling(4096, 1 << 20))?;
        journal.append_batch(&transactions_from(0, 3)?)?;
    }
    assert_eq!(file_len(&accepted.segment(0))?, total_len);
    let rejected = Fixture::new("batch-budget-replay-no")?;
    let mut journal =
        rejected.open(SegmentLimits::new(8, 1 << 20, 8 << 20, 2).with_rolling(4096, 1 << 20))?;
    let before = rejected.directory()?;
    let error = match journal.append_batch(&transactions_from(0, 3)?) {
        Ok(()) => return unexpected("a batch over the replay budget must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        SegmentError::ReplayBudgetExceeded { records: 3, max: 2 }
    ));
    assert_eq!(
        rejected.directory()?,
        before,
        "a rejected batch writes nothing"
    );
    drop(journal);

    // Total bytes: exactly the measured footprint, then one byte less.
    let accepted = Fixture::new("batch-budget-total-ok")?;
    {
        let limits = SegmentLimits::new(8, 1 << 20, total_len, 1 << 20).with_rolling(4096, 1 << 20);
        let mut journal = accepted.open(limits)?;
        journal.append_batch(&transactions_from(0, 3)?)?;
    }
    assert_eq!(file_len(&accepted.segment(0))?, total_len);
    let rejected = Fixture::new("batch-budget-total-no")?;
    let limits = SegmentLimits::new(8, 1 << 20, total_len - 1, 1 << 20).with_rolling(4096, 1 << 20);
    let mut journal = rejected.open(limits)?;
    let before = rejected.directory()?;
    let error = match journal.append_batch(&transactions_from(0, 3)?) {
        Ok(()) => return unexpected("a batch over the total budget must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        SegmentError::TotalBytesExceeded { bytes, max }
            if bytes == total_len && max == total_len - 1
    ));
    assert_eq!(
        rejected.directory()?,
        before,
        "a rejected batch writes nothing"
    );
    Ok(())
}

#[test]
fn an_empty_batch_writes_nothing() -> Result<(), TestError> {
    let fixture = Fixture::new("batch-empty")?;
    let mut journal = fixture.open(limits())?;
    let before = fixture.directory()?;
    journal.append_batch(&[])?;
    assert_eq!(fixture.directory()?, before);
    assert_eq!(journal.log().len(), 0);
    assert_eq!(journal.cursor(), 0);
    Ok(())
}
