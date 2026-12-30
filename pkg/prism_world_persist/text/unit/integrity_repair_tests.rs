//! Read-only integrity scan and conservative repair tests.
//!
//! Every test drives the real filesystem: it builds a world through
//! [`SegmentedWorld`], damages the committed artifacts at a precise byte, and
//! then asserts what the scanner reports and what a repair does about it. The
//! invariants they pin down are:
//!
//! * a clean directory reports no issue and no repair item;
//! * a record that never reached a commit frame is dropped, and the surviving
//!   record count is exact;
//! * a missing commit record is rebuilt only when promotion is provably safe,
//!   while a commit record naming an absent generation is refused out loud
//!   rather than reported as an empty world;
//! * a segment gap or overlap is a human decision, never an automatic fix;
//! * an orphan temporary file is removed and the directory turns clean;
//! * a repair that fails midway leaves the directory byte-identical;
//! * lost sequences are named with concrete numbers;
//! * each of the four budgets rejects a scan or repair one unit under;
//! * the same directory scans field-identical twice, and repair is idempotent.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::repair::test_support;
use crate::{
    checksum32, plan_repair, ActorId, FieldId, IntegrityBudget, IntegrityError, IntegrityScanner,
    IssueClass, LogVerdict, LogicalClock, ManifestStatus, OverrideDelta, OverrideValue,
    PersistentId, RecoverySource, RepairAction, RepairError, SegmentError, SegmentLimits,
    SegmentedWorld, Transaction, TransactionId, SEGMENT_HEADER_LEN,
};

/// Segment header offset of the CRC-32 that covers the first 28 header bytes.
const HEADER_CRC: usize = 28;

/// Bytes that claim a 64-byte payload while holding only four, i.e. a record
/// cut short of its header.
const TORN_TAIL: [u8; 8] = [0x40, 0, 0, 0, 9, 0, 0, 0];

/// Failure of a test helper.
#[derive(Debug)]
enum TestError {
    /// The journal rejected the operation.
    Segment(SegmentError),
    /// The read-only scan rejected the operation.
    Integrity(IntegrityError),
    /// The repair pipeline rejected the operation.
    Repair(RepairError),
    /// A raw filesystem operation failed.
    Io(std::io::Error),
    /// An assertion helper could not build its input.
    Unexpected(String),
}

impl std::fmt::Display for TestError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Segment(error) => write!(formatter, "segment: {error}"),
            Self::Integrity(error) => write!(formatter, "integrity: {error}"),
            Self::Repair(error) => write!(formatter, "repair: {error}"),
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

impl From<IntegrityError> for TestError {
    fn from(error: IntegrityError) -> Self {
        Self::Integrity(error)
    }
}

impl From<RepairError> for TestError {
    fn from(error: RepairError) -> Self {
        Self::Repair(error)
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
            "prism-integrity-{label}-{}-{nanos}-{count}",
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

/// Returns the checkpoint base path inside `scratch`.
fn checkpoints(scratch: &Scratch) -> PathBuf {
    scratch.join("world.ckpt")
}

/// Returns the journal base path inside `scratch`.
fn journal(scratch: &Scratch) -> PathBuf {
    scratch.join("world.journal")
}

/// Returns the path of one journal segment inside `scratch`.
fn segment_file(scratch: &Scratch, index: u64) -> PathBuf {
    scratch.join(&std::format!("world.journal.j{index}"))
}

/// Returns a scanner aimed at `scratch`.
fn scanner(scratch: &Scratch) -> IntegrityScanner {
    IntegrityScanner::new(checkpoints(scratch)).with_journal_base(journal(scratch))
}

/// Returns limits that keep every record in one segment.
fn plain_limits() -> SegmentLimits {
    SegmentLimits::new(8, 1 << 20, 8 << 20, 1 << 20)
}

/// Returns limits that roll every `per_segment` records.
fn rolling_limits(per_segment: usize) -> SegmentLimits {
    plain_limits().with_rolling(per_segment, 1 << 20)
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

/// Appends `records` transactions through a fresh segmented world.
fn seed(scratch: &Scratch, records: u64, limits: SegmentLimits) -> Result<(), TestError> {
    let mut world = SegmentedWorld::open(checkpoints(scratch), journal(scratch), limits)?;
    for transaction in batch(records)? {
        world.append(transaction)?;
    }
    Ok(())
}

/// Appends `records` transactions and commits them as a checkpoint generation.
fn seed_checkpointed(
    scratch: &Scratch,
    records: u64,
    limits: SegmentLimits,
) -> Result<u64, TestError> {
    let mut world = SegmentedWorld::open(checkpoints(scratch), journal(scratch), limits)?;
    for transaction in batch(records)? {
        world.append(transaction)?;
    }
    Ok(world.checkpoint()?)
}

/// Appends raw bytes to one file.
fn append_bytes(path: &Path, extra: &[u8]) -> Result<(), TestError> {
    let mut bytes = fs::read(path)?;
    bytes.extend_from_slice(extra);
    fs::write(path, bytes)?;
    Ok(())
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

#[test]
fn clean_directory_reports_no_issues_and_no_repair_item() -> Result<(), TestError> {
    let scratch = Scratch::new("clean")?;
    seed_checkpointed(&scratch, 3, plain_limits())?;

    let report = scanner(&scratch).scan()?;
    assert!(
        report.is_clean(),
        "a clean directory reported {:?}",
        report.diagnostics()
    );
    assert!(report.diagnostics().is_empty());
    assert!(report.losses().is_empty());
    assert_eq!(report.lost_sequences(), 0);
    assert_eq!(report.journal_start(), 0);
    assert_eq!(report.journal_end(), 3);
    assert_eq!(report.latest_recoverable().sequence(), 3);
    assert_eq!(
        report.latest_recoverable().source(),
        RecoverySource::Checkpoint
    );
    assert_eq!(report.generations().len(), 1);
    assert_eq!(report.segments().len(), 1);
    assert_eq!(report.candidates().len(), 1);
    match report.manifest() {
        ManifestStatus::Valid(record) => {
            assert_eq!(record.generation(), 1);
            assert_eq!(record.sequence(), 3);
        }
        other => return unexpected(std::format!("manifest was {other:?}")),
    }

    let plan = plan_repair(&scanner(&scratch))?;
    assert!(plan.is_clean());
    assert_eq!(plan.operation_count(), 0);
    assert_eq!(plan.items().len(), 0);
    let receipt = plan.apply()?;
    assert!(receipt.applied().is_empty());
    assert_eq!(receipt.before(), receipt.after());
    assert_eq!(receipt.lost_sequences(), 0);
    Ok(())
}

#[test]
fn torn_tail_is_dropped_and_every_committed_record_survives() -> Result<(), TestError> {
    let scratch = Scratch::new("torn")?;
    seed(&scratch, 4, plain_limits())?;
    let segment = segment_file(&scratch, 0);
    let valid = fs::read(&segment)?.len() as u64;
    append_bytes(&segment, &TORN_TAIL)?;

    let report = scanner(&scratch).scan()?;
    assert!(!report.is_clean());
    assert_eq!(report.journal_end(), 4);
    assert_eq!(report.issues(IssueClass::Safe).count(), 1);
    assert!(report.losses().is_empty());
    let torn: Vec<&crate::LogSegmentStatus> = report
        .segments()
        .iter()
        .filter(|status| matches!(status.verdict(), LogVerdict::TornTail { .. }))
        .collect();
    assert_eq!(torn.len(), 1);
    assert!(matches!(
        torn[0].verdict(),
        LogVerdict::TornTail { offset, bytes } if offset == valid && bytes == 8
    ));

    let plan = plan_repair(&scanner(&scratch))?;
    assert_eq!(plan.operation_count(), 1);
    assert_eq!(plan.blockers().count(), 0);
    assert_eq!(plan.refusals().count(), 0);
    assert!(matches!(
        plan.items()[0].action(),
        Some(RepairAction::TruncateSegment { index, offset }) if *index == 0 && *offset == valid
    ));
    let receipt = plan.apply()?;
    assert_eq!(receipt.applied().len(), 1);

    let after = scanner(&scratch).scan()?;
    assert!(after.is_clean(), "repair left {:?}", after.diagnostics());
    assert_eq!(after.journal_end(), 4);
    assert_eq!(after.segments()[0].records(), 4);
    assert_eq!(fs::read(&segment)?.len() as u64, valid);
    Ok(())
}

#[test]
fn missing_manifest_promotes_the_newest_usable_generation() -> Result<(), TestError> {
    let scratch = Scratch::new("missing-manifest")?;
    assert_eq!(seed_checkpointed(&scratch, 4, plain_limits())?, 1);
    fs::remove_file(scratch.join("world.ckpt.manifest"))?;

    let report = scanner(&scratch).scan()?;
    assert!(matches!(report.manifest(), ManifestStatus::Missing));
    assert_eq!(report.issues(IssueClass::Safe).count(), 1);
    assert_eq!(report.generations().len(), 1);

    let plan = plan_repair(&scanner(&scratch))?;
    assert_eq!(plan.operation_count(), 1);
    assert!(matches!(
        plan.items()[0].action(),
        Some(RepairAction::WriteManifest { record })
            if record.generation() == 1 && record.sequence() == 4
    ));
    let receipt = plan.apply()?;
    assert_eq!(receipt.applied().len(), 1);
    assert_eq!(receipt.after().sequence(), 4);

    let after = scanner(&scratch).scan()?;
    assert!(after.is_clean(), "promotion left {:?}", after.diagnostics());
    match after.manifest() {
        ManifestStatus::Valid(record) => {
            assert_eq!(record.generation(), 1);
            assert_eq!(record.sequence(), 4);
        }
        other => return unexpected(std::format!("manifest was {other:?}")),
    }
    Ok(())
}

#[test]
fn manifest_naming_an_absent_generation_is_refused_not_silent() -> Result<(), TestError> {
    let scratch = Scratch::new("absent-generation")?;
    seed_checkpointed(&scratch, 4, plain_limits())?;
    fs::remove_file(scratch.join("world.ckpt.g1"))?;

    let report = scanner(&scratch).scan()?;
    assert_eq!(report.generations().len(), 0);
    assert!(matches!(report.manifest(), ManifestStatus::Valid(_)));
    assert_eq!(report.issues(IssueClass::Refused).count(), 1);
    assert!(matches!(
        report.diagnostics()[0].kind(),
        crate::DiagnosticKind::ManifestNamesMissingGeneration {
            generation: 1,
            repairable_to: None
        }
    ));
    // The world is not reported as empty: the journal tail is still reachable.
    assert_eq!(
        report.latest_recoverable().source(),
        RecoverySource::JournalTail
    );
    assert_eq!(report.latest_recoverable().sequence(), 4);
    assert_eq!(report.latest_recoverable().generation(), None);

    let plan = plan_repair(&scanner(&scratch))?;
    assert_eq!(plan.operation_count(), 0);
    assert_eq!(plan.refusals().count(), 1);
    assert_eq!(plan.blockers().count(), 0);
    let receipt = plan.apply()?;
    assert!(receipt.applied().is_empty());
    assert_eq!(receipt.lost_sequences(), 0);

    // The engine refuses the same directory, so nothing is silently emptied.
    assert!(
        SegmentedWorld::open(checkpoints(&scratch), journal(&scratch), plain_limits()).is_err()
    );
    Ok(())
}

#[test]
fn segment_gap_and_overlap_need_a_human() -> Result<(), TestError> {
    let overlap = Scratch::new("overlap")?;
    seed(&overlap, 6, rolling_limits(2))?;
    assert_eq!(scanner(&overlap).scan()?.segments().len(), 3);
    rewrite_start_sequence(&segment_file(&overlap, 1), 1)?;

    let report = scanner(&overlap).scan()?;
    assert!(!report.is_clean());
    // The rewritten header also leaves the records inside it inconsistent, so
    // the file is corrupt as well as overlapping: three honest complaints.
    assert_eq!(
        report.issues(IssueClass::NeedsHuman).count(),
        3,
        "{:?}",
        report.diagnostics()
    );
    assert!(report.diagnostics().iter().any(|diagnostic| matches!(
        diagnostic.kind(),
        crate::DiagnosticKind::SegmentOverlap { .. }
    )));
    let plan = plan_repair(&scanner(&overlap))?;
    assert_eq!(plan.operation_count(), 0);
    assert!(plan.needs_human());
    assert_eq!(plan.blockers().count(), 3);
    let receipt = plan.apply()?;
    assert!(receipt.applied().is_empty());
    assert!(!scanner(&overlap).scan()?.is_clean());

    let gap = Scratch::new("gap")?;
    seed(&gap, 6, rolling_limits(2))?;
    fs::remove_file(segment_file(&gap, 1))?;

    let report = scanner(&gap).scan()?;
    assert!(!report.is_clean());
    // The missing file is both an index hole and a sequence hole.
    assert_eq!(
        report.issues(IssueClass::NeedsHuman).count(),
        2,
        "{:?}",
        report.diagnostics()
    );
    assert!(report.diagnostics().iter().any(|diagnostic| matches!(
        diagnostic.kind(),
        crate::DiagnosticKind::SegmentIndexGap {
            expected: 1,
            actual: 2
        }
    )));
    let plan = plan_repair(&scanner(&gap))?;
    assert_eq!(plan.operation_count(), 0);
    assert!(plan.needs_human());
    Ok(())
}

#[test]
fn orphan_temporary_file_is_safe_to_clean() -> Result<(), TestError> {
    let scratch = Scratch::new("temporary")?;
    seed_checkpointed(&scratch, 2, plain_limits())?;
    let orphan = scratch.join(".world.ckpt.manifest.tmp-4242-7");
    fs::write(&orphan, b"half written manifest")?;

    let report = scanner(&scratch).scan()?;
    assert_eq!(report.temporaries().len(), 1);
    assert_eq!(
        report.temporaries()[0].name(),
        ".world.ckpt.manifest.tmp-4242-7"
    );
    assert_eq!(report.issues(IssueClass::Safe).count(), 1);
    assert_eq!(report.issues(IssueClass::NeedsHuman).count(), 0);

    let plan = plan_repair(&scanner(&scratch))?;
    assert_eq!(plan.operation_count(), 1);
    assert!(matches!(
        plan.items()[0].action(),
        Some(RepairAction::RemoveTemporary { .. })
    ));
    plan.apply()?;
    assert!(!orphan.exists());
    assert!(scanner(&scratch).scan()?.is_clean());
    Ok(())
}

#[test]
fn failed_repair_leaves_the_directory_byte_identical() -> Result<(), TestError> {
    let scratch = Scratch::new("atomic")?;
    seed(&scratch, 3, plain_limits())?;
    let segment = segment_file(&scratch, 0);
    append_bytes(&segment, &TORN_TAIL)?;
    fs::write(scratch.join(".world.journal.j0.tmp-99-1"), b"junk")?;

    let before = directory_state(&scratch.path)?;
    let plan = plan_repair(&scanner(&scratch))?;
    assert_eq!(plan.operation_count(), 2);

    // Let the truncation through and fail the removal behind it.
    test_support::arm(1);
    let outcome = plan.apply();
    test_support::disarm();
    match outcome {
        Err(RepairError::Io { .. }) => {}
        other => return unexpected(std::format!("expected an injected failure, got {other:?}")),
    }
    assert_eq!(directory_state(&scratch.path)?, before);
    // Both safe items are still there: the rollback undid nothing else.
    assert_eq!(
        scanner(&scratch).scan()?.issues(IssueClass::Safe).count(),
        2
    );
    Ok(())
}

#[test]
fn truncated_journal_reports_the_lost_sequence_range() -> Result<(), TestError> {
    let scratch = Scratch::new("loss")?;
    seed_checkpointed(&scratch, 6, plain_limits())?;
    let segment = segment_file(&scratch, 0);
    let mut bytes = fs::read(&segment)?;
    let starts = record_starts(&bytes)?;
    let cut = match starts.get(2) {
        Some(offset) => *offset,
        None => return unexpected("segment holds fewer than two records"),
    };
    bytes.truncate(cut);
    fs::write(&segment, &bytes)?;

    let report = scanner(&scratch).scan()?;
    assert_eq!(report.journal_end(), 2);
    assert_eq!(report.losses().len(), 1);
    assert_eq!(report.losses()[0].start(), 2);
    assert_eq!(report.losses()[0].end(), 6);
    assert_eq!(report.losses()[0].sequences(), 4);
    assert_eq!(report.lost_sequences(), 4);
    assert!(matches!(
        report.diagnostics()[0].kind(),
        crate::DiagnosticKind::ManifestAheadOfJournal {
            covered: 6,
            journal_end: 2
        }
    ));
    assert_eq!(
        report.latest_recoverable().source(),
        RecoverySource::JournalTail
    );
    assert_eq!(report.latest_recoverable().sequence(), 2);

    let plan = plan_repair(&scanner(&scratch))?;
    assert_eq!(plan.operation_count(), 0);
    assert_eq!(plan.blockers().count(), 0);
    assert_eq!(plan.refusals().count(), 1);
    assert_eq!(plan.lost_sequences(), 4);
    let receipt = plan.apply()?;
    // Repair never dresses the loss up as a recovery.
    assert_eq!(receipt.lost_sequences(), 4);
    assert_eq!(receipt.before().sequence(), 2);
    assert_eq!(receipt.after().sequence(), 2);
    Ok(())
}

#[test]
fn each_budget_rejects_one_unit_under() -> Result<(), TestError> {
    let scratch = Scratch::new("budget")?;
    seed_checkpointed(&scratch, 3, plain_limits())?;
    let usage = scanner(&scratch).scan()?.usage();
    assert!(usage.files() > 0);
    assert!(usage.bytes() > 0);
    assert!(usage.work() > 0);

    let files = IntegrityBudget::default_limits().with_max_files(usage.files() - 1);
    match scanner(&scratch).with_budget(files).scan() {
        Err(IntegrityError::Budget {
            kind: crate::BudgetKind::Files,
            ..
        }) => {}
        other => return unexpected(std::format!("files budget: {other:?}")),
    }

    let bytes = IntegrityBudget::default_limits().with_max_bytes(usage.bytes() - 1);
    match scanner(&scratch).with_budget(bytes).scan() {
        Err(IntegrityError::Budget {
            kind: crate::BudgetKind::Bytes,
            ..
        }) => {}
        other => return unexpected(std::format!("bytes budget: {other:?}")),
    }

    let work = IntegrityBudget::default_limits().with_max_work(usage.work() - 1);
    match scanner(&scratch).with_budget(work).scan() {
        Err(IntegrityError::Budget {
            kind: crate::BudgetKind::Work,
            ..
        }) => {}
        other => return unexpected(std::format!("work budget: {other:?}")),
    }

    let segment = segment_file(&scratch, 0);
    let valid = fs::read(&segment)?.len() as u64;
    append_bytes(&segment, &TORN_TAIL)?;
    let ops = IntegrityBudget::default_limits().with_max_repair_ops(0);
    let plan = plan_repair(&scanner(&scratch).with_budget(ops))?;
    assert_eq!(plan.operation_count(), 1);
    match plan.apply() {
        Err(RepairError::Budget {
            kind: crate::BudgetKind::RepairOps,
            observed: 1,
            max: 0,
        }) => {}
        other => return unexpected(std::format!("repair ops budget: {other:?}")),
    }
    // A refused plan changed nothing.
    assert_eq!(
        fs::read(&segment)?.len() as u64,
        valid + TORN_TAIL.len() as u64
    );
    Ok(())
}

#[test]
fn scans_are_deterministic_and_repair_is_idempotent() -> Result<(), TestError> {
    let scratch = Scratch::new("idempotent")?;
    seed(&scratch, 4, plain_limits())?;
    append_bytes(&segment_file(&scratch, 0), &TORN_TAIL)?;

    let first = scanner(&scratch).scan()?;
    let second = scanner(&scratch).scan()?;
    assert_eq!(std::format!("{first:?}"), std::format!("{second:?}"));
    assert_eq!(first.fingerprint(), second.fingerprint());

    let plan_a = plan_repair(&scanner(&scratch))?;
    let plan_b = plan_repair(&scanner(&scratch))?;
    assert_eq!(plan_a.fingerprint(), plan_b.fingerprint());
    assert_eq!(plan_a.operation_count(), plan_b.operation_count());
    assert_eq!(
        std::format!("{:?}", plan_a.items()),
        std::format!("{:?}", plan_b.items())
    );

    plan_a.apply()?;
    let cleaned = scanner(&scratch).scan()?;
    assert!(
        cleaned.is_clean(),
        "repair left {:?}",
        cleaned.diagnostics()
    );
    assert_eq!(cleaned.journal_end(), 4);

    let replanned = plan_repair(&scanner(&scratch))?;
    assert!(replanned.is_clean());
    assert_eq!(replanned.operation_count(), 0);
    let receipt = replanned.apply()?;
    assert!(receipt.applied().is_empty());

    let third = scanner(&scratch).scan()?;
    assert_eq!(std::format!("{cleaned:?}"), std::format!("{third:?}"));
    assert_eq!(cleaned.fingerprint(), third.fingerprint());
    Ok(())
}
