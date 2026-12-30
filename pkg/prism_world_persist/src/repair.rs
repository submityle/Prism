//! Conservative, atomic repair of one persisted world.
//!
//! [`plan_repair`] scans a directory with [`IntegrityScanner`] and turns every
//! diagnostic into a [`RepairItem`]. Each item states its [`IssueClass`] and a
//! human-readable reason, so a plan separates what can be fixed from what
//! needs a decision and from what must not be touched:
//!
//! * [`IssueClass::Safe`] items carry an action and restoring them never
//!   discards a recoverable sequence.
//! * [`IssueClass::NeedsHuman`] items carry no action: the tool cannot know
//!   which of the surviving bytes are the ones the operator wants.
//! * [`IssueClass::Refused`] items carry no action: the only repair would make
//!   lost data look present.
//!
//! [`RepairPlan::apply`] is all or nothing. It re-scans first and refuses to
//! act when the directory changed since planning, captures the exact bytes of
//! every file it is about to touch, applies the actions, and on any failure
//! writes the captured bytes back. A repair that would leave a safe issue
//! behind, or that would increase the reported loss, is rolled back too.
//!
//! Applying a plan never invents sequences: the receipt reports the recovery
//! point before and after, and [`RepairPlan::losses`] keeps naming every
//! sequence range the directory cannot recover.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::checkpoint::{
    encode_manifest, generation_path, manifest_path, write_atomic, ManifestFields,
};
use crate::integrity::{
    ArtifactRef, ArtifactRole, BudgetKind, BudgetUsage, Diagnostic, DiagnosticKind, IntegrityError,
    IntegrityReport, IntegrityScanner, IssueClass, LogVerdict, ManifestRecord, RecoveryPoint,
    SequenceLoss,
};
use crate::journal_segments::segment_path;

#[cfg(test)]
#[path = "../text/unit/repair_test_support.rs"]
pub(crate) mod test_support;

/// One file mutation a repair performs.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum RepairAction {
    /// Rewrite `<base>.manifest` so it commits one generation.
    WriteManifest {
        /// Commit record to write.
        record: ManifestRecord,
    },
    /// Drop the partial tail of one journal segment.
    TruncateSegment {
        /// Segment index.
        index: u64,
        /// Offset just past the last committed record.
        offset: u64,
    },
    /// Drop the partial tail of the single-file journal.
    TruncateJournal {
        /// Offset just past the last committed record.
        offset: u64,
    },
    /// Delete one journal segment the checkpoint already covers.
    RemoveSegment {
        /// Segment index.
        index: u64,
    },
    /// Delete one generation the plan's promotion supersedes.
    RemoveGeneration {
        /// Generation number.
        generation: u64,
    },
    /// Delete one leftover temporary file.
    RemoveTemporary {
        /// File name, without its directory.
        name: String,
        /// Base path the temporary file belongs to.
        role: ArtifactRole,
    },
}

impl RepairAction {
    /// Returns a stable name for the operation.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::WriteManifest { .. } => "write_manifest",
            Self::TruncateSegment { .. } => "truncate_segment",
            Self::TruncateJournal { .. } => "truncate_journal",
            Self::RemoveSegment { .. } => "remove_segment",
            Self::RemoveGeneration { .. } => "remove_generation",
            Self::RemoveTemporary { .. } => "remove_temporary",
        }
    }

    /// Returns the artifact the operation touches.
    pub fn artifact(&self) -> ArtifactRef {
        match self {
            Self::WriteManifest { .. } => ArtifactRef::Manifest,
            Self::TruncateSegment { index, .. } | Self::RemoveSegment { index } => {
                ArtifactRef::Segment { index: *index }
            }
            Self::TruncateJournal { .. } => ArtifactRef::Journal,
            Self::RemoveGeneration { generation } => ArtifactRef::Generation {
                generation: *generation,
            },
            Self::RemoveTemporary { name, role } => ArtifactRef::Temporary {
                name: name.clone(),
                role: *role,
            },
        }
    }
}

impl fmt::Display for RepairAction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.as_str(), self.artifact())
    }
}

/// One diagnostic with the decision the plan made about it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RepairItem {
    diagnostic: Diagnostic,
    action: Option<RepairAction>,
    reason: &'static str,
}

impl RepairItem {
    /// Builds an item from a diagnostic, its action, and the decision reason.
    pub const fn new(
        diagnostic: Diagnostic,
        action: Option<RepairAction>,
        reason: &'static str,
    ) -> Self {
        Self {
            diagnostic,
            action,
            reason,
        }
    }

    /// Returns the diagnostic the item answers.
    pub const fn diagnostic(&self) -> &Diagnostic {
        &self.diagnostic
    }

    /// Returns how the item is classified.
    pub const fn class(&self) -> IssueClass {
        self.diagnostic.class()
    }

    /// Returns the operation a repair would perform, when there is one.
    pub const fn action(&self) -> Option<&RepairAction> {
        self.action.as_ref()
    }

    /// Returns why the plan decided this way.
    pub const fn reason(&self) -> &'static str {
        self.reason
    }

    /// Returns whether the item is executable.
    pub const fn is_executable(&self) -> bool {
        self.action.is_some()
    }
}

impl fmt::Display for RepairItem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.action {
            Some(action) => write!(
                formatter,
                "{} -> {} ({})",
                self.diagnostic.artifact(),
                action.as_str(),
                self.reason
            ),
            None => write!(
                formatter,
                "{} ({}, {})",
                self.diagnostic.artifact(),
                self.class().as_str(),
                self.reason
            ),
        }
    }
}

/// A plan that says what a repair would and would not do.
#[derive(Clone, Debug)]
pub struct RepairPlan {
    scanner: IntegrityScanner,
    report: IntegrityReport,
    items: Vec<RepairItem>,
    losses: Vec<SequenceLoss>,
}

impl RepairPlan {
    /// Returns the report the plan was built from.
    pub const fn report(&self) -> &IntegrityReport {
        &self.report
    }

    /// Returns every item, in the report's diagnostic order.
    pub fn items(&self) -> &[RepairItem] {
        &self.items
    }

    /// Returns the sequence ranges the directory cannot recover.
    ///
    /// These are the same ranges the report names. A repair never shrinks this
    /// list by pretending: it only shrinks when the recovered data actually
    /// grows.
    pub fn losses(&self) -> &[SequenceLoss] {
        &self.losses
    }

    /// Returns how many sequences the directory cannot recover.
    pub fn lost_sequences(&self) -> u64 {
        self.losses.iter().map(|loss| loss.sequences()).sum()
    }

    /// Returns the items the plan will apply.
    pub fn executable(&self) -> impl Iterator<Item = &RepairItem> + '_ {
        self.items.iter().filter(|item| item.is_executable())
    }

    /// Returns the items that need a human decision.
    pub fn blockers(&self) -> impl Iterator<Item = &RepairItem> + '_ {
        self.items
            .iter()
            .filter(|item| item.class() == IssueClass::NeedsHuman)
    }

    /// Returns the items the plan refuses to repair.
    pub fn refusals(&self) -> impl Iterator<Item = &RepairItem> + '_ {
        self.items
            .iter()
            .filter(|item| item.class() == IssueClass::Refused)
    }

    /// Returns how many mutations the plan would perform.
    pub fn operation_count(&self) -> usize {
        self.executable().count()
    }

    /// Returns whether there is nothing left to repair.
    pub fn is_clean(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns whether the plan leaves issues for a human.
    pub fn needs_human(&self) -> bool {
        self.blockers().next().is_some()
    }

    /// Returns a stable 64-bit digest of the plan.
    pub fn fingerprint(&self) -> u64 {
        crate::hash64(format!("{self:?}").as_bytes())
    }

    /// Applies every executable item atomically.
    ///
    /// The plan re-scans first and returns [`RepairError::Stale`] when the
    /// directory no longer matches the plan. Every touched file is captured
    /// before its first mutation; any failure restores all of them, so a
    /// failed repair leaves the directory byte-identical.
    pub fn apply(&self) -> Result<RepairReceipt, RepairError> {
        let actions: Vec<RepairAction> = self
            .items
            .iter()
            .filter_map(|item| item.action.clone())
            .collect();
        let budget = self.scanner.budget();
        if actions.len() > budget.max_repair_ops() {
            return Err(RepairError::Budget {
                kind: BudgetKind::RepairOps,
                observed: actions.len() as u64,
                max: budget.max_repair_ops() as u64,
            });
        }
        let before = self.scanner.scan().map_err(RepairError::Scan)?;
        if before.fingerprint() != self.report.fingerprint() {
            return Err(RepairError::Stale {
                reason: "the directory changed since the plan was built",
            });
        }
        let mut captured: Vec<Capture> = Vec::new();
        let mut captured_paths: Vec<PathBuf> = Vec::new();
        for action in &actions {
            for path in self.paths_of(action) {
                if captured_paths.iter().any(|known| known == &path) {
                    continue;
                }
                captured.push(capture(&path)?);
                captured_paths.push(path);
            }
        }
        for action in &actions {
            if let Err(error) = self.perform(action, &before) {
                return match restore(&captured) {
                    Ok(()) => Err(error),
                    Err(rollback) => Err(RepairError::Rollback {
                        action: action.clone(),
                        source: error_source(error),
                        rollback,
                    }),
                };
            }
        }
        let after = self.scanner.scan().map_err(RepairError::Scan)?;
        let remaining = after.issues(IssueClass::Safe).count();
        let lost_after = after.lost_sequences();
        if remaining > 0 || lost_after > before.lost_sequences() {
            let rollback = restore(&captured).err();
            return Err(RepairError::Postcondition {
                remaining,
                lost_before: before.lost_sequences(),
                lost_after,
                rollback,
            });
        }
        let usage = BudgetUsage::new(
            before.usage().files(),
            before.usage().bytes(),
            actions.len(),
            before.usage().work(),
        );
        Ok(RepairReceipt {
            applied: actions,
            usage,
            before: before.latest_recoverable(),
            after: after.latest_recoverable(),
            losses: after.losses().to_vec(),
        })
    }

    /// Returns the files one action touches.
    fn paths_of(&self, action: &RepairAction) -> Vec<PathBuf> {
        let checkpoint_base = self.scanner.checkpoint_base();
        let journal_base = self.scanner.journal_base();
        match action {
            RepairAction::WriteManifest { .. } => vec![manifest_path(checkpoint_base)],
            RepairAction::RemoveGeneration { generation } => {
                vec![generation_path(checkpoint_base, *generation)]
            }
            RepairAction::TruncateSegment { index, .. } | RepairAction::RemoveSegment { index } => {
                vec![segment_path(journal_base, *index)]
            }
            RepairAction::TruncateJournal { .. } => vec![journal_base_to_path(journal_base)],
            RepairAction::RemoveTemporary { name, role } => {
                let base = match role {
                    ArtifactRole::Checkpoint => checkpoint_base,
                    ArtifactRole::Journal => journal_base,
                };
                vec![sibling_of(base, name)]
            }
        }
    }

    /// Performs one action after proving it still matches the fresh scan.
    fn perform(&self, action: &RepairAction, before: &IntegrityReport) -> Result<(), RepairError> {
        match action {
            RepairAction::WriteManifest { record } => {
                let status = before
                    .generation(record.generation())
                    .filter(|status| status.is_usable())
                    .ok_or(RepairError::Stale {
                        reason: "the generation to promote is gone",
                    })?;
                if status.bytes() != record.bytes_len() || status.crc32() != record.bytes_crc32() {
                    return Err(RepairError::Stale {
                        reason: "the generation to promote changed",
                    });
                }
                let fields = ManifestFields::from(*record);
                let bytes = encode_manifest(fields);
                mutate_write(&manifest_path(self.scanner.checkpoint_base()), &bytes)
                    .map_err(|source| repair_io(action.clone(), source))
            }
            RepairAction::TruncateSegment { index, offset } => {
                let status = before
                    .segments()
                    .iter()
                    .find(|segment| segment.index() == Some(*index))
                    .ok_or(RepairError::Stale {
                        reason: "the segment to truncate is gone",
                    })?;
                match status.verdict() {
                    LogVerdict::TornTail { offset: at, .. } if at == *offset => {}
                    _ => {
                        return Err(RepairError::Stale {
                            reason: "the segment tail changed",
                        });
                    }
                }
                mutate_truncate(&segment_path(self.scanner.journal_base(), *index), *offset)
                    .map_err(|source| repair_io(action.clone(), source))
            }
            RepairAction::TruncateJournal { offset } => {
                let status = before.single_journal().ok_or(RepairError::Stale {
                    reason: "the journal to truncate is gone",
                })?;
                match status.verdict() {
                    LogVerdict::TornTail { offset: at, .. } if at == *offset => {}
                    _ => {
                        return Err(RepairError::Stale {
                            reason: "the journal tail changed",
                        });
                    }
                }
                mutate_truncate(&journal_base_to_path(self.scanner.journal_base()), *offset)
                    .map_err(|source| repair_io(action.clone(), source))
            }
            RepairAction::RemoveSegment { index } => {
                let segments = before.segments();
                if segments.len() <= 1 {
                    return Err(RepairError::Stale {
                        reason: "the last remaining segment is never removed",
                    });
                }
                let floor = before.manifest().sequence().unwrap_or(0);
                let covered = segments
                    .iter()
                    .find(|segment| segment.index() == Some(*index))
                    .is_some_and(|segment| {
                        segment.is_complete() && segment.end_sequence() <= floor
                    });
                if !covered {
                    return Err(RepairError::Stale {
                        reason: "the segment is no longer covered by the checkpoint",
                    });
                }
                mutate_remove(&segment_path(self.scanner.journal_base(), *index))
                    .map_err(|source| repair_io(action.clone(), source))
            }
            RepairAction::RemoveGeneration { generation } => {
                let damaged = before
                    .generation(*generation)
                    .is_some_and(|status| !status.is_usable());
                let superseded = before.manifest().generation().is_some_and(|authority| {
                    *generation > authority
                        && before.diagnostics().iter().any(|diagnostic| {
                            diagnostic.kind()
                                == DiagnosticKind::GenerationSuperseded {
                                    generation: *generation,
                                }
                        })
                });
                if !damaged || !superseded {
                    return Err(RepairError::Stale {
                        reason: "the generation is no longer superseded",
                    });
                }
                mutate_remove(&generation_path(
                    self.scanner.checkpoint_base(),
                    *generation,
                ))
                .map_err(|source| repair_io(action.clone(), source))
            }
            RepairAction::RemoveTemporary { name, .. } => {
                let known = before
                    .temporaries()
                    .iter()
                    .any(|temporary| temporary.name() == name);
                if !known {
                    return Err(RepairError::Stale {
                        reason: "the temporary file is gone",
                    });
                }
                let role = match action {
                    RepairAction::RemoveTemporary { role, .. } => *role,
                    _ => ArtifactRole::Checkpoint,
                };
                let base = match role {
                    ArtifactRole::Checkpoint => self.scanner.checkpoint_base(),
                    ArtifactRole::Journal => self.scanner.journal_base(),
                };
                mutate_remove(&sibling_of(base, name))
                    .map_err(|source| repair_io(action.clone(), source))
            }
        }
    }
}

/// What a repair did.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RepairReceipt {
    applied: Vec<RepairAction>,
    usage: BudgetUsage,
    before: RecoveryPoint,
    after: RecoveryPoint,
    losses: Vec<SequenceLoss>,
}

impl RepairReceipt {
    /// Returns the operations that were applied.
    pub fn applied(&self) -> &[RepairAction] {
        &self.applied
    }

    /// Returns what the repair spent.
    pub const fn usage(&self) -> BudgetUsage {
        self.usage
    }

    /// Returns the recovery point before the repair.
    pub const fn before(&self) -> RecoveryPoint {
        self.before
    }

    /// Returns the recovery point after the repair.
    pub const fn after(&self) -> RecoveryPoint {
        self.after
    }

    /// Returns the sequence ranges the directory still cannot recover.
    pub fn losses(&self) -> &[SequenceLoss] {
        &self.losses
    }

    /// Returns how many sequences remain unrecoverable.
    pub fn lost_sequences(&self) -> u64 {
        self.losses.iter().map(|loss| loss.sequences()).sum()
    }
}

/// Why a repair plan could not be built or applied.
#[derive(Debug)]
pub enum RepairError {
    /// The scan the plan needs failed.
    Scan(IntegrityError),
    /// The directory no longer matches the plan.
    Stale {
        /// Which precondition failed.
        reason: &'static str,
    },
    /// The plan would exceed its budget.
    Budget {
        /// Which ceiling was exceeded.
        kind: BudgetKind,
        /// What the plan needs.
        observed: u64,
        /// The configured ceiling.
        max: u64,
    },
    /// One mutation failed; the directory was restored.
    Io {
        /// The operation that failed.
        action: RepairAction,
        /// The failure.
        source: io::Error,
    },
    /// Reading a file the repair has to capture failed.
    Capture {
        /// Which file could not be read.
        path: String,
        /// The failure.
        source: io::Error,
    },
    /// One mutation failed and restoring the directory failed too.
    Rollback {
        /// The operation that failed.
        action: RepairAction,
        /// The failure.
        source: io::Error,
        /// The rollback failure.
        rollback: io::Error,
    },
    /// The repair applied but did not reach its postcondition.
    Postcondition {
        /// How many safe issues remain.
        remaining: usize,
        /// Sequences unrecoverable before the repair.
        lost_before: u64,
        /// Sequences unrecoverable after the repair.
        lost_after: u64,
        /// The rollback failure, when restoring failed.
        rollback: Option<io::Error>,
    },
}

impl fmt::Display for RepairError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scan(error) => write!(formatter, "repair scan failed: {error}"),
            Self::Stale { reason } => write!(formatter, "repair plan is stale: {reason}"),
            Self::Budget {
                kind,
                observed,
                max,
            } => write!(
                formatter,
                "repair budget exceeded: {kind} needs {observed} of {max}"
            ),
            Self::Io { action, source } => {
                write!(
                    formatter,
                    "repair {action} failed: {source}; directory restored"
                )
            }
            Self::Capture { path, source } => {
                write!(formatter, "repair could not capture {path}: {source}")
            }
            Self::Rollback {
                action,
                source,
                rollback,
            } => write!(
                formatter,
                "repair {action} failed: {source}; rollback failed: {rollback}"
            ),
            Self::Postcondition {
                remaining,
                lost_before,
                lost_after,
                rollback,
            } => {
                write!(
                    formatter,
                    "repair postcondition failed: {remaining} safe issues remain, loss {lost_before} -> {lost_after}"
                )?;
                match rollback {
                    Some(error) => write!(formatter, "; rollback failed: {error}"),
                    None => formatter.write_str("; directory restored"),
                }
            }
        }
    }
}

impl std::error::Error for RepairError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Scan(error) => Some(error),
            Self::Io { source, .. } | Self::Capture { source, .. } => Some(source),
            Self::Rollback { source, .. } => Some(source),
            Self::Stale { .. } | Self::Budget { .. } | Self::Postcondition { .. } => None,
        }
    }
}

/// Scans one directory and plans a conservative repair.
pub fn plan_repair(scanner: &IntegrityScanner) -> Result<RepairPlan, RepairError> {
    let report = scanner.scan().map_err(RepairError::Scan)?;
    let items = report
        .diagnostics()
        .iter()
        .map(|diagnostic| item_for(diagnostic, &report))
        .collect();
    Ok(RepairPlan {
        scanner: scanner.clone(),
        losses: report.losses().to_vec(),
        items,
        report,
    })
}

/// Turns one diagnostic into a repair item.
fn item_for(diagnostic: &Diagnostic, report: &IntegrityReport) -> RepairItem {
    let action = match (diagnostic.class(), diagnostic.kind()) {
        (IssueClass::Safe, DiagnosticKind::ManifestMissing { repairable_to }) => repairable_to
            .and_then(|generation| promote_action(report, generation))
            .map(|record| RepairAction::WriteManifest { record }),
        (IssueClass::Safe, DiagnosticKind::ManifestInvalid { repairable_to, .. }) => repairable_to
            .and_then(|generation| promote_action(report, generation))
            .map(|record| RepairAction::WriteManifest { record }),
        (
            IssueClass::Safe,
            DiagnosticKind::ManifestNamesMissingGeneration { repairable_to, .. },
        ) => repairable_to
            .and_then(|generation| promote_action(report, generation))
            .map(|record| RepairAction::WriteManifest { record }),
        (IssueClass::Safe, DiagnosticKind::GenerationSuperseded { generation }) => {
            Some(RepairAction::RemoveGeneration { generation })
        }
        (IssueClass::Safe, DiagnosticKind::SegmentTornTail { index, offset, .. }) => {
            Some(RepairAction::TruncateSegment { index, offset })
        }
        (IssueClass::Safe, DiagnosticKind::JournalTornTail { offset, .. }) => {
            Some(RepairAction::TruncateJournal { offset })
        }
        (IssueClass::Safe, DiagnosticKind::SegmentCoveredByCheckpoint { index }) => {
            if report.segments().len() > 1 {
                Some(RepairAction::RemoveSegment { index })
            } else {
                None
            }
        }
        (IssueClass::Safe, DiagnosticKind::TemporaryFile { .. }) => match diagnostic.artifact() {
            ArtifactRef::Temporary { name, role } => Some(RepairAction::RemoveTemporary {
                name: name.clone(),
                role: *role,
            }),
            _ => None,
        },
        _ => None,
    };
    let reason = reason_for(diagnostic, action.is_some());
    RepairItem::new(diagnostic.clone(), action, reason)
}

/// Builds the commit record that promotes one generation.
fn promote_action(report: &IntegrityReport, generation: u64) -> Option<ManifestRecord> {
    let status = report.generation(generation)?;
    if !status.is_usable() {
        return None;
    }
    Some(ManifestRecord::new(
        status.generation(),
        status.sequence()?,
        status.bytes(),
        status.crc32(),
    ))
}

/// Returns the human-readable reason behind one classification.
const fn reason_for(diagnostic: &Diagnostic, executable: bool) -> &'static str {
    match diagnostic.kind() {
        DiagnosticKind::ManifestMissing { .. } | DiagnosticKind::ManifestInvalid { .. } => {
            if executable {
                "promote the newest usable generation the journal can replay"
            } else {
                "no usable generation can be promoted without hiding a sequence loss"
            }
        }
        DiagnosticKind::ManifestNamesMissingGeneration { .. } => {
            if executable {
                "the journal still replays from an older generation, so promoting it loses nothing"
            } else {
                "the commit record names an absent generation; its sequences may still be salvageable by hand"
            }
        }
        DiagnosticKind::ManifestAheadOfJournal { .. } => {
            "the journal lost records the commit record covers; any rewrite would publish that loss as clean"
        }
        DiagnosticKind::CommittedGenerationDamaged { .. } => {
            if executable {
                "promote the newest usable generation below the damaged one"
            } else {
                "the committed generation is damaged and no older generation covers the journal"
            }
        }
        DiagnosticKind::GenerationDamaged { .. } => {
            "a damaged generation outside the commit record; dropping it would hide how far the loss reaches"
        }
        DiagnosticKind::GenerationUncommitted { .. } => {
            "the generation is newer than the commit record and holds data nothing committed"
        }
        DiagnosticKind::GenerationSuperseded { .. } => {
            "the promotion supersedes this generation, so removing it keeps the directory to two generations"
        }
        DiagnosticKind::SegmentIndexGap { .. }
        | DiagnosticKind::SegmentSequenceGap { .. }
        | DiagnosticKind::SegmentOverlap { .. } => {
            "adjacent segments disagree; the missing range may hold committed records"
        }
        DiagnosticKind::SegmentCoverageGap { .. } => {
            "the journal no longer reaches the committed checkpoint; the gap is lost either way"
        }
        DiagnosticKind::SegmentCorrupt { .. }
        | DiagnosticKind::SegmentInvalidHeader { .. }
        | DiagnosticKind::JournalCorrupt { .. } => {
            "the file is damaged before its end; truncating it would drop committed records"
        }
        DiagnosticKind::SegmentEmpty { .. } => {
            "an interior segment holds nothing; merging it would renumber the ones after it"
        }
        DiagnosticKind::SegmentTornTail { .. } => {
            "the partial tail was never committed, so dropping it loses no sequence"
        }
        DiagnosticKind::SegmentCoveredByCheckpoint { .. } => {
            "the checkpoint already covers every record the segment holds"
        }
        DiagnosticKind::JournalHeaderInvalid => {
            "the journal header is unreadable; the records cannot be trusted or dropped safely"
        }
        DiagnosticKind::JournalTornTail { .. } => {
            "the partial tail was never committed, so dropping it loses no sequence"
        }
        DiagnosticKind::TemporaryFile { .. } => {
            "the file is an abandoned atomic-write temporary and no artifact names it"
        }
    }
}

/// One file captured before a repair mutates it.
struct Capture {
    path: PathBuf,
    original: Original,
}

/// The bytes one file held before the repair.
enum Original {
    /// The file did not exist.
    Absent,
    /// The file held these bytes.
    Present(Vec<u8>),
}

/// Reads one file so the repair can restore it.
fn capture(path: &Path) -> Result<Capture, RepairError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Capture {
            path: path.to_path_buf(),
            original: Original::Present(bytes),
        }),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Capture {
            path: path.to_path_buf(),
            original: Original::Absent,
        }),
        Err(error) => Err(RepairError::Capture {
            path: path.to_string_lossy().into_owned(),
            source: error,
        }),
    }
}

/// Writes every captured file back and removes the ones that were absent.
fn restore(captured: &[Capture]) -> io::Result<()> {
    for entry in captured.iter().rev() {
        match &entry.original {
            Original::Present(bytes) => write_atomic(&entry.path, bytes)?,
            Original::Absent => match fs::remove_file(&entry.path) {
                Ok(()) => sync_parent(&entry.path)?,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            },
        }
    }
    Ok(())
}

/// Writes one file atomically.
fn mutate_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    injected()?;
    write_atomic(path, bytes)
}

/// Cuts one file back to `offset`.
fn mutate_truncate(path: &Path, offset: u64) -> io::Result<()> {
    injected()?;
    let handle = fs::OpenOptions::new().write(true).open(path)?;
    handle.set_len(offset)?;
    handle.sync_all()?;
    drop(handle);
    sync_parent(path)
}

/// Deletes one file.
fn mutate_remove(path: &Path) -> io::Result<()> {
    injected()?;
    fs::remove_file(path)?;
    sync_parent(path)
}

/// Returns the injected failure, when a test asked for one.
#[cfg(test)]
fn injected() -> io::Result<()> {
    test_support::maybe_fail()
}

/// Returns no failure; the production build never injects one.
#[cfg(not(test))]
const fn injected() -> io::Result<()> {
    Ok(())
}

/// Flushes one directory entry so a rename or removal is durable.
fn sync_parent(path: &Path) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    match fs::File::open(parent) {
        Ok(directory) => directory.sync_all(),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Returns the journal file path for the single-file layout.
fn journal_base_to_path(base: &Path) -> PathBuf {
    base.to_path_buf()
}

/// Returns a sibling of one base path.
fn sibling_of(base: &Path, name: &str) -> PathBuf {
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Wraps one mutation failure with the action that failed.
fn repair_io(action: RepairAction, source: io::Error) -> RepairError {
    RepairError::Io { action, source }
}

/// Returns the io failure inside a repair error, when it has one.
fn error_source(error: RepairError) -> io::Error {
    match error {
        RepairError::Io { source, .. } => source,
        RepairError::Capture { source, .. } => source,
        other => io::Error::other(format!("{other}")),
    }
}
