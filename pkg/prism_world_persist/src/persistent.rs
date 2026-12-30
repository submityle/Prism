//! One persistence entry for both journal layouts.
//!
//! The crate has two journal layouts that must be interchangeable from a
//! caller's point of view:
//!
//! * [`JournalLayout::Single`] keeps every transaction in one `PWRJ` file
//!   ([`FileJournal`](crate::FileJournal)).
//! * [`JournalLayout::Segmented`] spreads the same records over `PWJS` segments
//!   ([`SegmentedJournal`](crate::SegmentedJournal)) so a committed prefix can
//!   be pruned.
//!
//! [`PersistentWorld`] is the single entry that hides which one is in use. It
//! recovers, appends, batches, and checkpoints identically through either
//! layout, and [`PersistentWorld::report`] normalizes each layout's recovery
//! detail into one vocabulary, so "what happened to the tail" has one answer
//! regardless of how the records were stored.
//!
//! The two layouts share a record frame and a commit frame, so the same
//! transaction sequence encodes to the same bytes in both and a batch is
//! similarly all-or-nothing in both. Only two things legitimately differ, and
//! both are reported rather than hidden: a segmented journal can drop the
//! segment prefix a committed checkpoint covers
//! ([`PersistentWorld::checkpoint_and_prune`] returns `None` for a single-file
//! journal, which keeps every byte), and only the segmented journal has a
//! pre-materialization replay budget.

use std::path::Path;

use crate::{
    CheckpointError, CheckpointedWorld, PruneOutcome, RecoveryReason, SegmentError, SegmentLimits,
    SegmentRecoveryReason, SegmentedWorld, Transaction, WorldState,
};

/// Which journal layout a [`PersistentWorld`] uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JournalLayout {
    /// One `PWRJ` file holding every record.
    ///
    /// Recovery truncates a torn tail in place. There is no segment pruning, so
    /// the file only ever grows.
    Single,
    /// `PWJS` segments with the given budgets.
    Segmented(SegmentLimits),
}

impl JournalLayout {
    /// Returns the budgets of a segmented layout, or `None` for a single file.
    pub const fn segment_limits(self) -> Option<SegmentLimits> {
        match self {
            Self::Single => None,
            Self::Segmented(limits) => Some(limits),
        }
    }
}

/// What a tail repair discarded, normalized across both layouts.
///
/// These are the recovery reasons of the single-file journal, which is the
/// narrower vocabulary. Segmented-only detail maps onto it: a truncated record
/// and an unterminated batch member run are both [`Self::Truncated`], a commit
/// frame whose hash disagreed is [`Self::ChecksumMismatch`], and a commit frame
/// whose shape disagreed is [`Self::InvalidPayload`]. The exact segmented reason
/// stays available on
/// [`SegmentRecovery::reason`](crate::SegmentRecovery::reason).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PersistentFault {
    /// A record or batch frame was cut short and the tail was discarded.
    Truncated,
    /// A record or commit checksum did not match its bytes.
    ChecksumMismatch,
    /// A record or commit payload was structurally impossible.
    InvalidPayload,
    /// A record sequence disagreed with its position.
    SequenceMismatch,
    /// A record decoded but violated append-only log rules.
    LogValidation,
    /// A segment header was unusable and the segment was recreated.
    InvalidHeader,
}

/// One layout-independent view of what recovery did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PersistentReport {
    layout: JournalLayout,
    base_generation: Option<u64>,
    base_sequence: u64,
    replayed_transactions: usize,
    replay_upper_bound: usize,
    truncated_bytes: u64,
    fault: Option<PersistentFault>,
}

impl PersistentReport {
    /// Returns the layout this report came from.
    pub const fn layout(self) -> JournalLayout {
        self.layout
    }

    /// Returns the committed checkpoint generation recovery started from.
    pub const fn base_generation(self) -> Option<u64> {
        self.base_generation
    }

    /// Returns the sequence that checkpoint covered.
    pub const fn base_sequence(self) -> u64 {
        self.base_sequence
    }

    /// Returns how many transactions were replayed on top of the checkpoint.
    pub const fn replayed_transactions(self) -> usize {
        self.replayed_transactions
    }

    /// Returns the upper bound recovery verified before materializing anything.
    pub const fn replay_upper_bound(self) -> usize {
        self.replay_upper_bound
    }

    /// Returns how many bytes a tail repair discarded.
    pub const fn truncated_bytes(self) -> u64 {
        self.truncated_bytes
    }

    /// Returns why the tail was repaired, when it was.
    pub const fn fault(self) -> Option<PersistentFault> {
        self.fault
    }
}

/// Errors from opening, appending to, or checkpointing a [`PersistentWorld`].
#[derive(Debug)]
pub enum PersistError {
    /// The single-file layout rejected the operation.
    Single(CheckpointError),
    /// The segmented layout rejected the operation.
    Segmented(SegmentError),
}

impl core::fmt::Display for PersistError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Single(error) => write!(formatter, "{error}"),
            Self::Segmented(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for PersistError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Single(error) => Some(error),
            Self::Segmented(error) => Some(error),
        }
    }
}

impl From<CheckpointError> for PersistError {
    fn from(error: CheckpointError) -> Self {
        Self::Single(error)
    }
}

impl From<SegmentError> for PersistError {
    fn from(error: SegmentError) -> Self {
        Self::Segmented(error)
    }
}

/// Maps a single-file recovery reason onto the shared vocabulary.
const fn single_fault(reason: RecoveryReason) -> PersistentFault {
    match reason {
        RecoveryReason::Truncated => PersistentFault::Truncated,
        RecoveryReason::ChecksumMismatch => PersistentFault::ChecksumMismatch,
        RecoveryReason::InvalidPayload => PersistentFault::InvalidPayload,
        RecoveryReason::SequenceMismatch => PersistentFault::SequenceMismatch,
        RecoveryReason::LogValidation => PersistentFault::LogValidation,
    }
}

/// Maps a segmented recovery reason onto the shared vocabulary.
const fn segment_fault(reason: SegmentRecoveryReason) -> PersistentFault {
    match reason {
        SegmentRecoveryReason::TruncatedHeader | SegmentRecoveryReason::InvalidHeader => {
            PersistentFault::InvalidHeader
        }
        SegmentRecoveryReason::TruncatedRecord | SegmentRecoveryReason::BatchIncomplete => {
            PersistentFault::Truncated
        }
        SegmentRecoveryReason::ChecksumMismatch | SegmentRecoveryReason::BatchChecksumMismatch => {
            PersistentFault::ChecksumMismatch
        }
        SegmentRecoveryReason::InvalidPayload | SegmentRecoveryReason::BatchShapeMismatch => {
            PersistentFault::InvalidPayload
        }
        SegmentRecoveryReason::SequenceMismatch => PersistentFault::SequenceMismatch,
        SegmentRecoveryReason::LogValidation => PersistentFault::LogValidation,
    }
}

/// A recovered world behind one entry, independent of the journal layout.
///
/// Both variants recover the same way: load the newest committed checkpoint, replay
/// the journal tail after it, and report any tail repair. Appends and batches are
/// ordered so the journal is durable before the in-memory state moves, which is
/// what makes a crash between the two steps harmless in either layout.
pub enum PersistentWorld {
    /// One `PWRJ` journal file plus its checkpoint store.
    Single(CheckpointedWorld),
    /// `PWJS` segments plus the same checkpoint store.
    Segmented(SegmentedWorld),
}

impl PersistentWorld {
    /// Opens and recovers a world in the requested layout.
    ///
    /// For [`JournalLayout::Single`], `journal` names the journal file; for
    /// [`JournalLayout::Segmented`], it names the segment base path, from which
    /// `<base>.j<index>` files are derived. `checkpoint` is the same directory in
    /// both cases, so a world can be migrated by replaying its transactions into
    /// the other layout without changing checkpoint handling.
    pub fn open(
        checkpoint: impl AsRef<Path>,
        journal: impl AsRef<Path>,
        layout: JournalLayout,
    ) -> Result<Self, PersistError> {
        match layout {
            JournalLayout::Single => {
                Ok(Self::Single(CheckpointedWorld::open(checkpoint, journal)?))
            }
            JournalLayout::Segmented(limits) => Ok(Self::Segmented(SegmentedWorld::open(
                checkpoint, journal, limits,
            )?)),
        }
    }

    /// Returns the layout this world uses.
    pub const fn layout(&self) -> JournalLayout {
        match self {
            Self::Single(_) => JournalLayout::Single,
            Self::Segmented(world) => JournalLayout::Segmented(world.journal().limits()),
        }
    }

    /// Returns the recovered materialized state.
    pub const fn state(&self) -> &WorldState {
        match self {
            Self::Single(world) => world.state(),
            Self::Segmented(world) => world.state(),
        }
    }

    /// Returns the layout-independent recovery report.
    pub fn report(&self) -> PersistentReport {
        match self {
            Self::Single(world) => {
                let report = world.report();
                let recovery = report.journal_recovery();
                PersistentReport {
                    layout: JournalLayout::Single,
                    base_generation: report.base_generation(),
                    base_sequence: report.base_sequence(),
                    replayed_transactions: report.replayed_transactions(),
                    replay_upper_bound: world.journal().log().len(),
                    truncated_bytes: recovery.map_or(0, |details| details.truncated_bytes()),
                    fault: recovery.map(|details| single_fault(details.reason())),
                }
            }
            Self::Segmented(world) => {
                let report = world.report();
                let recovery = report.journal_recovery();
                PersistentReport {
                    layout: JournalLayout::Segmented(world.journal().limits()),
                    base_generation: report.base_generation(),
                    base_sequence: report.base_sequence(),
                    replayed_transactions: report.replayed_transactions(),
                    replay_upper_bound: report.replay_upper_bound(),
                    truncated_bytes: recovery.map_or(0, |details| details.truncated_bytes()),
                    fault: recovery.map(|details| segment_fault(details.reason())),
                }
            }
        }
    }

    /// Appends one transaction and advances the materialized state.
    pub fn append(&mut self, transaction: Transaction) -> Result<(), PersistError> {
        match self {
            Self::Single(world) => world.append(transaction).map_err(PersistError::Single),
            Self::Segmented(world) => world.append(transaction).map_err(PersistError::Segmented),
        }
    }

    /// Appends a batch of transactions atomically.
    ///
    /// Both layouts write one commit frame, so recovery publishes either every
    /// transaction of the batch or none of them.
    pub fn append_batch(&mut self, transactions: &[Transaction]) -> Result<(), PersistError> {
        match self {
            Self::Single(world) => world
                .append_batch(transactions)
                .map_err(PersistError::Single),
            Self::Segmented(world) => world
                .append_batch(transactions)
                .map_err(PersistError::Segmented),
        }
    }

    /// Commits the current state as a new checkpoint generation.
    pub fn checkpoint(&self) -> Result<u64, PersistError> {
        match self {
            Self::Single(world) => world.checkpoint().map_err(PersistError::Single),
            Self::Segmented(world) => world.checkpoint().map_err(PersistError::Segmented),
        }
    }

    /// Commits a checkpoint and then prunes what it covers.
    ///
    /// The order is fixed: the checkpoint manifest is the commit point, so it is
    /// written first and only then may segments be deleted. A crash in between
    /// leaves whole extra segments, never a hole. The single-file layout has no
    /// prunable prefix, so it returns `None` after committing the checkpoint.
    pub fn checkpoint_and_prune(&mut self) -> Result<(u64, Option<PruneOutcome>), PersistError> {
        match self {
            Self::Single(world) => {
                let generation = world.checkpoint().map_err(PersistError::Single)?;
                Ok((generation, None))
            }
            Self::Segmented(world) => {
                let (generation, outcome) = world
                    .checkpoint_and_prune()
                    .map_err(PersistError::Segmented)?;
                Ok((generation, Some(outcome)))
            }
        }
    }
}

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/persistent_entry_tests.rs"]
mod persistent_entry_tests;
