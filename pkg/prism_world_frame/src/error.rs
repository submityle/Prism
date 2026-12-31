//! The frame failure model.
//!
//! A frame never fails silently and never fails without saying what it did with
//! the work it had already done. Every failure carries four things: the stage it
//! happened in, its cause, the explicit [`WorldFrameRollback`] applied to state
//! already mutated, and the [`WorldFrameRecovery`] the host should take before
//! the next [`crate::WorldFrameDriver::advance`].

use alloc::boxed::Box;
use core::fmt;

use prism_world::fixed_step::FixedStepError;

use crate::budget::{WorldFrameBudgetExceeded, WorldFrameWorkDimension};
use crate::report::WorldFrameReport;
use crate::stage::WorldFrameStage;
use crate::traits::WorldFrameStreamingPhase;

/// A frame contract the driver can check itself.
///
/// These are not stage-internal errors: they are order and accounting rules the
/// frame is responsible for, so a violation is always a bug in the composition
/// or in an adapter — never in the frame's user input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldFrameContractRule {
    /// A mid-frame pass tried to publish; only the frame's last pass may.
    InterimCommit,
    /// A frame tried to publish twice; the streaming contract allows one commit.
    SecondCommit,
    /// A pass reported phases that are not a prefix of the canonical order.
    PhaseOrder {
        /// Index of the reported phase that broke the order.
        position: u8,
        /// The offending phase.
        phase: WorldFrameStreamingPhase,
        /// The phase the canonical order required instead.
        expected: WorldFrameStreamingPhase,
    },
    /// A pass reported a commit without reporting the commit phase.
    CommitPhaseMissing,
    /// A stage reported a different sub-step count than the frame planned.
    SubStepCount {
        /// Sub-steps the frame planned.
        planned: u32,
        /// Sub-steps the stage reported.
        reported: u32,
    },
    /// A stage reported a different frame number than the one the clock assigned.
    FrameNumber {
        /// Frame number the clock assigned.
        expected: u64,
        /// Frame number the stage reported.
        reported: u64,
    },
    /// The physics seal does not account for every planned sub-step.
    SealArithmetic {
        /// Sub-steps the frame planned.
        planned: u32,
        /// Sub-steps the seal executed.
        executed: u32,
        /// Sub-steps the seal abandoned.
        abandoned: u32,
    },
}

impl WorldFrameContractRule {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::InterimCommit => "interim_commit",
            Self::SecondCommit => "second_commit",
            Self::PhaseOrder { .. } => "phase_order",
            Self::CommitPhaseMissing => "commit_phase_missing",
            Self::SubStepCount { .. } => "sub_step_count",
            Self::FrameNumber { .. } => "frame_number",
            Self::SealArithmetic { .. } => "seal_arithmetic",
        }
    }
}

/// Why the frame stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldFrameCause {
    /// The fixed-step clock refused the frame; no stage ran.
    Clock(FixedStepError),
    /// A stage reported its own error.
    Stage {
        /// Stage that reported it.
        stage: WorldFrameStage,
        /// The stage's stable failure code.
        code: &'static str,
    },
    /// A frame budget refused an action before it ran.
    Budget {
        /// Stage whose action was refused.
        stage: WorldFrameStage,
        /// The refused charge.
        exceeded: WorldFrameBudgetExceeded,
    },
    /// A stage spent more than it declared for the action.
    Overspend {
        /// Stage that overspent.
        stage: WorldFrameStage,
        /// Dimension that overflowed.
        dimension: WorldFrameWorkDimension,
        /// Units the stage declared before the action.
        declared: u64,
        /// Units the stage reported afterwards.
        actual: u64,
    },
    /// A stage broke a frame contract the driver can verify.
    Contract {
        /// Stage that broke it.
        stage: WorldFrameStage,
        /// The broken rule.
        rule: WorldFrameContractRule,
    },
}

impl WorldFrameCause {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clock(_) => "clock",
            Self::Stage { code, .. } => code,
            Self::Budget { .. } => "budget",
            Self::Overspend { .. } => "overspend",
            Self::Contract { rule, .. } => rule.label(),
        }
    }
}

impl fmt::Display for WorldFrameCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Clock(error) => write!(formatter, "fixed-step clock refused the frame: {error}"),
            Self::Stage { stage, code } => {
                write!(formatter, "stage {stage} failed with code {code}")
            }
            Self::Budget { stage, exceeded } => {
                write!(formatter, "stage {stage} was refused: {exceeded}")
            }
            Self::Overspend {
                stage,
                dimension,
                declared,
                actual,
            } => write!(
                formatter,
                "stage {stage} overspent {dimension}: declared {declared}, spent {actual}"
            ),
            Self::Contract { stage, rule } => {
                write!(
                    formatter,
                    "stage {stage} broke contract rule {}",
                    rule.label()
                )
            }
        }
    }
}

/// What the frame kept when it failed.
///
/// This is the answer to the only question that matters after a partial frame:
/// does the world still match what the host was told, or did some of it get
/// retracted? The driver never guesses — it derives this from the state it
/// actually observed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldFrameRollback {
    /// Nothing reached the world and nothing had to be retracted.
    NothingPublished,
    /// No publish happened, and the clock retracted the frame's sub-steps.
    SubStepsRetracted {
        /// Sub-steps that completed every stage before the failure.
        executed: u32,
        /// Sub-steps the clock retracted.
        retracted: u32,
    },
    /// A publish happened and is retained; the frame's remaining work is dropped.
    ///
    /// Rolling a commit back would be a second publish of the previous world,
    /// which the streaming contract forbids — so the published state is kept and
    /// the next frame works from it.
    PublishedRetained {
        /// Cells that reached the world.
        cells: u32,
        /// Scene trees that reached the world.
        trees: u32,
    },
}

impl WorldFrameRollback {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::NothingPublished => "nothing_published",
            Self::SubStepsRetracted { .. } => "sub_steps_retracted",
            Self::PublishedRetained { .. } => "published_retained",
        }
    }

    /// Whether world truth changed before the failure.
    pub const fn published(self) -> bool {
        matches!(self, Self::PublishedRetained { .. })
    }
}

impl fmt::Display for WorldFrameRollback {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NothingPublished => formatter.write_str("nothing published"),
            Self::SubStepsRetracted {
                executed,
                retracted,
            } => write!(
                formatter,
                "{executed} sub-step(s) executed, {retracted} retracted"
            ),
            Self::PublishedRetained { cells, trees } => {
                write!(
                    formatter,
                    "published {cells} cell(s) and {trees} tree(s) retained"
                )
            }
        }
    }
}

/// What the host must do before the next frame can succeed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldFrameRecovery {
    /// Re-run `advance` with a later timestamp; the clock consumed no time.
    LaterTimestamp,
    /// The next `advance` is expected to succeed unchanged.
    NextFrame,
    /// The next `advance` is expected to succeed because the physics ledger was
    /// abandoned and sealed on the failure path.
    NextFrameAfterPhysicsAbandon,
    /// The host must repair the named stage before the next frame.
    HostRepair {
        /// Stage that broke a contract.
        stage: WorldFrameStage,
    },
}

impl WorldFrameRecovery {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::LaterTimestamp => "later_timestamp",
            Self::NextFrame => "next_frame",
            Self::NextFrameAfterPhysicsAbandon => "next_frame_after_physics_abandon",
            Self::HostRepair { .. } => "host_repair",
        }
    }

    /// Whether the host has to intervene.
    pub const fn requires_host_action(self) -> bool {
        matches!(self, Self::HostRepair { .. })
    }
}

impl fmt::Display for WorldFrameRecovery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LaterTimestamp => formatter.write_str("retry with a later timestamp"),
            Self::NextFrame => formatter.write_str("retry on the next frame"),
            Self::NextFrameAfterPhysicsAbandon => {
                formatter.write_str("retry on the next frame; the physics ledger was abandoned")
            }
            Self::HostRepair { stage } => write!(formatter, "host must repair stage {stage}"),
        }
    }
}

/// A frame failure, complete enough to act on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldFrameFailure {
    /// Stage the frame failed in.
    pub stage: WorldFrameStage,
    /// Why it failed.
    pub cause: WorldFrameCause,
    /// What the frame kept.
    pub rollback: WorldFrameRollback,
    /// What the host should do next.
    pub recovery: WorldFrameRecovery,
}

impl WorldFrameFailure {
    /// Stable, machine-readable label of the cause.
    pub const fn code(self) -> &'static str {
        self.cause.label()
    }
}

impl fmt::Display for WorldFrameFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "stage {} failed ({}): {}; rollback: {}; recovery: {}",
            self.stage,
            self.code(),
            self.cause,
            self.rollback,
            self.recovery
        )
    }
}

/// A failed frame: the failure, plus the report of everything that did happen.
#[derive(Clone, Debug)]
pub struct WorldFrameError {
    /// What went wrong and what it left behind.
    pub failure: WorldFrameFailure,
    /// The partial frame report.
    pub report: Box<WorldFrameReport>,
}

impl WorldFrameError {
    /// Builds an error from a resolved failure and its report.
    pub(crate) fn new(failure: WorldFrameFailure, report: WorldFrameReport) -> Self {
        Self {
            failure,
            report: Box::new(report),
        }
    }

    /// Stage the frame failed in.
    pub const fn stage(&self) -> WorldFrameStage {
        self.failure.stage
    }

    /// Stable, machine-readable failure code.
    pub const fn code(&self) -> &'static str {
        self.failure.code()
    }

    /// What the frame kept.
    pub const fn rollback(&self) -> WorldFrameRollback {
        self.failure.rollback
    }

    /// What the host should do next.
    pub const fn recovery(&self) -> WorldFrameRecovery {
        self.failure.recovery
    }
}

impl fmt::Display for WorldFrameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "world frame {} failed: {}",
            self.report.frame, self.failure
        )
    }
}

impl core::error::Error for WorldFrameError {}
