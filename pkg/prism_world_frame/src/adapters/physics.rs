//! The physics stage: one barrier ticket per fixed sub-step.
//!
//! The frame's physics ordering is owned by `SdfPhysicsCommitBarrier`: a frame
//! is committed before any of its sub-steps may be stepped, every sub-step
//! consumes exactly one ticket, and the frame is sealed only after every
//! planned sub-step has either stepped or been abandoned. This adapter adds no
//! scheduling of its own; it only translates the frame's plans and seals into
//! barrier calls and reports the barrier's own counters back.

use core::fmt;

use prism_world::fixed_step::{FramePlan, FrameSeal, StepIndex};
use prism_world_physics_bridge::{SdfBarrierError, SdfPhysicsCommitBarrier};

use crate::traits::{
    PhysicsFrameReceipt, PhysicsSealReceipt, PhysicsStepReceipt, WorldFramePhysics,
    WorldFrameStageError,
};

/// Binds a [`SdfPhysicsCommitBarrier`] to the frame's physics stage.
///
/// The barrier counts sub-steps rather than work, so the stage charges a flat
/// [`work_per_step`](Self::work_per_step) cost per sub-step and reports that
/// same cost in every receipt. A host with a real cost model sets its own value;
/// the frame budget still rejects the sub-step before the barrier is touched.
pub struct SdfPhysicsStage {
    barrier: SdfPhysicsCommitBarrier,
    work_per_step: u64,
    open: bool,
}

impl SdfPhysicsStage {
    /// Binds `barrier`, charging one work unit per sub-step.
    pub const fn new(barrier: SdfPhysicsCommitBarrier) -> Self {
        Self {
            barrier,
            work_per_step: 1,
            open: false,
        }
    }

    /// Replaces the flat per-sub-step work cost.
    pub const fn with_work_per_step(mut self, work_per_step: u64) -> Self {
        self.work_per_step = work_per_step;
        self
    }

    /// The bound barrier.
    pub const fn barrier(&self) -> &SdfPhysicsCommitBarrier {
        &self.barrier
    }

    /// The bound barrier, for host-side inspection.
    pub const fn barrier_mut(&mut self) -> &mut SdfPhysicsCommitBarrier {
        &mut self.barrier
    }

    /// Whether a frame is committed and not yet sealed.
    pub const fn is_open(&self) -> bool {
        self.open
    }
}

impl WorldFramePhysics for SdfPhysicsStage {
    type Error = SdfPhysicsStageError;

    fn step_work(&self, _step: &StepIndex) -> u64 {
        self.work_per_step
    }

    fn begin_frame(&mut self, plan: FramePlan) -> Result<PhysicsFrameReceipt, Self::Error> {
        let outcome = self.barrier.commit_frame(plan.steps);
        match outcome {
            Ok(frame) => {
                self.open = true;
                Ok(PhysicsFrameReceipt {
                    frame,
                    steps_planned: plan.steps,
                })
            }
            Err(cause) => Err(SdfPhysicsStageError { cause }),
        }
    }

    fn step(&mut self, step: StepIndex) -> Result<PhysicsStepReceipt, Self::Error> {
        let ticket = self
            .barrier
            .commit_step(step.dt_nanos)
            .map_err(|cause| SdfPhysicsStageError { cause })?;
        let id = self
            .barrier
            .step(ticket)
            .map_err(|cause| SdfPhysicsStageError { cause })?;
        Ok(PhysicsStepReceipt {
            ticket_id: id.get(),
            work_units: self.work_per_step,
        })
    }

    /// Seals the frame the stage opened.
    ///
    /// An aborted frame abandons its unstepped sub-steps first, which is the
    /// barrier's own way to close a short frame; the seal then always succeeds.
    /// A frame that never opened reports an empty seal and leaves the barrier
    /// untouched, so a rejected `begin_frame` cannot corrupt the next frame.
    fn end_frame(&mut self, seal: FrameSeal) -> Result<PhysicsSealReceipt, Self::Error> {
        if !self.open {
            return Ok(PhysicsSealReceipt::EMPTY);
        }
        let abandoned = if seal.aborted {
            self.barrier.abandon_frame()
        } else {
            0
        };
        let executed = self.barrier.steps_executed();
        let outcome = self.barrier.finish_frame();
        match outcome {
            Ok(_frame) => {
                self.open = false;
                Ok(PhysicsSealReceipt {
                    steps_executed: executed,
                    steps_abandoned: abandoned,
                })
            }
            Err(cause) => Err(SdfPhysicsStageError { cause }),
        }
    }
}

/// A barrier call the frame must react to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfPhysicsStageError {
    cause: SdfBarrierError,
}

impl SdfPhysicsStageError {
    /// The barrier's own error.
    pub const fn cause(self) -> SdfBarrierError {
        self.cause
    }

    /// Stable code of a barrier error.
    ///
    /// Every code names a distinct way the frame order was violated, which is
    /// what makes the diagnosis actionable: `not_committed` means the frame
    /// stepped before opening, `stale_ticket` means a ticket from another frame
    /// was presented, and `missing_sub_steps` means the frame was sealed short.
    pub const fn code_of(cause: SdfBarrierError) -> &'static str {
        match cause {
            SdfBarrierError::NotCommitted { .. } => "not_committed",
            SdfBarrierError::PendingStepNotStepped { .. } => "pending_step_not_stepped",
            SdfBarrierError::FrameNotSealed { .. } => "frame_not_sealed",
            SdfBarrierError::SubStepCapExceeded { .. } => "sub_step_cap_exceeded",
            SdfBarrierError::SubStepsExhausted { .. } => "sub_steps_exhausted",
            SdfBarrierError::StaleTicket { .. } => "stale_ticket",
            SdfBarrierError::DuplicateStep { .. } => "duplicate_step",
            SdfBarrierError::StepOutOfOrder { .. } => "step_out_of_order",
            SdfBarrierError::SubStepMismatch { .. } => "sub_step_mismatch",
            SdfBarrierError::MissingSubSteps { .. } => "missing_sub_steps",
            _ => "barrier_rejected",
        }
    }
}

impl From<SdfBarrierError> for SdfPhysicsStageError {
    fn from(cause: SdfBarrierError) -> Self {
        Self { cause }
    }
}

impl WorldFrameStageError for SdfPhysicsStageError {
    fn code(&self) -> &'static str {
        Self::code_of(self.cause)
    }
}

impl fmt::Display for SdfPhysicsStageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "physics barrier rejected: {}", self.cause)
    }
}

impl core::error::Error for SdfPhysicsStageError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        Some(&self.cause)
    }
}
