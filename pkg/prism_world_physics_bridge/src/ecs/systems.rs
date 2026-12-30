//! Schedule wiring for the physics tick.
//!
//! The tick is split into two exclusive systems so the frame order is explicit
//! in the schedule graph rather than implied by one monolith:
//!
//! * [`sdf_physics_step_system`] — in [`SdfPhysicsSet::Step`], after
//!   [`SdfPhysicsSet::Commit`]: one full physics sub-step per planned step
//!   (extraction, budgets, mirror sync, contact generation, solve), applied to
//!   the components immediately so the next sub-step extracts what the previous
//!   one solved;
//! * [`sdf_physics_writeback_system`] — in [`SdfPhysicsSet::Writeback`], after
//!   `Step`: applies the write-back table for a driver that did *not* already
//!   apply it, and is a no-op when [`sdf_physics_step_system`] did.
//!
//! # Why a commit barrier exists
//!
//! The streaming tick runs physics as its fifth phase, *after* the atomic
//! commit of phase four (`StreamingTickPhase::Physics` in `prism_world`), so a
//! physics tick must be able to prove it observed a commit. Graph edges alone
//! cannot prove that at run time: a host can forget the edge, or add physics to
//! a schedule that never commits. [`SdfPhysicsCommitBarrier`] therefore carries
//! the frame the commit published, and the step system refuses to run when the
//! barrier does not report that exact frame. A misordered schedule thus
//! produces [`SdfPhysicsFailure::OrderingViolation`] instead of silently
//! simulating stale world data.
//!
//! # Why the barrier counts sub-steps, not frames
//!
//! A fixed-step scheduler may run several steps for one frame, so "one commit
//! per frame" is not enough to prove that every step ran exactly once. The
//! barrier is therefore a *ledger of sub-steps inside the committed frame*:
//!
//! 1. [`SdfPhysicsCommitBarrier::commit_frame`] publishes a frame and the
//!    number of sub-steps it plans to run, and refuses to overwrite a frame
//!    that has not been sealed — a frame that lost a step can never be swept
//!    under the next commit;
//! 2. [`SdfPhysicsCommitBarrier::commit_step`] hands out one ticket per step
//!    with a strictly increasing [`SdfSubStepId`], and refuses to hand out more
//!    tickets than the frame planned;
//! 3. [`SdfPhysicsCommitBarrier::step`] accepts exactly the ticket that is
//!    currently admitted: a duplicate id, a skipped id, a different frame, or a
//!    ticket whose position does not match the executed count is rejected with
//!    [`SdfBarrierError`] and leaves the ledger untouched;
//! 4. [`SdfPhysicsCommitBarrier::finish_frame`] seals the frame and reports
//!    [`SdfBarrierError::MissingSubSteps`] when fewer steps ran than planned.
//!
//! The ledger is monotonic across frames (`step_id` never rewinds), which is
//! what makes "the same step ran twice" observable at all. A host that replays
//! a frame from scratch must therefore build a fresh barrier, exactly as it
//! builds a fresh physics runtime.

use core::fmt;

use prism_ecs::resource::Resource;
use prism_ecs::schedule::set::SystemSetId;
use prism_ecs::schedule::{IntoSystemConfigs, Phase, Schedule, SetConfig, SystemSet};
use prism_ecs::world::World;

use super::component::{SdfBodyState, SdfSleepFlag};
use super::runtime::{
    SdfBodyWriteback, SdfPhysicsBudgetKind, SdfPhysicsFailure, SdfPhysicsRuntime,
    SdfPhysicsTerrain, SdfPhysicsTickReport,
};

/// Identity of one physics sub-step.
///
/// The id is one-based and strictly increasing for the lifetime of a
/// [`SdfPhysicsCommitBarrier`]; `0` is the absent id, so a default-initialised
/// report cannot be mistaken for "step zero ran".
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct SdfSubStepId(u64);

impl SdfSubStepId {
    /// The id no step carries.
    pub const NONE: Self = Self(0);

    /// Wraps a raw id, where `0` is [`Self::NONE`].
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// The raw id.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Whether this is the absent id.
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    /// The id of the step that follows this one.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Zero-based position of this step in the ledger.
    #[must_use]
    pub const fn index(self) -> u64 {
        self.0.saturating_sub(1)
    }
}

impl fmt::Display for SdfSubStepId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "step {}", self.0)
    }
}

/// One admitted sub-step, handed from the commit side to the step side.
///
/// The ticket is the only value [`SdfPhysicsCommitBarrier::step`] accepts: it
/// names the frame, the position inside the frame, the frame's planned length,
/// the monotonic step id, and the step interval. Passing a ticket twice, or
/// passing one the barrier never admitted, is an error rather than a silent
/// re-simulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfSubStepTicket {
    /// Frame the step belongs to.
    pub frame: u64,
    /// Zero-based position of the step inside its frame.
    pub substep: u32,
    /// Sub-steps the frame planned.
    pub steps_in_frame: u32,
    /// Monotonic identity of the step.
    pub step_id: SdfSubStepId,
    /// Step interval, in nanoseconds.
    pub dt_nanos: u64,
}

impl SdfSubStepTicket {
    /// Builds a ticket from explicit values.
    #[must_use]
    pub const fn new(
        frame: u64,
        substep: u32,
        steps_in_frame: u32,
        step_id: SdfSubStepId,
        dt_nanos: u64,
    ) -> Self {
        Self {
            frame,
            substep,
            steps_in_frame,
            step_id,
            dt_nanos,
        }
    }

    /// Adapts the identity a sub-step scheduler hands its body.
    ///
    /// `prism_world`'s scheduler publishes `StepIndex { frame, substep,
    /// absolute, dt_nanos }` and `StepIndex::step_id()` is `absolute + 1`, so a
    /// host glue layer builds the ticket with this constructor and does no
    /// arithmetic of its own. The dependency edge runs one way only (a host
    /// depends on both crates), which is why the argument is a `u64` and not a
    /// `StepIndex`.
    #[must_use]
    pub const fn from_scheduler_step(
        frame: u64,
        substep: u32,
        steps_in_frame: u32,
        step_id: u64,
        dt_nanos: u64,
    ) -> Self {
        Self::new(
            frame,
            substep,
            steps_in_frame,
            SdfSubStepId::new(step_id),
            dt_nanos,
        )
    }

    /// Zero-based absolute index of the step in the barrier ledger.
    #[must_use]
    pub const fn absolute(&self) -> u64 {
        self.step_id.index()
    }
}

/// Why the sub-step ledger refused a commit or a step.
///
/// Every variant is a report: the barrier keeps its previous state, so the
/// caller can either fix the schedule and retry, or abandon the frame with
/// [`SdfPhysicsCommitBarrier::abandon_frame`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfBarrierError {
    /// The current frame was never committed.
    NotCommitted {
        /// Frame the barrier is on.
        frame: u64,
        /// Frame the most recent commit published.
        committed: Option<u64>,
    },
    /// A ticket was committed but never stepped before the next commit.
    PendingStepNotStepped {
        /// The admitted ticket that never ran.
        step_id: SdfSubStepId,
    },
    /// The previous frame still has planned steps that neither ran nor were
    /// abandoned, so committing over it would lose them.
    FrameNotSealed {
        /// Frame that is still open.
        frame: u64,
        /// Steps it planned.
        planned: u32,
        /// Steps it executed.
        executed: u32,
    },
    /// The frame planned more sub-steps than the barrier's own ceiling.
    SubStepCapExceeded {
        /// Frame that was being committed.
        frame: u64,
        /// Steps it planned.
        steps: u32,
        /// Configured ceiling.
        cap: u32,
    },
    /// Every planned sub-step of the frame already ran.
    SubStepsExhausted {
        /// Frame that is exhausted.
        frame: u64,
        /// Steps it planned.
        planned: u32,
    },
    /// The frame was already stepped to completion and is being stepped again.
    FrameAlreadyStepped {
        /// Frame that is exhausted.
        frame: u64,
        /// Steps it executed.
        executed: u32,
    },
    /// The ticket is not the one the barrier admitted.
    StepOutOfOrder {
        /// Ticket the barrier admitted, or the next id when none is admitted.
        expected: SdfSubStepId,
        /// Ticket that was presented.
        got: SdfSubStepId,
    },
    /// The ticket repeats the step that already ran.
    DuplicateStep {
        /// The repeated id.
        step_id: SdfSubStepId,
    },
    /// The ticket's position inside the frame does not match the executed count.
    SubStepMismatch {
        /// Position the ledger expected.
        expected: u32,
        /// Position the ticket carried.
        got: u32,
    },
    /// The ticket belongs to a frame that is no longer current.
    StaleTicket {
        /// Frame the barrier is on.
        frame: u64,
        /// Frame the ticket carried.
        ticket_frame: u64,
    },
    /// The frame ran fewer sub-steps than it planned and was not abandoned.
    MissingSubSteps {
        /// Frame that is short.
        frame: u64,
        /// Steps it planned.
        planned: u32,
        /// Steps it executed.
        executed: u32,
    },
}

impl fmt::Display for SdfBarrierError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NotCommitted { frame, committed } => write!(
                formatter,
                "frame {frame} was not committed (committed {committed:?})"
            ),
            Self::PendingStepNotStepped { step_id } => {
                write!(formatter, "{step_id} was committed but never stepped")
            }
            Self::FrameNotSealed {
                frame,
                planned,
                executed,
            } => write!(
                formatter,
                "frame {frame} is not sealed: {executed} of {planned} sub-steps ran"
            ),
            Self::SubStepCapExceeded { frame, steps, cap } => write!(
                formatter,
                "frame {frame} planned {steps} sub-steps, above the ceiling of {cap}"
            ),
            Self::SubStepsExhausted { frame, planned } => write!(
                formatter,
                "frame {frame} already committed all {planned} sub-steps"
            ),
            Self::FrameAlreadyStepped { frame, executed } => write!(
                formatter,
                "frame {frame} already stepped {executed} sub-steps"
            ),
            Self::StepOutOfOrder { expected, got } => {
                write!(formatter, "expected {expected}, got {got}")
            }
            Self::DuplicateStep { step_id } => write!(formatter, "{step_id} already ran"),
            Self::SubStepMismatch { expected, got } => write!(
                formatter,
                "sub-step position {got} out of order, expected {expected}"
            ),
            Self::StaleTicket {
                frame,
                ticket_frame,
            } => write!(
                formatter,
                "ticket for frame {ticket_frame} presented on frame {frame}"
            ),
            Self::MissingSubSteps {
                frame,
                planned,
                executed,
            } => write!(
                formatter,
                "frame {frame} planned {planned} sub-steps but ran {executed}"
            ),
        }
    }
}

impl std::error::Error for SdfBarrierError {}

/// The commit ledger physics must observe: one committed frame, N sub-steps.
///
/// The host owns one of these as a resource, commits the frame it is about to
/// simulate with [`Self::commit_frame`], and the step system walks the frame's
/// sub-steps through [`Self::commit_step`] / [`Self::step`] /
/// [`Self::finish_frame`]. [`Self::advance`] is the historical one-step commit
/// and keeps a host that runs exactly one physics step per frame unchanged.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfPhysicsCommitBarrier {
    frame: u64,
    committed: Option<u64>,
    steps_planned: u32,
    steps_committed: u32,
    steps_executed: u32,
    steps_abandoned: u32,
    admitted: Option<SdfSubStepId>,
    last_step_id: SdfSubStepId,
    next_step_id: u64,
    substep_cap: u32,
}

impl SdfPhysicsCommitBarrier {
    /// Creates a barrier with no committed frame and no sub-step ceiling.
    ///
    /// A fresh barrier is deliberately *not* ready, so a schedule that runs
    /// physics without ever committing fails on its first tick instead of
    /// passing on an accidental default.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frame: 0,
            committed: None,
            steps_planned: 0,
            steps_committed: 0,
            steps_executed: 0,
            steps_abandoned: 0,
            admitted: None,
            last_step_id: SdfSubStepId::NONE,
            next_step_id: 1,
            substep_cap: u32::MAX,
        }
    }

    /// Creates a barrier that rejects frames planning more than `cap` steps.
    #[must_use]
    pub const fn with_substep_cap(cap: u32) -> Self {
        let mut barrier = Self::new();
        barrier.substep_cap = cap;
        barrier
    }

    /// The frame the next physics tick will run for.
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// The frame the most recent commit published, if any.
    #[must_use]
    pub const fn committed(&self) -> Option<u64> {
        self.committed
    }

    /// Sub-steps the current frame planned.
    #[must_use]
    pub const fn steps_planned(&self) -> u32 {
        self.steps_planned
    }

    /// Sub-steps of the current frame that were given a ticket.
    #[must_use]
    pub const fn steps_committed(&self) -> u32 {
        self.steps_committed
    }

    /// Sub-steps of the current frame that ran to completion.
    #[must_use]
    pub const fn steps_executed(&self) -> u32 {
        self.steps_executed
    }

    /// Sub-steps of the current frame that were abandoned unexecuted.
    #[must_use]
    pub const fn steps_abandoned(&self) -> u32 {
        self.steps_abandoned
    }

    /// The ticket currently admitted, if a step was committed but not yet run.
    #[must_use]
    pub const fn admitted(&self) -> Option<SdfSubStepId> {
        self.admitted
    }

    /// The id of the most recent completed step.
    #[must_use]
    pub const fn last_step_id(&self) -> SdfSubStepId {
        self.last_step_id
    }

    /// The id the next [`Self::commit_step`] will hand out.
    #[must_use]
    pub const fn next_step_id(&self) -> SdfSubStepId {
        SdfSubStepId::new(self.next_step_id)
    }

    /// The configured sub-step ceiling of one frame.
    #[must_use]
    pub const fn substep_cap(&self) -> u32 {
        self.substep_cap
    }

    /// Returns `true` when the current frame has been committed.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        matches!(self.committed, Some(frame) if frame == self.frame)
    }

    /// Returns `true` when the current frame has run every planned step.
    #[must_use]
    pub const fn is_frame_complete(&self) -> bool {
        self.is_ready()
            && self.admitted.is_none()
            && self.steps_executed == self.steps_planned
            && self.steps_abandoned == 0
    }

    /// Commits the next frame and publishes how many sub-steps it will run.
    ///
    /// Fails when the current frame lost a step: either a ticket is admitted
    /// but unrun ([`SdfBarrierError::PendingStepNotStepped`]) or the frame ran
    /// fewer steps than it planned ([`SdfBarrierError::FrameNotSealed`]). A
    /// misordered or short frame therefore cannot be overwritten by the next
    /// commit — it has to be abandoned explicitly, which keeps the loss
    /// observable instead of silent.
    ///
    /// # Errors
    ///
    /// See [`SdfBarrierError`]; the barrier state is unchanged on error.
    pub fn commit_frame(&mut self, steps: u32) -> Result<u64, SdfBarrierError> {
        if self.is_ready() {
            if let Some(step_id) = self.admitted {
                return Err(SdfBarrierError::PendingStepNotStepped { step_id });
            }
            if self.steps_executed.saturating_add(self.steps_abandoned) != self.steps_planned {
                return Err(SdfBarrierError::FrameNotSealed {
                    frame: self.frame,
                    planned: self.steps_planned,
                    executed: self.steps_executed,
                });
            }
        }
        if steps > self.substep_cap {
            return Err(SdfBarrierError::SubStepCapExceeded {
                frame: self.frame.saturating_add(1),
                steps,
                cap: self.substep_cap,
            });
        }
        self.frame = self.frame.saturating_add(1);
        self.committed = Some(self.frame);
        self.steps_planned = steps;
        self.steps_committed = 0;
        self.steps_executed = 0;
        self.steps_abandoned = 0;
        self.admitted = None;
        Ok(self.frame)
    }

    /// Commits the next frame with exactly one sub-step.
    ///
    /// This is what a commit system calls after its atomic commit succeeded,
    /// and it is the historical one-physics-step-per-frame behaviour: any frame
    /// that is still open is abandoned rather than reported, because a
    /// one-step host has no way to fix a short frame and blocking every
    /// subsequent frame would be worse than counting the loss.
    pub fn advance(&mut self) -> u64 {
        self.abandon_frame();
        self.frame = self.frame.saturating_add(1);
        self.committed = Some(self.frame);
        self.steps_planned = 1;
        self.steps_committed = 0;
        self.steps_executed = 0;
        self.steps_abandoned = 0;
        self.admitted = None;
        self.frame
    }

    /// Admits one sub-step of the committed frame.
    ///
    /// # Errors
    ///
    /// * [`SdfBarrierError::NotCommitted`] when no frame was committed;
    /// * [`SdfBarrierError::PendingStepNotStepped`] when the previous ticket
    ///   was never stepped;
    /// * [`SdfBarrierError::SubStepsExhausted`] when the frame already handed
    ///   out every planned ticket.
    pub fn commit_step(&mut self, dt_nanos: u64) -> Result<SdfSubStepTicket, SdfBarrierError> {
        if !self.is_ready() {
            return Err(SdfBarrierError::NotCommitted {
                frame: self.frame,
                committed: self.committed,
            });
        }
        if let Some(step_id) = self.admitted {
            return Err(SdfBarrierError::PendingStepNotStepped { step_id });
        }
        if self.steps_committed >= self.steps_planned {
            return Err(SdfBarrierError::SubStepsExhausted {
                frame: self.frame,
                planned: self.steps_planned,
            });
        }
        let step_id = SdfSubStepId::new(self.next_step_id);
        self.next_step_id = self.next_step_id.saturating_add(1);
        self.steps_committed = self.steps_committed.saturating_add(1);
        let ticket = SdfSubStepTicket::new(
            self.frame,
            self.steps_committed.saturating_sub(1),
            self.steps_planned,
            step_id,
            dt_nanos,
        );
        self.admitted = Some(step_id);
        Ok(ticket)
    }

    /// Marks the admitted ticket's step as completed.
    ///
    /// # Errors
    ///
    /// * [`SdfBarrierError::StaleTicket`] when the ticket is for another frame;
    /// * [`SdfBarrierError::DuplicateStep`] when the ticket repeats a step that
    ///   already ran;
    /// * [`SdfBarrierError::StepOutOfOrder`] when the ticket is not the one
    ///   currently admitted, including a skipped id;
    /// * [`SdfBarrierError::SubStepMismatch`] when the ticket's position is not
    ///   the next one to execute.
    ///
    /// The ledger is unchanged on error, so a retry with the admitted ticket
    /// still succeeds.
    pub fn step(&mut self, ticket: SdfSubStepTicket) -> Result<SdfSubStepId, SdfBarrierError> {
        if ticket.frame != self.frame {
            return Err(SdfBarrierError::StaleTicket {
                frame: self.frame,
                ticket_frame: ticket.frame,
            });
        }
        match self.admitted {
            Some(step_id) if step_id == ticket.step_id => {}
            Some(step_id) => {
                return Err(SdfBarrierError::StepOutOfOrder {
                    expected: step_id,
                    got: ticket.step_id,
                });
            }
            None => {
                if self.last_step_id == ticket.step_id {
                    return Err(SdfBarrierError::DuplicateStep {
                        step_id: ticket.step_id,
                    });
                }
                return Err(SdfBarrierError::StepOutOfOrder {
                    expected: SdfSubStepId::new(self.next_step_id),
                    got: ticket.step_id,
                });
            }
        }
        if ticket.substep != self.steps_executed {
            return Err(SdfBarrierError::SubStepMismatch {
                expected: self.steps_executed,
                got: ticket.substep,
            });
        }
        self.admitted = None;
        self.steps_executed = self.steps_executed.saturating_add(1);
        self.last_step_id = ticket.step_id;
        Ok(ticket.step_id)
    }

    /// Seals the frame and proves every planned sub-step ran.
    ///
    /// # Errors
    ///
    /// [`SdfBarrierError::MissingSubSteps`] when the frame ran fewer steps than
    /// it planned without abandoning them, plus the same commit/step errors as
    /// [`Self::commit_step`].
    pub fn finish_frame(&self) -> Result<u64, SdfBarrierError> {
        if !self.is_ready() {
            return Err(SdfBarrierError::NotCommitted {
                frame: self.frame,
                committed: self.committed,
            });
        }
        if let Some(step_id) = self.admitted {
            return Err(SdfBarrierError::PendingStepNotStepped { step_id });
        }
        if self.steps_executed.saturating_add(self.steps_abandoned) != self.steps_planned {
            return Err(SdfBarrierError::MissingSubSteps {
                frame: self.frame,
                planned: self.steps_planned,
                executed: self.steps_executed,
            });
        }
        Ok(self.frame)
    }

    /// Abandons the steps of the current frame that did not run.
    ///
    /// Returns how many planned steps were dropped. This is the explicit way to
    /// close a frame that failed part-way: the loss is counted once, the frame
    /// becomes sealable, and the next commit is accepted.
    pub fn abandon_frame(&mut self) -> u32 {
        let pending = self
            .steps_planned
            .saturating_sub(self.steps_executed)
            .saturating_sub(self.steps_abandoned);
        self.admitted = None;
        self.steps_abandoned = self.steps_abandoned.saturating_add(pending);
        pending
    }
}

impl Resource for SdfPhysicsCommitBarrier {}

/// The three sets the physics tick occupies in a schedule.
///
/// `Commit` holds no system of this crate: it is the anchor a host puts its own
/// commit system into, so the ordering edge `Commit → Step → Writeback` is
/// expressed once, in [`install_physics_schedule`], instead of being repeated
/// by every host.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SdfPhysicsSet {
    /// Host commit systems; physics observes their result.
    Commit,
    /// Extraction through solve, once per planned sub-step.
    Step,
    /// Component write-back for a driver that did not apply it inline.
    Writeback,
}

impl SystemSet for SdfPhysicsSet {
    fn set_id(&self) -> SystemSetId {
        SystemSetId::with::<Self>(*self as u64)
    }
}

/// Orders the physics sets and installs the two tick systems.
///
/// The systems are placed in [`Phase::FixedUpdate`] because the tick is a fixed
/// timestep step; the phase chain already orders every `FixedUpdate` system
/// after `Update`, and the explicit `Commit → Step` edge orders it after the
/// commit inside whichever phase the host chose.
pub fn install_physics_schedule(schedule: &mut Schedule) -> &mut Schedule {
    schedule
        .configure_set(SdfPhysicsSet::Commit, SetConfig::new())
        .configure_set(
            SdfPhysicsSet::Step,
            SetConfig::new().after(SdfPhysicsSet::Commit),
        )
        .configure_set(
            SdfPhysicsSet::Writeback,
            SetConfig::new().after(SdfPhysicsSet::Step),
        )
        .add_systems(
            (
                sdf_physics_step_system.in_set(SdfPhysicsSet::Step),
                sdf_physics_writeback_system.in_set(SdfPhysicsSet::Writeback),
            )
                .chain()
                .in_phase(Phase::FixedUpdate),
        )
}

/// Marks the current frame as committed with a single sub-step.
///
/// A host registers this (or its own equivalent) in [`SdfPhysicsSet::Commit`]
/// at the end of its streaming commit. A host that runs N steps per frame calls
/// [`sdf_physics_commit_frame`] with N instead; both end up in the same ledger.
pub fn sdf_physics_commit_system(world: &mut World) {
    if let Some(barrier) = world.get_resource_mut::<SdfPhysicsCommitBarrier>() {
        barrier.advance();
    }
}

/// Commits the next frame with an explicit sub-step count.
///
/// This is the sub-step aware replacement for [`sdf_physics_commit_system`]: a
/// fixed-step scheduler that plans N steps calls it once with `N`, and the step
/// system then runs exactly N physics sub-steps. Nothing is committed when the
/// call fails, so a host can report the error and keep the previous frame.
///
/// # Errors
///
/// Returns [`SdfBarrierError`] when no barrier resource exists, when the open
/// frame lost a step, or when `steps` exceeds the barrier's own ceiling.
pub fn sdf_physics_commit_frame(
    world: &mut World,
    steps: u32,
) -> Result<u64, SdfPhysicsCommitFrameError> {
    let Some(mut barrier) = world.get_resource::<SdfPhysicsCommitBarrier>().copied() else {
        return Err(SdfPhysicsCommitFrameError::MissingBarrier);
    };
    let frame = barrier
        .commit_frame(steps)
        .map_err(SdfPhysicsCommitFrameError::Barrier)?;
    world.insert_resource(barrier);
    Ok(frame)
}

/// Why [`sdf_physics_commit_frame`] could not commit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfPhysicsCommitFrameError {
    /// No [`SdfPhysicsCommitBarrier`] resource exists.
    MissingBarrier,
    /// The ledger refused the commit.
    Barrier(SdfBarrierError),
}

impl fmt::Display for SdfPhysicsCommitFrameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MissingBarrier => formatter.write_str("no commit barrier resource"),
            Self::Barrier(error) => write!(formatter, "commit refused: {error}"),
        }
    }
}

impl std::error::Error for SdfPhysicsCommitFrameError {}

/// Runs the whole committed frame: one full physics step per planned sub-step.
///
/// Each sub-step goes through the same sequence a single-frame tick always had
/// — extraction, bodies budget, mirror sync, contact generation, solve, contact
/// and work budgets — and its write-back table is applied immediately, so the
/// next sub-step extracts exactly what the previous one solved. That is what
/// makes "one frame of N steps" bit-identical to "N frames of one step": the
/// only difference is the frame number, not the sequence of physics work.
///
/// The runtime is taken out of the world for the duration of the frame so the
/// systems can pass `&mut World` to extraction and to the write-back without
/// aliasing a resource.
pub fn sdf_physics_step_system(world: &mut World) {
    let Some(mut runtime) = world.remove_resource::<SdfPhysicsRuntime>() else {
        world.insert_resource(SdfPhysicsTickReport {
            failure: Some(SdfPhysicsFailure::NotInitialized),
            ..SdfPhysicsTickReport::default()
        });
        return;
    };
    let terrain = world.remove_resource::<SdfPhysicsTerrain>();
    let Some(mut barrier) = world.get_resource::<SdfPhysicsCommitBarrier>().copied() else {
        runtime.begin_frame(0, 0);
        runtime.fail(SdfPhysicsFailure::MissingCommitBarrier);
        restore(world, runtime, terrain);
        return;
    };

    let planned = barrier.steps_planned();
    runtime.begin_frame(barrier.frame(), planned);
    if barrier.committed() != Some(barrier.frame()) {
        runtime.fail(SdfPhysicsFailure::OrderingViolation {
            frame: barrier.frame(),
            committed: barrier.committed(),
        });
        restore(world, runtime, terrain);
        return;
    }
    if let Err(failure) = runtime.check_budget(SdfPhysicsBudgetKind::SubSteps, u64::from(planned)) {
        runtime.fail(failure);
        restore(world, runtime, terrain);
        return;
    }

    let dt_nanos = runtime.config().dt_nanos();
    let mut aborted = false;
    for _ in 0..planned {
        let ticket = match barrier.commit_step(dt_nanos) {
            Ok(ticket) => ticket,
            Err(error) => {
                runtime.fail(SdfPhysicsFailure::Barrier(error));
                aborted = true;
                break;
            }
        };
        if !runtime.step_substep(world, ticket, terrain.as_ref()) {
            barrier.abandon_frame();
            aborted = true;
            break;
        }
        let (applied, skipped) = apply_writeback(world, runtime.writeback());
        runtime.record_writeback(applied, skipped);
        if let Err(error) = barrier.step(ticket) {
            runtime.fail(SdfPhysicsFailure::Barrier(error));
            aborted = true;
            break;
        }
    }
    runtime.record_abandoned(barrier.steps_abandoned());
    if !aborted && let Err(error) = barrier.finish_frame() {
        runtime.fail(SdfPhysicsFailure::Barrier(error));
    }

    world.insert_resource(barrier);
    restore(world, runtime, terrain);
}

/// Publishes a finished frame's report and runtime back into the world.
fn restore(world: &mut World, runtime: SdfPhysicsRuntime, terrain: Option<SdfPhysicsTerrain>) {
    let report = *runtime.report();
    world.insert_resource(report);
    world.insert_resource(runtime);
    if let Some(terrain) = terrain {
        world.insert_resource(terrain);
    }
}

/// Applies the write-back table to the components.
///
/// This is the only component-writing step and it cannot fail: every row was
/// fully resolved before the sub-step finished, so all that is left is a
/// per-entity store. A row whose entity or component disappeared between
/// extraction and here is skipped and counted, never reported as an error.
/// Returns `(applied, skipped)`.
pub fn apply_writeback(world: &mut World, rows: &[SdfBodyWriteback]) -> (usize, usize) {
    let mut applied = 0usize;
    let mut skipped = 0usize;
    for row in rows {
        let row: SdfBodyWriteback = *row;
        let mut wrote = false;
        if let Some(mut state) = world.get_mut::<SdfBodyState>(row.entity) {
            state.position = row.position;
            state.orientation = row.orientation;
            state.linear_velocity = row.linear_velocity;
            state.angular_velocity = row.angular_velocity;
            wrote = true;
        }
        if let Some(mut flag) = world.get_mut::<SdfSleepFlag>(row.entity) {
            flag.sleeping = row.sleeping;
        }
        if wrote {
            applied = applied.saturating_add(1);
        } else {
            skipped = skipped.saturating_add(1);
        }
    }
    (applied, skipped)
}

/// Applies the write-back table when the step system did not already do it.
///
/// [`sdf_physics_step_system`] applies each sub-step's table immediately
/// because the next sub-step has to extract the solved state. A schedule that
/// runs only this system after a step-inline frame therefore observes no second
/// write: the guard makes the write-back exactly-once instead of idempotent by
/// luck.
pub fn sdf_physics_writeback_system(world: &mut World) {
    let Some(mut runtime) = world.remove_resource::<SdfPhysicsRuntime>() else {
        return;
    };
    if runtime.writeback_applied() {
        world.insert_resource(runtime);
        return;
    }
    let (applied, skipped) = apply_writeback(world, runtime.writeback());
    runtime.record_writeback(applied, skipped);
    world.insert_resource(*runtime.report());
    world.insert_resource(runtime);
}
