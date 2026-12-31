//! Stage contracts the driver composes.
//!
//! The driver owns no algorithm. It decides *when* each subsystem runs, *how
//! much* each subsystem may spend, and *what happens* when one of them fails;
//! the subsystems themselves are reached only through these traits. That keeps
//! the frame order testable without a world, and it lets a host link the frame
//! with any single subsystem present.
//!
//! Every stage is optional. Each trait has a blanket-free implementation for
//! `()`, which reports [`WorldFrameStage::is_present`] as `false`, spends
//! nothing and never fails — so `WorldFrameDriver<(), (), (), ()>` is a valid
//! fixed-step frame that does no subsystem work at all.

use alloc::vec::Vec;
use core::convert::Infallible;
use core::fmt::Debug;

use prism_world::fixed_step::{FramePass, FramePlan, FrameSeal, StepIndex};

/// What a stage already published when it failed.
///
/// A stage reports this only when its failure left externally visible state
/// behind; the driver uses it to decide the frame's [`crate::WorldFrameRollback`]
/// instead of guessing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorldFramePublished {
    /// Cells that reached the committed world.
    pub cells: u32,
    /// Scene trees that reached the committed world.
    pub trees: u32,
}

/// The failure surface of one stage.
///
/// A stage error must describe itself twice: with a stable code the frame
/// report can carry without formatting, and — when it applies — with the
/// amount of state it published before failing.
pub trait WorldFrameStageError: Debug {
    /// Stable, machine-readable failure code.
    fn code(&self) -> &'static str;

    /// State the stage published before it failed, if any.
    fn published(&self) -> Option<WorldFramePublished> {
        None
    }
}

impl WorldFrameStageError for Infallible {
    fn code(&self) -> &'static str {
        "infallible"
    }
}

/// One phase of a streaming pass, mirroring the streaming tick's own order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum WorldFrameStreamingPhase {
    /// Collect the sectors the frame demands.
    Demand,
    /// Admit I/O for the demanded sectors.
    IoAdmission,
    /// Drain completions.
    Completion,
    /// Publish the committed truth — the only publishing phase.
    Commit,
    /// Run the post-commit physics hook.
    Physics,
}

impl WorldFrameStreamingPhase {
    /// The phases a streaming pass must report, in order
    /// (`StreamingTickPhase::ORDER`, `pkg/prism_world/src/streaming_tick.rs`).
    pub const ORDER: [Self; 5] = [
        Self::Demand,
        Self::IoAdmission,
        Self::Completion,
        Self::Commit,
        Self::Physics,
    ];

    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Demand => "demand",
            Self::IoAdmission => "io_admission",
            Self::Completion => "completion",
            Self::Commit => "commit",
            Self::Physics => "physics",
        }
    }

    /// Whether this phase publishes world truth.
    pub const fn publishes(self) -> bool {
        matches!(self, Self::Commit)
    }
}

/// Which streaming pass a frame boundary is running.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum WorldFramePassKind {
    /// A mid-frame pass: it may not publish.
    Interim,
    /// The frame's last pass: it is the only pass allowed to publish.
    Final,
}

impl WorldFramePassKind {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Interim => "interim",
            Self::Final => "final",
        }
    }

    /// Whether this pass may publish world truth.
    pub const fn publishes(self) -> bool {
        matches!(self, Self::Final)
    }
}

/// What one world simulation sub-step spent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SimulationStepReceipt {
    /// Work units the simulation consumed.
    pub work_units: u64,
    /// Output records the simulation produced.
    pub output_records: u32,
    /// Dirty regions the simulation marked.
    pub dirty_regions: u32,
}

impl SimulationStepReceipt {
    /// A receipt that spent and produced nothing.
    pub const EMPTY: Self = Self {
        work_units: 0,
        output_records: 0,
        dirty_regions: 0,
    };
}

/// What opening a frame on the physics stage returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsFrameReceipt {
    /// Frame number the physics ledger committed.
    pub frame: u64,
    /// Sub-steps the physics ledger admitted for that frame.
    pub steps_planned: u32,
}

/// What one physics sub-step spent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PhysicsStepReceipt {
    /// Barrier ticket id the sub-step ran under.
    pub ticket_id: u64,
    /// Work units the physics step consumed.
    pub work_units: u64,
}

impl PhysicsStepReceipt {
    /// A receipt that spent nothing on no ticket.
    pub const EMPTY: Self = Self {
        ticket_id: 0,
        work_units: 0,
    };
}

/// What sealing a frame on the physics stage returned.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PhysicsSealReceipt {
    /// Sub-steps the ledger executed.
    pub steps_executed: u32,
    /// Sub-steps the ledger explicitly abandoned.
    pub steps_abandoned: u32,
}

impl PhysicsSealReceipt {
    /// A receipt that executed and abandoned nothing.
    pub const EMPTY: Self = Self {
        steps_executed: 0,
        steps_abandoned: 0,
    };
}

/// What one streaming pass spent and published.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StreamingPassReceipt {
    /// Phases the pass ran, in the order it ran them.
    pub phases: Vec<WorldFrameStreamingPhase>,
    /// Whether the pass attempted the atomic publish.
    pub commit_attempted: bool,
    /// Cells the pass published.
    pub committed_cells: u32,
    /// Scene trees the pass published.
    pub committed_trees: u32,
    /// Work units the pass consumed.
    pub work_units: u64,
    /// Demand entries the pass deferred.
    pub deferred: u32,
}

impl StreamingPassReceipt {
    /// A receipt for a pass that ran no phase and published nothing.
    pub fn empty() -> Self {
        Self::default()
    }
}

/// What one residency plan spent and selected.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResidencyReceipt {
    /// Clusters the plan considered.
    pub clusters: u32,
    /// Level switches the plan selected.
    pub switches: u32,
    /// Load requests the plan generated.
    pub requests: u32,
    /// Work units the plan consumed.
    pub work_units: u64,
    /// Deterministic digest of the plan, for cross-run comparison.
    pub digest: u64,
}

impl ResidencyReceipt {
    /// A receipt that selected and requested nothing.
    pub const EMPTY: Self = Self {
        clusters: 0,
        switches: 0,
        requests: 0,
        work_units: 0,
        digest: 0,
    };
}

/// The world simulation stage.
pub trait WorldFrameSimulator {
    /// Failure surface of this stage.
    type Error: WorldFrameStageError;

    /// Whether a simulation stage is installed.
    fn is_present(&self) -> bool {
        true
    }

    /// Work units this stage will charge for `step`, declared before it runs.
    fn step_work(&self, step: &StepIndex) -> u64;

    /// Runs the simulation tick of one fixed sub-step.
    ///
    /// # Errors
    ///
    /// Returns the stage's own error, which the driver turns into a frame
    /// failure with an explicit rollback.
    fn step(&mut self, step: StepIndex) -> Result<SimulationStepReceipt, Self::Error>;
}

/// The physics sub-step stage.
///
/// The frame opens it once, steps it once per sub-step, and seals it once —
/// matching the `commit → step → seal` state machine of the barrier it wraps.
pub trait WorldFramePhysics {
    /// Failure surface of this stage.
    type Error: WorldFrameStageError;

    /// Whether a physics stage is installed.
    fn is_present(&self) -> bool {
        true
    }

    /// Work units this stage will charge for `step`, declared before it runs.
    fn step_work(&self, step: &StepIndex) -> u64;

    /// Opens the frame and returns the admitted sub-step count.
    ///
    /// # Errors
    ///
    /// Returns the stage's own error; the driver reports it at
    /// [`crate::WorldFrameStage::Prepare`].
    fn begin_frame(&mut self, plan: FramePlan) -> Result<PhysicsFrameReceipt, Self::Error>;

    /// Runs one physics sub-step.
    ///
    /// # Errors
    ///
    /// Returns the stage's own error; the driver reports it at
    /// [`crate::WorldFrameStage::Physics`].
    fn step(&mut self, step: StepIndex) -> Result<PhysicsStepReceipt, Self::Error>;

    /// Seals the frame.
    ///
    /// This runs on the abort path as well, so an implementation must accept a
    /// short frame — abandoning the remainder and sealing — rather than refuse.
    ///
    /// # Errors
    ///
    /// Returns the stage's own error; the driver reports it at
    /// [`crate::WorldFrameStage::Seal`].
    fn end_frame(&mut self, seal: FrameSeal) -> Result<PhysicsSealReceipt, Self::Error>;
}

/// The streaming stage.
pub trait WorldFrameStreaming {
    /// Failure surface of this stage.
    type Error: WorldFrameStageError;

    /// Demand the host passes to every pass of the frame.
    type Demand: ?Sized;

    /// Whether a streaming stage is installed.
    fn is_present(&self) -> bool {
        true
    }

    /// Whether the stage can run a mid-frame pass that does not publish.
    ///
    /// A stage whose only pass publishes — which is the case for a wrapper over
    /// the streaming tick's single atomic commit — returns `false`; the driver
    /// then refuses a `streaming_stride` that would ask for a mid-frame pass.
    fn supports_interim(&self) -> bool {
        false
    }

    /// Work units this stage will charge for a pass, declared before it runs.
    fn pass_work(&self, pass: &FramePass, kind: WorldFramePassKind) -> u64;

    /// Runs one streaming pass at a fixed-step boundary.
    ///
    /// # Errors
    ///
    /// Returns the stage's own error; the driver reports it at
    /// [`crate::WorldFrameStage::Stream`].
    fn pass(
        &mut self,
        pass: FramePass,
        kind: WorldFramePassKind,
        demand: &Self::Demand,
    ) -> Result<StreamingPassReceipt, Self::Error>;
}

/// The residency and HLOD stage.
pub trait WorldFrameResidency {
    /// Failure surface of this stage.
    type Error: WorldFrameStageError;

    /// View the host passes to the frame's residency plan.
    type View: ?Sized;

    /// Whether a residency stage is installed.
    fn is_present(&self) -> bool {
        true
    }

    /// Work units this stage will charge for a plan, declared before it runs.
    fn plan_work(&self, view: &Self::View) -> u64;

    /// Selects residency levels and generates load requests for one frame.
    ///
    /// # Errors
    ///
    /// Returns the stage's own error; the driver reports it at
    /// [`crate::WorldFrameStage::Residency`]. An implementation must derive the
    /// whole plan before mutating any state so a rejected plan is a no-op.
    fn plan(&mut self, frame: u64, view: &Self::View) -> Result<ResidencyReceipt, Self::Error>;
}

impl WorldFrameSimulator for () {
    type Error = Infallible;

    fn is_present(&self) -> bool {
        false
    }

    fn step_work(&self, _step: &StepIndex) -> u64 {
        0
    }

    fn step(&mut self, _step: StepIndex) -> Result<SimulationStepReceipt, Self::Error> {
        Ok(SimulationStepReceipt::EMPTY)
    }
}

impl WorldFramePhysics for () {
    type Error = Infallible;

    fn is_present(&self) -> bool {
        false
    }

    fn step_work(&self, _step: &StepIndex) -> u64 {
        0
    }

    fn begin_frame(&mut self, _plan: FramePlan) -> Result<PhysicsFrameReceipt, Self::Error> {
        Ok(PhysicsFrameReceipt {
            frame: 0,
            steps_planned: 0,
        })
    }

    fn step(&mut self, _step: StepIndex) -> Result<PhysicsStepReceipt, Self::Error> {
        Ok(PhysicsStepReceipt::EMPTY)
    }

    fn end_frame(&mut self, _seal: FrameSeal) -> Result<PhysicsSealReceipt, Self::Error> {
        Ok(PhysicsSealReceipt::EMPTY)
    }
}

impl WorldFrameStreaming for () {
    type Error = Infallible;
    type Demand = ();

    fn is_present(&self) -> bool {
        false
    }

    fn pass_work(&self, _pass: &FramePass, _kind: WorldFramePassKind) -> u64 {
        0
    }

    fn pass(
        &mut self,
        _pass: FramePass,
        _kind: WorldFramePassKind,
        _demand: &Self::Demand,
    ) -> Result<StreamingPassReceipt, Self::Error> {
        Ok(StreamingPassReceipt::empty())
    }
}

impl WorldFrameResidency for () {
    type Error = Infallible;
    type View = ();

    fn is_present(&self) -> bool {
        false
    }

    fn plan_work(&self, _view: &Self::View) -> u64 {
        0
    }

    fn plan(&mut self, _frame: u64, _view: &Self::View) -> Result<ResidencyReceipt, Self::Error> {
        Ok(ResidencyReceipt::EMPTY)
    }
}
