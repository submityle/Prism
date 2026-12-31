//! Shared fixtures for the world-frame tests.
//!
//! Every fixture is a recording stage: it keeps the callbacks it received and
//! answers with receipts the test dictates. That way a test can assert on the
//! frame's order, on the budget it charged, and on the partial report a failure
//! produced, without depending on any subsystem's internal algorithms.
#![allow(
    dead_code,
    reason = "shared fixtures: every test binary uses a different subset"
)]

extern crate alloc;

use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt;

use prism_world::fixed_step::{
    FixedStepBudget, FixedStepClock, FramePass, FramePlan, FrameSeal, StepIndex,
};
use prism_world_frame::{
    PhysicsFrameReceipt, PhysicsSealReceipt, PhysicsStepReceipt, ResidencyReceipt,
    SimulationStepReceipt, StreamingPassReceipt, WorldFrameBudget, WorldFrameDriver,
    WorldFramePassKind, WorldFramePhysics, WorldFrameResidency, WorldFrameSimulator,
    WorldFrameStageError, WorldFrameStreaming, WorldFrameStreamingPhase,
};

/// Length of one fixed step, in nanoseconds.
pub const STEP_NANOS: u64 = 10_000_000;

/// One call a fixture observed, in the order the frame made it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogEntry {
    /// The frame was opened.
    Begin(u64),
    /// A physics sub-step ran.
    Physics(u32),
    /// A simulation sub-step ran.
    Simulation(u32),
    /// A streaming pass ran for the given frame.
    Stream(u64),
    /// A residency plan was derived for the given frame.
    Residency(u64),
    /// The frame was sealed.
    Seal(u64),
}

/// A shared call log.
pub type Log = Rc<RefCell<Vec<LogEntry>>>;

/// An empty call log.
pub fn log() -> Log {
    Rc::new(RefCell::new(Vec::new()))
}

/// The entries a log holds.
pub fn entries(log: &Log) -> Vec<LogEntry> {
    log.borrow().clone()
}

/// A clock with a ten-millisecond step and room for `max_substeps` sub-steps.
pub fn clock(max_substeps: u32) -> FixedStepClock {
    let budget = FixedStepBudget::new(max_substeps, 4_096, 250_000_000, 1);
    let outcome = FixedStepClock::new(STEP_NANOS, budget);
    match outcome {
        Ok(clock) => clock,
        Err(_) => panic!("the fixture clock is valid by construction"),
    }
}

/// A stage failure the fixtures raise on request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TestError(&'static str);

impl TestError {
    /// A failure with a stable code.
    pub const fn new(code: &'static str) -> Self {
        Self(code)
    }
}

impl WorldFrameStageError for TestError {
    fn code(&self) -> &'static str {
        self.0
    }
}

impl fmt::Display for TestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "fixture failure: {}", self.0)
    }
}

impl std::error::Error for TestError {}

/// A recording simulation stage.
pub struct FakeSimulation {
    /// Sub-steps that returned a receipt.
    pub steps: Vec<StepIndex>,
    /// Sub-step index that fails instead of stepping.
    pub fail_at: Option<u32>,
    /// Work declared before each step.
    pub work: u64,
    /// Work reported after each step.
    pub actual: u64,
    /// Output records reported per step.
    pub records: u32,
    /// Dirty regions reported per step.
    pub regions: u32,
    /// Shared call log.
    pub log: Log,
}

impl FakeSimulation {
    /// A stage that declares and reports `work` units per step.
    pub fn new(work: u64) -> Self {
        Self {
            steps: Vec::new(),
            fail_at: None,
            work,
            actual: work,
            records: 0,
            regions: 0,
            log: log(),
        }
    }

    /// Shares `log` with the other fixtures.
    #[must_use]
    pub fn with_log(mut self, log: &Log) -> Self {
        self.log = Rc::clone(log);
        self
    }
}

impl WorldFrameSimulator for FakeSimulation {
    type Error = TestError;

    fn step_work(&self, _step: &StepIndex) -> u64 {
        self.work
    }

    fn step(&mut self, step: StepIndex) -> Result<SimulationStepReceipt, Self::Error> {
        self.log
            .borrow_mut()
            .push(LogEntry::Simulation(step.substep));
        if self.fail_at == Some(step.substep) {
            return Err(TestError::new("simulation_failed"));
        }
        self.steps.push(step);
        Ok(SimulationStepReceipt {
            work_units: self.actual,
            output_records: self.records,
            dirty_regions: self.regions,
        })
    }
}

/// A recording physics stage.
pub struct FakePhysics {
    /// Frames opened, in order.
    pub begins: Vec<FramePlan>,
    /// Sub-steps that returned a receipt.
    pub steps: Vec<StepIndex>,
    /// Seals observed, in order.
    pub seals: Vec<FrameSeal>,
    /// Sub-step index that fails instead of stepping.
    pub fail_at: Option<u32>,
    /// Whether opening the frame fails.
    pub fail_begin: bool,
    /// Whether sealing the frame fails.
    pub fail_seal: bool,
    /// Work declared before each step.
    pub work: u64,
    /// Work reported after each step.
    pub actual: u64,
    /// Shared call log.
    pub log: Log,
    /// Frame number the open receipt reports instead of the planned one.
    pub frame_override: Option<u64>,
    /// Sub-step count the open receipt reports instead of the planned one.
    pub planned_override: Option<u32>,
    /// Executed count the seal reports instead of the observed one.
    pub seal_executed_override: Option<u32>,
    next_ticket: u64,
}

impl FakePhysics {
    /// A stage that declares and reports `work` units per step.
    pub fn new(work: u64) -> Self {
        Self {
            begins: Vec::new(),
            steps: Vec::new(),
            seals: Vec::new(),
            fail_at: None,
            fail_begin: false,
            fail_seal: false,
            work,
            actual: work,
            log: log(),
            frame_override: None,
            planned_override: None,
            seal_executed_override: None,
            next_ticket: 1,
        }
    }

    /// Shares `log` with the other fixtures.
    #[must_use]
    pub fn with_log(mut self, log: &Log) -> Self {
        self.log = Rc::clone(log);
        self
    }
}

impl WorldFramePhysics for FakePhysics {
    type Error = TestError;

    fn step_work(&self, _step: &StepIndex) -> u64 {
        self.work
    }

    fn begin_frame(&mut self, plan: FramePlan) -> Result<PhysicsFrameReceipt, Self::Error> {
        self.log.borrow_mut().push(LogEntry::Begin(plan.frame));
        if self.fail_begin {
            return Err(TestError::new("physics_begin_failed"));
        }
        self.begins.push(plan);
        Ok(PhysicsFrameReceipt {
            frame: self.frame_override.unwrap_or(plan.frame),
            steps_planned: self.planned_override.unwrap_or(plan.steps),
        })
    }

    fn step(&mut self, step: StepIndex) -> Result<PhysicsStepReceipt, Self::Error> {
        self.log.borrow_mut().push(LogEntry::Physics(step.substep));
        if self.fail_at == Some(step.substep) {
            return Err(TestError::new("physics_step_failed"));
        }
        self.steps.push(step);
        let ticket = self.next_ticket;
        self.next_ticket = self.next_ticket.saturating_add(1);
        Ok(PhysicsStepReceipt {
            ticket_id: ticket,
            work_units: self.actual,
        })
    }

    fn end_frame(&mut self, seal: FrameSeal) -> Result<PhysicsSealReceipt, Self::Error> {
        self.log.borrow_mut().push(LogEntry::Seal(seal.frame));
        if self.fail_seal {
            return Err(TestError::new("physics_seal_failed"));
        }
        self.seals.push(seal);
        Ok(PhysicsSealReceipt {
            steps_executed: self.seal_executed_override.unwrap_or(seal.physics_steps),
            steps_abandoned: 0,
        })
    }
}

/// A recording streaming stage.
pub struct FakeStreaming {
    /// Passes observed, in order.
    pub passes: Vec<FramePass>,
    /// Kind of each observed pass.
    pub kinds: Vec<WorldFramePassKind>,
    /// Whether the frame's last pass reports a commit.
    pub commit_final: bool,
    /// Whether a mid-frame pass reports a commit; always a contract violation.
    pub commit_interim: bool,
    /// Whether the stage serves mid-frame passes.
    pub interim: bool,
    /// Whether a pass fails.
    pub fail: bool,
    /// Work declared before each pass.
    pub work: u64,
    /// Work reported after each pass.
    pub actual: u64,
    /// Cells reported as published.
    pub cells: u32,
    /// Trees reported as published.
    pub trees: u32,
    /// Phases reported by every pass; `None` reports the canonical prefix.
    pub phases: Option<Vec<WorldFrameStreamingPhase>>,
    /// Shared call log.
    pub log: Log,
}

impl FakeStreaming {
    /// A stage that declares and reports `work` units per pass.
    pub fn new(work: u64) -> Self {
        Self {
            passes: Vec::new(),
            kinds: Vec::new(),
            commit_final: true,
            commit_interim: false,
            interim: false,
            fail: false,
            work,
            actual: work,
            cells: 0,
            trees: 0,
            phases: None,
            log: log(),
        }
    }

    /// Shares `log` with the other fixtures.
    #[must_use]
    pub fn with_log(mut self, log: &Log) -> Self {
        self.log = Rc::clone(log);
        self
    }

    /// The phases a pass reports when none is scripted.
    fn canonical(&self, commits: bool) -> Vec<WorldFrameStreamingPhase> {
        match &self.phases {
            Some(phases) => phases.clone(),
            None => {
                if commits {
                    WorldFrameStreamingPhase::ORDER.to_vec()
                } else {
                    let order = WorldFrameStreamingPhase::ORDER;
                    order
                        .get(..3)
                        .map_or_else(Vec::new, <[WorldFrameStreamingPhase]>::to_vec)
                }
            }
        }
    }
}

impl WorldFrameStreaming for FakeStreaming {
    type Error = TestError;
    type Demand = ();

    fn supports_interim(&self) -> bool {
        self.interim
    }

    fn pass_work(&self, _pass: &FramePass, _kind: WorldFramePassKind) -> u64 {
        self.work
    }

    fn pass(
        &mut self,
        pass: FramePass,
        kind: WorldFramePassKind,
        _demand: &(),
    ) -> Result<StreamingPassReceipt, Self::Error> {
        self.log.borrow_mut().push(LogEntry::Stream(pass.frame));
        if self.fail {
            return Err(TestError::new("streaming_failed"));
        }
        self.passes.push(pass);
        self.kinds.push(kind);
        let commits = if kind == WorldFramePassKind::Final {
            self.commit_final
        } else {
            self.commit_interim
        };
        let phases = self.canonical(commits);
        Ok(StreamingPassReceipt {
            phases,
            commit_attempted: commits,
            committed_cells: self.cells,
            committed_trees: self.trees,
            work_units: self.actual,
            deferred: 0,
        })
    }
}

/// A recording residency stage.
pub struct FakeResidency {
    /// Frames planned, in order.
    pub frames: Vec<u64>,
    /// Whether a plan fails.
    pub fail: bool,
    /// Work declared before each plan.
    pub work: u64,
    /// Work reported after each plan.
    pub actual: u64,
    /// Clusters evaluated per plan.
    pub clusters: u32,
    /// Digest reported per plan.
    pub digest: u64,
    /// Shared call log.
    pub log: Log,
}

impl FakeResidency {
    /// A stage that declares and reports `work` units per plan.
    pub fn new(work: u64) -> Self {
        Self {
            frames: Vec::new(),
            fail: false,
            work,
            actual: work,
            clusters: 0,
            digest: 0,
            log: log(),
        }
    }

    /// Shares `log` with the other fixtures.
    #[must_use]
    pub fn with_log(mut self, log: &Log) -> Self {
        self.log = Rc::clone(log);
        self
    }
}

impl WorldFrameResidency for FakeResidency {
    type Error = TestError;
    type View = ();

    fn plan_work(&self, _view: &()) -> u64 {
        self.work
    }

    fn plan(&mut self, frame: u64, _view: &()) -> Result<ResidencyReceipt, Self::Error> {
        self.log.borrow_mut().push(LogEntry::Residency(frame));
        if self.fail {
            return Err(TestError::new("residency_failed"));
        }
        self.frames.push(frame);
        Ok(ResidencyReceipt {
            clusters: self.clusters,
            switches: 0,
            requests: 0,
            work_units: self.actual,
            digest: self.digest,
        })
    }
}

/// A driver over the recording fixtures.
pub type TestDriver = WorldFrameDriver<FakeSimulation, FakePhysics, FakeStreaming, FakeResidency>;

/// A driver over the recording fixtures with the given clock and budget.
pub fn driver(max_substeps: u32, budget: WorldFrameBudget) -> TestDriver {
    driver_with_log(max_substeps, budget, &log())
}

/// A driver over the recording fixtures that writes every callback to `log`.
pub fn driver_with_log(max_substeps: u32, budget: WorldFrameBudget, log: &Log) -> TestDriver {
    WorldFrameDriver::new(
        clock(max_substeps),
        budget,
        FakeSimulation::new(1).with_log(log),
        FakePhysics::new(1).with_log(log),
        FakeStreaming::new(1).with_log(log),
        FakeResidency::new(1).with_log(log),
    )
}

/// A driver over caller-supplied fixtures.
pub fn composed(
    max_substeps: u32,
    budget: WorldFrameBudget,
    simulation: FakeSimulation,
    physics: FakePhysics,
    streaming: FakeStreaming,
    residency: FakeResidency,
) -> TestDriver {
    WorldFrameDriver::new(
        clock(max_substeps),
        budget,
        simulation,
        physics,
        streaming,
        residency,
    )
}

/// A driver over caller-supplied fixtures with an explicit streaming stride.
pub fn composed_with_stride(
    max_substeps: u32,
    budget: WorldFrameBudget,
    stride: u32,
    simulation: FakeSimulation,
    physics: FakePhysics,
    streaming: FakeStreaming,
    residency: FakeResidency,
) -> TestDriver {
    WorldFrameDriver::new(
        clock(max_substeps),
        budget,
        simulation,
        physics,
        streaming,
        residency,
    )
    .with_streaming_stride(stride)
}

/// Runs the origin frame, which admits no sub-step.
pub fn prime<Sim, Phy, Str, Res>(driver: &mut WorldFrameDriver<Sim, Phy, Str, Res>)
where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming<Demand = ()>,
    Res: WorldFrameResidency<View = ()>,
{
    prime_with(driver, &(), &());
}

/// Runs the origin frame with whatever demand and view the stages take.
pub fn prime_with<Sim, Phy, Str, Res>(
    driver: &mut WorldFrameDriver<Sim, Phy, Str, Res>,
    demand: &Str::Demand,
    view: &Res::View,
) where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming,
    Res: WorldFrameResidency,
{
    let outcome = driver.advance(STEP_NANOS, demand, view);
    assert!(outcome.is_ok());
}

/// A clock with a ten-millisecond step and an explicit pending-time ceiling.
pub fn clock_with(max_substeps: u32, max_pending_nanos: u64) -> FixedStepClock {
    let budget = FixedStepBudget::new(max_substeps, 4_096, max_pending_nanos, 1);
    let outcome = FixedStepClock::new(STEP_NANOS, budget);
    match outcome {
        Ok(clock) => clock,
        Err(_) => panic!("the fixture clock is valid by construction"),
    }
}

/// A driver over the recording fixtures with an explicit pending-time ceiling.
pub fn stalling_driver(max_substeps: u32, max_pending_nanos: u64) -> TestDriver {
    WorldFrameDriver::new(
        clock_with(max_substeps, max_pending_nanos),
        WorldFrameBudget::UNLIMITED,
        FakeSimulation::new(1),
        FakePhysics::new(1),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    )
}
