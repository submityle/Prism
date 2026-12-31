//! The per-frame report.
//!
//! The report is the frame's whole observable output. It is derived only from
//! the clock's own [`FrameStepReport`] plus the receipts the stages returned, so
//! two runs over the same input sequence produce byte-identical reports.

use alloc::vec::Vec;

use prism_world::fixed_step::{FixedAlpha, FrameStepReport, StepDrops, StepIndex};

use crate::budget::{WorldFrameWorkDimension, WorldFrameWorkSnapshot};
use crate::stage::WorldFrameStage;
use crate::traits::{RegionRebuildReceipt, WorldFrameStreamingPhase};

/// One executed fixed sub-step and what each stage spent on it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldFrameSubStep {
    /// The clock's index for this sub-step.
    pub index: StepIndex,
    /// Barrier ticket id the physics stage ran this sub-step under.
    pub ticket_id: u64,
    /// Physics work units charged for this sub-step.
    pub physics_work: u64,
    /// Simulation work units charged for this sub-step.
    pub simulation_work: u64,
    /// Simulation output records for this sub-step.
    pub simulation_records: u32,
}

/// Whether the frame reached its tail: the streaming commit and the residency
/// plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldFrameTail {
    /// The tail ran to completion.
    Ran,
    /// The tail did not run.
    Skipped(WorldFrameTailSkip),
}

impl Default for WorldFrameTail {
    fn default() -> Self {
        Self::Skipped(WorldFrameTailSkip::NoSubSteps)
    }
}

impl WorldFrameTail {
    /// Whether the tail ran.
    pub const fn ran(self) -> bool {
        matches!(self, Self::Ran)
    }
}

/// Why the frame tail did not run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldFrameTailSkip {
    /// The clock refused the frame, so there was no tail.
    ClockRejected,
    /// The frame planned no sub-step, so no streaming boundary existed.
    NoSubSteps,
    /// The frame failed before its final streaming pass completed.
    Aborted,
}

impl WorldFrameTailSkip {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ClockRejected => "clock_rejected",
            Self::NoSubSteps => "no_sub_steps",
            Self::Aborted => "aborted",
        }
    }
}

/// Aggregated world simulation spend.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorldFrameSimulationSummary {
    /// Sub-steps the simulation ran.
    pub steps: u32,
    /// Work units the simulation consumed.
    pub work_units: u64,
    /// Output records the simulation produced.
    pub output_records: u64,
    /// Dirty regions the simulation marked.
    pub dirty_regions: u64,
}

/// Aggregated physics sub-step spend.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorldFramePhysicsSummary {
    /// Sub-steps the physics stage ran.
    pub steps: u32,
    /// Work units the physics stage consumed.
    pub work_units: u64,
    /// First barrier ticket id of the frame.
    pub first_ticket: u64,
    /// Last barrier ticket id of the frame.
    pub last_ticket: u64,
    /// Sub-steps the ledger abandoned when the frame was sealed.
    pub abandoned: u32,
    /// Whether the stage was sealed.
    pub sealed: bool,
}

/// Aggregated streaming spend.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WorldFrameStreamingSummary {
    /// Passes the frame offered.
    pub passes: u32,
    /// Passes that were mid-frame and could not publish.
    pub interim: u32,
    /// Passes that attempted the atomic publish.
    pub commits: u32,
    /// Cells published this frame.
    pub committed_cells: u32,
    /// Scene trees published this frame.
    pub committed_trees: u32,
    /// Work units streaming consumed.
    pub work_units: u64,
    /// Demand entries streaming deferred.
    pub deferred: u32,
    /// Every phase the frame's passes reported, in first-seen order.
    pub phases: Vec<WorldFrameStreamingPhase>,
}

/// Aggregated residency spend.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorldFrameResidencySummary {
    /// Clusters the plan considered.
    pub clusters: u32,
    /// Level switches the plan selected.
    pub switches: u32,
    /// Load requests the plan generated.
    pub requests: u32,
    /// Work units residency consumed.
    pub work_units: u64,
    /// Deterministic digest of the plan.
    pub digest: u64,
}

/// Everything one world frame did, in the order it did it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorldFrameReport {
    /// Frame number the clock assigned.
    pub frame: u64,
    /// Whether this frame is the clock's origin frame.
    pub origin: bool,
    /// Whether the clock considered the frame idle.
    pub idle: bool,
    /// Time admitted into the accumulator this frame.
    pub delta_nanos: u64,
    /// Accumulated time the clock admitted.
    pub admitted_nanos: u64,
    /// Sub-steps the clock was asked for.
    pub steps_requested: u64,
    /// Sub-steps the clock planned.
    pub steps_planned: u32,
    /// Sub-steps that completed every stage.
    pub steps_executed: u32,
    /// Sub-steps that were abandoned mid-frame.
    pub steps_aborted: u32,
    /// Absolute index of the frame's first sub-step.
    pub first_step: u64,
    /// Accumulator remainder after the frame, in nanoseconds.
    pub accumulator_nanos: u64,
    /// Interpolation factor for presentation.
    pub alpha: FixedAlpha,
    /// Presentation timestamp, in nanoseconds.
    pub presentation_nanos: u64,
    /// Everything the clock dropped this frame.
    pub drops: StepDrops,
    /// Every stage the frame entered, each once, in first-entry order.
    pub stage_order: Vec<WorldFrameStage>,
    /// The frame's executed sub-steps.
    pub substeps: Vec<WorldFrameSubStep>,
    /// Charged work per dimension.
    pub work: WorldFrameWorkSnapshot,
    /// Simulation spend.
    pub simulation: WorldFrameSimulationSummary,
    /// Physics spend.
    pub physics: WorldFramePhysicsSummary,
    /// Streaming spend.
    pub streaming: WorldFrameStreamingSummary,
    /// Terrain write-back and region rebuild, when the stage ran.
    ///
    /// A frame whose terrain stage ran is recorded even when it changed nothing
    /// (a receipt of zeros), so "no erosion output" is an assertion about
    /// counters rather than an absence in the report.
    pub region: Option<RegionRebuildReceipt>,
    /// Residency plan, when the tail ran.
    pub residency: Option<WorldFrameResidencySummary>,
    /// Whether the frame reached its tail.
    pub tail: WorldFrameTail,
}

impl Default for WorldFrameReport {
    fn default() -> Self {
        Self {
            frame: 0,
            origin: false,
            idle: false,
            delta_nanos: 0,
            admitted_nanos: 0,
            steps_requested: 0,
            steps_planned: 0,
            steps_executed: 0,
            steps_aborted: 0,
            first_step: 0,
            accumulator_nanos: 0,
            alpha: FixedAlpha::ZERO,
            presentation_nanos: 0,
            drops: StepDrops::NONE,
            stage_order: Vec::new(),
            substeps: Vec::new(),
            work: WorldFrameWorkSnapshot::default(),
            simulation: WorldFrameSimulationSummary::default(),
            physics: WorldFramePhysicsSummary::default(),
            streaming: WorldFrameStreamingSummary::default(),
            region: None,
            residency: None,
            tail: WorldFrameTail::Skipped(WorldFrameTailSkip::NoSubSteps),
        }
    }
}

impl WorldFrameReport {
    /// Whether the frame ran under degraded conditions.
    ///
    /// A frame is degraded when the clock dropped work or when it aborted, even
    /// if the failure was recovered from within the same frame.
    pub fn is_degraded(&self) -> bool {
        self.drops.is_degraded()
            || self.steps_aborted > 0
            || self.region.as_ref().is_some_and(|region| !region.complete)
    }

    /// Whether the frame entered `stage`.
    pub fn stage_visited(&self, stage: WorldFrameStage) -> bool {
        self.stage_order.contains(&stage)
    }

    /// The report row of one sub-step.
    pub fn substep_of(&self, substep: u32) -> Option<&WorldFrameSubStep> {
        self.substeps
            .iter()
            .find(|row| row.index.substep == substep)
    }

    /// Units charged in one dimension.
    pub fn work_used(&self, dimension: WorldFrameWorkDimension) -> u64 {
        self.work.used(dimension)
    }

    /// Opens a report from the clock's frame report, copying its counters.
    ///
    /// The frame report is a superset of [`FrameStepReport`]: every clock
    /// counter is carried over verbatim, and the orchestration fields start
    /// empty so a failure before the first stage still reports the clock's view.
    pub(crate) fn opening(clock: &FrameStepReport) -> Self {
        Self {
            frame: clock.frame,
            origin: clock.origin,
            idle: clock.idle,
            delta_nanos: clock.delta_nanos,
            admitted_nanos: clock.admitted_nanos,
            steps_requested: clock.steps_requested,
            steps_planned: clock.steps_planned,
            steps_executed: clock.steps_executed,
            steps_aborted: clock.steps_aborted,
            first_step: clock.first_step,
            accumulator_nanos: clock.accumulator_nanos,
            alpha: clock.alpha,
            presentation_nanos: clock.presentation_nanos,
            drops: clock.drops,
            ..Self::default()
        }
    }
}
