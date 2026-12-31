//! The world frame driver: the one place the subsystems are ordered.

use alloc::vec::Vec;
use core::fmt;

use prism_world::fixed_step::{
    FixedStepClock, FixedStepError, FrameAbort, FramePass, FramePlan, FrameSeal, FrameStepReport,
    StepIndex, SubStepBody, SubStepOutcome, SubStepScheduler,
};

use crate::budget::{WorldFrameBudget, WorldFrameWorkDimension, WorldFrameWorkLedger};
use crate::error::{
    WorldFrameCause, WorldFrameContractRule, WorldFrameError, WorldFrameFailure,
    WorldFrameRecovery, WorldFrameRollback,
};
use crate::report::{
    WorldFramePhysicsSummary, WorldFrameReport, WorldFrameResidencySummary,
    WorldFrameSimulationSummary, WorldFrameStreamingSummary, WorldFrameSubStep, WorldFrameTail,
    WorldFrameTailSkip,
};
use crate::stage::WorldFrameStage;
use crate::traits::{
    RegionRebuildReceipt, StreamingPassReceipt, WorldFramePassKind, WorldFramePhysics,
    WorldFramePublished, WorldFrameRegionRebuild, WorldFrameResidency, WorldFrameSimulator,
    WorldFrameStageError, WorldFrameStreaming, WorldFrameStreamingPhase,
};

/// Static configuration of a driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldFrameDriverConfig {
    /// Per-dimension frame budget.
    pub budget: WorldFrameBudget,
    /// Streaming stride, with the scheduler's semantics: `0` runs one pass after
    /// the frame's last sub-step, `n > 0` runs one pass after every `n`-th
    /// sub-step and after the last one.
    pub streaming_stride: u32,
}

impl WorldFrameDriverConfig {
    /// A budget that refuses nothing and a single end-of-frame streaming pass.
    pub const DEFAULT: Self = Self {
        budget: WorldFrameBudget::UNLIMITED,
        streaming_stride: 0,
    };
}

impl Default for WorldFrameDriverConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A driver configuration the frame order cannot honour.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldFrameConfigRule {
    /// A positive stride asks for mid-frame streaming passes, but the installed
    /// stage publishes in every pass. A mid-frame pass may not publish (the
    /// streaming contract allows one atomic commit per frame), so such a
    /// configuration can only ever fail at runtime.
    StrideRequiresInterimStreaming {
        /// The refused stride.
        stride: u32,
    },
}

impl WorldFrameConfigRule {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::StrideRequiresInterimStreaming { .. } => "stride_requires_interim_streaming",
        }
    }
}

/// A rejected driver configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldFrameConfigError {
    /// The rule that rejected it.
    pub rule: WorldFrameConfigRule,
}

impl fmt::Display for WorldFrameConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.rule {
            WorldFrameConfigRule::StrideRequiresInterimStreaming { stride } => write!(
                formatter,
                "streaming stride {stride} needs mid-frame passes, but the installed \
                 streaming stage publishes in every pass"
            ),
        }
    }
}

impl core::error::Error for WorldFrameConfigError {}

/// A stage fault observed inside the frame body.
///
/// This is the scheduler body's error type; the scheduler only needs it to be
/// [`core::fmt::Debug`]. The driver keeps the information it needs to resolve a
/// [`WorldFrameFailure`] afterwards, against the final report.
#[derive(Clone, Copy, Debug)]
struct FrameFault {
    stage: WorldFrameStage,
    cause: WorldFrameCause,
    published: Option<WorldFramePublished>,
}

/// The frame body: every stage transition happens here, never in a callback of
/// its own.
struct FrameRunner<'a, Sim, Phy, Str, Res, Reg>
where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming,
    Res: WorldFrameResidency,
    Reg: WorldFrameRegionRebuild,
{
    policy: SubStepScheduler,
    simulation: &'a mut Sim,
    physics: &'a mut Phy,
    streaming: &'a mut Str,
    residency: &'a mut Res,
    region: &'a mut Reg,
    demand: &'a Str::Demand,
    view: &'a Res::View,
    ledger: WorldFrameWorkLedger,
    stage_order: Vec<WorldFrameStage>,
    substeps: Vec<WorldFrameSubStep>,
    simulation_summary: WorldFrameSimulationSummary,
    physics_summary: WorldFramePhysicsSummary,
    streaming_summary: WorldFrameStreamingSummary,
    region_summary: Option<RegionRebuildReceipt>,
    residency_summary: Option<WorldFrameResidencySummary>,
    passes_total: u32,
    passes_seen: u32,
    /// Frame number, as the clock planned it. The terrain write-back is a
    /// function of the frame's simulated output, so it is driven by the frame's
    /// own last sub-step rather than by a wall clock of its own.
    frame: u64,
    steps_planned: u32,
    simulation_steps: u32,
    /// Whether the terrain stage already ran this frame, so a second trigger
    /// point can not run it twice.
    region_done: bool,
    prepared: bool,
    tail_ran: bool,
    seal_failure: Option<FrameFault>,
}

impl<Sim, Phy, Str, Res, Reg> FrameRunner<'_, Sim, Phy, Str, Res, Reg>
where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming,
    Res: WorldFrameResidency,
    Reg: WorldFrameRegionRebuild,
{
    /// Records that the frame entered `stage`, keeping first-entry order.
    ///
    /// A stage is recorded once even when it runs once per sub-step, so
    /// `stage_order` reads as the frame's structure rather than its traffic.
    fn enter(&mut self, stage: WorldFrameStage) {
        if !self.stage_order.contains(&stage) {
            self.stage_order.push(stage);
        }
    }

    /// Charges a dimension before its action runs.
    fn charge(
        &mut self,
        stage: WorldFrameStage,
        dimension: WorldFrameWorkDimension,
        units: u64,
    ) -> Result<(), FrameFault> {
        match self.ledger.reserve(dimension, units) {
            Ok(()) => Ok(()),
            Err(exceeded) => Err(FrameFault {
                stage,
                cause: WorldFrameCause::Budget { stage, exceeded },
                published: None,
            }),
        }
    }

    /// Rejects a stage that spent more than it declared.
    ///
    /// The check is after the fact by necessity — the spend is only known once
    /// the action ran — but it is never silent: the ledger keeps the declared
    /// charge and the failure reports both numbers.
    fn check_overspend(
        &self,
        stage: WorldFrameStage,
        dimension: WorldFrameWorkDimension,
        declared: u64,
        actual: u64,
    ) -> Result<(), FrameFault> {
        if actual > declared {
            return Err(FrameFault {
                stage,
                cause: WorldFrameCause::Overspend {
                    stage,
                    dimension,
                    declared,
                    actual,
                },
                published: None,
            });
        }
        Ok(())
    }

    /// Wraps a stage's own error.
    fn stage_fault<E: WorldFrameStageError>(
        &self,
        stage: WorldFrameStage,
        error: &E,
    ) -> FrameFault {
        FrameFault {
            stage,
            cause: WorldFrameCause::Stage {
                stage,
                code: error.code(),
            },
            published: error.published(),
        }
    }

    /// Wraps a broken frame contract.
    fn contract_fault(&self, stage: WorldFrameStage, rule: WorldFrameContractRule) -> FrameFault {
        FrameFault {
            stage,
            cause: WorldFrameCause::Contract { stage, rule },
            published: None,
        }
    }

    /// Counts the streaming boundaries the scheduler will open for this frame.
    ///
    /// The count comes from the scheduler's own `runs_streaming` predicate —
    /// never a second copy of the stride rule — so the frame and the clock can
    /// not disagree about where a frame's last pass is.
    fn pass_count(&self, steps: u32) -> u32 {
        let mut count = 0_u32;
        for substep in 0..steps {
            if self.policy.runs_streaming(substep, steps) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Validates and records one streaming pass.
    fn record_pass(
        &mut self,
        kind: WorldFramePassKind,
        receipt: &StreamingPassReceipt,
    ) -> Result<(), FrameFault> {
        for (position, phase) in receipt.phases.iter().enumerate() {
            let expected = WorldFrameStreamingPhase::ORDER
                .get(position)
                .copied()
                .unwrap_or(WorldFrameStreamingPhase::Physics);
            if expected != *phase {
                let position = u8::try_from(position).unwrap_or(u8::MAX);
                return Err(self.contract_fault(
                    WorldFrameStage::Stream,
                    WorldFrameContractRule::PhaseOrder {
                        position,
                        phase: *phase,
                        expected,
                    },
                ));
            }
        }
        if receipt.commit_attempted {
            if !kind.publishes() {
                return Err(self.contract_fault(
                    WorldFrameStage::Stream,
                    WorldFrameContractRule::InterimCommit,
                ));
            }
            if self.streaming_summary.commits > 0 {
                return Err(self.contract_fault(
                    WorldFrameStage::Stream,
                    WorldFrameContractRule::SecondCommit,
                ));
            }
            if !receipt.phases.iter().any(|phase| phase.publishes()) {
                return Err(self.contract_fault(
                    WorldFrameStage::Stream,
                    WorldFrameContractRule::CommitPhaseMissing,
                ));
            }
        }
        self.streaming_summary.passes = self.streaming_summary.passes.saturating_add(1);
        if kind == WorldFramePassKind::Interim {
            self.streaming_summary.interim = self.streaming_summary.interim.saturating_add(1);
        }
        if receipt.commit_attempted {
            self.streaming_summary.commits = self.streaming_summary.commits.saturating_add(1);
            self.streaming_summary.committed_cells = self
                .streaming_summary
                .committed_cells
                .saturating_add(receipt.committed_cells);
            self.streaming_summary.committed_trees = self
                .streaming_summary
                .committed_trees
                .saturating_add(receipt.committed_trees);
        }
        self.streaming_summary.work_units = self
            .streaming_summary
            .work_units
            .saturating_add(receipt.work_units);
        self.streaming_summary.deferred = self
            .streaming_summary
            .deferred
            .saturating_add(receipt.deferred);
        for phase in &receipt.phases {
            if !self.streaming_summary.phases.contains(phase) {
                self.streaming_summary.phases.push(*phase);
            }
        }
        Ok(())
    }

    /// Runs the frame tail: the residency plan over the committed world.
    fn run_tail(&mut self, frame: u64) -> Result<(), FrameFault> {
        self.enter(WorldFrameStage::Residency);
        if self.residency.is_present() {
            let view = self.view;
            let declared = self.residency.plan_work(view);
            self.charge(
                WorldFrameStage::Residency,
                WorldFrameWorkDimension::Residency,
                declared,
            )?;
            let outcome = self.residency.plan(frame, view);
            let receipt = match outcome {
                Ok(receipt) => receipt,
                Err(error) => return Err(self.stage_fault(WorldFrameStage::Residency, &error)),
            };
            self.check_overspend(
                WorldFrameStage::Residency,
                WorldFrameWorkDimension::Residency,
                declared,
                receipt.work_units,
            )?;
            self.residency_summary = Some(WorldFrameResidencySummary {
                clusters: receipt.clusters,
                switches: receipt.switches,
                requests: receipt.requests,
                work_units: receipt.work_units,
                digest: receipt.digest,
            });
        }
        self.tail_ran = true;
        Ok(())
    }

    /// Runs the terrain write-back and region rebuild of this frame.
    ///
    /// The stage is split in three so a budget refusal cannot leave a partially
    /// written world behind: [`WorldFrameRegionRebuild::prepare`] derives the
    /// whole write-back without mutating anything, [`WorldFrameRegionRebuild::prepared_work`]
    /// reports what it will cost, this function charges that cost, and only then
    /// does [`WorldFrameRegionRebuild::commit`] touch the world. A refusal
    /// therefore happens before the first change.
    ///
    /// It runs once per frame, at the end of the frame's last simulation step —
    /// the scheduler always calls that step before the frame's final streaming
    /// pass, so the rebuild lands between [`WorldFrameStage::Simulate`] and
    /// [`WorldFrameStage::Stream`] and the streaming commit can only publish
    /// post-edit geometry.
    fn run_region(&mut self) -> Result<(), FrameFault> {
        if self.region_done {
            return Ok(());
        }
        self.region_done = true;
        // The stage is entered even when no handle is composed, exactly like the
        // streaming and residency stages: `stage_order` records the canonical order
        // a frame reached, while the receipt records what the stage did.
        self.enter(WorldFrameStage::Region);
        if !self.region.is_present() {
            return Ok(());
        }
        let frame = self.frame;
        let prepared = match self.region.prepare(frame) {
            Ok(prepared) => prepared,
            Err(error) => return Err(self.stage_fault(WorldFrameStage::Region, &error)),
        };
        let Some(prepared) = prepared else {
            // No erosion output this frame. The stage still ran and still
            // reports: a receipt of zeros is the evidence that nothing was
            // rebuilt, which is stronger than an absent report.
            self.region_summary = Some(RegionRebuildReceipt::nothing(frame));
            return Ok(());
        };
        let declared = self.region.prepared_work(&prepared);
        self.charge(
            WorldFrameStage::Region,
            WorldFrameWorkDimension::Region,
            declared,
        )?;
        let receipt = match self.region.commit(prepared) {
            Ok(receipt) => receipt,
            Err(error) => return Err(self.stage_fault(WorldFrameStage::Region, &error)),
        };
        if receipt.frame != frame {
            // A receipt for another frame cannot be trusted for anything else,
            // and the commit that produced it may already have published: say so
            // instead of reporting a clean frame.
            return Err(FrameFault {
                stage: WorldFrameStage::Region,
                cause: WorldFrameCause::Contract {
                    stage: WorldFrameStage::Region,
                    rule: WorldFrameContractRule::FrameNumber {
                        expected: frame,
                        reported: receipt.frame,
                    },
                },
                published: Some(WorldFramePublished {
                    cells: receipt.published_tiles,
                    trees: 0,
                }),
            });
        }
        self.check_overspend(
            WorldFrameStage::Region,
            WorldFrameWorkDimension::Region,
            declared,
            receipt.work_units,
        )?;
        self.region_summary = Some(receipt);
        Ok(())
    }

    /// Builds the frame report from the clock's report plus what the frame did.
    fn finalize(&mut self, clock: &FrameStepReport) -> WorldFrameReport {
        let mut report = WorldFrameReport::opening(clock);
        report.stage_order = core::mem::take(&mut self.stage_order);
        report.substeps = core::mem::take(&mut self.substeps);
        report.work = self.ledger.snapshot();
        report.simulation = self.simulation_summary;
        report.physics = self.physics_summary;
        report.streaming = core::mem::take(&mut self.streaming_summary);
        report.region = self.region_summary.take();
        report.residency = self.residency_summary;
        report.tail = if clock.steps_planned == 0 {
            WorldFrameTail::Skipped(WorldFrameTailSkip::NoSubSteps)
        } else if self.tail_ran {
            WorldFrameTail::Ran
        } else {
            WorldFrameTail::Skipped(WorldFrameTailSkip::Aborted)
        };
        report
    }

    /// Finalizes a frame the clock refused.
    fn rejected(&self, frame: u64, error: FixedStepError) -> WorldFrameError {
        let report = WorldFrameReport {
            frame,
            work: self.ledger.snapshot(),
            stage_order: Vec::from([WorldFrameStage::Clock]),
            tail: WorldFrameTail::Skipped(WorldFrameTailSkip::ClockRejected),
            ..WorldFrameReport::default()
        };
        WorldFrameError::new(
            WorldFrameFailure {
                stage: WorldFrameStage::Clock,
                cause: WorldFrameCause::Clock(error),
                rollback: WorldFrameRollback::NothingPublished,
                recovery: WorldFrameRecovery::LaterTimestamp,
            },
            report,
        )
    }

    /// Finalizes a frame that completed.
    fn completed(&mut self, clock: &FrameStepReport) -> Result<WorldFrameReport, WorldFrameError> {
        let seal_failure = self.seal_failure.take();
        let report = self.finalize(clock);
        match seal_failure {
            Some(fault) => {
                let failure = resolve_failure(fault, &report, true);
                Err(WorldFrameError::new(failure, report))
            }
            None => Ok(report),
        }
    }

    /// Finalizes a frame that aborted mid-way.
    fn aborted(&mut self, abort: FrameAbort<FrameFault>) -> WorldFrameError {
        let seal_failed = self.seal_failure.is_some();
        let fault = abort.error;
        let report = self.finalize(&abort.report);
        let failure = resolve_failure(fault, &report, seal_failed);
        WorldFrameError::new(failure, report)
    }
}

impl<Sim, Phy, Str, Res, Reg> SubStepBody for FrameRunner<'_, Sim, Phy, Str, Res, Reg>
where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming,
    Res: WorldFrameResidency,
    Reg: WorldFrameRegionRebuild,
{
    type Error = FrameFault;

    fn begin_frame(&mut self, plan: FramePlan) -> Result<(), Self::Error> {
        self.enter(WorldFrameStage::Prepare);
        self.passes_total = self.pass_count(plan.steps);
        self.frame = plan.frame;
        self.steps_planned = plan.steps;
        self.charge(
            WorldFrameStage::Prepare,
            WorldFrameWorkDimension::SubSteps,
            u64::from(plan.steps),
        )?;
        if self.physics.is_present() {
            let outcome = self.physics.begin_frame(plan);
            let receipt = match outcome {
                Ok(receipt) => receipt,
                Err(error) => return Err(self.stage_fault(WorldFrameStage::Prepare, &error)),
            };
            if receipt.frame != plan.frame {
                return Err(self.contract_fault(
                    WorldFrameStage::Prepare,
                    WorldFrameContractRule::FrameNumber {
                        expected: plan.frame,
                        reported: receipt.frame,
                    },
                ));
            }
            if receipt.steps_planned != plan.steps {
                return Err(self.contract_fault(
                    WorldFrameStage::Prepare,
                    WorldFrameContractRule::SubStepCount {
                        planned: plan.steps,
                        reported: receipt.steps_planned,
                    },
                ));
            }
        }
        self.prepared = true;
        Ok(())
    }

    fn physics_step(&mut self, step: StepIndex) -> Result<(), Self::Error> {
        self.enter(WorldFrameStage::Physics);
        let declared = self.physics.step_work(&step);
        self.charge(
            WorldFrameStage::Physics,
            WorldFrameWorkDimension::Physics,
            declared,
        )?;
        let outcome = self.physics.step(step);
        let receipt = match outcome {
            Ok(receipt) => receipt,
            Err(error) => return Err(self.stage_fault(WorldFrameStage::Physics, &error)),
        };
        self.check_overspend(
            WorldFrameStage::Physics,
            WorldFrameWorkDimension::Physics,
            declared,
            receipt.work_units,
        )?;
        self.substeps.push(WorldFrameSubStep {
            index: step,
            ticket_id: receipt.ticket_id,
            physics_work: receipt.work_units,
            simulation_work: 0,
            simulation_records: 0,
        });
        self.physics_summary.steps = self.physics_summary.steps.saturating_add(1);
        self.physics_summary.work_units = self
            .physics_summary
            .work_units
            .saturating_add(receipt.work_units);
        if self.physics_summary.steps == 1 {
            self.physics_summary.first_ticket = receipt.ticket_id;
        }
        self.physics_summary.last_ticket = receipt.ticket_id;
        Ok(())
    }

    fn simulation_step(&mut self, step: StepIndex) -> Result<(), Self::Error> {
        self.enter(WorldFrameStage::Simulate);
        let declared = self.simulation.step_work(&step);
        self.charge(
            WorldFrameStage::Simulate,
            WorldFrameWorkDimension::Simulation,
            declared,
        )?;
        let outcome = self.simulation.step(step);
        let receipt = match outcome {
            Ok(receipt) => receipt,
            Err(error) => return Err(self.stage_fault(WorldFrameStage::Simulate, &error)),
        };
        self.check_overspend(
            WorldFrameStage::Simulate,
            WorldFrameWorkDimension::Simulation,
            declared,
            receipt.work_units,
        )?;
        if let Some(row) = self.substeps.last_mut()
            && row.index == step
        {
            row.simulation_work = receipt.work_units;
            row.simulation_records = receipt.output_records;
        }
        self.simulation_summary.steps = self.simulation_summary.steps.saturating_add(1);
        self.simulation_summary.work_units = self
            .simulation_summary
            .work_units
            .saturating_add(receipt.work_units);
        self.simulation_summary.output_records = self
            .simulation_summary
            .output_records
            .saturating_add(u64::from(receipt.output_records));
        self.simulation_summary.dirty_regions = self
            .simulation_summary
            .dirty_regions
            .saturating_add(u64::from(receipt.dirty_regions));
        self.simulation_steps = self.simulation_steps.saturating_add(1);
        if self.simulation_steps == self.steps_planned {
            self.run_region()?;
        }
        Ok(())
    }

    fn streaming_pass(&mut self, pass: FramePass) -> Result<(), Self::Error> {
        self.enter(WorldFrameStage::Stream);
        self.passes_seen = self.passes_seen.saturating_add(1);
        let kind = if self.passes_seen >= self.passes_total {
            WorldFramePassKind::Final
        } else {
            WorldFramePassKind::Interim
        };
        if self.streaming.is_present() {
            let declared = self.streaming.pass_work(&pass, kind);
            self.charge(
                WorldFrameStage::Stream,
                WorldFrameWorkDimension::Streaming,
                declared,
            )?;
            let demand = self.demand;
            let outcome = self.streaming.pass(pass, kind, demand);
            let receipt = match outcome {
                Ok(receipt) => receipt,
                Err(error) => return Err(self.stage_fault(WorldFrameStage::Stream, &error)),
            };
            self.check_overspend(
                WorldFrameStage::Stream,
                WorldFrameWorkDimension::Streaming,
                declared,
                receipt.work_units,
            )?;
            self.record_pass(kind, &receipt)?;
        }
        if kind == WorldFramePassKind::Final {
            self.run_tail(pass.frame)?;
        }
        Ok(())
    }

    fn end_frame(&mut self, seal: FrameSeal) {
        self.enter(WorldFrameStage::Seal);
        if !self.physics.is_present() {
            self.physics_summary.abandoned = seal.steps_planned.saturating_sub(seal.steps_executed);
            return;
        }
        let outcome = self.physics.end_frame(seal);
        match outcome {
            Ok(receipt) => {
                self.physics_summary.sealed = true;
                self.physics_summary.abandoned = receipt.steps_abandoned;
                if seal.aborted || !self.prepared {
                    return;
                }
                let accounted = receipt
                    .steps_executed
                    .saturating_add(receipt.steps_abandoned);
                if accounted != seal.steps_planned {
                    self.seal_failure = Some(self.contract_fault(
                        WorldFrameStage::Seal,
                        WorldFrameContractRule::SealArithmetic {
                            planned: seal.steps_planned,
                            executed: receipt.steps_executed,
                            abandoned: receipt.steps_abandoned,
                        },
                    ));
                }
            }
            Err(error) => {
                self.seal_failure = Some(self.stage_fault(WorldFrameStage::Seal, &error));
            }
        }
    }
}

/// Resolves a fault into an actionable failure, against the frame's own report.
///
/// The rollback is derived from what the frame observed, never from the stage's
/// claim alone: a stage that says it published nothing still counts as having
/// published if the frame saw a commit go through.
fn resolve_failure(
    fault: FrameFault,
    report: &WorldFrameReport,
    seal_failed: bool,
) -> WorldFrameFailure {
    let executed = report.steps_executed;
    let retracted = report.steps_planned.saturating_sub(executed);
    let rollback = match fault.published {
        Some(published) => WorldFrameRollback::PublishedRetained {
            cells: published.cells,
            trees: published.trees,
        },
        None if report.streaming.commits > 0 => WorldFrameRollback::PublishedRetained {
            cells: report.streaming.committed_cells,
            trees: report.streaming.committed_trees,
        },
        None if executed == 0 && retracted == 0 => WorldFrameRollback::NothingPublished,
        None => WorldFrameRollback::SubStepsRetracted {
            executed,
            retracted,
        },
    };
    let recovery = if seal_failed {
        WorldFrameRecovery::HostRepair {
            stage: WorldFrameStage::Seal,
        }
    } else {
        match &fault.cause {
            WorldFrameCause::Contract { stage, .. } => {
                WorldFrameRecovery::HostRepair { stage: *stage }
            }
            WorldFrameCause::Clock(_) => WorldFrameRecovery::LaterTimestamp,
            _ if fault.stage == WorldFrameStage::Seal => {
                WorldFrameRecovery::NextFrameAfterPhysicsAbandon
            }
            _ => WorldFrameRecovery::NextFrame,
        }
    };
    WorldFrameFailure {
        stage: fault.stage,
        cause: fault.cause,
        rollback,
        recovery,
    }
}

/// Runs one world frame at a time, in the canonical order.
///
/// The driver owns the clock, the budget and the four stage handles; it owns no
/// subsystem algorithm. [`WorldFrameDriver::advance`] is the only way time moves.
pub struct WorldFrameDriver<Sim, Phy, Str, Res, Reg = ()>
where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming,
    Res: WorldFrameResidency,
    Reg: WorldFrameRegionRebuild,
{
    scheduler: SubStepScheduler,
    budget: WorldFrameBudget,
    simulation: Sim,
    physics: Phy,
    streaming: Str,
    residency: Res,
    region: Reg,
}

impl<Sim, Phy, Str, Res> WorldFrameDriver<Sim, Phy, Str, Res, ()>
where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming,
    Res: WorldFrameResidency,
{
    /// Builds a driver from a fixed-step clock and one handle per stage.
    ///
    /// The streaming stride starts at `0`: one pass, after the frame's last
    /// sub-step, which is the only boundary a publishing stage can use.
    pub fn new(
        clock: FixedStepClock,
        budget: WorldFrameBudget,
        simulation: Sim,
        physics: Phy,
        streaming: Str,
        residency: Res,
    ) -> Self {
        Self {
            scheduler: SubStepScheduler::new(clock),
            budget,
            simulation,
            physics,
            streaming,
            residency,
            region: (),
        }
    }

    /// Builds a driver from a clock and a configuration, rejecting a
    /// configuration the frame order cannot honour.
    ///
    /// # Errors
    ///
    /// Returns [`WorldFrameConfigError`] when the configured stride needs
    /// mid-frame passes and the installed streaming stage can only publish.
    pub fn with_config(
        clock: FixedStepClock,
        config: WorldFrameDriverConfig,
        simulation: Sim,
        physics: Phy,
        streaming: Str,
        residency: Res,
    ) -> Result<Self, WorldFrameConfigError> {
        Self::new(
            clock,
            config.budget,
            simulation,
            physics,
            streaming,
            residency,
        )
        .try_with_streaming_stride(config.streaming_stride)
    }
}

impl<Sim, Phy, Str, Res, Reg> WorldFrameDriver<Sim, Phy, Str, Res, Reg>
where
    Sim: WorldFrameSimulator,
    Phy: WorldFramePhysics,
    Str: WorldFrameStreaming,
    Res: WorldFrameResidency,
    Reg: WorldFrameRegionRebuild,
{
    /// Builds a driver that also owns the terrain write-back stage.
    ///
    /// The five-stage constructor stays available through the `Reg = ()` default,
    /// so a host that has no terrain pipeline is unaffected; a host that has one
    /// builds it here and sizes its rebuild with
    /// [`WorldFrameBudget::with_region_work`].
    pub fn new_with_region(
        clock: FixedStepClock,
        budget: WorldFrameBudget,
        simulation: Sim,
        physics: Phy,
        streaming: Str,
        residency: Res,
        region: Reg,
    ) -> Self {
        Self {
            scheduler: SubStepScheduler::new(clock),
            budget,
            simulation,
            physics,
            streaming,
            residency,
            region,
        }
    }

    /// The fixed-step clock.
    pub const fn clock(&self) -> &FixedStepClock {
        self.scheduler.clock()
    }

    /// The frame budget.
    pub const fn budget(&self) -> WorldFrameBudget {
        self.budget
    }

    /// The streaming stride.
    pub const fn streaming_stride(&self) -> u32 {
        self.scheduler.streaming_stride()
    }

    /// The installed stages, for inspection.
    pub fn stages(&self) -> (&Sim, &Phy, &Str, &Res) {
        (
            &self.simulation,
            &self.physics,
            &self.streaming,
            &self.residency,
        )
    }

    /// The installed stages, for repair.
    pub fn stages_mut(&mut self) -> (&mut Sim, &mut Phy, &mut Str, &mut Res) {
        (
            &mut self.simulation,
            &mut self.physics,
            &mut self.streaming,
            &mut self.residency,
        )
    }

    /// The installed terrain write-back stage, for inspection.
    pub const fn region(&self) -> &Reg {
        &self.region
    }

    /// The installed terrain write-back stage, for repair.
    pub const fn region_mut(&mut self) -> &mut Reg {
        &mut self.region
    }

    /// Sets the streaming stride.
    ///
    /// This does not validate that the installed stage can serve a mid-frame
    /// pass; use [`WorldFrameDriver::try_with_streaming_stride`] when the stride
    /// comes from configuration rather than from code.
    #[must_use]
    pub fn with_streaming_stride(mut self, stride: u32) -> Self {
        self.scheduler = self.scheduler.with_streaming_stride(stride);
        self
    }

    /// Sets the streaming stride, rejecting one the frame order cannot serve.
    ///
    /// # Errors
    ///
    /// Returns [`WorldFrameConfigError`] when `stride > 0`, a streaming stage is
    /// installed, and that stage reports [`WorldFrameStreaming::supports_interim`]
    /// as `false`.
    pub fn try_with_streaming_stride(mut self, stride: u32) -> Result<Self, WorldFrameConfigError> {
        if stride > 0 && self.streaming.is_present() && !self.streaming.supports_interim() {
            return Err(WorldFrameConfigError {
                rule: WorldFrameConfigRule::StrideRequiresInterimStreaming { stride },
            });
        }
        self.scheduler = self.scheduler.with_streaming_stride(stride);
        Ok(self)
    }

    /// Advances the world by one frame at `now_nanos`.
    ///
    /// The frame runs in [`WorldFrameStage::ORDER`]: the clock admits the
    /// timestamp, the frame is opened, and then the frame runs the sub-steps the
    /// clock planned, each one physics → simulation → streaming where the stride
    /// opens a boundary. The frame's last simulation step is followed by the
    /// terrain write-back and region rebuild, so the final streaming pass
    /// publishes post-edit geometry; that pass publishes and is immediately
    /// followed by the residency plan, and the frame is then sealed.
    ///
    /// # Errors
    ///
    /// Returns [`WorldFrameError`] carrying both the [`WorldFrameFailure`] and the
    /// partial [`WorldFrameReport`]. The failure always states what was kept.
    pub fn advance(
        &mut self,
        now_nanos: u64,
        demand: &Str::Demand,
        view: &Res::View,
    ) -> Result<WorldFrameReport, WorldFrameError> {
        let Self {
            scheduler,
            budget,
            simulation,
            physics,
            streaming,
            residency,
            region,
        } = self;
        let policy = *scheduler;
        let mut runner = FrameRunner {
            policy,
            simulation,
            physics,
            streaming,
            residency,
            region,
            demand,
            view,
            ledger: WorldFrameWorkLedger::new(*budget),
            // The clock admits the timestamp before any stage body runs, so it is
            // already entered when the runner is built.
            stage_order: Vec::from([WorldFrameStage::Clock]),
            substeps: Vec::new(),
            simulation_summary: WorldFrameSimulationSummary::default(),
            physics_summary: WorldFramePhysicsSummary::default(),
            streaming_summary: WorldFrameStreamingSummary::default(),
            region_summary: None,
            residency_summary: None,
            passes_total: 0,
            passes_seen: 0,
            frame: 0,
            steps_planned: 0,
            simulation_steps: 0,
            region_done: false,
            prepared: false,
            tail_ran: false,
            seal_failure: None,
        };
        let outcome = scheduler.advance(now_nanos, &mut runner);
        let prospective = scheduler.clock().frames().saturating_add(1);
        match outcome {
            SubStepOutcome::Frame(clock) => runner.completed(&clock),
            SubStepOutcome::Rejected(error) => Err(runner.rejected(prospective, error)),
            SubStepOutcome::Aborted(abort) => Err(runner.aborted(*abort)),
        }
    }
}

/// Compile-time evidence that the empty driver is a valid frame.
///
/// A host that installs no subsystem still gets the clock's fixed-step frame;
/// this function exists so the property is checked by the compiler rather than
/// only by a test.
///
/// # Errors
///
/// Only a clock rejection, which is reported like any other frame failure.
pub fn advance_empty_frame(
    driver: &mut WorldFrameDriver<(), (), (), ()>,
    now_nanos: u64,
) -> Result<WorldFrameReport, WorldFrameError> {
    driver.advance(now_nanos, &(), &())
}
