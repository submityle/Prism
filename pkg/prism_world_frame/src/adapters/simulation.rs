//! The world simulation stage: one deterministic tick per fixed sub-step.
//!
//! The tick itself is `WorldSim::step`; this adapter only decides what to charge
//! the frame budget and how to report what the tick spent. It declares the
//! tick's own work allowance as the frame charge, so a tick can never exceed the
//! frame budget it was admitted under, while the receipt still reports the work
//! the tick actually used.

use core::fmt;

use prism_world::fixed_step::StepIndex;
use prism_world_sim::{SimulationError, TickBudget, TickReport, WorldSim};

use crate::traits::{SimulationStepReceipt, WorldFrameSimulator, WorldFrameStageError};

/// Binds a [`WorldSim`] to the frame's simulation stage.
pub struct WorldSimStage {
    simulation: WorldSim,
    budget: TickBudget,
}

impl WorldSimStage {
    /// Binds `simulation` and the per-sub-step tick budget it runs under.
    pub const fn new(simulation: WorldSim, budget: TickBudget) -> Self {
        Self { simulation, budget }
    }

    /// The bound simulation.
    pub const fn simulation(&self) -> &WorldSim {
        &self.simulation
    }

    /// The bound simulation, for host-side inspection and repair.
    pub const fn simulation_mut(&mut self) -> &mut WorldSim {
        &mut self.simulation
    }

    /// The tick budget every sub-step runs under.
    pub const fn budget(&self) -> TickBudget {
        self.budget
    }
}

impl WorldFrameSimulator for WorldSimStage {
    type Error = WorldSimStageError;

    /// Declares the tick's work allowance, which bounds what the tick may spend.
    fn step_work(&self, _step: &StepIndex) -> u64 {
        u64::from(self.budget.work_units)
    }

    fn step(&mut self, _step: StepIndex) -> Result<SimulationStepReceipt, Self::Error> {
        let outcome = self.simulation.step(self.budget);
        match outcome {
            Ok(report) => Ok(receipt_of(&report)),
            Err(cause) => Err(WorldSimStageError { cause }),
        }
    }
}

/// The receipt of one simulation tick.
///
/// `dirty_regions` is clipped to `u32::MAX`; a frame that produced more regions
/// than that has already exceeded any sane frame budget.
fn receipt_of(report: &TickReport) -> SimulationStepReceipt {
    SimulationStepReceipt {
        work_units: u64::from(report.budget.work_units),
        output_records: report.budget.output_records,
        dirty_regions: u32::try_from(report.dirty_regions.len()).unwrap_or(u32::MAX),
    }
}

/// A simulation tick the frame must react to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldSimStageError {
    cause: SimulationError,
}

impl WorldSimStageError {
    /// The simulation's own error.
    pub const fn cause(self) -> SimulationError {
        self.cause
    }

    /// Stable code of a simulation error.
    ///
    /// The budget overruns are named individually because they are the ones a
    /// host can act on: each is rejected before any field changes, so a retry
    /// with a larger budget observes the same state.
    pub const fn code_of(cause: SimulationError) -> &'static str {
        match cause {
            SimulationError::TickOverflow => "tick_overflow",
            SimulationError::SedimentBudgetExceeded { .. } => "sediment_budget_exceeded",
            SimulationError::ClimateBudgetExceeded { .. } => "climate_budget_exceeded",
            SimulationError::VegetationBudgetExceeded { .. } => "vegetation_budget_exceeded",
            SimulationError::ZeroWaterCost => "zero_water_cost",
            SimulationError::ZeroErosionLimit => "zero_erosion_limit",
            SimulationError::InvalidEcologyConfig => "invalid_ecology_config",
            SimulationError::InvalidCouplingConfig => "invalid_coupling_config",
            SimulationError::InvalidClimateConfig => "invalid_climate_config",
            _ => "simulation_rejected",
        }
    }
}

impl From<SimulationError> for WorldSimStageError {
    fn from(cause: SimulationError) -> Self {
        Self { cause }
    }
}

impl WorldFrameStageError for WorldSimStageError {
    fn code(&self) -> &'static str {
        Self::code_of(self.cause)
    }
}

impl fmt::Display for WorldSimStageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "simulation tick rejected ({:?})", self.cause)
    }
}

impl core::error::Error for WorldSimStageError {}
