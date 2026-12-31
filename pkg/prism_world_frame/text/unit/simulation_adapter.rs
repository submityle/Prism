//! The simulation adapter drives the real world simulation from a frame.

#[path = "support.rs"]
mod support;

use prism_world_frame::adapters::simulation::{WorldSimStage, WorldSimStageError};
use prism_world_frame::{
    WorldFrameBudget, WorldFrameBudgetExceeded, WorldFrameCause, WorldFrameDriver, WorldFrameError,
    WorldFrameSimulator, WorldFrameStage, WorldFrameStageError,
};
use prism_world_sim::{EcologyConfig, TickBudget, WorldSim, WorldSimConfig};

use support::{clock, prime, STEP_NANOS};

/// A real simulation stage over a default configuration.
fn stage(work_units: u32) -> WorldSimStage {
    let config = WorldSimConfig::new(None, 1, 1, EcologyConfig::default());
    let Some(config) = config else {
        panic!("the fixture configuration is valid");
    };
    let simulation = match WorldSim::new(config) {
        Ok(simulation) => simulation,
        Err(error) => panic!("the fixture simulation is valid: {error:?}"),
    };
    WorldSimStage::new(simulation, TickBudget::new(work_units, 4, 2))
}

#[test]
fn the_real_simulation_ticks_once_per_substep() {
    let stage = stage(64);
    let mut driver =
        WorldFrameDriver::new(clock(4), WorldFrameBudget::UNLIMITED, stage, (), (), ());
    prime(&mut driver);

    let outcome = driver.advance(STEP_NANOS * 3, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    assert_eq!(report.steps_planned, 2);
    assert_eq!(report.simulation.steps, 2);
    // The frame charged the declared ceiling for each sub-step ...
    assert_eq!(
        report
            .work
            .used(prism_world_frame::WorldFrameWorkDimension::Simulation),
        128
    );
    // ... and the receipt never exceeds that ceiling.
    assert!(report.simulation.work_units <= 128);
    assert_eq!(report.substeps.len(), 2);
    assert_eq!(driver.stages().0.simulation().current_tick(), 2);
}

#[test]
fn the_declared_work_is_the_tick_ceiling() {
    let stage = stage(64);
    let mut driver =
        WorldFrameDriver::new(clock(4), WorldFrameBudget::UNLIMITED, stage, (), (), ());
    prime(&mut driver);
    let report = match driver.advance(STEP_NANOS * 2, &(), &()) {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    let step = report.substeps[0].index;
    // The receipt may be smaller than the ceiling, but the charge is the
    // ceiling, so the frame budget can never be surprised by a tick.
    assert_eq!(driver.stages().0.step_work(&step), 64);
    assert!(report.substeps[0].simulation_work <= 64);
}

#[test]
fn a_budget_one_unit_short_stops_the_frame_before_the_tick() {
    let stage = stage(64);
    let mut driver = WorldFrameDriver::new(
        clock(4),
        WorldFrameBudget::new(4, 63, u64::MAX, u64::MAX, u64::MAX),
        stage,
        (),
        (),
        (),
    );
    prime(&mut driver);

    let outcome = driver.advance(STEP_NANOS * 3, &(), &());
    let error = match outcome {
        Ok(report) => panic!("the budget must refuse the frame, got {report:?}"),
        Err(error) => error,
    };

    assert_eq!(error.stage(), WorldFrameStage::Simulate);
    match error.failure.cause {
        WorldFrameCause::Budget { stage, exceeded } => {
            assert_eq!(stage, WorldFrameStage::Simulate);
            assert_eq!(
                exceeded,
                WorldFrameBudgetExceeded {
                    dimension: prism_world_frame::WorldFrameWorkDimension::Simulation,
                    used: 0,
                    requested: 64,
                    required: 64,
                    limit: 63,
                }
            );
        }
        other => panic!("expected a budget cause, got {other:?}"),
    }
    // The tick never ran, so the simulation is still where it was.
    assert_eq!(driver.stages().0.simulation().current_tick(), 0);
    assert_eq!(error.report.simulation.steps, 0);
}

#[test]
fn every_simulation_rejection_maps_to_a_stable_code() {
    use prism_world_sim::SimulationError;

    assert_eq!(
        WorldSimStageError::code_of(SimulationError::TickOverflow),
        "tick_overflow"
    );
    assert_eq!(
        WorldSimStageError::code_of(SimulationError::ZeroWaterCost),
        "zero_water_cost"
    );
    assert_eq!(
        WorldSimStageError::code_of(SimulationError::InvalidEcologyConfig),
        "invalid_ecology_config"
    );
    let error = WorldSimStageError::from(SimulationError::TickOverflow);
    assert_eq!(WorldFrameStageError::code(&error), "tick_overflow");
    assert_eq!(error.cause(), SimulationError::TickOverflow);
}

#[test]
fn the_frame_reports_the_simulation_totals() {
    let stage = stage(64);
    let mut driver =
        WorldFrameDriver::new(clock(8), WorldFrameBudget::UNLIMITED, stage, (), (), ());
    prime(&mut driver);

    let outcome: Result<_, WorldFrameError> = driver.advance(STEP_NANOS * 2, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(report.simulation.steps, 1);
    assert!(report.simulation.output_records <= 4);
    assert!(report.simulation.dirty_regions <= 1);
    assert_eq!(
        report.simulation,
        prism_world_frame::WorldFrameSimulationSummary {
            steps: 1,
            work_units: report.simulation.work_units,
            output_records: report.simulation.output_records,
            dirty_regions: report.simulation.dirty_regions,
        }
    );
}
