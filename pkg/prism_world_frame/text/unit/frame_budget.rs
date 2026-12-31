//! Frame-level budgets: every dimension is checked before its action runs.

#[path = "support.rs"]
mod support;

use prism_world_frame::{
    WorldFrameBudget, WorldFrameCause, WorldFrameStage, WorldFrameWorkDimension,
};

use support::{
    composed, prime, FakePhysics, FakeResidency, FakeSimulation, FakeStreaming, TestDriver,
    STEP_NANOS,
};

/// Builds a driver that charges one unit per action, primes it, and runs one
/// frame with three sub-steps.
fn three_step_driver(budget: WorldFrameBudget) -> (TestDriver, prism_world_frame::WorldFrameError) {
    let mut driver = composed(
        4,
        budget,
        FakeSimulation::new(1),
        FakePhysics::new(1),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    );
    prime(&mut driver);
    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    match outcome {
        Ok(report) => panic!("the frame must be refused, got {report:?}"),
        Err(error) => (driver, error),
    }
}

/// The refused charge of a budget failure.
fn exceeded(
    error: &prism_world_frame::WorldFrameError,
) -> prism_world_frame::WorldFrameBudgetExceeded {
    match error.failure.cause {
        WorldFrameCause::Budget { exceeded, .. } => exceeded,
        other => panic!("expected a budget cause, got {other:?}"),
    }
}

#[test]
fn the_substep_dimension_is_checked_when_the_frame_opens() {
    let (_driver, error) = three_step_driver(WorldFrameBudget::new(
        2,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
    ));

    assert_eq!(error.stage(), WorldFrameStage::Prepare);
    let refused = exceeded(&error);
    assert_eq!(refused.dimension, WorldFrameWorkDimension::SubSteps);
    assert_eq!(refused.used, 0);
    assert_eq!(refused.requested, 3);
    assert_eq!(refused.required, 3);
    assert_eq!(refused.limit, 2);

    // Nothing ran: the refused charge is taken before the ledger opens.
    assert!(error.report.substeps.is_empty());
    assert_eq!(error.report.simulation.steps, 0);
    assert_eq!(error.report.physics.steps, 0);
    assert_eq!(error.report.streaming.passes, 0);
}

#[test]
fn the_physics_dimension_refuses_one_unit_short() {
    let (_driver, error) =
        three_step_driver(WorldFrameBudget::new(4, u64::MAX, 0, u64::MAX, u64::MAX));

    assert_eq!(error.stage(), WorldFrameStage::Physics);
    let refused = exceeded(&error);
    assert_eq!(refused.dimension, WorldFrameWorkDimension::Physics);
    assert_eq!(refused.used, 0);
    assert_eq!(refused.requested, 1);
    assert_eq!(refused.limit, 0);

    // The sub-step never reached the physics stage.
    assert_eq!(error.report.physics.steps, 0);
    assert_eq!(error.report.simulation.steps, 0);
}

#[test]
fn the_simulation_dimension_refuses_one_unit_short() {
    let (_driver, error) =
        three_step_driver(WorldFrameBudget::new(4, 0, u64::MAX, u64::MAX, u64::MAX));

    assert_eq!(error.stage(), WorldFrameStage::Simulate);
    let refused = exceeded(&error);
    assert_eq!(refused.dimension, WorldFrameWorkDimension::Simulation);
    assert_eq!(refused.limit, 0);

    // Physics of the same sub-step already ran; the simulation did not.
    let report = &error.report;
    assert_eq!(report.physics.steps, 1);
    assert_eq!(report.simulation.steps, 0);
}

#[test]
fn the_streaming_dimension_refuses_one_unit_short() {
    let (_driver, error) =
        three_step_driver(WorldFrameBudget::new(4, u64::MAX, u64::MAX, 0, u64::MAX));

    assert_eq!(error.stage(), WorldFrameStage::Stream);
    let refused = exceeded(&error);
    assert_eq!(refused.dimension, WorldFrameWorkDimension::Streaming);
    assert_eq!(refused.limit, 0);
    assert_eq!(error.report.streaming.passes, 0);
}

#[test]
fn the_residency_dimension_refuses_one_unit_short() {
    let (_driver, error) =
        three_step_driver(WorldFrameBudget::new(4, u64::MAX, u64::MAX, u64::MAX, 0));

    assert_eq!(error.stage(), WorldFrameStage::Residency);
    let refused = exceeded(&error);
    assert_eq!(refused.dimension, WorldFrameWorkDimension::Residency);
    assert_eq!(refused.limit, 0);

    // The publish already happened and is retained; only the plan is refused.
    let report = &error.report;
    assert_eq!(report.streaming.commits, 1);
    assert!(report.residency.is_none());
}

#[test]
fn an_exactly_sufficient_budget_is_admitted() {
    let mut driver = composed(
        4,
        WorldFrameBudget::new(3, 3, 3, 1, 1),
        FakeSimulation::new(1),
        FakePhysics::new(1),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    );
    prime(&mut driver);

    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("an exact budget must be admitted: {error}"),
    };

    assert_eq!(report.work.used(WorldFrameWorkDimension::SubSteps), 3);
    assert_eq!(report.work.used(WorldFrameWorkDimension::Physics), 3);
    assert_eq!(report.work.used(WorldFrameWorkDimension::Simulation), 3);
    assert_eq!(report.work.used(WorldFrameWorkDimension::Streaming), 1);
    assert_eq!(report.work.used(WorldFrameWorkDimension::Residency), 1);
    for dimension in WorldFrameWorkDimension::ORDER {
        assert_eq!(report.work.used(dimension), report.work.limit(dimension));
    }
}

#[test]
fn a_stage_that_spends_more_than_it_declared_is_rejected() {
    let mut simulation = FakeSimulation::new(1);
    simulation.actual = 2;
    let mut driver = composed(
        4,
        WorldFrameBudget::UNLIMITED,
        simulation,
        FakePhysics::new(1),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    );
    prime(&mut driver);

    let outcome = driver.advance(STEP_NANOS * 2, &(), &());
    let error = match outcome {
        Ok(report) => panic!("the overspend must be rejected, got {report:?}"),
        Err(error) => error,
    };

    assert_eq!(error.stage(), WorldFrameStage::Simulate);
    match error.failure.cause {
        WorldFrameCause::Overspend {
            stage,
            dimension,
            declared,
            actual,
        } => {
            assert_eq!(stage, WorldFrameStage::Simulate);
            assert_eq!(dimension, WorldFrameWorkDimension::Simulation);
            assert_eq!(declared, 1);
            assert_eq!(actual, 2);
        }
        other => panic!("expected an overspend cause, got {other:?}"),
    }
}

#[test]
fn an_unlimited_budget_never_refuses_a_frame() {
    let mut driver = composed(
        4,
        WorldFrameBudget::UNLIMITED,
        FakeSimulation::new(1),
        FakePhysics::new(1),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    );
    prime(&mut driver);

    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("the frame must be admitted: {error}"),
    };
    assert_eq!(report.steps_planned, 3);
    assert_eq!(report.work.used(WorldFrameWorkDimension::SubSteps), 3);
    assert_eq!(report.work.total_used(), 3 + 3 + 3 + 1 + 1);
}
