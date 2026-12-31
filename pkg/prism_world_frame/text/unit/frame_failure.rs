//! The frame failure policy: which stage, what was kept, and how the next frame
//! recovers.

#[path = "support.rs"]
mod support;

use prism_world::fixed_step::FixedStepError;
use prism_world_frame::{
    WorldFrameBudget, WorldFrameCause, WorldFrameContractRule, WorldFrameRecovery,
    WorldFrameRollback, WorldFrameStage, WorldFrameTail, WorldFrameTailSkip,
};

use support::{
    composed, prime, FakePhysics, FakeResidency, FakeSimulation, FakeStreaming, TestDriver,
    STEP_NANOS,
};

/// A primed driver over the default fixtures.
fn driver() -> TestDriver {
    let mut driver = composed(
        4,
        WorldFrameBudget::UNLIMITED,
        FakeSimulation::new(1),
        FakePhysics::new(1),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    );
    prime(&mut driver);
    driver
}

/// Runs three sub-steps and returns the expected failure.
fn failing(driver: &mut TestDriver) -> prism_world_frame::WorldFrameError {
    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    match outcome {
        Ok(report) => panic!("the frame must fail, got {report:?}"),
        Err(error) => error,
    }
}

#[test]
fn a_failed_simulation_step_retracts_the_remaining_substeps() {
    let mut driver = driver();
    driver.stages_mut().0.fail_at = Some(1);

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Simulate);
    assert_eq!(error.code(), "simulation_failed");
    match error.failure.cause {
        WorldFrameCause::Stage { stage, code } => {
            assert_eq!(stage, WorldFrameStage::Simulate);
            assert_eq!(code, "simulation_failed");
        }
        other => panic!("expected a stage cause, got {other:?}"),
    }
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::SubStepsRetracted {
            executed: 1,
            retracted: 2,
        }
    );
    assert_eq!(error.recovery(), WorldFrameRecovery::NextFrame);

    let report = &error.report;
    assert_eq!(report.steps_planned, 3);
    assert_eq!(report.steps_executed, 1);
    assert_eq!(report.steps_aborted, 1);
    assert_eq!(
        report.tail,
        WorldFrameTail::Skipped(WorldFrameTailSkip::Aborted)
    );
    assert_eq!(report.simulation.steps, 1);
    assert_eq!(report.streaming.commits, 0);
    assert!(report.residency.is_none());
    assert!(report.drops.is_degraded());
}

#[test]
fn a_failed_physics_step_still_seals_the_ledger() {
    let mut driver = driver();
    driver.stages_mut().1.fail_at = Some(1);

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Physics);
    assert_eq!(error.recovery(), WorldFrameRecovery::NextFrame);

    let (_, physics, _, _) = driver.stages();
    // The frame is sealed on the abort path too, so the ledger cannot be left
    // open with an unstepped ticket.
    assert_eq!(physics.seals.len(), 2);
    assert!(physics.seals[1].aborted);
    assert_eq!(physics.seals[1].steps_planned, 3);
    assert_eq!(physics.seals[1].steps_executed, 1);
}

#[test]
fn a_failed_prepare_publishes_nothing_and_the_next_frame_recovers() {
    let mut driver = driver();
    driver.stages_mut().1.fail_begin = true;

    let error = failing(&mut driver);
    assert_eq!(error.stage(), WorldFrameStage::Prepare);
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::SubStepsRetracted {
            executed: 0,
            retracted: 3,
        }
    );

    driver.stages_mut().1.fail_begin = false;
    let outcome = driver.advance(STEP_NANOS * 5, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("the next frame must recover: {error}"),
    };
    assert_eq!(report.steps_planned, 1);
    assert_eq!(report.frame, 3);
    assert!(report.physics.sealed);
}

#[test]
fn a_failed_streaming_pass_leaves_the_world_unpublished() {
    let mut driver = driver();
    driver.stages_mut().2.fail = true;

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Stream);
    // The failure lands in the last sub-step's streaming phase, which runs
    // before that sub-step is counted as executed, so the clock retracts it.
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::SubStepsRetracted {
            executed: 2,
            retracted: 1,
        }
    );
    assert_eq!(error.recovery(), WorldFrameRecovery::NextFrame);
    assert_eq!(error.report.streaming.passes, 0);
    assert_eq!(error.report.streaming.commits, 0);
}

#[test]
fn a_retained_publish_is_reported_when_the_frame_later_fails() {
    let mut driver = driver();
    driver.stages_mut().2.cells = 12;
    driver.stages_mut().2.trees = 4;
    driver.stages_mut().3.fail = true;

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Residency);
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::PublishedRetained {
            cells: 12,
            trees: 4,
        }
    );
    assert_eq!(error.recovery(), WorldFrameRecovery::NextFrame);
    assert_eq!(error.report.streaming.commits, 1);
    assert!(error.report.residency.is_none());
}

#[test]
fn an_interim_publish_is_a_contract_failure_that_needs_a_repair() {
    let mut driver = driver();
    {
        let (_, _, streaming, _) = driver.stages_mut();
        streaming.interim = true;
        streaming.commit_interim = true;
        streaming.commit_final = true;
    }
    let mut driver = match driver.try_with_streaming_stride(2) {
        Ok(driver) => driver,
        Err(error) => panic!("stride rejected: {error}"),
    };

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Stream);
    match error.failure.cause {
        WorldFrameCause::Contract { stage, rule } => {
            assert_eq!(stage, WorldFrameStage::Stream);
            assert_eq!(rule, WorldFrameContractRule::InterimCommit);
        }
        other => panic!("expected a contract cause, got {other:?}"),
    }
    assert_eq!(
        error.recovery(),
        WorldFrameRecovery::HostRepair {
            stage: WorldFrameStage::Stream,
        }
    );
    assert_eq!(error.report.streaming.commits, 0);
}

#[test]
fn a_stage_reporting_a_foreign_frame_number_is_a_contract_failure() {
    let mut driver = driver();
    driver.stages_mut().1.frame_override = Some(99);

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Prepare);
    assert_eq!(
        error.failure.cause,
        WorldFrameCause::Contract {
            stage: WorldFrameStage::Prepare,
            rule: WorldFrameContractRule::FrameNumber {
                expected: 2,
                reported: 99,
            },
        }
    );
}

#[test]
fn a_stage_reporting_the_wrong_substep_count_is_a_contract_failure() {
    let mut driver = driver();
    driver.stages_mut().1.planned_override = Some(9);

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Prepare);
    assert_eq!(
        error.failure.cause,
        WorldFrameCause::Contract {
            stage: WorldFrameStage::Prepare,
            rule: WorldFrameContractRule::SubStepCount {
                planned: 3,
                reported: 9,
            },
        }
    );
}

#[test]
fn a_seal_that_does_not_account_for_every_substep_is_a_contract_failure() {
    let mut driver = driver();
    driver.stages_mut().1.seal_executed_override = Some(1);

    let error = failing(&mut driver);

    assert_eq!(error.stage(), WorldFrameStage::Seal);
    assert_eq!(
        error.failure.cause,
        WorldFrameCause::Contract {
            stage: WorldFrameStage::Seal,
            rule: WorldFrameContractRule::SealArithmetic {
                planned: 3,
                executed: 1,
                abandoned: 0,
            },
        }
    );
    assert_eq!(
        error.recovery(),
        WorldFrameRecovery::HostRepair {
            stage: WorldFrameStage::Seal,
        }
    );
}

#[test]
fn a_clock_rejection_consumes_no_state() {
    let mut driver = driver();
    // A timestamp before the primed one is a regression.
    let outcome = driver.advance(STEP_NANOS / 2, &(), &());
    let error = match outcome {
        Ok(report) => panic!("the clock must reject the regression, got {report:?}"),
        Err(error) => error,
    };

    assert_eq!(error.stage(), WorldFrameStage::Clock);
    match error.failure.cause {
        WorldFrameCause::Clock(cause) => {
            assert!(matches!(cause, FixedStepError::NonMonotonic { .. }));
        }
        other => panic!("expected a clock cause, got {other:?}"),
    }
    assert_eq!(error.rollback(), WorldFrameRollback::NothingPublished);
    assert_eq!(error.recovery(), WorldFrameRecovery::LaterTimestamp);
    assert_eq!(
        error.report.tail,
        WorldFrameTail::Skipped(WorldFrameTailSkip::ClockRejected)
    );
    assert_eq!(error.report.steps_planned, 0);
    assert_eq!(error.report.substeps.len(), 0);
    assert_eq!(error.report.stage_order, vec![WorldFrameStage::Clock]);

    // The failure is recoverable: the same state advances a valid timestamp.
    let outcome = driver.advance(STEP_NANOS * 2, &(), &());
    assert!(outcome.is_ok());
}
