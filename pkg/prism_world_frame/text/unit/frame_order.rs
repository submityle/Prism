//! The frame's stage order, sub-step interleaving, and streaming boundaries.

#[path = "support.rs"]
mod support;

use prism_world_frame::{
    WorldFrameBudget, WorldFrameConfigRule, WorldFramePassKind, WorldFrameStage, WorldFrameTail,
    WorldFrameTailSkip,
};

use support::{entries, log, Log, LogEntry, TestDriver, STEP_NANOS};

/// A budget that refuses nothing.
fn unlimited() -> WorldFrameBudget {
    WorldFrameBudget::UNLIMITED
}

/// Builds a driver and runs its origin frame, which admits no sub-step.
///
/// The clock's first `advance` only records the timestamp it will measure from;
/// every test therefore primes the clock first and asserts on later frames.
fn primed(max_substeps: u32, budget: WorldFrameBudget, call_log: &Log) -> TestDriver {
    let mut driver = support::driver_with_log(max_substeps, budget, call_log);
    let outcome = driver.advance(STEP_NANOS, &(), &());
    assert!(outcome.is_ok());
    call_log.borrow_mut().clear();
    driver
}

#[test]
fn single_frame_visits_every_stage_in_order() {
    let call_log = log();
    let mut driver = primed(4, unlimited(), &call_log);

    let outcome = driver.advance(STEP_NANOS * 2, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    assert_eq!(report.frame, 2);
    assert_eq!(report.steps_planned, 1);
    assert_eq!(report.steps_executed, 1);
    assert_eq!(report.steps_aborted, 0);
    assert_eq!(report.stage_order, WorldFrameStage::ORDER.to_vec());
    assert_eq!(report.tail, WorldFrameTail::Ran);

    assert_eq!(
        entries(&call_log),
        vec![
            LogEntry::Begin(2),
            LogEntry::Physics(0),
            LogEntry::Simulation(0),
            LogEntry::Stream(2),
            LogEntry::Residency(2),
            LogEntry::Seal(2),
        ]
    );

    // The fixtures also observed the origin frame, which opened and sealed the
    // ledger without running a sub-step.
    let (simulation, physics, streaming, residency) = driver.stages();
    assert_eq!(physics.begins.len(), 2);
    assert_eq!(physics.steps.len(), 1);
    assert_eq!(physics.seals.len(), 2);
    assert_eq!(simulation.steps.len(), 1);
    assert_eq!(streaming.passes.len(), 1);
    assert_eq!(streaming.kinds, vec![WorldFramePassKind::Final]);
    assert_eq!(residency.frames, vec![2]);

    assert_eq!(report.physics.steps, 1);
    assert!(report.physics.sealed);
    assert_eq!(report.simulation.steps, 1);
    assert_eq!(report.streaming.passes, 1);
    assert_eq!(report.streaming.commits, 1);
    assert_eq!(report.streaming.interim, 0);
    assert!(report.residency.is_some());
}

#[test]
fn three_substeps_run_physics_before_simulation_each() {
    let call_log = log();
    let mut driver = primed(4, unlimited(), &call_log);

    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    assert_eq!(report.steps_planned, 3);
    assert_eq!(report.steps_executed, 3);

    assert_eq!(
        entries(&call_log),
        vec![
            LogEntry::Begin(2),
            LogEntry::Physics(0),
            LogEntry::Simulation(0),
            LogEntry::Physics(1),
            LogEntry::Simulation(1),
            LogEntry::Physics(2),
            LogEntry::Simulation(2),
            LogEntry::Stream(2),
            LogEntry::Residency(2),
            LogEntry::Seal(2),
        ]
    );

    let (simulation, physics, _, _) = driver.stages();
    let physics_substeps: Vec<u32> = physics.steps.iter().map(|step| step.substep).collect();
    let simulation_substeps: Vec<u32> = simulation.steps.iter().map(|step| step.substep).collect();
    assert_eq!(physics_substeps, vec![0, 1, 2]);
    assert_eq!(simulation_substeps, vec![0, 1, 2]);
    assert_eq!(report.physics.first_ticket, 1);
    assert_eq!(report.physics.last_ticket, 3);
    assert_eq!(report.substeps.len(), 3);
    assert_eq!(report.substeps[2].index.substep, 2);
}

#[test]
fn streaming_runs_once_after_the_last_substep_at_stride_zero() {
    let mut driver = primed(4, unlimited(), &log());
    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    assert!(outcome.is_ok());

    let (_, _, streaming, _) = driver.stages();
    assert_eq!(streaming.passes.len(), 1);
    let pass = streaming.passes[0];
    assert_eq!(pass.frame, 2);
    assert_eq!(pass.steps, 3);
    assert_eq!(streaming.kinds[0], WorldFramePassKind::Final);
    assert_eq!(driver.streaming_stride(), 0);
}

#[test]
fn a_positive_stride_adds_interim_passes_before_the_final_one() {
    let mut driver = primed(4, unlimited(), &log());
    {
        let (_, _, streaming, _) = driver.stages_mut();
        streaming.interim = true;
        streaming.commit_final = true;
        streaming.commit_interim = false;
    }
    let mut driver = match driver.try_with_streaming_stride(2) {
        Ok(driver) => driver,
        Err(error) => panic!("stride rejected: {error}"),
    };

    let outcome = driver.advance(STEP_NANOS * 5, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    let (_, _, streaming, _) = driver.stages();
    assert_eq!(streaming.passes.len(), 2);
    assert_eq!(
        streaming.kinds,
        vec![WorldFramePassKind::Interim, WorldFramePassKind::Final]
    );
    assert_eq!(report.steps_planned, 4);
    assert_eq!(report.streaming.passes, 2);
    assert_eq!(report.streaming.interim, 1);
    assert_eq!(report.streaming.commits, 1);
}

#[test]
fn a_stride_the_installed_stage_cannot_serve_is_rejected_before_it_runs() {
    let driver = support::driver_with_log(4, unlimited(), &log());
    assert!(!driver.stages().2.interim);

    let outcome = driver.try_with_streaming_stride(2);
    match outcome {
        Err(error) => assert_eq!(
            error.rule,
            WorldFrameConfigRule::StrideRequiresInterimStreaming { stride: 2 }
        ),
        Ok(_) => panic!("the stride must be rejected"),
    }
}

#[test]
fn a_clock_only_frame_runs_no_tail_and_publishes_nothing() {
    let call_log = log();
    let mut driver = primed(4, unlimited(), &call_log);

    // The same timestamp as the primed one admits no sub-step.
    let outcome = driver.advance(STEP_NANOS, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("idle frame failed: {error}"),
    };

    assert_eq!(report.frame, 2);
    assert_eq!(report.steps_planned, 0);
    assert_eq!(report.steps_executed, 0);
    assert_eq!(
        report.tail,
        WorldFrameTail::Skipped(WorldFrameTailSkip::NoSubSteps)
    );
    assert!(!report.stage_visited(WorldFrameStage::Stream));
    assert!(!report.stage_visited(WorldFrameStage::Residency));
    assert!(report.stage_visited(WorldFrameStage::Prepare));
    assert!(report.stage_visited(WorldFrameStage::Seal));
    assert!(report.residency.is_none());

    // The frame is still opened and sealed on the physics ledger, with zero
    // sub-steps, so the ledger's frame number keeps pace with the clock's.
    let (_, physics, streaming, residency) = driver.stages();
    assert_eq!(physics.begins.len(), 2);
    assert_eq!(physics.begins[1].steps, 0);
    assert_eq!(physics.seals.len(), 2);
    assert!(physics.seals[1].is_complete());
    assert_eq!(streaming.passes.len(), 0);
    assert_eq!(residency.frames, Vec::new());
}

#[test]
fn the_empty_driver_still_runs_a_fixed_step_frame() {
    let mut driver: TestDriver = support::driver_with_log(4, unlimited(), &log());

    let origin = driver.advance(STEP_NANOS, &(), &());
    assert!(origin.is_ok());
    let outcome = driver.advance(STEP_NANOS * 2, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(report.steps_planned, 1);
    assert_eq!(report.simulation.steps, 1);
}
