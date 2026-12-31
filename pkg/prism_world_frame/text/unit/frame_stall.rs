//! A stalled frame: the clock drops sub-steps, and the frame still seals.

#[path = "support.rs"]
mod support;

use prism_world_frame::{WorldFrameBudget, WorldFrameStage, WorldFrameTail, WorldFrameTailSkip};

use support::{
    composed, prime, stalling_driver, FakePhysics, FakeResidency, FakeSimulation, FakeStreaming,
    TestDriver, STEP_NANOS,
};

/// A driver whose sub-step ceiling is two, so a long gap must drop work.
fn capped_driver() -> TestDriver {
    let mut driver = composed(
        2,
        WorldFrameBudget::UNLIMITED,
        FakeSimulation::new(1),
        FakePhysics::new(1),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    );
    prime(&mut driver);
    driver
}

#[test]
fn a_long_gap_is_capped_by_the_substep_budget() {
    let mut driver = capped_driver();

    // Nine steps are due, two are allowed.
    let outcome = driver.advance(STEP_NANOS * 10, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("a stall is not an error: {error}"),
    };

    assert_eq!(report.steps_requested, 9);
    assert_eq!(report.steps_planned, 2);
    assert_eq!(report.steps_executed, 2);
    assert!(report.drops.substeps > 0);
    assert!(report.drops.nanos > 0);
    assert!(report.is_degraded());
    assert_eq!(report.simulation.steps, 2);
    assert_eq!(report.physics.steps, 2);
    assert!(report.tail == WorldFrameTail::Ran);
    assert_eq!(report.stage_order, WorldFrameStage::ORDER);
}

#[test]
fn a_gap_past_the_pending_ceiling_abandons_pending_time() {
    // Twenty-five milliseconds may wait; the frame jumps two hundred.
    let mut driver = stalling_driver(8, 25_000_000);
    prime(&mut driver);

    let outcome = driver.advance(STEP_NANOS * 21, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("a stall is not an error: {error}"),
    };

    assert!(
        report.drops.pending_nanos > 0,
        "pending time must be dropped"
    );
    // The pending ceiling, not the sub-step cap, is what limits this frame.
    assert_eq!(report.drops.substeps, 0);
    assert!(report.steps_planned <= 8);
    assert!(report.is_degraded());
    // The presentation fraction stays in [0, 1) no matter how long the gap was.
    assert!(report.alpha.q16() < 65_536);
}

#[test]
fn a_stalled_frame_still_seals_the_ledger_and_the_next_frame_runs() {
    let mut driver = capped_driver();

    let outcome = driver.advance(STEP_NANOS * 12, &(), &());
    assert!(outcome.is_ok(), "the stalled frame must still complete");
    {
        let (_, physics, _, _) = driver.stages();
        assert!(physics.seals[1].is_complete());
        assert_eq!(physics.seals[1].steps_planned, 2);
    }

    let outcome = driver.advance(STEP_NANOS * 13, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("the frame after the stall must run: {error}"),
    };
    assert_eq!(report.steps_planned, 1);
    assert_eq!(report.frame, 3);
    assert!(!report.is_degraded());
}

#[test]
fn an_idle_frame_skips_the_tail_and_reports_it() {
    let mut driver = capped_driver();

    // The same timestamp twice: no sub-step is due.
    let outcome = driver.advance(STEP_NANOS, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("an idle frame is not an error: {error}"),
    };

    assert!(report.idle);
    assert_eq!(report.steps_planned, 0);
    assert_eq!(
        report.tail,
        WorldFrameTail::Skipped(WorldFrameTailSkip::NoSubSteps)
    );
    assert!(report.residency.is_none());
    assert_eq!(report.streaming.passes, 0);
    assert_eq!(report.streaming.commits, 0);
    assert!(report.stage_visited(WorldFrameStage::Prepare));
    assert!(report.stage_visited(WorldFrameStage::Seal));
    assert!(!report.stage_visited(WorldFrameStage::Stream));
}

#[test]
fn a_short_gap_runs_exactly_the_due_substeps() {
    let mut driver = capped_driver();

    // Three steps due, the ceiling is two, so one is dropped and two run.
    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(report.steps_requested, 3);
    assert_eq!(report.steps_planned, 2);
    assert_eq!(report.drops.substeps, 1);

    // And the leftover time keeps being consumed on the next frame.
    let outcome = driver.advance(STEP_NANOS * 5, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(report.steps_planned, 1);
}
