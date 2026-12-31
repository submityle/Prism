//! Two runs over the same input must report the same frame, field for field.

#[path = "support.rs"]
mod support;

use prism_world_frame::{WorldFrameBudget, WorldFrameError, WorldFrameReport};

use support::{
    composed_with_stride, entries, log, FakePhysics, FakeResidency, FakeSimulation, FakeStreaming,
    Log, TestDriver, STEP_NANOS,
};

/// One frame's outcome, successful or not.
type Outcome = Result<WorldFrameReport, WorldFrameError>;

/// A driver whose stages fail on the same sub-steps in both runs.
fn driver(call_log: &Log) -> TestDriver {
    let mut simulation = FakeSimulation::new(1).with_log(call_log);
    simulation.fail_at = Some(2);
    simulation.records = 3;
    let mut streaming = FakeStreaming::new(2).with_log(call_log);
    streaming.cells = 7;
    streaming.trees = 2;
    streaming.interim = true;
    let mut residency = FakeResidency::new(1).with_log(call_log);
    residency.digest = 0x5eed;
    composed_with_stride(
        4,
        WorldFrameBudget::new(16, 64, 64, 64, 64),
        2,
        simulation,
        FakePhysics::new(1).with_log(call_log),
        streaming,
        residency,
    )
}

/// The timestamp sequence both runs replay.
const TIMESTAMPS: [u64; 7] = [
    STEP_NANOS,
    STEP_NANOS * 4,
    STEP_NANOS * 5,
    STEP_NANOS * 5,
    STEP_NANOS * 6,
    STEP_NANOS * 20,
    STEP_NANOS * 22,
];

/// Replays the sequence and collects every outcome.
fn replay() -> (Vec<Outcome>, Vec<support::LogEntry>) {
    let call_log = log();
    let mut driver = driver(&call_log);
    let mut outcomes = Vec::new();
    for now in TIMESTAMPS {
        outcomes.push(driver.advance(now, &(), &()));
    }
    let recorded = entries(&call_log);
    (outcomes, recorded)
}

#[test]
fn two_runs_report_the_same_frames() {
    let (first, first_log) = replay();
    let (second, second_log) = replay();

    assert_eq!(first.len(), TIMESTAMPS.len());
    for (index, (left, right)) in first.iter().zip(second.iter()).enumerate() {
        match (left, right) {
            (Ok(left), Ok(right)) => assert_eq!(left, right, "frame {index} differs"),
            (Err(left), Err(right)) => {
                assert_eq!(left.failure, right.failure, "failure {index} differs");
                assert_eq!(left.report, right.report, "failure report {index} differs");
            }
            _ => panic!("frame {index} differs in outcome"),
        }
    }

    // The stages were called in the same order, with the same arguments.
    assert_eq!(first_log, second_log);
}

#[test]
fn a_failing_frame_is_reproducible() {
    let (outcomes, _) = replay();
    let failing: Vec<usize> = outcomes
        .iter()
        .enumerate()
        .filter(|(_, outcome)| outcome.is_err())
        .map(|(index, _)| index)
        .collect();

    // Only the frames that reach the third sub-step run into the injected
    // fault, and they do so in both runs.
    assert_eq!(failing, vec![1, 5]);

    let (again, _) = replay();
    for (index, outcome) in outcomes.iter().enumerate() {
        match (outcome, &again[index]) {
            (Err(left), Err(right)) => {
                assert_eq!(left.code(), right.code(), "code {index}");
                assert_eq!(left.rollback(), right.rollback(), "rollback {index}");
            }
            (Ok(left), Ok(right)) => assert_eq!(left, right, "report {index}"),
            _ => panic!("frame {index} differs in outcome"),
        }
    }
}

#[test]
fn a_stall_frame_is_reproducible() {
    let mut driver = driver_for_stall(&log());
    support::prime(&mut driver);

    // A twenty-step gap against a four-sub-step ceiling.
    let outcome = driver.advance(STEP_NANOS * 20, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(report.steps_planned, 4);
    assert!(report.drops.substeps > 0);
    assert!(report.is_degraded());

    let mut other = driver_for_stall(&log());
    support::prime(&mut other);
    let again = match other.advance(STEP_NANOS * 20, &(), &()) {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(report, again);
}

/// A driver without an injected fault, for the stall comparison.
fn driver_for_stall(call_log: &Log) -> TestDriver {
    composed_with_stride(
        4,
        WorldFrameBudget::new(16, 64, 64, 64, 64),
        4,
        FakeSimulation::new(1).with_log(call_log),
        FakePhysics::new(1).with_log(call_log),
        FakeStreaming::new(2).with_log(call_log),
        FakeResidency::new(1).with_log(call_log),
    )
}
