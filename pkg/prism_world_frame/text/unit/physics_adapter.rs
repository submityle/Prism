//! The physics adapter drives the real SDF commit barrier from a frame.

#[path = "support.rs"]
mod support;

use prism_world_frame::adapters::physics::{SdfPhysicsStage, SdfPhysicsStageError};
use prism_world_frame::{
    WorldFrameBudget, WorldFrameCause, WorldFrameDriver, WorldFrameStage, WorldFrameStageError,
    WorldFrameWorkDimension,
};
use prism_world_physics_bridge::{SdfBarrierError, SdfPhysicsCommitBarrier};

use support::{clock, prime, STEP_NANOS};

/// A driver whose only stage is the real barrier.
fn driver(budget: WorldFrameBudget) -> WorldFrameDriver<(), SdfPhysicsStage, (), ()> {
    let mut driver = WorldFrameDriver::new(
        clock(8),
        budget,
        (),
        SdfPhysicsStage::new(SdfPhysicsCommitBarrier::new()),
        (),
        (),
    );
    prime(&mut driver);
    driver
}

#[test]
fn the_barrier_frame_tracks_the_frame_number() {
    let mut driver = driver(WorldFrameBudget::UNLIMITED);
    // The origin frame committed the barrier's first frame.
    assert_eq!(driver.stages().1.barrier().frame(), 1);
    assert!(!driver.stages().1.is_open());

    let outcome = driver.advance(STEP_NANOS * 2, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(report.frame, 2);
    assert_eq!(driver.stages().1.barrier().frame(), 2);
    assert_eq!(report.physics.steps, 1);
    assert!(report.physics.sealed);
    assert_eq!(report.physics.abandoned, 0);
}

#[test]
fn one_ticket_is_consumed_per_substep_in_order() {
    let mut driver = driver(WorldFrameBudget::UNLIMITED);

    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    assert_eq!(report.steps_planned, 3);
    assert_eq!(report.physics.steps, 3);
    assert_eq!(report.physics.first_ticket, 1);
    assert_eq!(report.physics.last_ticket, 3);
    assert_eq!(report.substeps.len(), 3);
    for (position, row) in report.substeps.iter().enumerate() {
        assert_eq!(row.ticket_id, (position as u64) + 1);
        assert_eq!(row.index.substep, position as u32);
    }
    let barrier = driver.stages().1.barrier();
    assert_eq!(barrier.steps_planned(), 3);
    assert_eq!(barrier.steps_executed(), 3);
    assert_eq!(barrier.steps_abandoned(), 0);
    // Abandoned ids are never reclaimed, so the next ticket is the fourth.
    assert_eq!(
        barrier.next_step_id(),
        prism_world_physics_bridge::SdfSubStepId::new(4)
    );
}

#[test]
fn tickets_never_repeat_across_frames() {
    let mut driver = driver(WorldFrameBudget::UNLIMITED);

    let first = match driver.advance(STEP_NANOS * 2, &(), &()) {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    let second = match driver.advance(STEP_NANOS * 3, &(), &()) {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    assert_eq!(first.physics.last_ticket, 1);
    assert_eq!(second.physics.first_ticket, 2);
    assert_eq!(second.physics.last_ticket, 2);
}

#[test]
fn a_budget_refusal_mid_frame_abandons_the_rest_and_the_next_frame_recovers() {
    // Two work units are affordable, the frame wants three.
    let mut driver = driver(WorldFrameBudget::new(8, u64::MAX, 2, u64::MAX, u64::MAX));

    let outcome = driver.advance(STEP_NANOS * 4, &(), &());
    let error = match outcome {
        Ok(report) => panic!("the budget must refuse the third sub-step, got {report:?}"),
        Err(error) => error,
    };

    assert_eq!(error.stage(), WorldFrameStage::Physics);
    match error.failure.cause {
        WorldFrameCause::Budget { exceeded, .. } => {
            assert_eq!(exceeded.dimension, WorldFrameWorkDimension::Physics);
            assert_eq!(exceeded.used, 2);
            assert_eq!(exceeded.requested, 1);
            assert_eq!(exceeded.limit, 2);
        }
        other => panic!("expected a budget cause, got {other:?}"),
    }
    // The barrier sealed its short frame: two sub-steps stepped, one abandoned.
    assert_eq!(error.report.physics.steps, 2);
    let barrier = driver.stages().1.barrier();
    assert_eq!(barrier.steps_planned(), 3);
    assert_eq!(barrier.steps_executed(), 2);
    assert_eq!(barrier.steps_abandoned(), 1);
    assert!(!driver.stages().1.is_open());

    // One sub-step fits the budget, so the next frame recovers on its own.
    let outcome = driver.advance(STEP_NANOS * 5, &(), &());
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("the frame after the refusal must run: {error}"),
    };
    assert_eq!(report.frame, 3);
    assert_eq!(report.steps_planned, 1);
    assert_eq!(report.physics.steps, 1);
    // Tickets 1 and 2 were spent, and abandoning did not reclaim the third.
    assert_eq!(report.physics.first_ticket, 3);
    assert!(report.physics.sealed);
}

#[test]
fn every_barrier_rejection_maps_to_a_stable_code() {
    assert_eq!(
        SdfPhysicsStageError::code_of(SdfBarrierError::NotCommitted {
            frame: 1,
            committed: None,
        }),
        "not_committed"
    );
    assert_eq!(
        SdfPhysicsStageError::code_of(SdfBarrierError::DuplicateStep {
            step_id: prism_world_physics_bridge::SdfSubStepId::new(4),
        }),
        "duplicate_step"
    );
    let error = SdfPhysicsStageError::from(SdfBarrierError::SubStepsExhausted {
        frame: 1,
        planned: 2,
    });
    assert_eq!(WorldFrameStageError::code(&error), "sub_steps_exhausted");
}
