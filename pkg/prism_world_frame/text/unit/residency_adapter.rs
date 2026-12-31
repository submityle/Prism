//! The residency adapter drives the real HLOD selector from a frame.

#[path = "support.rs"]
mod support;

use prism_world_frame::adapters::residency::{HlodResidencyStage, HlodStageError};
use prism_world_frame::{
    WorldFrameBudget, WorldFrameCause, WorldFrameDriver, WorldFrameResidency, WorldFrameStage,
    WorldFrameStageError, WorldFrameWorkDimension,
};
use prism_world_residency::{
    HlodCluster, HlodLevel, HlodStreamingBudget, HlodStreamingCluster, HlodStreamingConfig,
    HlodStreamingError, HlodStreamingSelector, HlodView,
};

use support::{clock, prime_with, STEP_NANOS};

/// One cluster with a near and a far level, sitting at the origin.
fn one_cluster() -> HlodStreamingCluster {
    let cluster = HlodCluster::new(
        7,
        vec![11, 12],
        vec![
            HlodLevel {
                asset_key: 11,
                enter_distance: 0,
                transition_width: 10,
            },
            HlodLevel {
                asset_key: 12,
                enter_distance: 100,
                transition_width: 10,
            },
        ],
    );
    let cluster = match cluster {
        Ok(cluster) => cluster,
        Err(error) => panic!("the fixture cluster is valid: {error}"),
    };
    let streaming = HlodStreamingCluster::new(cluster, [0, 0, 0], vec![1, 2]);
    match streaming {
        Ok(streaming) => streaming,
        Err(error) => panic!("the fixture cluster is streamable: {error}"),
    }
}

/// A selector with a small but non-trivial work ceiling.
fn selector(max_work: u64) -> HlodStreamingSelector {
    let budget = HlodStreamingBudget::new(8, 8, 8, max_work);
    let config = HlodStreamingConfig::new(budget, 0, 0, 0);
    match HlodStreamingSelector::new(config) {
        Ok(selector) => selector,
        Err(error) => panic!("the fixture configuration is valid: {error}"),
    }
}

fn stage(max_work: u64, clusters: Vec<HlodStreamingCluster>) -> HlodResidencyStage {
    HlodResidencyStage::new(selector(max_work), clusters)
}

fn frame_driver(
    budget: WorldFrameBudget,
    stage: HlodResidencyStage,
) -> WorldFrameDriver<(), (), (), HlodResidencyStage> {
    let mut driver = WorldFrameDriver::new(clock(4), budget, (), (), (), stage);
    prime_with(&mut driver, &(), &HlodView::new([0, 0, 0]));
    driver
}

#[test]
fn the_plan_runs_after_the_streaming_pass() {
    let mut driver = frame_driver(WorldFrameBudget::UNLIMITED, stage(64, vec![one_cluster()]));

    let outcome = driver.advance(STEP_NANOS * 2, &(), &HlodView::new([0, 0, 0]));
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    let position = |stage: WorldFrameStage| {
        report
            .stage_order
            .iter()
            .position(|visited| *visited == stage)
    };
    let stream = position(WorldFrameStage::Stream);
    let residency = position(WorldFrameStage::Residency);
    assert!(stream.is_some(), "the streaming stage must run");
    assert!(residency.is_some(), "the residency stage must run");
    assert!(stream < residency, "residency plans after the publish");
    assert!(report.residency.is_some());
}

#[test]
fn the_plan_is_charged_at_the_configured_ceiling() {
    let driver = frame_driver(WorldFrameBudget::UNLIMITED, stage(64, vec![one_cluster()]));
    let view = HlodView::new([0, 0, 0]);
    assert_eq!(driver.stages().3.plan_work(&view), 64);

    // One unit short of the ceiling, and the plan never runs.
    let mut refused = frame_driver(
        WorldFrameBudget::new(4, u64::MAX, u64::MAX, u64::MAX, 63),
        stage(64, vec![one_cluster()]),
    );
    let outcome = refused.advance(STEP_NANOS * 2, &(), &view);
    let error = match outcome {
        Ok(report) => panic!("the budget must refuse the plan, got {report:?}"),
        Err(error) => error,
    };
    assert_eq!(error.stage(), WorldFrameStage::Residency);
    match error.failure.cause {
        WorldFrameCause::Budget { exceeded, .. } => {
            assert_eq!(exceeded.dimension, WorldFrameWorkDimension::Residency);
            assert_eq!(exceeded.requested, 64);
            assert_eq!(exceeded.limit, 63);
        }
        other => panic!("expected a budget cause, got {other:?}"),
    }
    assert!(error.report.residency.is_none());
    // The plan is the frame's tail, so it runs before the last sub-step is
    // counted: the frame planned one sub-step, executed none as far as the
    // seal is concerned, and the rollback says exactly that.
    assert_eq!(error.report.steps_planned, 1);
    assert_eq!(error.report.steps_executed, 0);
    assert_eq!(
        error.failure.rollback,
        prism_world_frame::WorldFrameRollback::SubStepsRetracted {
            executed: 0,
            retracted: 1,
        }
    );
}

#[test]
fn an_empty_cluster_set_plans_an_empty_frame() {
    let mut driver = frame_driver(WorldFrameBudget::UNLIMITED, stage(64, Vec::new()));

    let outcome = driver.advance(STEP_NANOS * 2, &(), &HlodView::new([0, 0, 0]));
    let report = match outcome {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };

    let Some(residency) = report.residency else {
        panic!("the plan must be reported even when it is empty");
    };
    assert_eq!(residency.clusters, 0);
    assert_eq!(residency.switches, 0);
    assert_eq!(residency.requests, 0);
    assert_eq!(residency.work_units, 0);
}

#[test]
fn the_plan_digest_is_stable_across_two_runs() {
    let mut left = frame_driver(WorldFrameBudget::UNLIMITED, stage(64, vec![one_cluster()]));
    let mut right = frame_driver(WorldFrameBudget::UNLIMITED, stage(64, vec![one_cluster()]));

    let view = HlodView::new([0, 0, 0]);
    let left_report = match left.advance(STEP_NANOS * 2, &(), &view) {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    let right_report = match right.advance(STEP_NANOS * 2, &(), &view) {
        Ok(report) => report,
        Err(error) => panic!("frame failed: {error}"),
    };
    assert_eq!(left_report.residency, right_report.residency);
    let digest = left_report
        .residency
        .map_or(0, |residency| residency.digest);
    assert_eq!(
        digest,
        right_report
            .residency
            .map_or(1, |residency| residency.digest)
    );
    // And the frame's own plan is deterministic for the same input.
    assert!(left_report.stage_order == right_report.stage_order);
}

#[test]
fn a_rejection_maps_to_a_stable_code() {
    let error = HlodStageError::from(HlodStreamingError::DuplicateCluster(7));
    assert_eq!(WorldFrameStageError::code(&error), "residency_rejected");
    assert_eq!(error.cause(), HlodStreamingError::DuplicateCluster(7));
}
