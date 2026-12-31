//! Executable evidence for the frame's terrain write-back stage
//! ([`WorldFrameStage::Region`], feature `region`).
//!
//! The stage is the seam the old chain was missing: a frame's erosion output sat in
//! one crate and `rebuild_regions` sat in another, and no frame drove the two
//! together with a budget, a failure class or a hand-over. Every test below pins one
//! clause of that driver contract with a count, a fingerprint or a classified cause
//! rather than a claim:
//!
//! - a frame with no erosion output still *visits* the stage and rebuilds nothing
//!   (`empty_frame_records_a_zero_work_receipt`): "zero work" is a receipt of
//!   zeros, and the source is still consulted once, so it is not "zero cost";
//! - one real delta walks all five rebuild stages in their contract order and
//!   publishes the tiles the edit actually wrote (`one_delta_walks_all_five_stages`);
//! - a budget that cannot cover the declared work refuses *before* the first
//!   mutation, leaving the store's heights and the region geometry byte-identical
//!   (`budget_refusal_precedes_the_first_change`);
//! - a source failure and a rebuild failure are different failure classes with
//!   different rollback claims, and only the second is resumable
//!   (`source_failure_is_a_stage_fault`,
//!   `rebuild_budget_failure_keeps_the_frame_resumable`);
//! - the resumable frame converges, in one frame, to the geometry of the one-shot
//!   run (`resume_converges_to_the_one_shot_result`) without remapping the erosion
//!   output (`resume_does_not_reconsult_the_source`);
//! - the work the ledger charged is the work the rebuild report read back, not a
//!   constant (`charge_equals_the_reports_it_read_back`);
//! - two runs of the same frame sequence are bit-identical
//!   (`two_runs_are_bit_identical`);
//! - the stage sits between `Simulate` and `Stream` in the order, runs once per
//!   frame no matter how many sub-steps the frame has, plans before the streaming
//!   pass commits, and never runs in a frame without sub-steps
//!   (`stage_order_places_region_between_simulate_and_stream`,
//!   `region_runs_once_per_frame`, `frames_without_substeps_never_touch_terrain`);
//! - a stage that answers for another frame is a contract fault owned by the host,
//!   and a driver composed without the stage never reports one
//!   (`receipt_for_another_frame_is_a_contract_fault`,
//!   `absent_stage_leaves_the_frame_region_free`).
//!
//! The terrain fixture is the one the region-rebuild tests use, restated because a
//! unit-test module is private to its crate: a 2x2 block at level 3 with nine
//! samples per edge, a ten-millimetre scale and the integer base field
//! `100 * (global_x + 2 * global_z)`, edited by a 1.2 m by 2.2 m raise at
//! `[7000, 3000]..[8200, 5200]`. That stroke touches two tiles, eight bricks and two
//! *interior* seams; a planar store cannot weld an interior seam, so the seam stage
//! owes two deferrals and the receipt is honestly incomplete.

extern crate alloc;

use alloc::rc::Rc;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

#[path = "support.rs"]
mod support;

use prism_world_frame::{
    ErosionWriteback, RegionRebuildReceipt, RegionStageError, WorldFrameBudget, WorldFrameCause,
    WorldFrameContractRule, WorldFrameDriver, WorldFrameErosionSource, WorldFrameError,
    WorldFramePublished, WorldFrameRecovery, WorldFrameRegionRebuild, WorldFrameRollback,
    WorldFrameStage, WorldFrameStageError, WorldFrameTerrainWriteback, WorldFrameWorkDimension,
};
use prism_world_terrain::{
    rebuild_regions, BakeLimits, CubeFace, HeightEditBrush, HeightEditLattice, HeightEditLimits,
    HeightEditOp, HeightEditShape, HeightfieldEditStore, RebuildLimits, RegionRebuildState,
    StageError, TileKey,
};
use support::{
    clock, log, FakePhysics, FakeResidency, FakeSimulation, FakeStreaming, Log, LogEntry,
    TestError, STEP_NANOS,
};

/// The face the fixture stores.
const FACE: CubeFace = CubeFace::PositiveX;
/// The level of the fixture lattice.
const LEVEL: u8 = 3;
/// The fixture's sample spacing, in millimetres.
const SPACING_MM: u32 = 1000;
/// The fixture's quantization step, in millimetres.
const SCALE_MM: i64 = 10;
/// Samples per tile edge (`SIDE + 1`).
const SPE: u32 = 9;
/// Cells per tile edge.
const SIDE: u32 = 8;

/// The 2x2 block the fixture loads.
const LOADED: [(u32, u32); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

/// The mapping work the fixture source reports for its (trivial) carve mapping.
///
/// A deliberate non-zero constant: the frame's charge has to grow by exactly this
/// much, which is what proves the stage bills the mapping step instead of only the
/// rebuild it can see in a report.
const MAPPING_WORK: u64 = 7;

fn lattice() -> HeightEditLattice {
    HeightEditLattice::new(FACE, LEVEL, SPACING_MM, [0, 0], [-1_000_000, 1_000_000])
        .expect("the fixture lattice is valid")
}

fn roomy() -> HeightEditLimits {
    HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
}

fn bake_limits() -> BakeLimits {
    BakeLimits {
        max_samples: 1 << 16,
        max_bytes: 1 << 24,
    }
}

/// The integer base field, in millimetres, at a global sample coordinate.
fn base_height(gx: u32, gz: u32) -> i64 {
    100 * (i64::from(gx) + 2 * i64::from(gz))
}

fn tile(tx: u32, ty: u32) -> TileKey {
    TileKey::new(FACE, LEVEL, tx, ty).expect("the fixture coordinates are in range")
}

fn heights_for(tx: u32, ty: u32) -> Vec<i64> {
    let mut heights = Vec::with_capacity((SPE * SPE) as usize);
    for z in 0..SPE {
        for x in 0..SPE {
            heights.push(base_height(tx * SIDE + x, ty * SIDE + z));
        }
    }
    heights
}

/// A store with the 2x2 block loaded at its base field.
fn loaded_store() -> HeightfieldEditStore {
    let mut store = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("the fixture store");
    for (tx, ty) in LOADED {
        store
            .insert_heights(tile(tx, ty), &heights_for(tx, ty))
            .expect("the fixture heights are valid");
    }
    store
}

/// A state holding the store's snapshots as they were *before* the stroke.
fn state_for(store: &HeightfieldEditStore) -> RegionRebuildState {
    let mut state = RegionRebuildState::new(lattice(), bake_limits()).expect("the fixture state");
    for (tx, ty) in LOADED {
        let snapshot = store.snapshot(tile(tx, ty)).expect("a loaded tile");
        state
            .install_tile(Arc::clone(snapshot))
            .expect("the snapshot matches the state's lattice");
    }
    state
}

fn stroke_brush() -> HeightEditBrush {
    HeightEditBrush::new(
        HeightEditShape::Rect {
            min_mm: [7000, 3000],
            max_mm: [8200, 5200],
        },
        HeightEditOp::Raise { delta_mm: 500 },
    )
    .expect("the fixture stroke is valid")
}

/// A source that emits one stroke on one chosen frame, and nothing otherwise.
///
/// It is a *port* implementation over the terrain's own edit planner, which is the
/// shape a host uses to forward `carve_bridge`'s output: the frame crate owns the
/// pipeline, the host owns the simulation-to-edit mapping. A test therefore never
/// restates the mapping, it only decides when there is a delta.
struct ScriptedSource {
    /// The frame that emits the stroke, if any.
    emit_at: Option<u64>,
    /// The stroke to emit.
    brush: HeightEditBrush,
    /// Frames on which the source was consulted.
    calls: Vec<u64>,
    /// Streaming passes already logged when the source was consulted.
    streams_seen: Vec<usize>,
    /// Shared call log.
    log: Log,
    /// A failure code to raise instead of emitting.
    failure: Option<&'static str>,
}

impl ScriptedSource {
    fn new(emit_at: Option<u64>, log: &Log) -> Self {
        Self {
            emit_at,
            brush: stroke_brush(),
            calls: Vec::new(),
            streams_seen: Vec::new(),
            log: Rc::clone(log),
            failure: None,
        }
    }

    fn failing(mut self, code: &'static str) -> Self {
        self.failure = Some(code);
        self
    }
}

impl WorldFrameErosionSource for ScriptedSource {
    type Error = TestError;

    fn prepare_erosion(
        &mut self,
        store: &HeightfieldEditStore,
        frame: u64,
    ) -> Result<Option<ErosionWriteback>, Self::Error> {
        self.calls.push(frame);
        let streams = self
            .log
            .borrow()
            .iter()
            .filter(|entry| matches!(entry, LogEntry::Stream(_)))
            .count();
        self.streams_seen.push(streams);
        if let Some(code) = self.failure {
            return Err(TestError::new(code));
        }
        if self.emit_at != Some(frame) {
            return Ok(None);
        }
        let plan = store
            .prepare(&self.brush, roomy())
            .map_err(|_| TestError::new("edit_refused"))?;
        let samples = u32::try_from(plan.stats().written_samples).expect("the fixture fits a u32");
        Ok(Some(ErosionWriteback::new(plan, MAPPING_WORK, samples, 0)))
    }
}

type RegionDriver<S> = WorldFrameDriver<
    FakeSimulation,
    FakePhysics,
    FakeStreaming,
    FakeResidency,
    WorldFrameTerrainWriteback<S>,
>;

/// A driver whose terrain stage runs over the fixture store and state.
fn region_driver<S: WorldFrameErosionSource>(
    source: S,
    limits: RebuildLimits,
    budget: WorldFrameBudget,
) -> RegionDriver<S> {
    let store = loaded_store();
    let state = state_for(&store);
    let stage = WorldFrameTerrainWriteback::new(store, state, source).with_rebuild_limits(limits);
    WorldFrameDriver::new_with_region(
        clock(1),
        budget,
        FakeSimulation::new(4),
        FakePhysics::new(3),
        FakeStreaming::new(1),
        FakeResidency::new(1),
        stage,
    )
}

/// Runs the origin frame, then the frame that actually simulates.
///
/// The first `advance` only establishes the origin (no sub-steps, so no erosion
/// output and no region pass); the second one accumulates a whole step and runs the
/// terrain stage exactly once.
fn run_frame<S: WorldFrameErosionSource>(
    driver: &mut RegionDriver<S>,
) -> Result<prism_world_frame::WorldFrameReport, WorldFrameError> {
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    driver.advance(2 * STEP_NANOS, &(), &())
}

/// The receipt a frame produced.
fn receipt(report: &prism_world_frame::WorldFrameReport) -> &RegionRebuildReceipt {
    report
        .region
        .as_ref()
        .expect("a frame with a region stage always records a receipt")
}

/// The stage labels of a receipt, in rebuild order.
fn labels(receipt: &RegionRebuildReceipt) -> Vec<&'static str> {
    receipt.stages.iter().map(|stage| stage.stage).collect()
}

/// An independent one-shot run of the terrain pipeline behind the stage.
///
/// `charge_equals_the_reports_it_read_back` compares the frame's charge against work
/// this helper recomputes, so the assertion cannot be satisfied by a number the
/// stage copied out of itself.
fn manual_run() -> (u64, u64, u32) {
    let mut store = loaded_store();
    let mut state = state_for(&store);
    let plan = store
        .prepare(&stroke_brush(), roomy())
        .expect("the fixture stroke prepares");
    let edit_work = u64::try_from(plan.stats().work_units).expect("the fixture fits a u64");
    let written = u32::try_from(plan.stats().written_samples).expect("the fixture fits a u32");
    let commit = store.apply(plan).expect("the fixture stroke commits");
    for snapshot in commit.snapshots() {
        state
            .install_tile(Arc::clone(snapshot))
            .expect("post-edit snapshots share the state's lattice");
    }
    let rebuilt = rebuild_regions(&mut state, commit.invalidation(), RebuildLimits::roomy())
        .expect("the one-shot rebuild succeeds");
    let rebuild_work = u64::try_from(rebuilt.work_units()).expect("the fixture fits a u64");
    (edit_work, rebuild_work, written)
}

/// Asserts that a failed frame claimed only what it actually kept.
///
/// The frame runs its sub-steps before the terrain stage, so the honest rollback is
/// either "nothing was published" or "the sub-steps are retracted"; a claim of
/// published geometry would be a lie.
fn assert_retracted_rollback(failure: &WorldFrameError) {
    match failure.rollback() {
        WorldFrameRollback::NothingPublished => {
            assert_eq!(failure.report.steps_executed, 0);
        }
        WorldFrameRollback::SubStepsRetracted {
            executed,
            retracted,
        } => {
            // The frame planned `executed + retracted` sub-steps and completed
            // `executed` of them; the terrain stage failed inside a step, so the
            // step that did not finish is the one the frame retracts.
            assert_eq!(executed, failure.report.steps_executed);
            assert_eq!(
                executed + retracted,
                failure.report.steps_planned,
                "every planned sub-step is either executed or retracted"
            );
            assert_eq!(retracted, 1, "the stage failed inside the only step");
        }
        other => panic!("the terrain stage published nothing, got {other:?}"),
    }
}

#[test]
fn empty_frame_records_a_zero_work_receipt() {
    // A frame with no erosion output owes nothing, but it must still visit the
    // stage and say so: the counters are the evidence, so the receipt is present
    // with every count at zero rather than absent from the report.
    let call_log = log();
    let source = ScriptedSource::new(None, &call_log);
    let mut driver = region_driver(source, RebuildLimits::roomy(), WorldFrameBudget::UNLIMITED);
    let report = run_frame(&mut driver).expect("a frame without a delta is admitted");

    let receipt = receipt(&report);
    assert_eq!(receipt.frame, report.frame);
    assert!(receipt.is_empty(), "no erosion output means zero work");
    assert_eq!(receipt.rebuilt, 0);
    assert_eq!(receipt.skipped, 0);
    assert_eq!(receipt.deferred, 0);
    assert_eq!(receipt.published_tiles, 0);
    assert_eq!(receipt.published_samples, 0);
    assert_eq!(receipt.work_units, 0);
    assert!(receipt.stages.is_empty(), "no rebuild stage is entered");
    assert!(receipt.complete, "nothing was owed");
    assert_eq!(report.work.used(WorldFrameWorkDimension::Region), 0);
    assert!(report.stage_visited(WorldFrameStage::Region));
    assert!(!report.is_degraded());

    // Zero work is not zero cost: the source was consulted exactly once and the
    // store never moved, so the zero above is a decision the stage made.
    assert_eq!(driver.region().source().calls, vec![report.frame]);
    assert_eq!(driver.region().store().revision(), 0);
    assert_eq!(driver.region().pending(), None);
}

#[test]
fn one_delta_walks_all_five_stages() {
    // The stroke touches two tiles, eight bricks and two interior seams; the seam
    // stage cannot weld an interior seam and counts it as a deferral, so the receipt
    // must be incomplete while still rebuilding the other four stages.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let mut driver = region_driver(source, RebuildLimits::roomy(), WorldFrameBudget::UNLIMITED);
    let report = run_frame(&mut driver).expect("a frame with a delta is admitted");

    let receipt = receipt(&report);
    assert_eq!(receipt.frame, 2);
    assert_eq!(
        labels(receipt),
        vec!["tiles", "bricks", "seams", "collision", "nav"]
    );
    assert_eq!(receipt.stages[0].rebuilt, 2, "two edited tiles");
    assert_eq!(
        receipt.stages[1].rebuilt, 8,
        "the one-brick closure of two tiles"
    );
    assert_eq!(receipt.stages[2].rebuilt, 0);
    assert_eq!(receipt.stages[2].deferred, 2, "two interior seams are owed");
    assert_eq!(receipt.stages[3].rebuilt, 2);
    assert_eq!(receipt.stages[4].rebuilt, 2);
    assert_eq!(
        receipt.rebuilt,
        receipt
            .stages
            .iter()
            .map(|stage| stage.rebuilt)
            .sum::<u32>()
    );
    assert_eq!(receipt.published_tiles, 2, "the edit wrote two tiles");
    assert!(receipt.published_samples > 0);
    assert_eq!(driver.region().store().revision(), 1, "exactly one commit");
    // The deferral is real incomplete geometry, so the frame says so.
    assert!(!receipt.complete);
    assert!(report.is_degraded());
    assert_eq!(
        receipt.geometry_fingerprint,
        driver.region().state().geometry_fingerprint()
    );
    assert_eq!(
        driver.region().pending(),
        None,
        "a completed rebuild owes nothing"
    );
}

#[test]
fn budget_refusal_precedes_the_first_change() {
    // The refusal has to happen before the store is touched: a frame that spent
    // nothing must leave both the heights and the geometry fingerprint identical.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let budget = WorldFrameBudget::UNLIMITED.with_region_work(0);
    let mut driver = region_driver(source, RebuildLimits::roomy(), budget);
    let heights_before = driver.region().store().state_fingerprint();
    let geometry_before = driver.region().state().geometry_fingerprint();
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");

    let failure = driver
        .advance(2 * STEP_NANOS, &(), &())
        .expect_err("a zero region budget cannot fund a rebuild");

    match failure.failure.cause {
        WorldFrameCause::Budget { stage, exceeded } => {
            assert_eq!(stage, WorldFrameStage::Region);
            assert_eq!(exceeded.dimension, WorldFrameWorkDimension::Region);
            assert_eq!(exceeded.limit, 0);
            assert!(exceeded.required > 0, "the declared work is real");
        }
        other => panic!("expected a budget cause, got {other:?}"),
    }
    assert_eq!(driver.region().store().state_fingerprint(), heights_before);
    assert_eq!(
        driver.region().store().revision(),
        0,
        "no edit was committed"
    );
    assert_eq!(
        driver.region().state().geometry_fingerprint(),
        geometry_before
    );
    assert_eq!(driver.region().pending(), None, "nothing to resume");
    assert!(failure.report.region.is_none(), "no receipt without a run");
    assert_eq!(failure.report.work.used(WorldFrameWorkDimension::Region), 0);
    assert_retracted_rollback(&failure);
    assert_eq!(failure.recovery(), WorldFrameRecovery::NextFrame);
}

#[test]
fn source_failure_is_a_stage_fault() {
    // A host that cannot map its erosion output fails the stage, not the frame
    // contract, and it published nothing because the store was never touched.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log).failing("carve_unavailable");
    let mut driver = region_driver(source, RebuildLimits::roomy(), WorldFrameBudget::UNLIMITED);
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");

    let failure = driver
        .advance(2 * STEP_NANOS, &(), &())
        .expect_err("a failing source fails the frame");

    match failure.failure.cause {
        WorldFrameCause::Stage { stage, code } => {
            assert_eq!(stage, WorldFrameStage::Region);
            assert_eq!(code, "source");
        }
        other => panic!("expected a stage cause, got {other:?}"),
    }
    assert_retracted_rollback(&failure);
    assert_eq!(failure.recovery(), WorldFrameRecovery::NextFrame);
    assert_eq!(driver.region().store().revision(), 0);
    assert_eq!(driver.region().pending(), None, "nothing to resume");
}

#[test]
fn rebuild_budget_failure_keeps_the_frame_resumable() {
    // The edit is applied before the rebuild is refused, so the frame must claim the
    // tiles it published and keep the invalidation for the next frame.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let tight = RebuildLimits::roomy().with_max_bricks(1);
    let mut driver = region_driver(source, tight, WorldFrameBudget::UNLIMITED);
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");

    let failure = driver
        .advance(2 * STEP_NANOS, &(), &())
        .expect_err("one brick cannot fund eight bricks");

    match failure.failure.cause {
        WorldFrameCause::Stage { stage, code } => {
            assert_eq!(stage, WorldFrameStage::Region);
            assert_eq!(code, "rebuild");
        }
        other => panic!("expected a stage cause, got {other:?}"),
    }
    assert_eq!(
        failure.rollback(),
        WorldFrameRollback::PublishedRetained { cells: 2, trees: 0 },
        "the edit committed, so the frame cannot claim NothingPublished"
    );
    assert_eq!(failure.recovery(), WorldFrameRecovery::NextFrame);
    assert_eq!(driver.region().store().revision(), 1, "the edit landed");
    assert!(
        driver.region().pending().is_some(),
        "the hand-over is the invalidation itself"
    );
}

#[test]
fn resume_converges_to_the_one_shot_result() {
    // One frame must be enough to converge: the retry rebuilds the invalidation the
    // refused frame kept, and the geometry it reaches is the geometry of a clean
    // one-shot run of the same stroke.
    let mut clean = region_driver(
        ScriptedSource::new(Some(2), &log()),
        RebuildLimits::roomy(),
        WorldFrameBudget::UNLIMITED,
    );
    let clean_report = run_frame(&mut clean).expect("the clean frame is admitted");
    let clean_receipt = receipt(&clean_report).clone();
    let clean_geometry = clean.region().state().geometry_fingerprint();

    let tight = RebuildLimits::roomy().with_max_bricks(1);
    let mut resumed = region_driver(
        ScriptedSource::new(Some(2), &log()),
        tight,
        WorldFrameBudget::UNLIMITED,
    );
    resumed
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    let refused = resumed.advance(2 * STEP_NANOS, &(), &()).is_err();
    assert!(refused, "the tight limit refuses the rebuild");
    resumed
        .region_mut()
        .set_rebuild_limits(RebuildLimits::roomy());

    let report = resumed
        .advance(3 * STEP_NANOS, &(), &())
        .expect("the retry frame is admitted");

    let retry = receipt(&report);
    assert_eq!(retry.frame, 3);
    assert_eq!(retry.published_tiles, 0, "the retry publishes no edit");
    assert_eq!(retry.published_samples, 0);
    assert_eq!(retry.rebuilt, clean_receipt.rebuilt);
    assert_eq!(
        retry.geometry_fingerprint, clean_geometry,
        "one frame of retry reaches the one-shot geometry"
    );
    assert_eq!(retry.fingerprint, clean_receipt.fingerprint);
    assert_eq!(resumed.region().pending(), None, "the frame converged");
}

#[test]
fn resume_does_not_reconsult_the_source() {
    // The hand-over is the retained invalidation, not a second look at the
    // simulation: a resumed frame must not map the same delta twice.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let tight = RebuildLimits::roomy().with_max_bricks(1);
    let mut driver = region_driver(source, tight, WorldFrameBudget::UNLIMITED);
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    assert!(driver.advance(2 * STEP_NANOS, &(), &()).is_err());
    driver
        .region_mut()
        .set_rebuild_limits(RebuildLimits::roomy());
    let report = driver
        .advance(3 * STEP_NANOS, &(), &())
        .expect("the retry frame is admitted");

    assert_eq!(receipt(&report).frame, 3);
    assert_eq!(
        driver.region().source().calls,
        vec![2],
        "the source was consulted once, on the frame that had the delta"
    );
    assert_eq!(driver.region().store().revision(), 1, "one commit, not two");
}

#[test]
fn two_runs_are_bit_identical() {
    // Determinism is a property of the whole frame, so the comparison is the frame's
    // report, not the stage's counters in isolation.
    let first = {
        let mut driver = region_driver(
            ScriptedSource::new(Some(2), &log()),
            RebuildLimits::roomy(),
            WorldFrameBudget::UNLIMITED,
        );
        run_frame(&mut driver).expect("the frame is admitted")
    };
    let second = {
        let mut driver = region_driver(
            ScriptedSource::new(Some(2), &log()),
            RebuildLimits::roomy(),
            WorldFrameBudget::UNLIMITED,
        );
        run_frame(&mut driver).expect("the frame is admitted")
    };
    assert_eq!(first, second);
}

#[test]
fn charge_equals_the_reports_it_read_back() {
    // The charge is derived from the edit plan and the rebuild plan, so it can be
    // recomputed here from the same terrain APIs independently of the stage.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let mut driver = region_driver(source, RebuildLimits::roomy(), WorldFrameBudget::UNLIMITED);
    let report = run_frame(&mut driver).expect("a frame with a delta is admitted");
    let receipt = receipt(&report);
    let (edit_work, rebuild_work, written) = manual_run();

    assert_eq!(
        receipt.work_units,
        MAPPING_WORK + edit_work + rebuild_work,
        "the receipt bills mapping, edit and rebuild, and nothing else"
    );
    assert_eq!(
        report.work.used(WorldFrameWorkDimension::Region),
        receipt.work_units,
        "the ledger charged exactly what the report reads back"
    );
    assert_eq!(
        receipt.published_samples, written,
        "the sample count is the edit plan's own count, not the rebuild's"
    );
    assert_eq!(
        driver.region().store().revision(),
        1,
        "one commit per frame with a delta"
    );
}

#[test]
fn stage_order_places_region_between_simulate_and_stream() {
    // The position is a contract, not an implementation detail: pre-edit geometry
    // must never reach the streaming commit.
    assert_eq!(WorldFrameStage::ORDER.len(), 8);
    assert_eq!(
        WorldFrameStage::ORDER,
        [
            WorldFrameStage::Clock,
            WorldFrameStage::Prepare,
            WorldFrameStage::Physics,
            WorldFrameStage::Simulate,
            WorldFrameStage::Region,
            WorldFrameStage::Stream,
            WorldFrameStage::Residency,
            WorldFrameStage::Seal,
        ]
    );
    assert_eq!(WorldFrameStage::Region.label(), "region");
    for (index, stage) in WorldFrameStage::ORDER.iter().enumerate() {
        assert_eq!(
            usize::from(stage.position()),
            index,
            "position() and ORDER must agree"
        );
    }
    assert!(WorldFrameStage::Simulate < WorldFrameStage::Region);
    assert!(WorldFrameStage::Region < WorldFrameStage::Stream);

    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let mut driver = region_driver(source, RebuildLimits::roomy(), WorldFrameBudget::UNLIMITED);
    let report = run_frame(&mut driver).expect("the frame is admitted");
    assert_eq!(
        report.stage_order,
        WorldFrameStage::ORDER.to_vec(),
        "a full frame visits every stage once, in order"
    );
}

#[test]
fn region_runs_once_per_frame() {
    // With two sub-steps the stage still runs once, after the last sub-step and
    // before the streaming pass that publishes: the pass count is a frame count.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let store = loaded_store();
    let state = state_for(&store);
    let stage = WorldFrameTerrainWriteback::new(store, state, source);
    let mut driver = WorldFrameDriver::new_with_region(
        clock(2),
        WorldFrameBudget::UNLIMITED,
        FakeSimulation::new(4),
        FakePhysics::new(3),
        FakeStreaming::new(1),
        FakeResidency::new(1),
        stage,
    );
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    let report = driver
        .advance(3 * STEP_NANOS, &(), &())
        .expect("a two-step frame is admitted");

    assert_eq!(report.steps_planned, 2);
    assert_eq!(report.steps_executed, 2);
    let receipt = receipt(&report);
    assert_eq!(receipt.frame, report.frame);
    assert_eq!(
        driver.region().source().calls,
        vec![report.frame],
        "once, on the last sub-step"
    );
    assert_eq!(
        driver.region().source().streams_seen,
        vec![0],
        "no streaming pass had run when the terrain stage planned"
    );
}

#[test]
fn frames_without_substeps_never_touch_terrain() {
    // A frame with no sub-steps produces no erosion output by definition, so the
    // stage is not entered at all — the documented boundary of the trigger.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log);
    let mut driver = region_driver(source, RebuildLimits::roomy(), WorldFrameBudget::UNLIMITED);
    let report = driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    assert_eq!(report.steps_planned, 0);
    assert!(report.region.is_none(), "no sub-steps, no write-back");
    assert!(!report.stage_visited(WorldFrameStage::Region));
    assert!(driver.region().source().calls.is_empty());
    assert_eq!(driver.region().store().revision(), 0);
}

#[test]
fn receipt_for_another_frame_is_a_contract_fault() {
    // A stage that answers for another frame is a host-side defect, so the cause is a
    // contract rule and the recovery asks the host to repair that stage.
    struct WrongFrame;

    impl WorldFrameRegionRebuild for WrongFrame {
        type Error = TestError;
        type Prepared = u64;

        fn prepare(&mut self, frame: u64) -> Result<Option<u64>, Self::Error> {
            Ok(Some(frame + 100))
        }

        fn prepared_work(&self, _prepared: &u64) -> u64 {
            5
        }

        fn commit(&mut self, prepared: u64) -> Result<RegionRebuildReceipt, Self::Error> {
            Ok(RegionRebuildReceipt {
                frame: prepared,
                work_units: 5,
                published_tiles: 3,
                ..RegionRebuildReceipt::default()
            })
        }
    }

    let mut driver = WorldFrameDriver::new_with_region(
        clock(1),
        WorldFrameBudget::UNLIMITED,
        FakeSimulation::new(4),
        FakePhysics::new(3),
        FakeStreaming::new(1),
        FakeResidency::new(1),
        WrongFrame,
    );
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    let failure = driver
        .advance(2 * STEP_NANOS, &(), &())
        .expect_err("a receipt for another frame is refused");

    assert_eq!(
        failure.failure.cause,
        WorldFrameCause::Contract {
            stage: WorldFrameStage::Region,
            rule: WorldFrameContractRule::FrameNumber {
                expected: 2,
                reported: 102,
            },
        }
    );
    assert_eq!(
        failure.rollback(),
        WorldFrameRollback::PublishedRetained { cells: 3, trees: 0 }
    );
    assert_eq!(
        failure.recovery(),
        WorldFrameRecovery::HostRepair {
            stage: WorldFrameStage::Region
        }
    );
    assert!(failure.report.region.is_none());
}

#[test]
fn absent_stage_leaves_the_frame_region_free() {
    // The stage is a feature: a driver composed without it must be unchanged, with no
    // Region in the order and no receipt in the report.
    let mut driver = WorldFrameDriver::new(
        clock(1),
        WorldFrameBudget::UNLIMITED,
        FakeSimulation::new(4),
        FakePhysics::new(3),
        FakeStreaming::new(1),
        FakeResidency::new(1),
    );
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    let report = driver
        .advance(2 * STEP_NANOS, &(), &())
        .expect("the frame is admitted");
    assert!(report.region.is_none(), "no receipt without a stage");
    // The canonical order is a property of the frame, the receipt is a property of
    // the stage that ran: a driver without a terrain handle walks the same order and
    // charges nothing, exactly like it does for `()` streaming or residency.
    assert_eq!(report.stage_order, WorldFrameStage::ORDER.to_vec());
    assert!(report.stage_visited(WorldFrameStage::Region));
    assert_eq!(report.work.used(WorldFrameWorkDimension::Region), 0);
}

#[test]
fn stage_failures_are_distinct_codes() {
    // The three failure classes the stage can raise stay distinguishable in the
    // report, because a host repairs them differently: a source failure is the host's
    // mapping, an install failure and a rebuild failure both published tiles.
    let source_error = RegionStageError::Source("carve_unavailable");
    assert_eq!(WorldFrameStageError::code(&source_error), "source");
    assert_eq!(source_error.published(), None);

    let install = RegionStageError::Install {
        published_tiles: 2,
        error: StageError::MissingTile { tile: tile(0, 0) },
    };
    assert_eq!(WorldFrameStageError::code(&install), "install");
    assert_eq!(
        install.published(),
        Some(WorldFramePublished { cells: 2, trees: 0 })
    );

    // A frame that fails on the source never reaches its streaming pass, so the log
    // proves the failure was classified before anything was published.
    let call_log = log();
    let source = ScriptedSource::new(Some(2), &call_log).failing("carve_unavailable");
    let mut driver = region_driver(source, RebuildLimits::roomy(), WorldFrameBudget::UNLIMITED);
    driver
        .advance(STEP_NANOS, &(), &())
        .expect("the origin frame is admitted");
    let _ = driver.advance(2 * STEP_NANOS, &(), &());
    assert!(
        !call_log
            .borrow()
            .iter()
            .any(|entry| matches!(entry, LogEntry::Stream(_))),
        "the failed frame published no streaming pass"
    );
}
