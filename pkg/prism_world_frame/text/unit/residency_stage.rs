//! Unit tests for the frame's residency stage (`src/residency_stage.rs`).
//!
//! Every test runs the stage against a fake backend that mints handles from a
//! counter, so a report is reproducible and a failure can be aimed at exactly one
//! payload. The invariant tests do not trust the stage's own verdict: they re-check
//! the ledger's display set against its resident set after each adopted frame.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::cell::Cell;

use prism_world::fixed_step::{FixedStepBudget, FixedStepClock};
use prism_world_frame::{
    ResidencyBackend, ResidencyDemand, ResidencyDimension, ResidencyHandle, ResidencyKey,
    ResidencyLimits, ResidencyPhase, ResidencyRequest, ResidencySpend, ResidencyStage,
    ResidencyStageError, ResidencyStageReport, ResidencyUsage, WorldFrameBudget, WorldFrameCause,
    WorldFrameDriver, WorldFrameRecovery, WorldFrameResidency, WorldFrameRollback, WorldFrameStage,
    WorldFrameStageError,
};

/// One fixed sub-step, in nanoseconds.
const STEP: u64 = 16_666_667;

/// What the fake backend can be told to break.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FakeFault {
    /// A key with no declared size.
    Missing,
    /// A payload that refuses to load.
    Load,
    /// A payload that refuses to unload.
    Unload,
}

impl core::fmt::Display for FakeFault {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(self.code())
    }
}

impl WorldFrameStageError for FakeFault {
    fn code(&self) -> &'static str {
        match self {
            Self::Missing => "fake_missing",
            Self::Load => "fake_load",
            Self::Unload => "fake_unload",
        }
    }
}

/// A backend that loads into a map and mints handles from a counter.
///
/// Nothing here is timed or hashed: handle `n` is the `n`th load the backend ever
/// performed, which is what makes "the same demand produces the same report"
/// checkable.
struct FakeBackend {
    sizes: BTreeMap<ResidencyKey, u64>,
    holders: BTreeMap<ResidencyKey, ResidencyHandle>,
    fail_load: Option<ResidencyKey>,
    fail_unload: Option<ResidencyHandle>,
    extra_bytes: u64,
    next_handle: u64,
    loads: u32,
    unloads: u32,
    declares: Cell<u32>,
}

impl FakeBackend {
    fn new(sizes: &[(u64, u32, u64)]) -> Self {
        Self {
            sizes: sizes
                .iter()
                .map(|(cluster, level, bytes)| (ResidencyKey::new(*cluster, *level), *bytes))
                .collect(),
            holders: BTreeMap::new(),
            fail_load: None,
            fail_unload: None,
            extra_bytes: 0,
            next_handle: 0,
            loads: 0,
            unloads: 0,
            declares: Cell::new(0),
        }
    }

    fn overreporting(mut self, extra_bytes: u64) -> Self {
        self.extra_bytes = extra_bytes;
        self
    }

    fn resident(&self) -> Vec<ResidencyKey> {
        self.holders.keys().copied().collect()
    }
}

impl ResidencyBackend for FakeBackend {
    type Error = FakeFault;

    fn declare(&self, key: ResidencyKey) -> Result<u64, Self::Error> {
        self.declares.set(self.declares.get() + 1);
        self.sizes.get(&key).copied().ok_or(FakeFault::Missing)
    }

    fn acquire(&mut self, key: ResidencyKey) -> Result<ResidencyHandle, Self::Error> {
        if self.fail_load == Some(key) {
            return Err(FakeFault::Load);
        }
        if let Some(handle) = self.holders.get(&key) {
            return Ok(*handle);
        }
        if !self.sizes.contains_key(&key) {
            return Err(FakeFault::Missing);
        }
        self.next_handle += 1;
        self.loads += 1;
        let handle = ResidencyHandle::new(self.next_handle);
        self.holders.insert(key, handle);
        Ok(handle)
    }

    fn release(&mut self, handle: ResidencyHandle) -> Result<(), Self::Error> {
        if self.fail_unload == Some(handle) {
            return Err(FakeFault::Unload);
        }
        self.unloads += 1;
        if let Some(key) = self
            .holders
            .iter()
            .find(|(_, held)| **held == handle)
            .map(|(key, _)| *key)
        {
            self.holders.remove(&key);
        }
        Ok(())
    }

    fn usage(&self) -> ResidencyUsage {
        let bytes = self
            .holders
            .keys()
            .filter_map(|key| self.sizes.get(key).copied())
            .sum::<u64>()
            .saturating_add(self.extra_bytes);
        ResidencyUsage::new(u32::try_from(self.holders.len()).unwrap_or(u32::MAX), bytes)
    }
}

/// The payload catalogue every test draws from: two levels of cluster 1, two other
/// clusters, and sizes that make a byte ceiling easy to state exactly.
const CATALOGUE: &[(u64, u32, u64)] = &[
    (1, 4, 100),
    (1, 5, 120),
    (2, 4, 200),
    (3, 7, 300),
    (4, 2, 50),
];

fn backend() -> FakeBackend {
    FakeBackend::new(CATALOGUE)
}

fn stage() -> ResidencyStage<FakeBackend> {
    ResidencyStage::unlimited(backend())
}

fn key(cluster: u64, level: u32) -> ResidencyKey {
    ResidencyKey::new(cluster, level)
}

/// A demand that displays exactly `entries`.
fn display(entries: &[(u64, u32)]) -> ResidencyDemand {
    ResidencyDemand::new().with_requests(
        entries
            .iter()
            .map(|(cluster, level)| ResidencyRequest::display(*cluster, *level))
            .collect(),
    )
}

/// Re-checks the invariant the stage exists for, from the outside.
fn assert_no_gap(stage: &ResidencyStage<FakeBackend>) {
    let snapshot = stage.snapshot();
    for (cluster, level) in snapshot.displays() {
        assert!(
            stage.handle_of(key(*cluster, *level)).is_some(),
            "cluster {cluster} displays level {level} with no resident handle"
        );
    }
}

fn expect_report(
    stage: &mut ResidencyStage<FakeBackend>,
    frame: u64,
    demand: &ResidencyDemand,
) -> ResidencyStageReport {
    match stage.plan_frame(frame, demand) {
        Ok(report) => report,
        Err(error) => panic!("frame {frame} was refused: {error}"),
    }
}

fn expect_refusal(
    stage: &mut ResidencyStage<FakeBackend>,
    frame: u64,
    demand: &ResidencyDemand,
) -> ResidencyStageError<FakeFault> {
    match stage.plan_frame(frame, demand) {
        Ok(report) => panic!("frame {frame} was admitted with report {report:?}"),
        Err(error) => error,
    }
}

#[test]
fn an_empty_demand_publishes_nothing() {
    let mut stage = stage();
    let report = expect_report(&mut stage, 1, &ResidencyDemand::new());
    assert_eq!(report.projected(), ResidencySpend::ZERO);
    assert_eq!(report.actual(), ResidencySpend::ZERO);
    assert!(report.loaded().is_empty());
    assert!(report.released().is_empty());
    assert!(report.switches().is_empty());
    assert_eq!(stage.snapshot().displays().len(), 0);
    assert_eq!(stage.snapshot().residents().len(), 0);
    assert_eq!(stage.backend().loads, 0);
    assert_eq!(stage.backend().declares.get(), 0);
}

#[test]
fn the_first_frame_loads_the_display_set() {
    let mut stage = stage();
    let demand = display(&[(1, 4), (2, 4)]);
    let report = expect_report(&mut stage, 1, &demand);
    assert_eq!(report.loaded(), &[key(1, 4), key(2, 4)]);
    assert!(report.released().is_empty());
    assert_eq!(report.actual().requests(), 2);
    assert_eq!(report.actual().handles(), 2);
    assert_eq!(report.actual().bytes(), 300);
    assert_eq!(report.actual().switches(), 2);
    assert_eq!(report.projected(), report.actual());
    assert_eq!(
        stage.backend().resident(),
        alloc::vec![key(1, 4), key(2, 4)]
    );
    assert_no_gap(&stage);
}

#[test]
fn a_stable_frame_issues_no_request() {
    let mut stage = stage();
    let demand = display(&[(1, 4), (2, 4)]);
    expect_report(&mut stage, 1, &demand);
    let before = stage.snapshot();
    let report = expect_report(&mut stage, 2, &demand);
    assert!(report.loaded().is_empty());
    assert!(report.released().is_empty());
    assert!(report.switches().is_empty());
    assert_eq!(report.actual().requests(), 0);
    assert_eq!(report.actual().handles(), 2);
    assert_eq!(stage.snapshot(), before);
    assert_no_gap(&stage);
}

#[test]
fn a_level_switch_loads_before_it_drops_the_old_level() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let report = expect_report(&mut stage, 2, &display(&[(1, 5)]));
    assert_eq!(report.loaded(), &[key(1, 5)]);
    assert_eq!(report.released(), &[key(1, 4)]);
    assert_eq!(report.actual().requests(), 2);
    assert_eq!(report.actual().switches(), 1);
    assert_eq!(report.switches()[0].from(), Some(4));
    assert_eq!(report.switches()[0].to(), Some(5));
    assert_eq!(stage.backend().resident(), alloc::vec![key(1, 5)]);
    assert_no_gap(&stage);
}

#[test]
fn hiding_a_cluster_releases_its_payload() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    let report = expect_report(&mut stage, 2, &display(&[(2, 4)]));
    assert_eq!(report.released(), &[key(1, 4)]);
    assert_eq!(report.actual().switches(), 1);
    assert_eq!(report.switches()[0].to(), None);
    assert_eq!(stage.displayed(1), None);
    assert_eq!(stage.backend().resident(), alloc::vec![key(2, 4)]);
    assert_no_gap(&stage);
}

#[test]
fn a_retained_level_survives_the_switch_and_is_pruned_when_it_is_dropped() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let retaining =
        ResidencyDemand::new().request(ResidencyRequest::display(1, 5).retaining(alloc::vec![4]));
    let report = expect_report(&mut stage, 2, &retaining);
    assert_eq!(report.loaded(), &[key(1, 5)]);
    assert!(report.released().is_empty());
    assert_eq!(report.actual().handles(), 2);
    assert_eq!(report.actual().bytes(), 220);
    assert_no_gap(&stage);
    let report = expect_report(&mut stage, 3, &display(&[(1, 5)]));
    assert_eq!(report.released(), &[key(1, 4)]);
    assert_eq!(report.actual().handles(), 1);
    assert_no_gap(&stage);
}

#[test]
fn an_explicit_release_frees_a_retained_payload() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let Some(handle) = stage.handle_of(key(1, 4)) else {
        panic!("the frame did not load the payload it displays")
    };
    let demand = ResidencyDemand::new().release(handle);
    let report = expect_report(&mut stage, 2, &demand);
    assert_eq!(report.released(), &[key(1, 4)]);
    assert_eq!(report.actual().requests(), 1);
    assert_eq!(stage.snapshot().residents().len(), 0);
    assert_no_gap(&stage);
}

#[test]
fn a_refusal_leaves_the_ledger_bit_for_bit_unchanged() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    let before = stage.snapshot();
    let loads = stage.backend().loads;
    let unloads = stage.backend().unloads;
    let duplicated = display(&[(1, 5), (1, 5)]);
    let error = expect_refusal(&mut stage, 2, &duplicated);
    assert!(matches!(
        error,
        ResidencyStageError::DuplicateCluster { cluster: 1 }
    ));
    assert_eq!(stage.snapshot(), before);
    assert_eq!(stage.backend().loads, loads);
    assert_eq!(stage.backend().unloads, unloads);
    assert_eq!(error.rollback(), WorldFrameRollback::NothingPublished);
    assert_eq!(error.recovery(), WorldFrameRecovery::NextFrame);
    assert!(stage
        .last_report()
        .is_some_and(|report| report.frame() == 1));
}

#[test]
fn releasing_a_displayed_payload_is_refused() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let Some(handle) = stage.handle_of(key(1, 4)) else {
        panic!("the frame did not load the payload it displays")
    };
    let demand = display(&[(1, 4)]).release(handle);
    let error = expect_refusal(&mut stage, 2, &demand);
    assert!(matches!(error, ResidencyStageError::ReleaseInUse { .. }));
    assert_eq!(stage.displayed(1), Some(4));
    assert_no_gap(&stage);
}

#[test]
fn an_unknown_handle_is_refused_without_a_backend_call() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let loads = stage.backend().loads;
    let unloads = stage.backend().unloads;
    let demand = ResidencyDemand::new().release(ResidencyHandle::new(9_999));
    let error = expect_refusal(&mut stage, 2, &demand);
    assert!(matches!(
        error,
        ResidencyStageError::UnknownHandle { handle } if handle.raw() == 9_999
    ));
    assert_eq!(stage.backend().loads, loads);
    assert_eq!(stage.backend().unloads, unloads);
}

#[test]
fn the_request_ceiling_refuses_one_request_short() {
    let limits = ResidencyLimits::new(1, u32::MAX, u64::MAX, u32::MAX);
    let mut stage = ResidencyStage::new(backend(), limits);
    let error = expect_refusal(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    assert!(matches!(
        error,
        ResidencyStageError::Budget {
            dimension: ResidencyDimension::Requests,
            projected: 2,
            limit: 1,
        }
    ));
    assert_eq!(stage.backend().loads, 0);
    assert_eq!(stage.snapshot().displays().len(), 0);
}

#[test]
fn the_handle_ceiling_refuses_one_handle_short() {
    let limits = ResidencyLimits::new(u32::MAX, 1, u64::MAX, u32::MAX);
    let mut stage = ResidencyStage::new(backend(), limits);
    let error = expect_refusal(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    assert!(matches!(
        error,
        ResidencyStageError::Budget {
            dimension: ResidencyDimension::Handles,
            projected: 2,
            limit: 1,
        }
    ));
    assert_eq!(stage.backend().loads, 0);
}

#[test]
fn the_byte_ceiling_refuses_one_byte_short() {
    let limits = ResidencyLimits::new(u32::MAX, u32::MAX, 299, u32::MAX);
    let mut stage = ResidencyStage::new(backend(), limits);
    let error = expect_refusal(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    assert!(matches!(
        error,
        ResidencyStageError::Budget {
            dimension: ResidencyDimension::Bytes,
            projected: 300,
            limit: 299,
        }
    ));
    assert_eq!(stage.backend().declares.get(), 2);
    assert_eq!(stage.backend().loads, 0);
}

#[test]
fn the_switch_ceiling_refuses_one_switch_short() {
    let limits = ResidencyLimits::new(u32::MAX, u32::MAX, u64::MAX, 1);
    let mut stage = ResidencyStage::new(backend(), limits);
    let error = expect_refusal(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    assert!(matches!(
        error,
        ResidencyStageError::Budget {
            dimension: ResidencyDimension::Switches,
            projected: 2,
            limit: 1,
        }
    ));
    assert_eq!(stage.backend().loads, 0);
}

#[test]
fn the_first_breaking_dimension_in_order_is_the_one_reported() {
    let mut stage = ResidencyStage::new(backend(), ResidencyLimits::new(0, 0, 0, 0));
    let error = expect_refusal(&mut stage, 1, &display(&[(1, 4)]));
    assert!(matches!(
        error,
        ResidencyStageError::Budget {
            dimension: ResidencyDimension::Requests,
            ..
        }
    ));
    assert_eq!(error.phase(), None);
    assert_eq!(error.rollback(), WorldFrameRollback::NothingPublished);
}

#[test]
fn the_byte_projection_covers_the_whole_resident_set() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let demand = display(&[(1, 4), (2, 4)]);
    let report = expect_report(&mut stage, 2, &demand);
    assert_eq!(report.loaded(), &[key(2, 4)]);
    assert_eq!(report.projected().bytes(), 300);
    assert_eq!(report.projected().handles(), 2);
    assert_eq!(report.actual().bytes(), 300);
}

#[test]
fn a_failed_load_rolls_back_the_frames_own_loads() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    let before = stage.snapshot();
    let unloads = stage.backend().unloads;
    stage.backend_mut().fail_load = Some(key(3, 7));
    let error = expect_refusal(&mut stage, 2, &display(&[(1, 5), (3, 7)]));
    assert!(matches!(
        error,
        ResidencyStageError::Backend {
            phase: ResidencyPhase::Acquire,
            cause: FakeFault::Load,
            ..
        }
    ));
    assert_eq!(error.rollback(), WorldFrameRollback::NothingPublished);
    assert_eq!(error.recovery(), WorldFrameRecovery::NextFrame);
    assert_eq!(stage.snapshot(), before);
    assert_eq!(
        stage.backend().resident(),
        alloc::vec![key(1, 4), key(2, 4)]
    );
    let rolled_back = stage.backend().unloads - unloads;
    assert_eq!(rolled_back, 1, "only the frame's own load is undone");
    assert_no_gap(&stage);
}

#[test]
fn a_failed_load_leaves_the_display_set_untouched() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    stage.backend_mut().fail_load = Some(key(2, 4));
    let error = expect_refusal(&mut stage, 2, &display(&[(2, 4)]));
    assert_eq!(error.phase(), Some(ResidencyPhase::Acquire));
    assert!(error.cause().is_some());
    assert_eq!(stage.displayed(1), Some(4));
    assert_eq!(stage.displayed(2), None);
    assert_no_gap(&stage);
}

#[test]
fn a_failed_release_after_the_publish_is_retained() {
    let mut stage = ResidencyStage::new(backend(), ResidencyLimits::UNLIMITED);
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let Some(doomed) = stage.handle_of(key(1, 4)) else {
        panic!("the frame did not load the payload it displays")
    };
    stage.backend_mut().fail_unload = Some(doomed);
    let error = expect_refusal(&mut stage, 2, &display(&[(1, 5)]));
    assert!(matches!(
        error,
        ResidencyStageError::Backend {
            phase: ResidencyPhase::Release,
            cause: FakeFault::Unload,
            ..
        }
    ));
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::PublishedRetained { cells: 0, trees: 2 }
    );
    assert_eq!(stage.displayed(1), Some(5));
    assert_no_gap(&stage);
}

#[test]
fn an_overspend_is_read_back_from_the_backend() {
    let mut stage = ResidencyStage::new(backend().overreporting(10), ResidencyLimits::UNLIMITED);
    let error = expect_refusal(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    assert!(matches!(
        error,
        ResidencyStageError::Overspend {
            dimension: ResidencyDimension::Bytes,
            declared: 300,
            actual: 310,
            published: 2,
        }
    ));
    assert_eq!(
        error.recovery(),
        WorldFrameRecovery::HostRepair {
            stage: WorldFrameStage::Residency
        }
    );
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::PublishedRetained { cells: 0, trees: 2 }
    );
    assert_eq!(stage.displayed(1), Some(4));
    assert_no_gap(&stage);
}

#[test]
fn the_declared_work_matches_the_frames_requests() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let demand = display(&[(1, 5), (2, 4)]);
    let declared = stage.plan_work(&demand);
    let report = expect_report(&mut stage, 2, &demand);
    assert_eq!(declared, u64::from(report.actual().requests()));
    assert_eq!(declared, 3, "two loads plus the level the frame drops");
}

#[test]
fn two_runs_over_the_same_demand_produce_identical_reports() {
    let script = [
        display(&[(3, 7), (1, 4)]),
        display(&[(1, 5), (2, 4)]),
        ResidencyDemand::new(),
        display(&[(1, 5)]),
        display(&[(4, 2), (1, 5)]),
    ];
    let mut first = stage();
    let mut second = stage();
    let mut reports_first = Vec::new();
    let mut reports_second = Vec::new();
    for (index, demand) in script.iter().enumerate() {
        let frame = index as u64 + 1;
        reports_first.push(expect_report(&mut first, frame, demand));
        reports_second.push(expect_report(&mut second, frame, demand));
    }
    assert_eq!(reports_first, reports_second);
    for pair in reports_first.windows(2) {
        assert_ne!(pair[0].digest(), pair[1].digest());
    }
    assert_eq!(first.snapshot(), second.snapshot());
    assert_no_gap(&first);
    assert_no_gap(&second);
}

#[test]
fn the_hosts_request_order_does_not_change_the_plan() {
    let forwards = display(&[(1, 4), (2, 4), (3, 7)]);
    let mut backwards_entries = alloc::vec![(1, 4), (2, 4), (3, 7)];
    backwards_entries.reverse();
    let backwards = display(&backwards_entries);
    let mut first = stage();
    let mut second = stage();
    let report_first = expect_report(&mut first, 1, &forwards);
    let report_second = expect_report(&mut second, 1, &backwards);
    assert_eq!(report_first, report_second);
    assert_eq!(report_first.digest(), report_second.digest());
}

#[test]
fn every_adopted_frame_ends_without_a_gap() {
    let script = [
        display(&[(1, 4), (2, 4)]),
        display(&[(1, 5), (2, 4), (3, 7)]),
        display(&[(1, 5)]),
        ResidencyDemand::new(),
        display(&[(4, 2), (1, 4)]),
    ];
    let mut stage = stage();
    for (index, demand) in script.iter().enumerate() {
        let frame = index as u64 + 1;
        let report = expect_report(&mut stage, frame, demand);
        assert_no_gap(&stage);
        let snapshot = stage.snapshot();
        let displayed = u32::try_from(snapshot.displays().len()).unwrap_or(u32::MAX);
        assert!(report.actual().handles() >= displayed);
    }
}

#[test]
fn a_frame_never_displays_more_clusters_than_it_holds_payloads() {
    let mut stage = stage();
    let demand = display(&[(1, 4), (2, 4), (3, 7), (4, 2)]);
    let report = expect_report(&mut stage, 1, &demand);
    assert_eq!(report.actual().handles(), 4);
    assert_eq!(stage.snapshot().displays().len(), 4);
    assert_eq!(report.actual().bytes(), 650);
    assert_no_gap(&stage);
}

fn driver(
    stage: ResidencyStage<FakeBackend>,
) -> WorldFrameDriver<(), (), (), ResidencyStage<FakeBackend>> {
    let Ok(clock) = FixedStepClock::new(STEP, FixedStepBudget::DEFAULT) else {
        panic!("the fixed-step clock refused its own default budget")
    };
    WorldFrameDriver::new(clock, WorldFrameBudget::UNLIMITED, (), (), (), stage)
}

#[test]
fn the_driver_reports_the_residency_receipt() {
    let mut driver = driver(stage());
    let demand = display(&[(3, 7), (1, 4)]);
    let Ok(origin) = driver.advance(STEP, &(), &demand) else {
        panic!("the origin frame was refused")
    };
    assert_eq!(origin.steps_planned, 0);
    let Ok(report) = driver.advance(STEP * 2, &(), &demand) else {
        panic!("the first real frame was refused")
    };
    assert_eq!(report.steps_planned, 1);
    let Some(residency) = report.residency else {
        panic!("the frame did not run a residency plan")
    };
    assert_eq!(residency.requests, 2);
    assert_eq!(residency.switches, 2);
    assert_eq!(residency.clusters, 2);
    assert_eq!(residency.work_units, 2);
    assert!(report.stage_order.contains(&WorldFrameStage::Residency));
}

#[test]
fn the_driver_surfaces_a_residency_refusal() {
    let mut driver = driver(ResidencyStage::new(
        backend(),
        ResidencyLimits::new(0, u32::MAX, u64::MAX, u32::MAX),
    ));
    let demand = display(&[(1, 4)]);
    let Ok(origin) = driver.advance(STEP, &(), &demand) else {
        panic!("the origin frame was refused")
    };
    assert_eq!(origin.steps_planned, 0);
    match driver.advance(STEP * 2, &(), &demand) {
        Ok(report) => panic!("the frame was admitted with report {report:?}"),
        Err(error) => {
            assert_eq!(error.failure.stage, WorldFrameStage::Residency);
            assert!(matches!(
                error.failure.cause,
                WorldFrameCause::Stage {
                    stage: WorldFrameStage::Residency,
                    code: "residency_budget",
                }
            ));
            assert_eq!(error.failure.recovery, WorldFrameRecovery::NextFrame);
        }
    }
}

#[test]
fn the_gap_variant_classifies_as_a_post_publish_failure() {
    // The stage's own verification runs after the publish, so a gap is by
    // definition a hole in something already adopted. The variant is exercised
    // here directly because the invariant tests below prove the stage never
    // reaches it: every display slot it publishes has a handle in the same frame.
    let error: ResidencyStageError<FakeFault> = ResidencyStageError::Gap {
        cluster: 3,
        published: 2,
    };
    assert_eq!(error.code(), "residency_gap");
    assert_eq!(error.phase(), None);
    assert_eq!(error.cause(), None);
    assert_eq!(
        error.rollback(),
        WorldFrameRollback::PublishedRetained { cells: 0, trees: 2 }
    );
    assert_eq!(
        error.recovery(),
        WorldFrameRecovery::HostRepair {
            stage: WorldFrameStage::Residency
        }
    );
    assert_eq!(
        error.published(),
        Some(prism_world_frame::WorldFramePublished { cells: 0, trees: 2 })
    );
}

#[test]
fn every_error_kind_names_itself_and_its_recovery() {
    let cases: [(
        ResidencyStageError<FakeFault>,
        &str,
        WorldFrameRollback,
        WorldFrameRecovery,
    ); 4] = [
        (
            ResidencyStageError::UnknownHandle {
                handle: ResidencyHandle::new(7),
            },
            "residency_unknown_handle",
            WorldFrameRollback::NothingPublished,
            WorldFrameRecovery::NextFrame,
        ),
        (
            ResidencyStageError::DuplicateCluster { cluster: 1 },
            "residency_duplicate_cluster",
            WorldFrameRollback::NothingPublished,
            WorldFrameRecovery::NextFrame,
        ),
        (
            ResidencyStageError::ReleaseInUse {
                handle: ResidencyHandle::new(2),
            },
            "residency_release_in_use",
            WorldFrameRollback::NothingPublished,
            WorldFrameRecovery::NextFrame,
        ),
        (
            ResidencyStageError::Budget {
                dimension: ResidencyDimension::Bytes,
                projected: 300,
                limit: 299,
            },
            "residency_budget",
            WorldFrameRollback::NothingPublished,
            WorldFrameRecovery::NextFrame,
        ),
    ];
    for (error, code, rollback, recovery) in cases {
        assert_eq!(error.code(), code);
        assert_eq!(error.rollback(), rollback);
        assert_eq!(error.recovery(), recovery);
        assert_eq!(error.published(), None);
        assert!(!error.to_string().is_empty());
    }
}

#[test]
fn a_pre_publish_backend_failure_is_not_a_publish() {
    let error: ResidencyStageError<FakeFault> = ResidencyStageError::Backend {
        phase: ResidencyPhase::Derive,
        cause: FakeFault::Missing,
        published: 0,
    };
    assert_eq!(error.code(), "residency_backend");
    assert_eq!(error.phase(), Some(ResidencyPhase::Derive));
    assert_eq!(error.cause(), Some(&FakeFault::Missing));
    assert_eq!(error.rollback(), WorldFrameRollback::NothingPublished);
    assert_eq!(error.published(), None);
    assert_eq!(ResidencyPhase::Acquire.label(), "acquire");
    assert_eq!(ResidencyPhase::Release.label(), "release");
    assert!(ResidencyPhase::Release.is_after_publish());
    assert!(!ResidencyPhase::Acquire.is_after_publish());
}

#[test]
fn a_stage_with_no_ceiling_never_refuses_on_budget() {
    let mut stage = ResidencyStage::new(backend(), ResidencyLimits::UNLIMITED);
    let limits = stage.limits();
    assert_eq!(limits.limit(ResidencyDimension::Bytes), u64::MAX);
    assert_eq!(
        limits.limit(ResidencyDimension::Handles),
        u64::from(u32::MAX)
    );
    for dimension in ResidencyDimension::ORDER {
        assert!(limits.limit(dimension) >= u64::from(u32::MAX));
    }
    let report = expect_report(&mut stage, 1, &display(&[(1, 4), (2, 4), (3, 7), (4, 2)]));
    assert_eq!(report.actual().handles(), 4);
    assert_eq!(report.actual().bytes(), 650);
    assert_no_gap(&stage);
}

#[test]
fn a_refused_frame_does_not_become_the_last_report() {
    let limits = ResidencyLimits::new(1, u32::MAX, u64::MAX, u32::MAX);
    let mut stage = ResidencyStage::new(backend(), limits);
    let error = expect_refusal(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    assert_eq!(error.code(), "residency_budget");
    assert!(stage.last_report().is_none());
    let report = expect_report(&mut stage, 2, &display(&[(1, 4)]));
    assert_eq!(report.frame(), 2);
    assert_eq!(
        stage.last_report().map(ResidencyStageReport::frame),
        Some(2)
    );
}

#[test]
fn a_hidden_request_drops_the_display_and_the_payload() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let hidden = ResidencyDemand::new().request(ResidencyRequest::hidden(1));
    let report = expect_report(&mut stage, 2, &hidden);
    assert_eq!(stage.displayed(1), None);
    assert_eq!(report.released(), &[key(1, 4)]);
    assert_eq!(report.switches()[0].to(), None);
    assert_no_gap(&stage);
}

#[test]
fn the_projection_is_the_frames_peak_not_its_end() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4)]));
    let report = expect_report(&mut stage, 2, &display(&[(1, 5)]));
    assert_eq!(
        report.projected().handles(),
        2,
        "the old payload is held until the new one loads"
    );
    assert_eq!(report.actual().handles(), 1);
    assert_eq!(report.projected().bytes(), 220);
    assert_eq!(report.actual().bytes(), 120);
    assert!(report.actual().handles() <= report.projected().handles());
    assert!(report.actual().bytes() <= report.projected().bytes());
}

#[test]
fn the_projection_covers_the_whole_resident_set_and_the_demand() {
    let mut stage = stage();
    expect_report(&mut stage, 1, &display(&[(1, 4), (2, 4)]));
    let demand = display(&[(3, 7)]);
    let report = expect_report(&mut stage, 2, &demand);
    assert_eq!(report.projected().handles(), 3);
    assert_eq!(report.projected().bytes(), 600);
    assert_eq!(report.actual().handles(), 1);
    assert_eq!(report.actual().bytes(), 300);
    assert_no_gap(&stage);
}

#[test]
fn a_demand_of_two_hundred_clusters_stays_in_order() {
    let entries: Vec<(u64, u32)> = (0..200).map(|index| (index, 4)).collect();
    let mut sizes: Vec<(u64, u32, u64)> = Vec::new();
    for entry in &entries {
        sizes.push((entry.0, entry.1, 10));
    }
    let mut large = ResidencyStage::new(FakeBackend::new(&sizes), ResidencyLimits::UNLIMITED);
    let report = expect_report(&mut large, 1, &display(&entries));
    let mut loaded = report.loaded().to_vec();
    assert_eq!(loaded.len(), 200);
    loaded.sort();
    assert_eq!(loaded, report.loaded(), "the report is in cluster order");
    assert_eq!(report.actual().bytes(), 2_000);
}
