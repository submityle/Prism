//! Streaming load/eviction evidence for physics cell residents.
//!
//! Every case drives the real [`PhysicsCellStreaming`] planner and the real
//! plan/apply protocol; only the backend (a source of bytes) and the sink (a
//! publisher) are test doubles, because the frame policy is what is under test
//! and the physics host itself is already covered by the sibling suites.
//!
//! The cases assert the four contracts that make streaming safe:
//!
//! * a queried cell is always complete, so a plan can never leave a hole;
//! * a referenced or just-queried cell is never evicted, and a plan that cannot
//!   make room says so instead of dropping it;
//! * a refused budget or a failing backend leaves the whole state bit-identical;
//! * two runs over one input sequence produce plans equal field for field.

extern crate alloc;

use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use prism_world_physics_cell_runtime::{
    BudgetDimension, BudgetPolicy, CellPriority, DeferralReason, FetchOutcome,
    PhysicsCellApplyError, PhysicsCellBudget, PhysicsCellBudgetError, PhysicsCellDemand,
    PhysicsCellLifecycleError, PhysicsCellPlan, PhysicsCellPlanError, PhysicsCellSink,
    PhysicsCellSource, PhysicsCellStreamError, PhysicsCellStreaming, PlanOutcome,
    WORK_PER_EVICTION, WORK_PER_LOAD,
};
use prism_world_stream::SectorId;

/// Test-only error type for the backend and the sink.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TestError(&'static str);

impl fmt::Display for TestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Error for TestError {}

/// Returns the sector of one cell on the X axis.
fn cell(x: i64) -> SectorId {
    SectorId::new(2, x, 0, 0)
}

/// A backend that serves fixed payloads and can refuse or stall one sector.
#[derive(Default)]
struct Source {
    payloads: Vec<(SectorId, Vec<u8>)>,
    refuse: Option<SectorId>,
    stall: Option<SectorId>,
    fetches: usize,
}

impl Source {
    /// Serves one payload of `bytes` zero bytes per sector.
    fn with(sectors: &[(SectorId, usize)]) -> Self {
        Self {
            payloads: sectors
                .iter()
                .map(|(sector, bytes)| (*sector, vec![0x5A; *bytes]))
                .collect(),
            refuse: None,
            stall: None,
            fetches: 0,
        }
    }

    /// Refuses the payload of one sector.
    fn refusing(mut self, sector: SectorId) -> Self {
        self.refuse = Some(sector);
        self
    }

    /// Stalls the payload of one sector.
    fn stalling(mut self, sector: SectorId) -> Self {
        self.stall = Some(sector);
        self
    }
}

impl PhysicsCellSource for Source {
    type Error = TestError;

    fn fetch(
        &mut self,
        load: &prism_world_physics_cell_runtime::PhysicsCellLoad,
    ) -> Result<FetchOutcome, Self::Error> {
        self.fetches += 1;
        if self.refuse == Some(load.sector) {
            return Err(TestError("backend refused the cell"));
        }
        if self.stall == Some(load.sector) {
            return Ok(FetchOutcome::Pending);
        }
        self.payloads
            .iter()
            .find(|(sector, _)| *sector == load.sector)
            .map(|(_, bytes)| FetchOutcome::Ready(bytes.clone()))
            .ok_or(TestError("no payload for the sector"))
    }
}

/// A sink that records what it published and can refuse one load.
#[derive(Default)]
struct Sink {
    loaded: Vec<(SectorId, usize)>,
    evicted: Vec<SectorId>,
    refuse: Option<SectorId>,
}

impl Sink {
    /// Refuses to publish one sector.
    fn refusing(mut self, sector: SectorId) -> Self {
        self.refuse = Some(sector);
        self
    }
}

impl PhysicsCellSink for Sink {
    type Error = TestError;

    fn load(
        &mut self,
        load: &prism_world_physics_cell_runtime::PhysicsCellLoad,
        payload: &[u8],
    ) -> Result<(), Self::Error> {
        if self.refuse == Some(load.sector) {
            return Err(TestError("sink refused the publish"));
        }
        self.loaded.push((load.sector, payload.len()));
        Ok(())
    }

    fn evict(&mut self, sector: SectorId) -> Result<(), Self::Error> {
        self.evicted.push(sector);
        Ok(())
    }
}

/// Returns a budget admitting exactly two 64-byte cells with one eviction.
fn two_cell_budget() -> PhysicsCellBudget {
    PhysicsCellBudget::new()
        .with_max_loads(4)
        .with_max_in_flight(4)
        .with_max_bytes(128)
        .with_max_evictions(2)
        .with_max_work(16)
}

/// Residency moves with the observer: loads follow priority order and every cell
/// queried in a frame is already complete when the frame is queried.
#[test]
fn moving_observer_loads_by_priority_and_leaves_no_hole() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64), (cell(2), 64)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::for_observer(cell(0), cell(0), 1, 64))?;
    driver.request(PhysicsCellDemand::for_observer(cell(1), cell(0), 1, 64))?;
    let plan = driver.plan()?;
    assert_eq!(
        plan.loads
            .iter()
            .map(|load| load.sector)
            .collect::<Vec<_>>(),
        vec![cell(0), cell(1)],
        "the cell the observer stands in loads first"
    );
    assert_eq!(plan.loads[0].priority, CellPriority::Critical);
    assert_eq!(plan.loads[1].priority, CellPriority::Near);
    assert_eq!(plan.outcome, PlanOutcome::Complete);
    assert_eq!(
        driver.apply(&plan, &mut source, &mut sink)?.loaded,
        vec![cell(0), cell(1)]
    );
    for sector in [cell(0), cell(1)] {
        driver.note_query(sector)?;
    }
    let first = driver.end_frame()?;
    assert_eq!(first.resident_bytes, 128);
    assert_eq!(first.loads, 2);

    driver.begin_frame(2)?;
    driver.request(PhysicsCellDemand::for_observer(cell(1), cell(1), 1, 64))?;
    driver.request(PhysicsCellDemand::for_observer(cell(2), cell(1), 1, 64))?;
    let plan = driver.plan()?;
    assert_eq!(plan.loads.len(), 1, "the resident cell is not reloaded");
    assert_eq!(plan.loads[0].sector, cell(2));
    assert_eq!(plan.evictions.len(), 1, "one cell must make room");
    assert_eq!(
        plan.evictions[0].sector,
        cell(0),
        "the cell that fell out of the near band is the victim"
    );
    let report = driver.apply(&plan, &mut source, &mut sink)?;
    assert_eq!(report.evicted, vec![cell(0)]);
    for sector in [cell(1), cell(2)] {
        driver.note_query(sector)?;
    }
    driver.end_frame()?;
    assert!(!driver.is_resident(cell(0)));
    assert_eq!(
        driver.resident_bytes(),
        128,
        "memory did not grow past the ceiling"
    );
    assert_eq!(
        driver.note_query(cell(0)),
        Err(PhysicsCellStreamError::NotResident { sector: cell(0) }),
        "an evicted cell answers with an explicit error, never a partial mesh"
    );
    Ok(())
}

/// A cell queried in this frame is kept one more tick, and the plan names the
/// reference instead of silently dropping the cell.
#[test]
fn a_queried_cell_is_kept_for_one_tick() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64), (cell(2), 64)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(cell(0), CellPriority::Near, 1, 64))?;
    driver.request(PhysicsCellDemand::new(
        cell(1),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    assert_eq!(plan.loads.len(), 2);
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;

    driver.begin_frame(2)?;
    driver.note_query(cell(0))?;
    driver.request(PhysicsCellDemand::new(
        cell(2),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    assert_eq!(
        plan.evictions
            .iter()
            .map(|entry| entry.sector)
            .collect::<Vec<_>>(),
        vec![cell(1)],
        "the queried cell is protected, so the other resident makes room"
    );
    assert_eq!(
        plan.deferred_evictions
            .iter()
            .map(|entry| entry.sector)
            .collect::<Vec<_>>(),
        vec![cell(0)],
        "the protected cell is reported, never silently dropped"
    );
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    assert!(driver.is_resident(cell(0)));

    driver.begin_frame(3)?;
    driver.request(PhysicsCellDemand::new(
        cell(3),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    assert!(
        plan.evictions.iter().any(|entry| entry.sector == cell(0)),
        "the lease expired with the frame, so the cell is evictable again"
    );
    driver.abort_frame()?;
    Ok(())
}

/// Every candidate referenced means the plan is refused, not over-budget.
#[test]
fn a_fully_referenced_residency_refuses_the_plan() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64), (cell(2), 64)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(cell(0), CellPriority::Near, 1, 64))?;
    driver.request(PhysicsCellDemand::new(cell(1), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;

    assert_eq!(driver.pin(cell(0))?, 1);
    assert_eq!(driver.pin(cell(1))?, 1);
    driver.begin_frame(2)?;
    driver.request(PhysicsCellDemand::new(
        cell(2),
        CellPriority::Critical,
        0,
        64,
    ))?;
    assert_eq!(
        driver.plan(),
        Err(PhysicsCellPlanError::EvictionBlocked {
            sector: cell(0),
            pins: 1,
        }),
        "a pinned cell is never evicted"
    );
    driver.abort_frame()?;

    assert_eq!(driver.unpin(cell(0))?, 0);
    assert_eq!(driver.unpin(cell(1))?, 0);
    driver.begin_frame(3)?;
    driver.request(PhysicsCellDemand::new(
        cell(2),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    assert_eq!(plan.evictions.len(), 1, "released references free the cell");
    Ok(())
}

/// Pinned residents are skipped while an unreferenced one is evicted, and the
/// residency actually falls.
#[test]
fn references_survive_eviction_while_memory_falls() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64), (cell(2), 32)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(cell(0), CellPriority::Near, 1, 64))?;
    driver.request(PhysicsCellDemand::new(cell(1), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    assert_eq!(driver.resident_bytes(), 128);
    driver.pin(cell(0))?;

    driver.begin_frame(2)?;
    driver.request(PhysicsCellDemand::new(
        cell(2),
        CellPriority::Critical,
        0,
        32,
    ))?;
    let plan = driver.plan()?;
    assert_eq!(
        plan.evictions
            .iter()
            .map(|entry| entry.sector)
            .collect::<Vec<_>>(),
        vec![cell(1)],
        "the referenced cell is not the victim"
    );
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    assert_eq!(driver.pins(cell(0)), Some(1), "the reference survived");
    assert!(driver.is_resident(cell(0)) && driver.is_resident(cell(2)));
    assert!(!driver.is_resident(cell(1)));
    assert_eq!(driver.resident_bytes(), 96, "the residency fell");
    Ok(())
}

/// Ten identical requests in one frame produce exactly one load.
#[test]
fn ten_duplicate_requests_merge_into_one_load() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    for _ in 0..10 {
        driver.request(PhysicsCellDemand::for_observer(cell(0), cell(0), 1, 64))?;
    }
    assert_eq!(driver.demand_count(), 1);
    assert_eq!(driver.merged_requests(), 9);
    let plan = driver.plan()?;
    assert_eq!(plan.load_count(), 1);
    let report = driver.apply(&plan, &mut source, &mut sink)?;
    assert_eq!(report.loaded, vec![cell(0)]);
    assert_eq!(sink.loaded.len(), 1, "the backend served one payload");
    let frame = driver.end_frame()?;
    assert_eq!(frame.demands, 1);
    assert_eq!(frame.merged, 9);
    Ok(())
}

/// A backend failure before the first publish changes no field of the state.
#[test]
fn a_backend_failure_leaves_the_state_bit_identical() -> Result<(), Box<dyn Error>> {
    let budget = two_cell_budget().with_max_bytes(256);
    let mut driver = PhysicsCellStreaming::new(budget);
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(cell(0), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    driver.pin(cell(0))?;

    let mut failing = Source::with(&[(cell(1), 64), (cell(2), 64)]).refusing(cell(2));
    let mut observing = Sink::default();
    driver.begin_frame(2)?;
    driver.request(PhysicsCellDemand::new(cell(1), CellPriority::Near, 1, 64))?;
    driver.request(PhysicsCellDemand::new(cell(2), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    assert_eq!(plan.load_count(), 2, "both cells fit the plan");
    let before = driver.fingerprint();
    let outcome = driver.apply(&plan, &mut failing, &mut observing);
    assert_eq!(
        outcome,
        Err(PhysicsCellApplyError::Source(TestError(
            "backend refused the cell"
        ))),
        "the refusal is reported before any publish"
    );
    assert_eq!(
        driver.fingerprint(),
        before,
        "no resident, no pin, no clock, and no in-flight entry changed"
    );
    assert!(observing.loaded.is_empty(), "the sink published nothing");
    assert!(observing.evicted.is_empty(), "the sink evicted nothing");
    Ok(())
}

/// A short read is refused instead of being published as a resident cell.
#[test]
fn a_short_read_is_refused_before_publishing() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 32)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(
        cell(0),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    assert_eq!(
        driver.apply(&plan, &mut source, &mut sink),
        Err(PhysicsCellApplyError::PayloadSize {
            sector: cell(0),
            expected: 64,
            actual: 32,
        })
    );
    assert!(!driver.is_resident(cell(0)));
    assert_eq!(driver.resident_bytes(), 0);
    assert!(sink.loaded.is_empty());
    Ok(())
}

/// A sink failure mid-commit keeps the driver equal to exactly what was
/// published, and no cell is ever half-published.
#[test]
fn a_sink_failure_keeps_the_state_equal_to_the_published_prefix() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64)]);
    let mut sink = Sink::default().refusing(cell(1));

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(
        cell(0),
        CellPriority::Critical,
        0,
        64,
    ))?;
    driver.request(PhysicsCellDemand::new(cell(1), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    assert_eq!(
        driver.apply(&plan, &mut source, &mut sink),
        Err(PhysicsCellApplyError::Sink {
            error: TestError("sink refused the publish"),
            applied: 1,
        })
    );
    assert!(
        driver.is_resident(cell(0)),
        "the published prefix is resident"
    );
    assert!(!driver.is_resident(cell(1)));
    assert_eq!(driver.resident_bytes(), 64);
    Ok(())
}

/// A stalled payload is admitted but stays in flight, and a query says so.
#[test]
fn a_stalled_payload_stays_in_flight_and_is_retried() -> Result<(), Box<dyn Error>> {
    let budget = two_cell_budget().with_max_in_flight(2);
    let mut driver = PhysicsCellStreaming::new(budget);
    let mut source = Source::with(&[(cell(0), 64)]).stalling(cell(0));
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(
        cell(0),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    let report = driver.apply(&plan, &mut source, &mut sink)?;
    assert_eq!(report.pending, vec![cell(0)]);
    assert_eq!(driver.in_flight(), 1);
    assert_eq!(
        driver.note_query(cell(0)),
        Err(PhysicsCellStreamError::Loading { sector: cell(0) }),
        "an in-flight cell answers explicitly instead of with a partial mesh"
    );
    driver.end_frame()?;

    let mut ready = Source::with(&[(cell(0), 64)]);
    driver.begin_frame(2)?;
    driver.request(PhysicsCellDemand::new(
        cell(0),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    assert!(
        plan.loads[0].retry,
        "the load is a retry of the in-flight cell"
    );
    driver.apply(&plan, &mut ready, &mut sink)?;
    driver.end_frame()?;
    assert!(driver.is_resident(cell(0)));
    assert_eq!(driver.in_flight(), 0, "the retry completed the load");
    Ok(())
}

/// Reducing any of the five budgets by one refuses the plan and names the
/// dimension, and the state is unchanged because planning mutates nothing.
#[test]
fn each_budget_reduced_by_one_is_refused() -> Result<(), Box<dyn Error>> {
    let base = PhysicsCellBudget::new()
        .with_max_loads(1)
        .with_max_in_flight(1)
        .with_max_bytes(64)
        .with_max_evictions(1)
        .with_max_work(WORK_PER_LOAD + WORK_PER_EVICTION);

    // One load and one eviction fill every dimension exactly, so each dimension
    // has room for exactly one unit less than the frame needs.
    let mut reference = primed(base)?;
    reference.begin_frame(2)?;
    reference.request(PhysicsCellDemand::new(
        cell(1),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = reference.plan()?;
    assert_eq!(plan.required.values(), [1, 1, 64, 1, 3]);
    assert_eq!(plan.required.values(), base.limits());
    assert_eq!(plan.outcome, PlanOutcome::Complete);
    assert_eq!(plan.evictions.len(), 1);
    assert_eq!(base.limits(), [1, 1, 64, 1, 3]);

    for dimension in BudgetDimension::ALL {
        let required = plan.required.dimension(dimension);
        let mut tightened = primed(base)?;
        tightened.set_budget(base.with_dimension(dimension, required - 1))?;
        tightened.begin_frame(2)?;
        tightened.request(PhysicsCellDemand::new(
            cell(1),
            CellPriority::Critical,
            0,
            64,
        ))?;
        let before = tightened.fingerprint();
        let error = tightened.plan();
        assert_eq!(
            error,
            Err(PhysicsCellPlanError::Budget(match dimension {
                BudgetDimension::Loads => PhysicsCellBudgetError::Loads {
                    required,
                    limit: required - 1,
                },
                BudgetDimension::InFlight => PhysicsCellBudgetError::InFlight {
                    required,
                    limit: required - 1,
                },
                BudgetDimension::Bytes => PhysicsCellBudgetError::Bytes {
                    required,
                    limit: required - 1,
                },
                BudgetDimension::Evictions => PhysicsCellBudgetError::Evictions {
                    required,
                    limit: required - 1,
                },
                BudgetDimension::Work => PhysicsCellBudgetError::Work {
                    required,
                    limit: required - 1,
                },
            })),
            "{dimension} reduced by one must be refused"
        );
        assert_eq!(
            tightened.fingerprint(),
            before,
            "a refused {dimension} budget changed no field"
        );
    }
    Ok(())
}

/// Builds a driver in the state after the first frame: one 64-byte resident cell
/// with no reference on it.
fn primed(budget: PhysicsCellBudget) -> Result<PhysicsCellStreaming, Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(budget);
    let mut source = Source::with(&[(cell(0), 64)]);
    let mut sink = Sink::default();
    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(cell(0), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    Ok(driver)
}

/// The same policy choice as `Strict`, expressed as deferral: the excess load is
/// deferred instead of refusing the frame, and the plan says so.
#[test]
fn deferring_policy_degrades_instead_of_refusing() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget().with_max_loads(1))
        .with_policy(BudgetPolicy::DeferExcess);
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64)]);
    let mut sink = Sink::default();

    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(
        cell(0),
        CellPriority::Critical,
        0,
        64,
    ))?;
    driver.request(PhysicsCellDemand::new(cell(1), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    assert_eq!(plan.outcome, PlanOutcome::Degraded);
    assert_eq!(
        plan.loads.len(),
        1,
        "only the highest priority load is admitted"
    );
    assert_eq!(plan.deferred_loads.len(), 1);
    assert_eq!(plan.deferred_loads[0].sector, cell(1));
    assert_eq!(plan.deferred_loads[0].reason, DeferralReason::Loads);
    assert_eq!(
        plan.exceeded(&driver.budget()),
        Some(BudgetDimension::Loads)
    );
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    assert!(driver.is_resident(cell(0)));
    assert!(!driver.is_resident(cell(1)));
    Ok(())
}

/// The frame protocol refuses out-of-order use and leaves the state untouched.
#[test]
fn the_frame_protocol_refuses_illegal_transitions() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64)]);
    let mut sink = Sink::default();

    assert_eq!(
        driver.begin_frame(0),
        Err(PhysicsCellLifecycleError::NonMonotonicTick {
            previous: 0,
            requested: 0,
        })
    );
    assert_eq!(
        driver.plan(),
        Err(PhysicsCellPlanError::Lifecycle(
            PhysicsCellLifecycleError::NoFrameOpen
        ))
    );
    driver.begin_frame(1)?;
    assert_eq!(
        driver.begin_frame(2),
        Err(PhysicsCellLifecycleError::FrameAlreadyOpen {
            open_tick: 1,
            requested_tick: 2,
        })
    );
    driver.request(PhysicsCellDemand::new(
        cell(0),
        CellPriority::Critical,
        0,
        64,
    ))?;
    let plan = driver.plan()?;
    assert_eq!(
        driver.end_frame(),
        Err(PhysicsCellLifecycleError::FrameNotApplied { tick: 1 }),
        "an unapplied plan cannot be forgotten between ticks"
    );
    driver.apply(&plan, &mut source, &mut sink)?;
    assert_eq!(
        driver.apply(&plan, &mut source, &mut sink),
        Err(PhysicsCellApplyError::Lifecycle(
            PhysicsCellLifecycleError::PlanAlreadyApplied { tick: 1 }
        )),
        "a plan is applied at most once"
    );
    let report = driver.end_frame()?;
    assert_eq!(report.tick, 1);
    assert_eq!(driver.tick(), 1);
    Ok(())
}

/// One input sequence planned twice yields plans equal field for field.
#[test]
fn two_runs_produce_identical_plans() -> Result<(), Box<dyn Error>> {
    let first = scripted_sequence()?;
    let second = scripted_sequence()?;
    assert_eq!(
        first, second,
        "the plan stream is a pure function of its input"
    );
    assert!(first.iter().all(|plan| !plan.loads.is_empty()));
    assert!(
        first
            .iter()
            .any(|plan| plan.outcome == PlanOutcome::Degraded),
        "the script must exercise the deferral path"
    );
    assert!(
        first
            .iter()
            .all(|plan| plan.loads.len() <= 2 && plan.evictions.len() <= 2),
        "no plan exceeded the admitted load or eviction ceiling"
    );
    assert_eq!(
        first.iter().map(|plan| plan.tick).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    Ok(())
}

/// Runs one four-tick script and returns every plan and every frame report.
fn scripted_sequence() -> Result<Vec<PhysicsCellPlan>, Box<dyn Error>> {
    let budget = PhysicsCellBudget::new()
        .with_max_loads(2)
        .with_max_in_flight(2)
        .with_max_bytes(256)
        .with_max_evictions(2)
        .with_max_work(8);
    let mut driver = PhysicsCellStreaming::new(budget).with_policy(BudgetPolicy::DeferExcess);
    let mut source = Source::with(&[
        (cell(0), 64),
        (cell(1), 64),
        (cell(2), 64),
        (cell(3), 64),
        (cell(4), 64),
        (cell(5), 64),
    ]);
    let mut sink = Sink::default();
    let mut plans = Vec::new();
    for step in 0..4_i64 {
        let tick = step.unsigned_abs() + 1;
        let observer = cell(step);
        driver.begin_frame(tick)?;
        for offset in 0..3 {
            driver.request(PhysicsCellDemand::for_observer(
                cell(step + offset),
                observer,
                1,
                64,
            ))?;
        }
        // A duplicate request must not change the plan.
        driver.request(PhysicsCellDemand::for_observer(cell(step), observer, 1, 64))?;
        let plan = driver.plan()?;
        driver.apply(&plan, &mut source, &mut sink)?;
        driver.end_frame()?;
        plans.push(plan);
    }
    Ok(plans)
}

/// The byte ceiling is enforced between frames, so lowering it evicts the
/// unreferenced residents instead of overshooting.
#[test]
fn lowering_the_byte_ceiling_evicts_unreferenced_residents() -> Result<(), Box<dyn Error>> {
    let mut driver = PhysicsCellStreaming::new(two_cell_budget());
    let mut source = Source::with(&[(cell(0), 64), (cell(1), 64)]);
    let mut sink = Sink::default();
    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::new(cell(0), CellPriority::Near, 1, 64))?;
    driver.request(PhysicsCellDemand::new(cell(1), CellPriority::Near, 1, 64))?;
    let plan = driver.plan()?;
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    driver.pin(cell(0))?;

    driver.set_budget(two_cell_budget().with_max_bytes(64))?;
    driver.begin_frame(2)?;
    let plan = driver.plan()?;
    assert_eq!(
        plan.evictions
            .iter()
            .map(|entry| entry.sector)
            .collect::<Vec<_>>(),
        vec![cell(1)],
        "the pinned cell is kept and the other one makes room"
    );
    driver.apply(&plan, &mut source, &mut sink)?;
    driver.end_frame()?;
    assert_eq!(driver.resident_bytes(), 64);
    Ok(())
}
