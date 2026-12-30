//! Unit and end-to-end tests of the [`StreamingCellIoAdapter`](crate::StreamingCellIoAdapter).
//!
//! The backend is a deterministic in-memory `CellIo`: legs advance exactly one
//! chunk per `poll_completion`, in submission order, and no thread, timer or
//! entropy source participates. A run is therefore a pure function of the tick
//! sequence, which is what makes the reproducibility assertions meaningful.
//!
//! The end-to-end test drives the real `prism_world::StreamingTickDriver` on top
//! of the real three-lane `PreemptiveCellIo` facade. Its assertions about
//! completion order, starvation freedom and token accounting are observations of
//! the production composition, not of the adapter in isolation.

#[cfg(feature = "tasks")]
use alloc::sync::Arc;
use core::cell::RefCell;
use core::num::NonZeroU64;
use core::task::{Context, Poll};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;

use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_scene::{
    spawn_typed_plan, ArchetypeGroup, ArchetypeSignature, InstantiationPlan, LocalEntityId,
    NestedProviderError, NestedSceneProvider, NestedSpawnLimits, ResidencyTier, SceneInstance,
    SceneInstancePersistence, SceneSpawn, SceneTemplate, TypedSpawnPlan,
};
#[cfg(feature = "tasks")]
use prism_tasks::PriorityCell;
use prism_world::{
    ByteRange, CellPersistenceState, NoopPhysicsHook, ObserverPose, SceneEcsHost, SceneEcsProvider,
    SceneHost, ScenePersistenceCapture, ScenePersistenceRestoreLayout, SceneTreeLedger,
    StreamingCellCompletion, StreamingCellIo, StreamingCellRequest, StreamingDeferralCause,
    StreamingDemandRules, StreamingFrameBudget, StreamingLane, StreamingTickBudget,
    StreamingTickConfig, StreamingTickDriver, StreamingTickPhase, StreamingTickStats,
    StreamingWorkDimension,
};
use prism_world_persist::PersistentId as WorldPersistentId;
use prism_world_stream::{AabbI64, CellManifest, DataLayerMask, GlobalPos, SectorId};

#[cfg(feature = "tasks")]
use crate::PriorityCellIo;
use crate::{
    CellIo, CellReadRequest, CellRequestSource, CellRequestTable, IoCompletion, IoLane,
    LaneThresholds, MissingCellRequest, PreemptLimits, PreemptPolicy, PreemptStats,
    PreemptiveCellIo, RequestId, StreamingCellIoAdapter, StreamingCellIoAdapterError,
    StreamingCellIoStats, StreamingPriorityMap, StreamingShareBudget, StreamingShareLedger,
    StreamingShareSnapshot, SubmitError,
};

/// Request of one whole-cell demand, as a tick driver would build it.
fn demand(sector: SectorId) -> StreamingCellRequest {
    StreamingCellRequest::new(sector)
}

/// Failure of a test fixture or of an expectation that did not hold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TestError {
    /// The fixture could not build a valid manifest AABB.
    Bounds,
    /// The fixture host refused to load a cell.
    Load,
    /// A streaming tick did not succeed.
    Tick,
    /// A read did not deliver a payload within the poll budget.
    Read,
}

/// Failure surface of the in-memory backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MockError {
    /// The backend refused or failed the read.
    Provider,
}

/// Returns the sector tag the backend reports a request under.
fn tag_of(request: CellReadRequest) -> u64 {
    request.manifest().derived_hash as u64
}

/// Builds the request of one whole-cell read.
///
/// The tag is derived from the sector so a payload is always attributable to the
/// sector that asked for it, exactly like a real manifest digest would be.
fn manifest(sector: SectorId, priority: u32, io_bytes: u64) -> Result<CellReadRequest, TestError> {
    let Some(bounds) = AabbI64::new(GlobalPos::new(0, 0, 0), GlobalPos::new(1, 1, 1)) else {
        return Err(TestError::Bounds);
    };
    Ok(CellReadRequest::new(
        CellManifest {
            sector,
            bounds,
            scene_key: 7,
            content_version: 3,
            derived_hash: sector.morton_hint() as u128,
            io_bytes,
            data_layers: DataLayerMask::EMPTY,
        },
        priority,
    ))
}

/// One in-flight leg of the deterministic backend.
struct Leg {
    request: CellReadRequest,
    remaining: u8,
    cancelled: bool,
}

/// Deterministic in-memory [`CellIo`].
///
/// `chunks` polls are needed before a leg reports its payload and legs advance
/// in submission order, exactly one chunk per `poll_completion`. A leg therefore
/// only makes progress while the facade considers it admitted, which is what
/// makes the facade's lane decisions observable from the outside.
struct MockCellIo {
    chunks: u8,
    next_leg: u64,
    legs: BTreeMap<u64, Leg>,
    order: VecDeque<u64>,
    starts: Vec<CellReadRequest>,
    cancels: usize,
    buffer_pointers: BTreeMap<u64, usize>,
    bytes_read: usize,
    ignore_range: bool,
    fail_request_for: Option<u64>,
    fail_poll: bool,
}

impl MockCellIo {
    /// First leg id; nonzero because a [`RequestId`] is never zero.
    const FIRST_LEG: u64 = 1000;

    fn new(chunks: u8) -> Self {
        Self {
            chunks: chunks.max(1),
            next_leg: Self::FIRST_LEG,
            legs: BTreeMap::new(),
            order: VecDeque::new(),
            starts: Vec::new(),
            cancels: 0,
            buffer_pointers: BTreeMap::new(),
            bytes_read: 0,
            ignore_range: false,
            fail_request_for: None,
            fail_poll: false,
        }
    }

    /// Returns the bytes a completed read of `request` carries.
    ///
    /// A conforming backend reads exactly the requested interval, so the payload
    /// length is derived from the request and not from the whole cell.
    fn payload(request: CellReadRequest) -> Vec<u8> {
        let tag = tag_of(request) as u8;
        (0..request.requested_len())
            .map(|index| (index as u8).wrapping_add(tag))
            .collect()
    }

    /// Returns the tags of the legs that started, in start order.
    fn started_tags(&self) -> Vec<u64> {
        self.starts.iter().map(|request| tag_of(*request)).collect()
    }

    /// Returns the requests the backend actually received, in start order.
    fn started_requests(&self) -> Vec<CellReadRequest> {
        self.starts.clone()
    }

    /// Returns how many payload bytes the backend produced in total.
    fn bytes_read(&self) -> usize {
        self.bytes_read
    }

    /// Makes every read produce a whole-cell payload, interval or not.
    ///
    /// This models a backend that cannot narrow a read and ignores the interval
    /// instead of rejecting it, which is exactly what the adapter has to detect.
    fn ignore_ranges(&mut self) {
        self.ignore_range = true;
    }

    /// Returns the address of the buffer handed to the adapter for `tag`.
    ///
    /// Comparing it against `StreamingCellPayload::bytes.as_ptr()` proves the
    /// completed buffer was moved into the payload instead of copied.
    fn buffer_pointer(&self, tag: u64) -> Option<usize> {
        self.buffer_pointers.get(&tag).copied()
    }

    /// Returns how often the backend was asked to cancel something.
    fn cancel_calls(&self) -> usize {
        self.cancels
    }

    /// Fails the read of `tag` once it completes.
    fn fail_request_for(&mut self, tag: u64) {
        self.fail_request_for = Some(tag);
    }

    /// Makes the next `poll_completion` report a backend-level error.
    fn fail_next_poll(&mut self) {
        self.fail_poll = true;
    }
}

impl CellIo for MockCellIo {
    type Error = MockError;

    fn submit(&mut self, request: CellReadRequest) -> Result<RequestId, SubmitError> {
        let leg = self.next_leg;
        self.next_leg = self.next_leg.saturating_add(1);
        let Some(id) = NonZeroU64::new(leg).map(RequestId::new) else {
            return Err(SubmitError::RequestIdExhausted);
        };
        self.starts.push(request);
        self.legs.insert(
            leg,
            Leg {
                request,
                remaining: self.chunks,
                cancelled: false,
            },
        );
        self.order.push_back(leg);
        Ok(id)
    }

    fn cancel(&mut self, id: RequestId) -> bool {
        self.cancels = self.cancels.saturating_add(1);
        let Some(leg) = self.legs.get_mut(&id.get()) else {
            return false;
        };
        leg.cancelled = true;
        true
    }

    fn in_flight(&self) -> usize {
        self.legs.len()
    }

    fn poll_completion(
        &mut self,
        _cx: &mut Context<'_>,
    ) -> Poll<Result<IoCompletion<Self::Error>, Self::Error>> {
        if core::mem::take(&mut self.fail_poll) {
            return Poll::Ready(Err(MockError::Provider));
        }
        let Some(leg) = self.order.front().copied() else {
            return Poll::Pending;
        };
        let Some((cancelled, remaining)) = self
            .legs
            .get(&leg)
            .map(|entry| (entry.cancelled, entry.remaining))
        else {
            self.order.pop_front();
            return Poll::Pending;
        };
        let Some(id) = NonZeroU64::new(leg).map(RequestId::new) else {
            return Poll::Pending;
        };
        if cancelled {
            let Some(entry) = self.legs.remove(&leg) else {
                return Poll::Pending;
            };
            self.order.pop_front();
            return Poll::Ready(Ok(IoCompletion::Cancelled {
                request_id: id,
                request: entry.request,
            }));
        }
        if remaining > 1 {
            if let Some(entry) = self.legs.get_mut(&leg) {
                entry.remaining = remaining - 1;
            }
            return Poll::Pending;
        }
        let Some(entry) = self.legs.remove(&leg) else {
            return Poll::Pending;
        };
        self.order.pop_front();
        let tag = tag_of(entry.request);
        if self.fail_request_for == Some(tag) {
            return Poll::Ready(Ok(IoCompletion::Failed {
                request_id: id,
                request: entry.request,
                error: MockError::Provider,
            }));
        }
        let bytes = if self.ignore_range {
            let tag = tag_of(entry.request) as u8;
            (0..entry.request.manifest().io_bytes)
                .map(|index| (index as u8).wrapping_add(tag))
                .collect()
        } else {
            Self::payload(entry.request)
        };
        self.bytes_read = self.bytes_read.saturating_add(bytes.len());
        self.buffer_pointers.insert(tag, bytes.as_ptr() as usize);
        Poll::Ready(Ok(IoCompletion::Completed {
            request_id: id,
            request: entry.request,
            bytes,
        }))
    }
}

#[cfg(feature = "tasks")]
impl PriorityCellIo for MockCellIo {
    fn submit_with_priority(
        &mut self,
        request: CellReadRequest,
        _priority: Arc<PriorityCell>,
    ) -> Result<RequestId, SubmitError> {
        self.submit(request)
    }
}

/// Handle to a [`MockCellIo`] that stays inspectable after ownership moved.
///
/// The facade and the adapter both take their backend by value, so a test that
/// wants to look at the backend afterwards has to share it instead of moving it.
struct SharedCellIo(Rc<RefCell<MockCellIo>>);

impl CellIo for SharedCellIo {
    type Error = MockError;

    fn submit(&mut self, request: CellReadRequest) -> Result<RequestId, SubmitError> {
        self.0.borrow_mut().submit(request)
    }

    fn cancel(&mut self, id: RequestId) -> bool {
        self.0.borrow_mut().cancel(id)
    }

    fn in_flight(&self) -> usize {
        self.0.borrow().in_flight()
    }

    fn poll_completion(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<IoCompletion<Self::Error>, Self::Error>> {
        self.0.borrow_mut().poll_completion(cx)
    }
}

/// Polls `token` until it reports an outcome or the poll budget runs out.
fn drive<I, S>(
    adapter: &mut StreamingCellIoAdapter<I, S>,
    token: u64,
) -> Result<Option<StreamingCellCompletion>, TestError>
where
    I: CellIo,
    I::Error: core::fmt::Debug,
    S: CellRequestSource,
    S::Error: core::fmt::Debug,
{
    for _ in 0..64 {
        if let Some(outcome) = adapter.poll(token) {
            return outcome.map(Some).map_err(|_| TestError::Read);
        }
    }
    Ok(None)
}

/// Builds an adapter over a deterministic backend with a single-sector table.
fn single(
    sector: SectorId,
    priority: u32,
    io_bytes: u64,
    chunks: u8,
) -> Result<StreamingCellIoAdapter<MockCellIo>, TestError> {
    let mut table = CellRequestTable::new();
    table.insert(manifest(sector, priority, io_bytes)?);
    Ok(StreamingCellIoAdapter::new(MockCellIo::new(chunks), table))
}

/// A completed read is handed over as the backend's own buffer, not a copy.
#[test]
fn payload_is_moved_out_of_the_backend_without_a_copy() -> Result<(), TestError> {
    let sector = SectorId::new(0, 1, 0, 0);
    let mut adapter = single(sector, 96, 24, 3)?;
    let token = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;
    let Some(completion) = drive(&mut adapter, token)? else {
        return Err(TestError::Read);
    };
    assert_eq!(completion.sector, sector);

    let Some(pointer) = adapter.backend().buffer_pointer(sector.morton_hint()) else {
        return Err(TestError::Read);
    };
    // The completion only names a handle; the bytes are read through it, and they
    // are the backend's own buffer: the address is unchanged, so nothing copied.
    let handle = completion.handle();
    let payload = adapter.payload(handle).map_err(|_| TestError::Read)?;
    assert_eq!(payload.as_bytes().as_ptr() as usize, pointer);
    assert_eq!(payload.len() as u64, 24);
    assert_eq!(payload.sector, sector);
    let expected = MockCellIo::payload(adapter.source().get(sector).ok_or(TestError::Read)?);
    assert_eq!(payload.as_bytes(), expected.as_slice());
    drop(payload);

    assert_eq!(adapter.stats().retained, 1);
    assert!(adapter.release(handle));
    assert!(!adapter.release(handle));
    assert_eq!(adapter.stats().payloads_released, 1);
    assert!(adapter.stats().retained == 0);
    assert!(adapter.stats().is_balanced());
    Ok(())
}

/// Tokens are monotone, never reused, and a cancelled token retires once.
#[test]
fn tokens_are_never_reused_after_a_cancel() -> Result<(), TestError> {
    let sector = SectorId::new(0, 2, 0, 0);
    let mut adapter = single(sector, 96, 8, 4)?;

    let first = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;
    assert_eq!(adapter.pending_tokens(), vec![first]);
    assert!(adapter.cancel(first));
    assert!(!adapter.cancel(first));
    assert!(adapter.pending_tokens().is_empty());
    assert_eq!(adapter.stats().cancelled, 1);

    let second = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;
    assert_ne!(first, second);
    assert_eq!(second, first.saturating_add(1));

    // A retired token is reported, never silently treated as "still pending".
    assert!(matches!(
        adapter.poll(first),
        Some(Err(StreamingCellIoAdapterError::UnknownToken(token))) if token == first
    ));
    Ok(())
}

/// A sector without request metadata fails before the backend is touched.
#[test]
fn a_missing_request_never_reaches_the_backend() -> Result<(), TestError> {
    let mut adapter = StreamingCellIoAdapter::new(MockCellIo::new(2), CellRequestTable::new());
    let sector = SectorId::new(0, 3, 0, 0);

    assert!(matches!(
        adapter.submit(demand(sector)),
        Err(StreamingCellIoAdapterError::Request(MissingCellRequest { sector: reported }))
            if reported == sector
    ));
    assert!(adapter.backend().started_tags().is_empty());
    assert_eq!(adapter.stats().submitted, 0);
    assert_eq!(adapter.stats().pending, 0);
    Ok(())
}

/// A request source that returns another sector's request is rejected.
#[test]
fn a_request_for_another_sector_is_rejected() -> Result<(), TestError> {
    /// Source that answers every sector with the same foreign request.
    struct ForeignSource(CellReadRequest);

    impl CellRequestSource for ForeignSource {
        type Error = MissingCellRequest;

        fn request_for(&self, _sector: SectorId) -> Result<CellReadRequest, Self::Error> {
            Ok(self.0)
        }
    }

    let requested = SectorId::new(0, 4, 0, 0);
    let reported = SectorId::new(0, 5, 0, 0);
    let mut adapter =
        StreamingCellIoAdapter::new(MockCellIo::new(2), ForeignSource(manifest(reported, 8, 4)?));

    assert!(matches!(
        adapter.submit(demand(requested)),
        Err(StreamingCellIoAdapterError::SectorMismatch {
            requested: asked,
            reported: answered,
        }) if asked == requested && answered == reported
    ));
    assert!(adapter.backend().started_tags().is_empty());
    Ok(())
}

/// A per-request backend failure is returned by that token, not swallowed.
#[test]
fn a_failed_read_is_returned_by_its_token() -> Result<(), TestError> {
    let sector = SectorId::new(0, 6, 0, 0);
    let mut adapter = single(sector, 48, 16, 2)?;
    adapter.backend_mut().fail_request_for(sector.morton_hint());
    let token = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;

    let mut outcome = None;
    for _ in 0..64 {
        if let Some(observed) = adapter.poll(token) {
            outcome = Some(observed);
            break;
        }
    }
    let Some(outcome) = outcome else {
        return Err(TestError::Read);
    };
    // The failure is attributed to this token's read, not to another sector.
    assert!(matches!(
        outcome,
        Err(StreamingCellIoAdapterError::Backend(MockError::Provider))
    ));
    assert_eq!(adapter.stats().failed, 1);
    assert_eq!(adapter.stats().pending, 0);
    assert_eq!(adapter.stats().delivered, 0);
    assert!(matches!(
        adapter.poll(token),
        Some(Err(StreamingCellIoAdapterError::UnknownToken(retired))) if retired == token
    ));
    Ok(())
}

/// A backend-level error is latched and delivered, never turned into `None`.
#[test]
fn a_backend_error_is_latched_and_delivered() -> Result<(), TestError> {
    let sector = SectorId::new(0, 7, 0, 0);
    let mut adapter = single(sector, 96, 8, 3)?;
    let token = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;
    adapter.backend_mut().fail_next_poll();

    assert!(matches!(
        adapter.poll(token),
        Some(Err(StreamingCellIoAdapterError::Backend(
            MockError::Provider
        )))
    ));
    assert_eq!(adapter.stats().backend_errors, 1);
    assert_eq!(adapter.stats().failed, 1);
    assert_eq!(adapter.stats().pending, 0);
    assert!(adapter.stats().is_balanced());
    Ok(())
}

/// Cancelling an in-flight read retires the token and drains its terminal.
#[test]
fn cancelling_an_in_flight_read_drains_its_terminal() -> Result<(), TestError> {
    let sector = SectorId::new(0, 8, 0, 0);
    let mut adapter = single(sector, 96, 8, 4)?;
    let token = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;
    assert!(adapter.cancel(token));

    // The backend honours the cancellation, so its admission slot is free again
    // without anybody having to poll the retired token.
    assert_eq!(adapter.backend().cancel_calls(), 1);
    assert_eq!(adapter.backend().in_flight(), 0);
    assert!(adapter.stats().is_balanced());
    assert!(adapter.buffered_tokens().is_empty());
    Ok(())
}

/// The terminal a cancellation retires is counted, not silently dropped.
#[test]
fn a_cancelled_read_terminal_is_counted_as_an_orphan() -> Result<(), TestError> {
    let sector = SectorId::new(0, 9, 0, 0);
    let mut adapter = single(sector, 96, 8, 4)?;
    let token = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;
    assert_eq!(adapter.stats().orphan_terminals, 0);

    // `cancel` retires the token first and cancels the request afterwards, so the
    // cancellation terminal the backend parks has no token left: it is
    // accounted as an orphan instead of being applied to a live read.
    assert!(adapter.cancel(token));
    assert_eq!(adapter.stats().orphan_terminals, 1);
    assert_eq!(adapter.stats().terminals_drained, 1);
    assert!(adapter.buffered_tokens().is_empty());
    assert_eq!(adapter.backend().in_flight(), 0);
    Ok(())
}

/// Two identical tick sequences produce field-identical results.
#[test]
fn identical_runs_produce_identical_results() -> Result<(), TestError> {
    let first = scenario()?;
    let second = scenario()?;

    assert_eq!(first.ticks, second.ticks);
    assert_eq!(first.adapter, second.adapter);
    assert_eq!(first.facade, second.facade);
    assert_eq!(first.started, second.started);
    assert_eq!(first.submitted, second.submitted);
    assert_eq!(first.completed, second.completed);
    assert_eq!(first.committed, second.committed);
    assert_eq!(first.low_commits, second.low_commits);
    assert_eq!(first.low_worst_gap, second.low_worst_gap);
    assert_eq!(first.orphans, second.orphans);
    Ok(())
}

/// Number of demanded cells of the end-to-end scenario.
const CELLS: i64 = 8;
/// Polls one backend leg needs before it reports its payload.
///
/// Wide enough that a leg is still in flight when the flood of more urgent cells
/// arrives, which is the situation the anti-starvation path exists for.
const CHUNKS: u8 = 8;
/// Ticks the scenario runs.
const TICKS: usize = 60;
/// Ticks that demand only the two least urgent cells before the flood.
const WARMUP: usize = 2;
/// Requests that rank ahead of the least urgent cell in the facade.
const QUEUED_AHEAD: u32 = 7;

/// Sector of the `index`-th scenario cell.
fn cell(index: i64) -> SectorId {
    SectorId::new(0, index, 0, 0)
}

/// Stream priority of the `index`-th scenario cell.
///
/// The scores mirror the driver's lanes: the observer neighbourhood floods the
/// facade with `Critical` work, one cell is `Urgent`, and the far cells are
/// `Normal`, which is the population the anti-starvation path has to protect.
fn priority(index: i64) -> u32 {
    match index {
        0 | 1 => 96,
        2 => 48,
        _ => 8,
    }
}

/// First occurrence order of `order`, without repeats.
fn first_occurrences(order: &[SectorId]) -> Vec<SectorId> {
    let mut seen = BTreeSet::new();
    let mut firsts = Vec::new();
    for sector in order {
        if seen.insert(*sector) {
            firsts.push(*sector);
        }
    }
    firsts
}

/// Observation of one full scenario run.
#[derive(Debug)]
struct Outcome {
    ticks: Vec<StreamingTickStats>,
    started: Vec<u64>,
    submitted: Vec<SectorId>,
    completed: Vec<SectorId>,
    committed: Vec<SectorId>,
    low_commits: Vec<u64>,
    low_worst_gap: u64,
    adapter: StreamingCellIoStats,
    facade: PreemptStats,
    orphans: u64,
    backend_legs: usize,
}

/// Runs the deterministic scenario: the first [`WARMUP`] ticks demand only the
/// two least urgent cells, the remaining ticks demand every cell, and finally
/// everything is evicted and the backend is drained.
fn scenario() -> Result<Outcome, TestError> {
    let sectors: Vec<SectorId> = (0..CELLS).map(cell).collect();
    let mut table = CellRequestTable::new();
    for index in 0..CELLS {
        table.insert(manifest(
            cell(index),
            priority(index),
            8 + index.unsigned_abs(),
        )?);
    }

    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    for sector in &sectors {
        if SceneHost::load_cell(&mut host, *sector).is_err() {
            return Err(TestError::Load);
        }
    }

    let mock = Rc::new(RefCell::new(MockCellIo::new(CHUNKS)));
    let backend = PreemptiveCellIo::new(
        SharedCellIo(Rc::clone(&mock)),
        // A window narrower than the demanded set is what forces the facade to
        // choose, which is the situation the adapter has to survive.
        PreemptLimits::new(16, 2),
    );
    let adapter = StreamingCellIoAdapter::new(backend, table);
    let config = StreamingTickConfig::new(
        ObserverPose::new(cell(0)),
        StreamingDemandRules::new(1, 4),
        StreamingTickBudget::new(8, 4, 4),
    );
    let mut driver = StreamingTickDriver::new(host, &mut ledger, Trees, adapter, config);
    let mut hook = NoopPhysicsHook;

    let mut ticks = Vec::with_capacity(TICKS);
    let mut submitted = Vec::new();
    let mut completed = Vec::new();
    let mut committed = Vec::new();
    let low = cell(CELLS - 1);
    let mut low_commits = Vec::new();
    let warmup: Vec<SectorId> = vec![cell(CELLS - 2), cell(CELLS - 1)];
    for tick_index in 0..TICKS {
        // The two least urgent cells start first, so the flood of more urgent
        // demand arrives while their legs are still running.
        let demanded = if tick_index < WARMUP {
            &warmup
        } else {
            &sectors
        };
        let report = driver
            .tick(demanded, &[], NestedSpawnLimits::default(), &mut hook)
            .map_err(|_| TestError::Tick)?;
        let stats = report.stats;
        if stats.committed.contains(&low) {
            low_commits.push(stats.tick);
        }
        submitted.extend(stats.submitted.iter().copied());
        completed.extend(stats.completed.iter().copied());
        committed.extend(stats.committed.iter().copied());
        ticks.push(stats);
    }

    // Evict every sector: the driver cancels every token it still holds.
    driver
        .tick(&[], &[], NestedSpawnLimits::default(), &mut hook)
        .map_err(|_| TestError::Tick)?;
    for _ in 0..256 {
        if mock.borrow().in_flight() == 0 {
            break;
        }
        driver.io_mut().drain_terminals();
    }

    let adapter_stats = driver.io().stats();
    let facade_stats = driver.io().backend().stats();
    let started = mock.borrow().started_tags();
    let backend_legs = mock.borrow().in_flight();
    // Starvation is a latency property, so the scenario measures the worst
    // observed wait of the least urgent cell rather than one completion.
    let mut low_worst_gap = low_commits.first().copied().unwrap_or(0);
    for pair in low_commits.windows(2) {
        low_worst_gap = low_worst_gap.max(pair[1] - pair[0]);
    }
    Ok(Outcome {
        ticks,
        started,
        submitted,
        completed,
        committed,
        low_commits,
        low_worst_gap,
        adapter: adapter_stats,
        facade: facade_stats,
        orphans: mock.borrow().cancel_calls() as u64,
        backend_legs,
    })
}

/// End-to-end: three-lane preemption, deterministic result set, bounded
/// completion of the least urgent cell and no leaked token.
#[test]
fn preemptive_streaming_tick_is_bounded_and_leak_free() -> Result<(), TestError> {
    let outcome = scenario()?;
    let sectors: BTreeSet<SectorId> = (0..CELLS).map(cell).collect();

    // ① The facade really arbitrated: it preempted running legs and re-queued
    //    them, and the completion order is not the submission order.
    assert!(
        outcome.facade.preemptions > 0,
        "no preemption recorded: {facade:?}",
        facade = outcome.facade
    );
    assert!(
        outcome.facade.restarts > 0,
        "no preempted leg was re-queued: {facade:?}",
        facade = outcome.facade
    );

    // A cell submitted after another one finished before it: the lanes, not the
    // submission order, decide who finishes first.
    let submitted_at = first_occurrences(&outcome.submitted);
    let mut earlier_submissions: Vec<usize> = Vec::new();
    let mut overtaken = false;
    for sector in first_occurrences(&outcome.completed) {
        let position = submitted_at
            .iter()
            .position(|submitted| *submitted == sector)
            .ok_or(TestError::Read)?;
        if earlier_submissions
            .iter()
            .any(|earlier| *earlier > position)
        {
            overtaken = true;
            break;
        }
        earlier_submissions.push(position);
    }
    assert!(
        overtaken,
        "no later-submitted cell overtook an earlier one: submitted {submitted:?}, \
         completed {completed:?}",
        submitted = &submitted_at[..submitted_at.len().min(8)],
        completed = &outcome.completed[..outcome.completed.len().min(8)],
    );

    // ② The result set is deterministic even though the completion order is not
    //    the submission order: every demanded cell committed.
    let committed: BTreeSet<SectorId> = outcome.committed.iter().copied().collect();
    assert_eq!(committed, sectors);
    assert_ne!(outcome.completed, outcome.submitted);

    // ③ The least urgent cell keeps being served: under the flood its worst
    //    observed wait stays inside the facade's published completion bound, and
    //    it is served more than once, so the bound is not satisfied by a single
    //    lucky completion.
    let policy = PreemptPolicy::default();
    let bound = policy.completion_bound(QUEUED_AHEAD, u64::from(CHUNKS));
    assert!(
        outcome.low_commits.len() >= 2,
        "least urgent cell committed {} times within {TICKS} ticks",
        outcome.low_commits.len()
    );
    assert!(
        outcome.low_worst_gap <= bound,
        "least urgent cell waited {} ticks between commits (first commit tick {}), \
         bound is {bound}: commits {:?}",
        outcome.low_worst_gap,
        outcome.low_commits.first().copied().unwrap_or(0),
        outcome.low_commits,
    );

    // ④ Token bookkeeping: every submitted token retired exactly once, and the
    //    three counters account for every token.
    assert!(
        outcome.adapter.is_balanced(),
        "adapter: {stats:?}",
        stats = outcome.adapter
    );
    assert_eq!(
        outcome.adapter.submitted,
        outcome.adapter.completed + outcome.adapter.cancelled + outcome.adapter.failed
    );
    // Every token either delivered a payload or was retired before delivering.
    assert!(outcome.adapter.delivered <= outcome.adapter.completed);
    assert!(outcome.orphans > 0, "eviction never reached the backend");
    assert!(
        outcome.backend_legs < 2,
        "backend still holds {} legs",
        outcome.backend_legs
    );
    Ok(())
}

/// Marker component carried by every cell entity of the fixture provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CellMarker(u32);

impl Component for CellMarker {}

/// Cell-side fixture provider of the streaming tick driver.
struct Cells;

impl Cells {
    /// Plan of one single-entity cell.
    fn cell_plan() -> InstantiationPlan {
        InstantiationPlan {
            entity_count: 1,
            groups: vec![ArchetypeGroup::new(
                ArchetypeSignature::default(),
                vec![LocalEntityId::new(0)].into_boxed_slice(),
                Box::new([]),
            )]
            .into_boxed_slice(),
            entity_valued_fields: Box::new([]),
            hierarchy: Box::new([]),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        }
    }

    /// Spawns one cell carrying `marker` and attaches its instance anchor.
    fn spawn(world: &mut World, sector: SectorId, marker: u32) -> Result<SceneSpawn, ()> {
        let spawn = spawn_typed_plan(
            world,
            &Self::cell_plan(),
            TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), CellMarker(marker)),
        )
        .map_err(|_| ())?;
        spawn
            .attach_instance(
                world,
                StableGuid::from_u128(sector.morton_hint() as u128 + u128::from(marker)),
                ResidencyTier::Streamed,
            )
            .map_err(|_| ())?;
        Ok(spawn)
    }
}

impl SceneEcsProvider for Cells {
    type Error = ();

    fn spawn_cell(
        &mut self,
        world: &mut World,
        sector: SectorId,
    ) -> Result<SceneSpawn, Self::Error> {
        Self::spawn(world, sector, 7)
    }

    fn stage_cell_reload(
        &mut self,
        world: &mut World,
        sector: SectorId,
        _previous: &SceneSpawn,
        _previous_instance: &SceneInstance,
    ) -> Result<SceneSpawn, Self::Error> {
        Self::spawn(world, sector, 70)
    }

    fn transition_residency(
        &mut self,
        _world: &mut World,
        _residency_id: u64,
        _sector: SectorId,
        _local: LocalEntityId,
        _entity: prism_ecs::entity::Entity,
        _from: prism_world_residency::ResidencyState,
        _to: prism_world_residency::ResidencyState,
    ) -> Result<(), Self::Error> {
        Err(())
    }

    fn persistence_objects(
        &mut self,
        _sector: SectorId,
    ) -> Result<Vec<WorldPersistentId>, Self::Error> {
        Ok(Vec::new())
    }

    fn scene_persistence_restore_layout(
        &mut self,
        _sector: SectorId,
    ) -> Result<Option<ScenePersistenceRestoreLayout>, Self::Error> {
        Ok(None)
    }

    fn capture_scene_persistence(
        &mut self,
        _world: &World,
        _sector: SectorId,
        _prior: &prism_world_persist::WorldState,
        _next_sequence: u64,
    ) -> Result<ScenePersistenceCapture, Self::Error> {
        // The driver only captures when it owns a persistence log, which this
        // fixture does not install.
        Err(())
    }

    fn replay_cell_persistence(
        &mut self,
        _world: &mut World,
        _sector: SectorId,
        _states: &[CellPersistenceState],
        _scene_snapshot: Option<&SceneInstancePersistence>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Tree-side fixture: the scenario demands no nested candidates.
struct Trees;

impl NestedSceneProvider for Trees {
    fn template(&self, _guid: StableGuid) -> Option<&SceneTemplate> {
        None
    }

    fn typed_plan(&self, _guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        Err(NestedProviderError::Unavailable)
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &SceneInstance,
        _replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// The adapter drives the shared-priority facade without any change.
#[cfg(feature = "tasks")]
#[test]
fn the_tasks_shared_priority_facade_is_drivable() -> Result<(), TestError> {
    let sector = SectorId::new(0, 10, 0, 0);
    let mut table = CellRequestTable::new();
    table.insert(manifest(sector, 96, 8)?);
    let backend =
        PreemptiveCellIo::with_shared_priority(MockCellIo::new(3), PreemptLimits::new(8, 2));
    let mut adapter = StreamingCellIoAdapter::new(backend, table);
    assert!(adapter.backend().retains_priority());

    let token = adapter
        .submit(demand(sector))
        .map_err(|_| TestError::Read)?;
    let Some(completion) = drive(&mut adapter, token)? else {
        return Err(TestError::Read);
    };
    let payload = adapter
        .payload(completion.handle())
        .map_err(|_| TestError::Read)?;
    assert_eq!(payload.sector, sector);
    assert_eq!(payload.len() as u64, 8);
    drop(payload);
    assert!(adapter.release(completion.handle()));
    assert!(adapter.stats().is_balanced());
    Ok(())
}

/// A ranged demand reaches the backend as an interval, and only its bytes are
/// read.
#[test]
fn a_ranged_read_reaches_the_backend_and_reads_only_the_interval() -> Result<(), TestError> {
    let sector = SectorId::new(0, 11, 0, 0);
    let mut adapter = single(sector, 96, 24, 2)?;
    let range = ByteRange::new(8, Some(8));
    let token = adapter
        .submit(StreamingCellRequest::new(sector).with_range(range))
        .map_err(|_| TestError::Read)?;
    let Some(completion) = drive(&mut adapter, token)? else {
        return Err(TestError::Read);
    };

    // The interval travelled unchanged: the backend received a windowed request.
    let started = adapter.backend().started_requests();
    let Some(request) = started.first().copied() else {
        return Err(TestError::Read);
    };
    assert_eq!(request.byte_range(), 8..16);
    assert_eq!(request.requested_len(), 8);
    // Only the interval was read: the backend counted what it produced.
    assert_eq!(adapter.backend().bytes_read(), 8);

    let handle = completion.handle();
    let payload = adapter.payload(handle).map_err(|_| TestError::Read)?;
    assert_eq!(payload.len() as u64, 8);
    assert_eq!(payload.sector, sector);
    drop(payload);

    let stats = adapter.stats();
    assert_eq!(stats.range_reads, 1);
    assert_eq!(stats.range_fallbacks, 0);
    assert!(adapter.release(handle));
    assert!(adapter.stats().is_balanced());
    Ok(())
}

/// A backend that ignores the interval is reported, not silently accepted.
#[test]
fn a_backend_that_ignores_the_interval_is_reported() -> Result<(), TestError> {
    let sector = SectorId::new(0, 12, 0, 0);
    let mut adapter = single(sector, 96, 24, 2)?;
    adapter.backend_mut().ignore_ranges();
    let token = adapter
        .submit(StreamingCellRequest::new(sector).with_range(ByteRange::new(4, Some(4))))
        .map_err(|_| TestError::Read)?;

    let mut outcome = None;
    for _ in 0..64 {
        if let Some(observed) = adapter.poll(token) {
            outcome = Some(observed);
            break;
        }
    }
    let Some(outcome) = outcome else {
        return Err(TestError::Read);
    };
    // Widening a 4-byte interval into a 24-byte payload is a contract violation:
    // the driver must see a failure it can defer, not a plausible payload.
    assert!(matches!(
        outcome,
        Err(StreamingCellIoAdapterError::BackendIgnoredRange {
            expected: 4,
            actual: 24,
            ..
        })
    ));
    let stats = adapter.stats();
    assert_eq!(stats.failed, 1);
    // The widened payload was dropped instead of being stored.
    assert_eq!(stats.retained, 0);
    assert!(stats.is_balanced());
    Ok(())
}

/// An interval that leaves the cell fails before the backend is touched.
#[test]
fn a_range_outside_the_cell_is_rejected_before_submission() -> Result<(), TestError> {
    let sector = SectorId::new(0, 13, 0, 0);
    let mut adapter = single(sector, 96, 24, 2)?;

    assert!(matches!(
        adapter.submit(StreamingCellRequest::new(sector).with_range(ByteRange::new(20, Some(8)))),
        Err(StreamingCellIoAdapterError::RangeOutOfBounds {
            sector: reported,
            offset: 20,
            len: 8,
            io_bytes: 24,
        }) if reported == sector
    ));
    assert!(adapter.backend().started_requests().is_empty());
    let stats = adapter.stats();
    assert_eq!(stats.submitted, 0);
    assert_eq!(stats.range_reads, 0);
    Ok(())
}

/// The lane of one tick becomes the backend priority of that submission.
#[test]
fn a_tick_lane_becomes_the_backend_priority() -> Result<(), TestError> {
    let sector = SectorId::new(0, 14, 0, 0);
    let mut adapter = single(sector, 96, 8, 2)?;
    let request = StreamingCellRequest::new(sector)
        .with_lane(StreamingLane::Near)
        .with_priority_score(5);
    let token = adapter.submit(request).map_err(|_| TestError::Read)?;

    let started = adapter.backend().started_requests();
    let Some(submitted) = started.first().copied() else {
        return Err(TestError::Read);
    };
    let expected = StreamingPriorityMap::DEFAULT.score_for(StreamingLane::Near, 5);
    assert_eq!(expected, 37);
    assert_eq!(submitted.priority(), expected);

    // Under the default thresholds the three bands are the three backend lanes.
    let thresholds = LaneThresholds::default();
    assert_eq!(thresholds.lane_of(expected), IoLane::Urgent);
    let saturated = u64::MAX;
    for (lane, backend_lane) in [
        (StreamingLane::Critical, IoLane::Critical),
        (StreamingLane::Near, IoLane::Urgent),
        (StreamingLane::Speculative, IoLane::Normal),
    ] {
        let score = StreamingPriorityMap::DEFAULT.score_for(lane, saturated);
        assert_eq!(thresholds.lane_of(score), backend_lane);
    }
    // The highest score the demand rules can produce is `3 * (deadline + 1) +
    // deadline` = 19, which is still below the lowest default threshold: passing
    // the raw tick score through would have collapsed every lane into the lowest
    // backend lane, which is why the map exists.
    assert_eq!(thresholds.lane_of(19), IoLane::Normal);

    assert!(adapter.cancel(token));
    assert!(adapter.stats().is_balanced());
    Ok(())
}

/// Bytes of one container cell body of the mapped fixtures.
#[cfg(feature = "asset_container_mmap")]
const MAPPED_BODY: usize = 4 * 1024;

/// Body of one container cell, distinct per seed.
#[cfg(feature = "asset_container_mmap")]
fn mapped_body(seed: u8) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(MAPPED_BODY);
    let mut state = 0x0100_0000u32 | u32::from(seed);
    for _ in 0..MAPPED_BODY {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bytes.push((state >> 16) as u8);
    }
    bytes
}

/// Manifest of one container-backed fixture cell.
#[cfg(feature = "asset_container_mmap")]
fn mapped_manifest(
    scene_key: u128,
    sector: SectorId,
    io_bytes: u64,
) -> Result<CellManifest, TestError> {
    let Some(bounds) = AabbI64::new(GlobalPos::new(0, 0, 0), GlobalPos::new(1, 1, 1)) else {
        return Err(TestError::Bounds);
    };
    Ok(CellManifest {
        sector,
        bounds,
        scene_key,
        content_version: 9,
        derived_hash: 11,
        io_bytes,
        data_layers: DataLayerMask::EMPTY,
    })
}

/// Removes the temporary container file of a fixture on drop.
#[cfg(feature = "asset_container_mmap")]
struct TempContainer {
    path: std::path::PathBuf,
}

#[cfg(feature = "asset_container_mmap")]
impl TempContainer {
    /// Writes `bytes` to a fresh temporary file.
    fn write(bytes: &[u8]) -> Result<Self, TestError> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "prism-streaming-mapped-{}-{}.prism",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).map_err(|_| TestError::Read)?;
        Ok(Self { path })
    }

    /// Returns the path of the temporary file.
    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

#[cfg(feature = "asset_container_mmap")]
impl Drop for TempContainer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Builds a raw (uncompressed) container holding `cells` and mounts it.
///
/// A raw entry is delivered as a window into the mapping, which is the path this
/// fixture exists for.
#[cfg(feature = "asset_container_mmap")]
fn mapped_container(
    cells: &[(CellManifest, &[u8])],
) -> Result<(crate::AssetContainerCellProvider, TempContainer), TestError> {
    use prism_asset_container::{
        ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerReader, ContainerWriter, OverlaySet,
    };

    let mut entries: Vec<(StableGuid, Vec<u8>)> = Vec::with_capacity(cells.len());
    let mut inputs: Vec<ChunkInput> = Vec::with_capacity(cells.len());
    for (index, (manifest, body)) in cells.iter().enumerate() {
        let mut stream = crate::ManifestHeader::from_manifest(*manifest).encode();
        stream.extend_from_slice(body);
        let guid = StableGuid::from_u128(manifest.scene_key);
        inputs.push(ChunkInput {
            guid,
            size: stream.len() as u64,
            alignment: 1,
            dependencies: Vec::new(),
            priority: u32::try_from(index).map_err(|_| TestError::Read)?,
        });
        entries.push((guid, stream));
    }
    let total = entries
        .iter()
        .map(|(_, bytes)| bytes.len() as u64)
        .sum::<u64>()
        .max(1);
    let policy = ChunkPolicy {
        max_chunk_size: total.next_multiple_of(64),
        chunk_alignment: 64,
        max_chunks: 2,
    };
    let plan = ChunkPlanner::new(policy)
        .plan(inputs)
        .map_err(|_| TestError::Read)?;
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(guid, bytes).map_err(|_| TestError::Read)?;
    }
    let file_bytes = writer
        .finish_with_chunk_compression(&plan, policy.chunk_alignment, Codec::Raw)
        .map_err(|_| TestError::Read)?;
    let file = TempContainer::write(&file_bytes)?;
    let reader = ContainerReader::from_mmap_file(file.path()).map_err(|_| TestError::Read)?;
    let mut overlays = OverlaySet::new();
    overlays.mount("world", 7, reader);
    let runtime = overlays.runtime_manifest().map_err(|_| TestError::Read)?;
    Ok((
        crate::AssetContainerCellProvider::new(runtime, overlays),
        file,
    ))
}

/// Page size of the mapping geometry assertions.
#[cfg(feature = "asset_container_mmap")]
const MAPPING_ALIGNMENT: usize = 4096;

/// The streaming payload of a mapped cell borrows the mapping instead of a copy.
///
/// The container provider delivers a raw entry as `CellPayload::Mapped { source,
/// range }`, and the streaming adapter stores it unchanged, so the borrowed
/// bytes of two different cells have to be windows of *one* mapping. The
/// geometry is what proves it: both slices are anchored at the same page-aligned
/// base once their own window offset is subtracted, and they differ by exactly
/// their in-container distance. A reassembled copy would produce two unrelated
/// heap addresses.
#[cfg(feature = "asset_container_mmap")]
#[test]
fn a_mapped_cell_payload_is_borrowed_from_the_mapping() -> Result<(), TestError> {
    let first_body = mapped_body(0x5A);
    let second_body = mapped_body(0x6B);
    let first_manifest = mapped_manifest(
        0xA11C_E201,
        SectorId::new(0, 20, 0, 0),
        (crate::CELL_HEADER_SIZE + first_body.len()) as u64,
    )?;
    let second_manifest = mapped_manifest(
        0xA11C_E202,
        SectorId::new(0, 21, 0, 0),
        (crate::CELL_HEADER_SIZE + second_body.len()) as u64,
    )?;
    let (provider, file) = mapped_container(&[
        (first_manifest, first_body.as_slice()),
        (second_manifest, second_body.as_slice()),
    ])?;
    let mut table = CellRequestTable::new();
    table.insert(CellReadRequest::new(first_manifest, 0));
    table.insert(CellReadRequest::new(second_manifest, 0));
    let mut io = crate::AssetContainerStreamingIo::new(provider, table);

    let mut anchors = Vec::new();
    for (manifest, expected_body) in [
        (first_manifest, first_body.as_slice()),
        (second_manifest, second_body.as_slice()),
    ] {
        let token = io
            .submit(StreamingCellRequest::new(manifest.sector))
            .map_err(|_| TestError::Read)?;
        let Some(completion) = io.poll(token) else {
            return Err(TestError::Read);
        };
        let completion = completion.map_err(|_| TestError::Read)?;
        let handle = completion.handle();
        assert_eq!(completion.sector, manifest.sector);

        // The retained payload is a window into a validated mapping.
        let Some(retained) = io.retained_payload(handle) else {
            return Err(TestError::Read);
        };
        assert!(retained.is_mapped());
        let crate::CellPayload::Mapped { source, range } = retained else {
            return Err(TestError::Read);
        };
        let window = range.clone();
        // The mapping is the anchor every window is measured against, and it
        // has to cover the whole window for the borrow to be a sub-slice.
        let mapping = source.mapped_bytes();
        assert!(mapping.len() >= window.end, "window outside the mapping");
        assert!(!window.is_empty());
        let whole_len = retained.len();
        // A raw entry is one uncompressed window, so the retained payload covers
        // the complete cell stream.
        assert_eq!(window.len(), whole_len);

        let payload = io.payload(handle).map_err(|_| TestError::Read)?;
        // The tick driver reads the mapping itself: the borrowed slice starts
        // exactly at the window, and the window inside the mapping is the whole
        // cell stream.
        let pointer = payload.as_bytes().as_ptr() as usize;
        // A reassembled copy would land anywhere on the heap; a borrow lands
        // exactly at the mapping base plus the entry's window start.
        assert_eq!(pointer, mapping.as_ptr() as usize + window.start);
        assert!(pointer + payload.len() <= mapping.as_ptr() as usize + mapping.len());
        let mut expected = crate::ManifestHeader::from_manifest(manifest).encode();
        expected.extend_from_slice(expected_body);
        assert_eq!(payload.as_bytes(), expected.as_slice());
        assert_eq!(payload.len() as u64, manifest.io_bytes);
        assert_eq!(payload.sector, manifest.sector);
        anchors.push(pointer.checked_sub(window.start).ok_or(TestError::Read)?);
        drop(payload);

        assert_eq!(io.stats().retained, 1);
        assert!(io.release(handle));
        assert!(io.stats().retained == 0);
    }

    // One shared, page-aligned mapping anchors both windows.
    assert_eq!(anchors.len(), 2);
    assert_eq!(anchors.first().copied(), anchors.last().copied());
    let Some(anchor) = anchors.first().copied() else {
        return Err(TestError::Read);
    };
    assert_eq!(anchor % MAPPING_ALIGNMENT, 0);
    let stats = io.stats();
    assert_eq!(stats.submitted, 2);
    assert_eq!(stats.delivered, 2);
    assert_eq!(stats.payloads_released, 2);
    assert!(stats.is_balanced());
    drop(file);
    Ok(())
}

/// Adapter over a deterministic backend with a multi-sector table and a ledger.
fn shared(
    sectors: &[SectorId],
    io_bytes: u64,
    chunks: u8,
    budget: StreamingShareBudget,
) -> Result<StreamingCellIoAdapter<MockCellIo>, TestError> {
    let mut table = CellRequestTable::new();
    for sector in sectors {
        table.insert(manifest(*sector, 96, io_bytes)?);
    }
    Ok(StreamingCellIoAdapter::new(MockCellIo::new(chunks), table).with_share_budget(budget))
}

/// Request of one whole-cell demand in an explicit lane.
fn demand_in(sector: SectorId, lane: StreamingLane) -> StreamingCellRequest {
    StreamingCellRequest::new(sector).with_lane(lane)
}

/// Request of one whole-cell speculative prefetch read.
fn prefetch(sector: SectorId) -> StreamingCellRequest {
    StreamingCellRequest::new(sector)
        .with_lane(StreamingLane::Speculative)
        .with_prefetch(true)
}

/// A `Critical` read may spend exactly what the lower lanes left unused.
///
/// The budget is 2 / 2 / 4 bytes. Filling `Critical`'s own reservation first
/// leaves the next 4-byte `Critical` read without own bytes, so it must borrow
/// 2 from `Near` and 2 from `Speculative` — and nothing from itself twice.
#[test]
fn a_critical_read_borrows_the_unused_lower_lane_shares() -> Result<(), TestError> {
    let budget = StreamingShareBudget {
        critical_bytes: 2,
        near_bytes: 2,
        speculative_bytes: 4,
        prefetch_bytes: 8,
    };
    let mut ledger = StreamingShareLedger::with_budget(budget);
    ledger.begin_tick(1);
    // The speculative lane is untouched by a critical read that still had own
    // bytes: borrowing happens only after the reservation is exhausted.
    let own = ledger
        .try_reserve(StreamingLane::Critical, false, 2)
        .map_err(|_| TestError::Read)?;
    assert_eq!(
        (own.own(), own.from_near(), own.from_speculative()),
        (2, 0, 0)
    );
    let borrowed = ledger
        .try_reserve(StreamingLane::Critical, false, 4)
        .map_err(|_| TestError::Read)?;
    assert_eq!(
        (
            borrowed.own(),
            borrowed.from_near(),
            borrowed.from_speculative()
        ),
        (0, 2, 2)
    );
    // 6 of the 8 bytes are charged, and the 2 speculative bytes nobody lent out
    // stay reachable from every lane; the charged 6 are reachable from none.
    assert_eq!(ledger.available(StreamingLane::Critical), 2);
    assert_eq!(ledger.available(StreamingLane::Near), 2);
    assert_eq!(ledger.available(StreamingLane::Speculative), 2);
    let snapshot = ledger.snapshot();
    assert_eq!(snapshot.reserved, [2, 2, 4]);
    assert_eq!(snapshot.charged, [6, 0, 0]);
    assert_eq!(snapshot.borrowed, [4, 0, 0]);
    assert_eq!(snapshot.lent, [0, 2, 2]);
    assert_eq!(snapshot.tick_granted, [6, 0, 0]);
    assert_eq!(snapshot.granted, 6);
    assert!(snapshot.is_balanced());
    // Refunds return every byte to the reservation it came from.
    ledger.release(own);
    ledger.release(borrowed);
    let snapshot = ledger.snapshot();
    assert_eq!(snapshot.charged, [0; 3]);
    assert_eq!(snapshot.lent, [0; 3]);
    assert_eq!(snapshot.released, 6);
    // Every lane is reachable again: a lane's available bytes are its own
    // reservation plus every strictly lower one.
    assert_eq!(snapshot.available, [8, 6, 4]);
    assert!(snapshot.is_balanced());
    Ok(())
}

/// A speculative read can never reach the `Critical` reservation.
///
/// The budget reserves 16 bytes for `Critical` and nothing for the other lanes,
/// and the denied read must leave the whole world untouched: no backend request,
/// no token, and a ledger whose only change is the rejection counter.
#[test]
fn a_speculative_read_cannot_take_the_critical_reserve() -> Result<(), TestError> {
    let sector = cell(1);
    let budget = StreamingShareBudget {
        critical_bytes: 16,
        near_bytes: 0,
        speculative_bytes: 0,
        prefetch_bytes: 0,
    };
    let mut adapter = shared(&[sector], 16, 2, budget)?;
    adapter.begin_tick(1);
    let before = adapter.share_snapshot().ok_or(TestError::Read)?;
    let outcome = adapter.submit(demand(sector));
    assert!(matches!(
        outcome,
        Err(StreamingCellIoAdapterError::ShareExceeded {
            lane: StreamingLane::Speculative,
            prefetch: false,
            requested: 16,
            available: 0,
        })
    ));
    // Fail-closed and countable: the refusal is visible, and nothing else moved.
    assert_eq!(adapter.stats().share_rejected, 1);
    assert_eq!(adapter.stats().submitted, 0);
    assert_eq!(adapter.stats().pending, 0);
    assert!(adapter.backend().started_requests().is_empty());
    assert!(adapter.prefetch_tokens().is_empty());
    let after = adapter.share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(after.rejected, before.rejected + 1);
    assert_eq!(after.granted, before.granted);
    assert_eq!(after.released, before.released);
    assert_eq!(after.charged, before.charged);
    assert_eq!(after.borrowed, before.borrowed);
    assert_eq!(after.lent, before.lent);
    assert_eq!(after.available, before.available);
    // The critical reservation is intact, so a real critical read still fits.
    assert_eq!(
        adapter
            .share_ledger()
            .map(|ledger| ledger.available(StreamingLane::Critical)),
        Some(16)
    );
    let admitted = adapter.submit(demand_in(sector, StreamingLane::Critical));
    assert!(admitted.is_ok());
    Ok(())
}

/// Prefetch reads are billed to their own pool and cannot displace a demand.
#[test]
fn a_prefetch_read_is_billed_to_the_separate_pool() -> Result<(), TestError> {
    let (first, second) = (cell(2), cell(3));
    let budget = StreamingShareBudget {
        critical_bytes: 16,
        near_bytes: 0,
        speculative_bytes: 0,
        prefetch_bytes: 8,
    };
    let mut adapter = shared(&[first, second], 8, 4, budget)?;
    adapter.begin_tick(1);
    assert!(adapter.submit(prefetch(first)).is_ok());
    let snapshot = adapter.share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(snapshot.prefetch_charged, 8);
    assert_eq!(snapshot.tick_prefetch_granted, 8);
    // Lane shares are untouched by a prefetch read.
    assert_eq!(snapshot.charged, [0; 3]);
    assert_eq!(snapshot.available, [16, 0, 0]);
    // The second prefetch read overruns the pool only, and fails closed.
    let outcome = adapter.submit(prefetch(second));
    assert!(matches!(
        outcome,
        Err(StreamingCellIoAdapterError::ShareExceeded {
            prefetch: true,
            requested: 8,
            available: 0,
            ..
        })
    ));
    let snapshot = adapter.share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(snapshot.prefetch_rejected, 1);
    assert_eq!(snapshot.rejected, 0);
    assert_eq!(snapshot.prefetch_charged, 8);
    assert_eq!(adapter.stats().share_rejected, 1);
    assert_eq!(adapter.stats().prefetch_submitted, 1);
    // The demand lane is still fully available: prefetch never ate its share.
    assert_eq!(
        adapter
            .share_ledger()
            .map(|ledger| ledger.available(StreamingLane::Critical)),
        Some(16)
    );
    Ok(())
}

/// A read that retires without being published gives its bytes back.
#[test]
fn retiring_a_read_refunds_its_share() -> Result<(), TestError> {
    let (completed, cancelled) = (cell(4), cell(5));
    let budget = StreamingShareBudget {
        critical_bytes: 8,
        near_bytes: 8,
        speculative_bytes: 8,
        prefetch_bytes: 8,
    };
    let mut adapter = shared(&[completed, cancelled], 8, 2, budget)?;
    adapter.begin_tick(1);
    let demand_token = adapter
        .submit(demand_in(completed, StreamingLane::Near))
        .map_err(|_| TestError::Read)?;
    let prefetch_token = adapter
        .submit(prefetch(cancelled))
        .map_err(|_| TestError::Read)?;
    let snapshot = adapter.share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(snapshot.charged, [0, 8, 0]);
    assert_eq!(snapshot.prefetch_charged, 8);
    assert!(snapshot.is_balanced());
    // Completion refunds the demand share while the payload stays retained.
    let Some(completion) = drive(&mut adapter, demand_token)? else {
        return Err(TestError::Read);
    };
    let snapshot = adapter.share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(snapshot.charged, [0; 3]);
    assert_eq!(snapshot.released, 8);
    assert_eq!(adapter.stats().prefetch_completed, 0);
    assert_eq!(adapter.stats().retained, 1);
    assert!(adapter.release(completion.handle()));
    // Cancellation refunds the prefetch share through the same ledger.
    assert_eq!(adapter.cancel_prefetch(1), 1);
    assert_eq!(adapter.stats().prefetch_cancelled, 1);
    assert_eq!(adapter.stats().prefetch_preempted, 1);
    assert!(adapter.prefetch_tokens().is_empty());
    let snapshot = adapter.share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(snapshot.prefetch_charged, 0);
    assert_eq!(snapshot.released, 16);
    assert_eq!(snapshot.granted, snapshot.released);
    assert!(snapshot.is_balanced());
    assert!(adapter.stats().is_balanced());
    let _ = prefetch_token;
    Ok(())
}

/// Cancelling a prefetch read gives the backend slot back to a real demand.
#[test]
fn cancelling_a_prefetch_read_frees_backend_capacity() -> Result<(), TestError> {
    let (first, second, demanded) = (cell(6), cell(7), cell(8));
    let budget = StreamingShareBudget {
        critical_bytes: 64,
        near_bytes: 64,
        speculative_bytes: 64,
        prefetch_bytes: 64,
    };
    let mut adapter = shared(&[first, second, demanded], 8, 8, budget)?;
    adapter.begin_tick(1);
    let first_token = adapter
        .submit(prefetch(first))
        .map_err(|_| TestError::Read)?;
    let second_token = adapter
        .submit(prefetch(second))
        .map_err(|_| TestError::Read)?;
    assert_eq!(adapter.prefetch_tokens(), vec![first_token, second_token]);
    assert_eq!(adapter.backend().in_flight(), 2);
    // Only the oldest token is dropped, and the backend request is fully drained.
    assert_eq!(adapter.cancel_prefetch(1), 1);
    assert_eq!(adapter.backend().in_flight(), 1);
    assert_eq!(adapter.backend().cancel_calls(), 1);
    assert_eq!(adapter.prefetch_tokens(), vec![second_token]);
    // A real demand takes the freed slot immediately.
    let critical = adapter.submit(demand_in(demanded, StreamingLane::Critical));
    assert!(critical.is_ok());
    assert_eq!(adapter.backend().in_flight(), 2);
    assert_eq!(adapter.stats().prefetch_preempted, 1);
    assert_eq!(adapter.stats().share_rejected, 0);
    Ok(())
}

/// Runs one mixed share sequence and returns its two tick snapshots plus the
/// adapter counters, so two runs can be compared field by field.
fn share_trace() -> Result<
    (
        StreamingShareSnapshot,
        StreamingShareSnapshot,
        StreamingCellIoStats,
    ),
    TestError,
> {
    let (a, b, c) = (cell(9), cell(10), cell(11));
    let budget = StreamingShareBudget {
        critical_bytes: 8,
        near_bytes: 4,
        speculative_bytes: 4,
        prefetch_bytes: 8,
    };
    // Eight polls per leg: no read finishes inside the trace, so the accounting
    // shown is the reservation state and not a mixture of grants and refunds.
    let mut adapter = shared(&[a, b, c], 8, 8, budget)?;
    adapter.begin_tick(1);
    let first = adapter.submit(demand_in(a, StreamingLane::Critical));
    assert!(first.is_ok());
    let borrowed = adapter.submit(demand_in(b, StreamingLane::Critical));
    assert!(borrowed.is_ok());
    // The speculative lane is now fully lent out, so this read is refused.
    let refused = adapter.submit(demand(c));
    assert!(refused.is_err());
    let prefetched = adapter.submit(prefetch(c));
    assert!(prefetched.is_ok());
    let tick_one = adapter.share_snapshot().ok_or(TestError::Read)?;
    // A new period resets only the per-tick gauges, never the reservations.
    adapter.begin_tick(2);
    let tick_two = adapter.share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(tick_two.tick, 2);
    assert_eq!(tick_two.tick_granted, [0; 3]);
    assert_eq!(tick_two.tick_prefetch_granted, 0);
    assert_eq!(tick_two.charged, tick_one.charged);
    assert_eq!(tick_two.borrowed, tick_one.borrowed);
    Ok((tick_one, tick_two, adapter.stats()))
}

/// The same share sequence produces the same accounting, twice over.
#[test]
fn share_accounting_is_deterministic_across_runs() -> Result<(), TestError> {
    let first = share_trace()?;
    let second = share_trace()?;
    assert_eq!(first.0, second.0);
    assert_eq!(first.1, second.1);
    assert_eq!(first.2, second.2);
    let snapshot = first.0;
    // 8 own + 8 borrowed + 8 prefetch, one refusal, and every byte attributed.
    assert_eq!(snapshot.granted, 24);
    assert_eq!(snapshot.released, 0);
    assert_eq!(snapshot.rejected, 1);
    assert_eq!(snapshot.prefetch_rejected, 0);
    assert_eq!(snapshot.charged, [16, 0, 0]);
    assert_eq!(snapshot.borrowed, [8, 0, 0]);
    assert_eq!(snapshot.lent, [0, 4, 4]);
    assert_eq!(snapshot.prefetch_charged, 8);
    assert_eq!(snapshot.tick_granted, [16, 0, 0]);
    assert_eq!(snapshot.tick_prefetch_granted, 8);
    assert!(snapshot.is_balanced());
    assert_eq!(first.2.submitted, 3);
    assert_eq!(first.2.share_rejected, 1);
    Ok(())
}

/// Asserts a frame stayed inside every bounded work dimension.
fn assert_within_frame_limits(stats: &StreamingTickStats) {
    for dimension in StreamingWorkDimension::ALL {
        let limit = stats.frame.limit_of(dimension);
        if limit == u64::MAX {
            continue;
        }
        assert!(
            stats.frame.used_of(dimension) <= limit,
            "frame {} exceeded {dimension:?}: used {} > limit {limit}",
            stats.frame.tick,
            stats.frame.used_of(dimension),
        );
    }
}

/// Drives one frame and asserts the accounting shared by both budgets.
///
/// Returns the frame report so a test can add scenario-specific assertions.
fn coexistence_frame(
    driver: &mut StreamingTickDriver<'_, '_, Cells, StreamingCellIoAdapter<MockCellIo>, Trees>,
    sectors: &[SectorId],
    hook: &mut NoopPhysicsHook,
) -> Result<StreamingTickStats, TestError> {
    let tick_index = driver.tick_index().saturating_add(1);
    driver.io_mut().begin_tick(tick_index);
    let report = driver
        .tick(sectors, &[], NestedSpawnLimits::default(), hook)
        .map_err(|_| TestError::Tick)?;
    let stats = report.stats;
    let adapter_stats = driver.io().stats();
    let share = driver.io().share_snapshot().ok_or(TestError::Read)?;
    assert!(
        share.is_balanced(),
        "the share ledger must stay balanced while the frame budget defers"
    );
    // A frame that defers the commit of a finished read still holds its
    // payload slot, so only the completion identity holds on every frame; the
    // full balance is asserted once the run has drained.
    assert_eq!(
        adapter_stats.submitted,
        adapter_stats.completed
            + adapter_stats.cancelled
            + adapter_stats.failed
            + adapter_stats.pending as u64,
        "submitted == completed + cancelled + failed + pending"
    );
    assert_within_frame_limits(&stats);
    // Only reads that actually reached the backend keep their io unit: a read
    // the ledger refused is refunded and must not look like frame work.
    assert_eq!(
        stats.frame.used_of(StreamingWorkDimension::Io),
        stats.submitted.len() as u64,
        "a refunded read is not frame work"
    );
    assert_eq!(
        stats.deferrals.len(),
        stats.lane_share_denied + stats.frame.deferred_demand_reads,
        "every refusal produces exactly one deferral record"
    );
    for deferral in &stats.deferrals {
        match deferral.cause {
            StreamingDeferralCause::LaneShare => assert_eq!(
                deferral.phase,
                StreamingTickPhase::IoAdmission,
                "a share denial happens while admitting reads"
            ),
            StreamingDeferralCause::FrameBudget(StreamingWorkDimension::Io) => {}
            other => assert_eq!(
                other,
                StreamingDeferralCause::FrameBudget(StreamingWorkDimension::Io),
                "no other cause may appear in this scenario"
            ),
        }
    }
    Ok(stats)
}

#[test]
fn share_denials_and_frame_budget_deferrals_stay_independent() -> Result<(), TestError> {
    let sectors: Vec<SectorId> = (0..5).map(cell).collect();
    let mut table = CellRequestTable::new();
    for sector in &sectors {
        table.insert(manifest(*sector, 96, 8)?);
    }
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    for sector in &sectors {
        if SceneHost::load_cell(&mut host, *sector).is_err() {
            return Err(TestError::Load);
        }
    }
    let base = StreamingTickConfig::new(
        ObserverPose::new(cell(0)),
        StreamingDemandRules::new(1, 4),
        StreamingTickBudget::new(8, 4, 4),
    );
    let starved = StreamingShareBudget {
        critical_bytes: 0,
        near_bytes: 0,
        speculative_bytes: 0,
        prefetch_bytes: 0,
    };
    let adapter = StreamingCellIoAdapter::new(MockCellIo::new(0), table).with_share_budget(starved);
    let mut driver = StreamingTickDriver::new(
        host,
        &mut ledger,
        Trees,
        adapter,
        base.with_frame(unbounded_io_frame()),
    );
    let mut hook = NoopPhysicsHook;
    let mut lane_denials = 0usize;
    let mut frame_deferrals = 0usize;
    let mut reads = 0usize;

    // Phase 1: the lanes are starved and the frame is wide open. Every read is
    // refused by the ledger, and because a refusal is refunded the frame reports
    // no work and no deferral of its own.
    for _ in 0..2 {
        let stats = coexistence_frame(&mut driver, &sectors, &mut hook)?;
        lane_denials += stats.lane_share_denied;
        frame_deferrals += stats.frame.deferred_demand_reads;
        reads += stats.submitted.len();
        assert_eq!(stats.lane_share_denied, sectors.len());
        assert_eq!(stats.frame.deferred_demand_reads, 0);
        assert_eq!(stats.frame.used_of(StreamingWorkDimension::Io), 0);
        assert!(stats.submitted.is_empty());
    }
    assert_eq!(reads, 0);

    // Phase 2: the lanes recover but the frame may pay for exactly one read, so
    // the same queue now waits on the frame ceiling instead of the ledger.
    if let Some(ledger) = driver.io_mut().share_ledger_mut() {
        ledger.set_budget(StreamingShareBudget::DEFAULT);
    }
    driver.set_config(base.with_frame(one_io_frame()));
    // A lane denial backs the demand off for a frame, so the queue needs a few
    // frames before the capped budget can be observed biting.
    for _ in 0..4 {
        let stats = coexistence_frame(&mut driver, &sectors, &mut hook)?;
        lane_denials += stats.lane_share_denied;
        frame_deferrals += stats.frame.deferred_demand_reads;
        assert_eq!(stats.lane_share_denied, 0, "the lanes admit again");
        assert!(
            stats.submitted.len() <= 1,
            "the frame pays for at most one read: {:?}",
            stats.submitted
        );
        assert!(stats.frame.used_of(StreamingWorkDimension::Io) <= 1);
    }
    assert!(frame_deferrals > 0, "the tight frame must defer reads");

    // Phase 3: both limits relax, and the queue that each of them deferred
    // finishes without the caller asking for it again.
    driver.set_config(base.with_frame(unbounded_io_frame()));
    let mut committed = BTreeSet::new();
    for _ in 0..4 {
        let stats = coexistence_frame(&mut driver, &sectors, &mut hook)?;
        lane_denials += stats.lane_share_denied;
        for sector in &stats.committed {
            committed.insert(*sector);
        }
        assert_eq!(stats.frame.budget_pressure(), 0);
    }

    // The two refusals were booked by their own counters only: ten lane denials
    // and eight frame deferrals, never the same event twice.
    assert_eq!(
        lane_denials, 10,
        "five denials on each of two starved frames"
    );
    assert!(frame_deferrals > 0, "the tight frame must defer reads");
    assert_eq!(reads, 0, "the starved phase admitted nothing");
    assert_eq!(
        committed.len(),
        sectors.len(),
        "no demand starves: {committed:?}"
    );
    // Demand stops and the driver drains: no read may still be in flight or
    // hold a payload slot, which is what "the deferrals were not a leak" means.
    for _ in 0..2 {
        coexistence_frame(&mut driver, &[], &mut hook)?;
    }
    let share = driver.io().share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(share.rejected, lane_denials as u64);
    assert_eq!(share.prefetch_rejected, 0, "no prefetch in this scenario");
    assert!(share.is_balanced(), "every granted byte is attributable");
    let stats = driver.io().stats();
    assert!(stats.is_balanced());
    assert_eq!(stats.share_rejected, lane_denials as u64);
    assert_eq!(
        stats.submitted,
        stats.completed + stats.cancelled + stats.failed + stats.pending as u64
    );
    assert_eq!(stats.pending, 0, "the mock backend retires every read");
    assert_eq!(stats.retained, 0, "no payload slot survives the run");
    assert_eq!(stats.buffered, 0);
    Ok(())
}

/// Frame budget that only bounds the io dimension.
fn one_io_frame() -> StreamingFrameBudget {
    StreamingFrameBudget::new(u64::MAX, 1, u64::MAX, u64::MAX, u64::MAX, u64::MAX)
}

/// Frame budget that leaves the io dimension unbounded.
fn unbounded_io_frame() -> StreamingFrameBudget {
    StreamingFrameBudget::new(u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX)
}

/// Raising the share budget drains the queue the frame budget kept deferring:
/// the two systems disagree about *why* work waits, not about *whether* it is
/// still owed.
#[test]
fn a_frame_budget_deferral_is_not_a_share_leak_once_the_lane_recovers() -> Result<(), TestError> {
    let sectors: Vec<SectorId> = (0..3).map(cell).collect();
    let mut table = CellRequestTable::new();
    for sector in &sectors {
        table.insert(manifest(*sector, 96, 8)?);
    }
    let mut world = World::new();
    let mut ledger = SceneTreeLedger::new();
    let mut host = SceneEcsHost::new(&mut world, Cells);
    for sector in &sectors {
        if SceneHost::load_cell(&mut host, *sector).is_err() {
            return Err(TestError::Load);
        }
    }
    let starved = StreamingShareBudget {
        critical_bytes: 0,
        near_bytes: 0,
        speculative_bytes: 0,
        prefetch_bytes: 0,
    };
    let adapter = StreamingCellIoAdapter::new(MockCellIo::new(0), table).with_share_budget(starved);
    let config = StreamingTickConfig::new(
        ObserverPose::new(cell(0)),
        StreamingDemandRules::new(1, 4),
        StreamingTickBudget::new(4, 4, 4),
    )
    .with_frame(StreamingFrameBudget::new(
        u64::MAX,
        2,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
    ));
    let mut driver = StreamingTickDriver::new(host, &mut ledger, Trees, adapter, config);
    let mut hook = NoopPhysicsHook;

    // A starved lane refuses every read, and the refund leaves the frame with
    // all of its io units: nothing is deferred by the frame ceiling.
    for _ in 0..2 {
        let stats = coexistence_frame(&mut driver, &sectors, &mut hook)?;
        assert!(
            stats.submitted.is_empty(),
            "the starved ledger admits nothing"
        );
        assert_eq!(stats.lane_share_denied, sectors.len());
        assert_eq!(stats.frame.deferred_demand_reads, 0);
        assert_eq!(stats.frame.used_of(StreamingWorkDimension::Io), 0);
        assert_eq!(stats.frame.budget_pressure(), 0);
    }
    let starved = driver.io().share_snapshot().ok_or(TestError::Read)?;
    assert_eq!(starved.rejected, 6, "three denials on each of two frames");
    assert_eq!(starved.granted, 0);

    // The lane recovers; the queue must drain without the demands being asked
    // for again, and the share ledger must attribute every byte it now grants.
    if let Some(ledger) = driver.io_mut().share_ledger_mut() {
        ledger.set_budget(StreamingShareBudget::DEFAULT);
    }
    let mut committed = BTreeSet::new();
    for _ in 0..8 {
        let stats = coexistence_frame(&mut driver, &sectors, &mut hook)?;
        for sector in &stats.committed {
            committed.insert(*sector);
        }
        let share = driver.io().share_snapshot().ok_or(TestError::Read)?;
        assert_eq!(share.rejected, 6, "no new denials after the recovery");
    }
    assert_eq!(
        committed.len(),
        sectors.len(),
        "the deferred queue must finish once the lanes recover: {committed:?}"
    );
    let share = driver.io().share_snapshot().ok_or(TestError::Read)?;
    assert!(share.is_balanced(), "every granted byte is attributable");
    let stats = driver.io().stats();
    assert!(stats.is_balanced());
    assert_eq!(
        stats.submitted,
        stats.completed + stats.cancelled + stats.failed + stats.pending as u64
    );
    assert_eq!(stats.retained, 0, "no payload slot survives the run");
    Ok(())
}
