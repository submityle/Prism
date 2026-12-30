//! Deterministic world streaming tick driver.
//!
//! The driver joins the three policy cores of this crate into one fixed
//! five-phase tick and publishes scene truth through exactly one atomic
//! transaction. Every tick runs, in this order:
//!
//! 1. **Demand derivation** — the demanded [`SectorId`] set is turned into
//!    three lanes with a reported priority score; sectors that stopped being
//!    demanded are evicted and their in-flight reads are cancelled.
//! 2. **IO admission** — at most [`StreamingTickBudget::max_io_submissions`]
//!    reads are submitted. The surplus stays queued in a stable order.
//! 3. **Completion backfill** — completed reads are moved into the driver's
//!    ready queue. A failed read is recorded and retried with a bounded delay.
//! 4. **Unified commit** — at most [`StreamingTickBudget::max_cell_commits`]
//!    ready cells plus the admitted tree candidates are published by one
//!    [`SceneEcsHost::reload_cells_and_trees_atomic`] call.
//! 5. **Physics hook** — an optional [`StreamingPhysicsHook`] observes the
//!    already committed world.
//!
//! # Failure atomicity
//!
//! Phases 1–3 only mutate driver-local bookkeeping, so they cannot publish a
//! half state. Phase 4 delegates publication to the unified scene transaction,
//! which is atomic by construction: on error it has already despawned every
//! staged replacement and leaves cells, trees and the persistence sequence
//! untouched. The driver never rolls anything back by hand, it only keeps the
//! affected sectors queued — so the failed tick publishes nothing and the next
//! tick retries. Phase 5 runs *after* the commit, therefore its failure can
//! never be rolled back either; the driver reports it as a typed error and the
//! report still carries the committed outcome.
//!
//! # No starvation
//!
//! The scheduler key is deliberately two-tiered, and that is the whole
//! anti-starvation argument:
//!
//! * **below the starvation deadline** the lane dominates the age, so fresh
//!   work is served by urgency first (lane reservation by priority);
//! * **at or after** [`StreamingDemandRules::starvation_deadline`] a demand is
//!   *promoted*, the lane drops to the first tie break and the **age
//!   dominates**. The promoted class therefore degenerates into pure
//!   oldest-first service, which is a lane reservation expressed per demand
//!   instead of per lane.
//!
//! The proof of progress is then one sentence long. Take any demanded sector
//! `x` and a provider that eventually completes or fails every request. While
//! `x` is queued its age strictly increases, so after `deadline` ticks it is
//! promoted and stays promoted. A demand can only be *ahead* of `x` in the
//! promoted class when it is older than `x`. A demand first seen later cannot
//! be older, because every entry starts at age zero; and each tick serves the
//! head, which removes one entry from the queue. The number of demands older
//! than `x` is therefore finite and non-increasing, it drops by at least one
//! per served tick, and no newly arriving demand can be inserted in front of
//! `x`. So `x` becomes the head and is served after at most as many ticks as
//! there are demands older than it — never forever, however fast the demand set
//! grows. The commit queue uses the same key, so the argument covers
//! publication as well; the `streaming_tick` test target asserts the resulting
//! `demand_count + starvation_deadline + pipeline` bound instead of assuming
//! it.
//!
//! # Determinism
//!
//! Every queue is a [`BTreeMap`] or a sorted slice and every comparator is a
//! total order ending in the sector identity or the tree key, so two runs of
//! the same input sequence produce field-for-field identical
//! [`StreamingTickStats`] values. No hash iteration order is ever observed.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Reverse;

use prism_ecs::world::World;
use prism_scene::{NestedSceneProvider, NestedSpawnLimits};
use prism_world_persist::AppendOnlyLog;
use prism_world_stream::SectorId;

use crate::scene_host::{SceneEcsHost, SceneEcsProvider};
use crate::scene_transaction::{
    SceneReloadError, SceneReloadOutcome, SceneTreeKey, SceneTreeLedger,
};

/// Largest retry delay, in ticks, the driver assigns to a repeatedly failing
/// sector. It bounds how much of a tick budget a permanently failing sector can
/// take, which keeps the no-starvation bound finite.
const MAX_RETRY_BACKOFF: u64 = 8;

/// Offset basis of the FNV-1a hash used to fingerprint committed payloads.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a prime, applied once per hashed byte.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Number of demand lanes.
const LANE_COUNT: usize = 3;

/// One read interval inside a cell.
///
/// `len == None` means "from `offset` to the end of the cell": that covers a
/// whole-cell read (`ByteRange::whole()`) and a tail restart. An explicit `len`
/// is what a preempted or partially satisfied read needs, so a restart re-reads
/// only the bytes it is still missing instead of the whole cell.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ByteRange {
    offset: u64,
    len: Option<u64>,
}

impl ByteRange {
    /// The whole cell, no offset and no explicit length.
    #[must_use]
    pub const fn whole() -> Self {
        Self {
            offset: 0,
            len: None,
        }
    }

    /// `len` bytes starting at `offset`; `None` means "to the end of the cell".
    #[must_use]
    pub const fn new(offset: u64, len: Option<u64>) -> Self {
        Self { offset, len }
    }

    /// Everything from `offset` to the end of the cell.
    #[must_use]
    pub const fn from_offset(offset: u64) -> Self {
        Self { offset, len: None }
    }

    /// First byte of the interval, relative to the start of the cell.
    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    /// Number of bytes read, or `None` for "to the end of the cell".
    #[must_use]
    pub const fn len(self) -> Option<u64> {
        self.len
    }

    /// Exclusive end offset, or `None` when the interval is open-ended.
    #[must_use]
    pub const fn end_offset(self) -> Option<u64> {
        match self.len {
            Some(len) => self.offset.checked_add(len),
            None => None,
        }
    }

    /// Returns `true` for the default whole-cell interval.
    #[must_use]
    pub const fn is_whole(self) -> bool {
        self.offset == 0 && self.len.is_none()
    }

    /// Returns `true` for an explicitly empty interval.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        matches!(self.len, Some(0))
    }
}

/// Provider-side slot that holds the bytes of one completed read.
///
/// The handle is the whole reason a payload can be borrowed without putting a
/// lifetime on the trait: `poll` returns a handle, the provider keeps the bytes,
/// and [`StreamingCellIo::payload`] borrows them for exactly as long as the
/// caller keeps the borrow. It is opaque on purpose — a caller can compare,
/// store and hand back a handle, but cannot fabricate a valid one by accident.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StreamingCellHandle(u64);

impl StreamingCellHandle {
    /// Wraps the raw slot number a provider allocated.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw slot number.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Identity plus access handle of one completed read.
///
/// `sector` keeps the identity check that a whole-payload type used to carry:
/// the driver compares it with the sector it asked for before it accepts the
/// completion, so a provider that mixes up reads is caught even when the bytes
/// never leave the provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingCellCompletion {
    /// Sector this completion was read for.
    pub sector: SectorId,
    /// Provider slot holding the bytes.
    pub handle: StreamingCellHandle,
}

impl StreamingCellCompletion {
    /// Builds a completion for `sector` whose bytes live in `handle`.
    #[must_use]
    pub const fn new(sector: SectorId, handle: StreamingCellHandle) -> Self {
        Self { sector, handle }
    }

    /// Sector this completion was read for.
    #[must_use]
    pub const fn sector(self) -> SectorId {
        self.sector
    }

    /// Provider slot holding the bytes.
    #[must_use]
    pub const fn handle(self) -> StreamingCellHandle {
        self.handle
    }
}

/// Borrowed-or-owned cell bytes of one completed read.
///
/// The payload borrows for as long as the caller holds it, which is what lets a
/// provider hand back an `mmap`ed view with no copy and no allocation. A
/// provider that only ever has owned bytes stores them in its own slot and
/// hands back `Cow::Borrowed` of that slot, which is still copy-free: the bytes
/// are moved into the slot when the read completes, never duplicated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamingCellPayload<'a> {
    /// Sector this payload was read for.
    pub sector: SectorId,
    /// Raw cell bytes, borrowed from the provider or owned by it.
    pub bytes: Cow<'a, [u8]>,
}

impl<'a> StreamingCellPayload<'a> {
    /// Builds a payload for `sector` out of borrowed or owned bytes.
    #[must_use]
    pub fn new(sector: SectorId, bytes: Cow<'a, [u8]>) -> Self {
        Self { sector, bytes }
    }

    /// Length of the payload in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` when the payload carries no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Returns the payload bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.bytes.as_ref()
    }
}

/// One cell read as the driver submits it.
///
/// This carries exactly the three things the driver knows per tick and a
/// provider needs per submission: which cell, which interval of it, and how
/// urgent the demand is this tick. `lane` and `priority_score` are re-derived
/// every tick from the observer pose, so a demand that gets closer or ages is
/// re-prioritised at the backend instead of being frozen at registration time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingCellRequest {
    sector: SectorId,
    range: Option<ByteRange>,
    lane: StreamingLane,
    priority_score: u64,
}

impl StreamingCellRequest {
    /// A whole-cell read of `sector`, with no urgency attached yet.
    #[must_use]
    pub const fn new(sector: SectorId) -> Self {
        Self {
            sector,
            range: None,
            lane: StreamingLane::Speculative,
            priority_score: 0,
        }
    }

    /// Restricts the read to `range`.
    #[must_use]
    pub const fn with_range(mut self, range: ByteRange) -> Self {
        self.range = Some(range);
        self
    }

    /// Sets the lane this tick derived for the demand.
    #[must_use]
    pub const fn with_lane(mut self, lane: StreamingLane) -> Self {
        self.lane = lane;
        self
    }

    /// Sets the scheduler score this tick derived for the demand.
    #[must_use]
    pub const fn with_priority_score(mut self, score: u64) -> Self {
        self.priority_score = score;
        self
    }

    /// Sector to read.
    #[must_use]
    pub const fn sector(self) -> SectorId {
        self.sector
    }

    /// Interval to read, or `None` for the whole cell.
    #[must_use]
    pub const fn range(self) -> Option<ByteRange> {
        self.range
    }

    /// Lane this tick derived for the demand.
    #[must_use]
    pub const fn lane(self) -> StreamingLane {
        self.lane
    }

    /// Scheduler score this tick derived for the demand.
    #[must_use]
    pub const fn priority_score(self) -> u64 {
        self.priority_score
    }
}

/// Minimal asynchronous cell-read contract the tick driver needs.
///
/// The contract is deliberately split into a completion and a payload access so
/// that a provider can hand back *borrowed* bytes. `poll` only reports identity
/// plus a handle; the bytes are fetched with [`StreamingCellIo::payload`], which
/// borrows the provider for the length of the borrow instead of forcing the
/// payload to own its bytes. See the module documentation of the runtime
/// adapter for the alternatives that were rejected.
///
/// A production host satisfies it with a thread pool or a preemptible scheduler;
/// the unit tests satisfy it with a deterministic in-memory provider.
/// `prism_world` cannot name `prism_world_runtime::io_preempt::PreemptiveCellIo`
/// because that crate depends on this one, so the adaptation lives on the
/// runtime side.
pub trait StreamingCellIo {
    /// Error reported while submitting, polling, reading or cancelling a read.
    type Error: core::fmt::Debug;

    /// Submits one read and returns its request token.
    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, Self::Error>;

    /// Polls `request`; `None` means the read is still in flight.
    ///
    /// A returned completion keeps its bytes in the provider until the caller
    /// releases the handle, so a read is not finished when it completes: it is
    /// finished when its bytes are released.
    fn poll(&mut self, request: u64) -> Option<Result<StreamingCellCompletion, Self::Error>>;

    /// Borrows the bytes of a completed read.
    ///
    /// The returned payload borrows `self`, so the driver fetches bytes and
    /// commits them without ever storing a borrow next to the provider.
    fn payload(&self, handle: StreamingCellHandle)
        -> Result<StreamingCellPayload<'_>, Self::Error>;

    /// Releases a completion, returning whether the handle was still known.
    ///
    /// Releasing is what frees provider capacity, so a caller that drops a
    /// completion without releasing it leaks a slot: the driver releases on
    /// commit, on eviction and on a failed retry.
    fn release(&mut self, handle: StreamingCellHandle) -> bool;

    /// Cancels `request`, returning whether it was still cancellable.
    fn cancel(&mut self, request: u64) -> bool;
}

/// The three demand lanes, from most to least urgent.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum StreamingLane {
    /// The observer's own sector, at distance zero.
    Critical,
    /// Within [`StreamingDemandRules::near_radius`] sectors of the observer.
    Near,
    /// Everything else that is still demanded.
    Speculative,
}

impl StreamingLane {
    /// Numeric urgency rank; higher is more urgent.
    pub const fn rank(self) -> u64 {
        match self {
            Self::Critical => 3,
            Self::Near => 2,
            Self::Speculative => 1,
        }
    }

    /// Index of this lane in [`StreamingTickStats::lane_counts`].
    pub const fn index(self) -> usize {
        match self {
            Self::Critical => 0,
            Self::Near => 1,
            Self::Speculative => 2,
        }
    }
}

/// The five phases of one tick, in execution order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum StreamingTickPhase {
    /// Phase ①: demand derivation.
    Demand,
    /// Phase ②: IO admission.
    IoAdmission,
    /// Phase ③: completion backfill.
    Completion,
    /// Phase ④: unified atomic commit of cells and trees.
    Commit,
    /// Phase ⑤: optional post-commit hook.
    Physics,
}

impl StreamingTickPhase {
    /// Canonical phase order.
    pub const ORDER: [Self; 5] = [
        Self::Demand,
        Self::IoAdmission,
        Self::Completion,
        Self::Commit,
        Self::Physics,
    ];
}

/// Rules that turn a sector list into three lanes with a reported score.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingDemandRules {
    /// Chebyshev distance, in sectors, that still counts as [`StreamingLane::Near`].
    pub near_radius: u64,
    /// Age, in ticks, at which a demand is promoted ahead of every younger one.
    ///
    /// Promotion is what makes the lane order non-starving: it is the only
    /// mechanism that lets a [`StreamingLane::Speculative`] demand outrank a
    /// continuously refreshed [`StreamingLane::Critical`] one.
    pub starvation_deadline: u64,
}

impl StreamingDemandRules {
    /// One near sector and a four-tick starvation deadline.
    pub const DEFAULT: Self = Self {
        near_radius: 1,
        starvation_deadline: 4,
    };

    /// Builds rules from a near radius and a starvation deadline.
    pub const fn new(near_radius: u64, starvation_deadline: u64) -> Self {
        Self {
            near_radius,
            starvation_deadline,
        }
    }

    /// Lane of a sector at `distance` Chebyshev sectors from the observer.
    pub const fn lane_for(&self, distance: u64) -> StreamingLane {
        if distance == 0 {
            StreamingLane::Critical
        } else if distance <= self.near_radius {
            StreamingLane::Near
        } else {
            StreamingLane::Speculative
        }
    }

    /// Reported priority score of `lane` at `age` ticks of age.
    ///
    /// The score is lexicographic in the lane and in the age clamped to the
    /// starvation deadline: `span = starvation_deadline + 1` keeps every
    /// younger demand of a more urgent lane ahead of every older demand of a
    /// less urgent one, and aging only reorders inside one lane. Promotion
    /// across lanes is a separate class in the scheduler key, not part of this
    /// score.
    pub const fn priority_score(&self, lane: StreamingLane, age: u64) -> u64 {
        let span = self.starvation_deadline.saturating_add(1);
        let clamped = if age < self.starvation_deadline {
            age
        } else {
            self.starvation_deadline
        };
        lane.rank().saturating_mul(span).saturating_add(clamped)
    }
}

impl Default for StreamingDemandRules {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Observer pose the demand lanes are derived from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObserverPose {
    /// Sector the observer currently occupies.
    pub sector: SectorId,
}

impl ObserverPose {
    /// Builds a pose at `sector`.
    pub const fn new(sector: SectorId) -> Self {
        Self { sector }
    }
}

/// Per-tick budgets of the five phases.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingTickBudget {
    /// Maximum sector reads submitted in phase ②.
    pub max_io_submissions: usize,
    /// Maximum cells published in phase ④.
    pub max_cell_commits: usize,
    /// Maximum tree candidates admitted into the phase ④ transaction.
    pub max_tree_commits: usize,
}

impl StreamingTickBudget {
    /// Eight reads, four cells and four trees per tick.
    pub const DEFAULT: Self = Self {
        max_io_submissions: 8,
        max_cell_commits: 4,
        max_tree_commits: 4,
    };

    /// Builds a budget from the three caps.
    pub const fn new(
        max_io_submissions: usize,
        max_cell_commits: usize,
        max_tree_commits: usize,
    ) -> Self {
        Self {
            max_io_submissions,
            max_cell_commits,
            max_tree_commits,
        }
    }
}

impl Default for StreamingTickBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Observer pose, demand rules and per-tick budgets in one value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingTickConfig {
    /// Observer pose.
    pub observer: ObserverPose,
    /// Demand rules.
    pub rules: StreamingDemandRules,
    /// Per-tick budgets.
    pub budget: StreamingTickBudget,
}

impl StreamingTickConfig {
    /// Builds a config from its three parts.
    pub const fn new(
        observer: ObserverPose,
        rules: StreamingDemandRules,
        budget: StreamingTickBudget,
    ) -> Self {
        Self {
            observer,
            rules,
            budget,
        }
    }
}

impl Default for StreamingTickConfig {
    fn default() -> Self {
        Self {
            observer: ObserverPose::new(SectorId::new(0, 0, 0, 0)),
            rules: StreamingDemandRules::DEFAULT,
            budget: StreamingTickBudget::DEFAULT,
        }
    }
}

/// Queue state of one demanded sector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingSectorState {
    /// Waiting for an IO slot in phase ②.
    Pending,
    /// Read submitted, waiting for the provider to finish it in phase ③.
    InFlight,
    /// Payload backfilled, waiting for a commit slot in phase ④.
    Ready,
}

/// Why one sector was deferred, and when it becomes eligible again.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamingSectorDeferral {
    /// Deferred sector.
    pub sector: SectorId,
    /// Phase that deferred it.
    pub phase: StreamingTickPhase,
    /// Rendered cause, either the provider error or a driver invariant.
    pub reason: String,
    /// First tick the sector is eligible again.
    pub retry_at: u64,
}

/// Observable view of one demanded sector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingSectorDemand {
    /// Demanded sector.
    pub sector: SectorId,
    /// Lane derived from the current observer pose.
    pub lane: StreamingLane,
    /// Chebyshev distance to the observer when the lane was derived.
    pub distance: u64,
    /// Consecutive ticks this sector has been demanded.
    pub age_ticks: u64,
    /// Reported lane-local priority score.
    pub priority_score: u64,
    /// Whether the demand reached the starvation deadline and now orders by age.
    pub promoted: bool,
    /// Queue state.
    pub state: StreamingSectorState,
    /// Consecutive failures recorded for this sector.
    pub failures: u32,
}

/// Per-tick counters and deferred-sector records.
///
/// The fields are plain data so that two ticks can be compared with `==`, which
/// is how the determinism test compares whole tick sequences.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StreamingTickStats {
    /// One-based tick index this record describes.
    pub tick: u64,
    /// Phases that actually ran, in execution order.
    ///
    /// A healthy tick reports exactly [`StreamingTickPhase::ORDER`]; a failed
    /// tick reports the canonical prefix ending in the failing phase.
    pub phases: Vec<StreamingTickPhase>,
    /// Demanded sectors after phase ①.
    pub demanded_sectors: usize,
    /// Demand count per lane after phase ①, indexed by [`StreamingLane::index`].
    pub lane_counts: [usize; LANE_COUNT],
    /// Sectors queued for an IO slot when phase ③ ended.
    pub queued_pending: usize,
    /// Sectors with a read in flight when phase ③ ended.
    pub queued_in_flight: usize,
    /// Sectors ready to commit when phase ③ ended, including the ones the
    /// commit budget then deferred.
    pub queued_ready: usize,
    /// Sectors submitted in phase ②, in submission order.
    pub submitted: Vec<SectorId>,
    /// Sectors whose payload was backfilled in phase ③, ascending.
    pub completed: Vec<SectorId>,
    /// Cells published by phase ④, ascending.
    pub committed: Vec<SectorId>,
    /// Trees published by phase ④, ascending.
    pub committed_trees: Vec<SceneTreeKey>,
    /// Sectors evicted in phase ① because they stopped being demanded.
    pub evicted: Vec<SectorId>,
    /// Every deferral of this tick, in the order the phases recorded them.
    pub deferrals: Vec<StreamingSectorDeferral>,
    /// Total payload bytes consumed by the commit of this tick.
    pub payload_bytes: usize,
    /// FNV-1a fingerprint of the committed payloads; `None` when nothing was
    /// committed.
    pub payload_checksum: Option<u64>,
    /// Whether phase ④ was entered at all.
    pub commit_attempted: bool,
    /// Persistence sequence replayed by the committed transaction, if any.
    pub persistence_snapshot: Option<u64>,
}

/// What one streaming tick produced.
#[derive(Debug)]
pub struct StreamingTickReport<C, H> {
    /// Per-tick counters and deferrals.
    pub stats: StreamingTickStats,
    /// Outcome of phase ④ when it committed.
    pub committed: Option<SceneReloadOutcome>,
    /// Error of phase ④ when it failed; exactly one of this and
    /// [`Self::committed`] is set once phase ④ ran.
    pub commit_error: Option<SceneReloadError<C>>,
    /// Error of phase ⑤. The commit of the same tick is already published and
    /// is never rolled back by a hook failure.
    pub physics_error: Option<H>,
}

/// Failure of one tick, carrying the full report of what did happen.
///
/// The report is boxed so that the `Err` variant of [`StreamingTickResult`]
/// stays small: a tick only fails on a cold path, and moving a whole report by
/// value on failure would make every `Result` of the hot path that much wider.
#[derive(Debug)]
pub struct StreamingTickFailure<C, H> {
    /// Phase the failure is attributed to; always the last entry of
    /// [`StreamingTickReport::stats`]'s `phases`.
    pub phase: StreamingTickPhase,
    /// The report of the failed tick, including anything that committed.
    pub report: Box<StreamingTickReport<C, H>>,
}

/// Result of one streaming tick.
pub type StreamingTickResult<C, H> = Result<StreamingTickReport<C, H>, StreamingTickFailure<C, H>>;

/// Optional post-commit hook, run as phase ⑤.
///
/// The hook receives the world *after* the commit, so a physics adapter can read
/// freshly published cells. `prism_world` deliberately does not depend on any
/// physics crate: a host implements this trait with its own step.
pub trait StreamingPhysicsHook {
    /// Error reported by the hook.
    type Error: core::fmt::Debug;

    /// Runs after the unified commit of `tick`.
    fn after_commit(
        &mut self,
        world: &World,
        tick: u64,
        committed: &[SectorId],
        trees: &[SceneTreeKey],
    ) -> Result<(), Self::Error>;
}

/// Hook that does nothing, for hosts without a physics step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoopPhysicsHook;

impl StreamingPhysicsHook for NoopPhysicsHook {
    type Error = core::convert::Infallible;

    fn after_commit(
        &mut self,
        _world: &World,
        _tick: u64,
        _committed: &[SectorId],
        _trees: &[SceneTreeKey],
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Byte accounting measured for the ready sectors of one commit.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PayloadMeasure {
    /// Total payload bytes of the sectors that were kept.
    bytes: usize,
    /// Checksum state after folding those payloads, `None` when nothing was
    /// measured.
    checksum: Option<u64>,
}

/// Driver-local queue entry of one demanded sector.
#[derive(Debug)]
struct DemandEntry {
    lane: StreamingLane,
    distance: u64,
    age_ticks: u64,
    priority_score: u64,
    promoted: bool,
    state: StreamingSectorState,
    token: Option<u64>,
    handle: Option<StreamingCellHandle>,
    failures: u32,
    retry_at: u64,
}

impl DemandEntry {
    fn new(rules: &StreamingDemandRules, lane: StreamingLane, distance: u64, tick: u64) -> Self {
        Self {
            lane,
            distance,
            age_ticks: 0,
            priority_score: rules.priority_score(lane, 0),
            promoted: false,
            state: StreamingSectorState::Pending,
            token: None,
            handle: None,
            failures: 0,
            retry_at: tick,
        }
    }

    /// Primary component of the scheduler key.
    ///
    /// Promoted demands order by raw age, so the oldest demand of any lane is
    /// served first; young demands order by the reported lane score, so urgency
    /// wins while nothing is starving.
    fn primary(&self) -> u64 {
        if self.promoted {
            self.age_ticks
        } else {
            self.priority_score
        }
    }

    /// Scheduler key: promoted demands first, then the tier primary value, then
    /// the lane rank, then the sector identity as the final tie break.
    ///
    /// `Reverse` turns the ascending slice sort into "largest first", and the
    /// trailing [`SectorId`] makes the key a strict total order, so the served
    /// set of a tick never depends on insertion or iteration order.
    fn sort_key(&self, sector: SectorId) -> (Reverse<bool>, Reverse<u64>, Reverse<u64>, SectorId) {
        (
            Reverse(self.promoted),
            Reverse(self.primary()),
            Reverse(self.lane.rank()),
            sector,
        )
    }
}

/// Deterministic streaming tick driver over one scene host.
///
/// The driver owns the scene host, a read-only view of the tree ledger and an
/// optional persistence log, so a host cannot mutate scene truth behind its
/// back and break the atomicity of phase ④.
pub struct StreamingTickDriver<'world, 'state, P, I, T>
where
    P: SceneEcsProvider,
    I: StreamingCellIo,
    T: NestedSceneProvider,
{
    host: SceneEcsHost<'world, P>,
    ledger: &'state mut SceneTreeLedger,
    log: Option<&'state AppendOnlyLog>,
    trees: T,
    io: I,
    config: StreamingTickConfig,
    demands: BTreeMap<SectorId, DemandEntry>,
    read_ranges: BTreeMap<SectorId, ByteRange>,
    tick: u64,
}

impl<'world, 'state, P, I, T> StreamingTickDriver<'world, 'state, P, I, T>
where
    P: SceneEcsProvider,
    P::Error: core::fmt::Debug,
    I: StreamingCellIo,
    T: NestedSceneProvider,
{
    /// Builds a driver around an already constructed scene host.
    ///
    /// `ledger` and `log` are borrowed for the lifetime of the driver because
    /// phase ④ must commit cells, trees and the persistence sequence through
    /// one transaction. The demanded sectors must already be resident: this
    /// driver streams *refreshes* of live cells, while the first load of a cell
    /// stays with [`crate::SceneHost::load_cell`].
    pub fn new(
        host: SceneEcsHost<'world, P>,
        ledger: &'state mut SceneTreeLedger,
        trees: T,
        io: I,
        config: StreamingTickConfig,
    ) -> Self {
        Self {
            host,
            ledger,
            log: None,
            trees,
            io,
            config,
            demands: BTreeMap::new(),
            read_ranges: BTreeMap::new(),
            tick: 0,
        }
    }

    /// Attaches the persistence log phase ④ replays, if the host has one.
    pub fn with_log(mut self, log: Option<&'state AppendOnlyLog>) -> Self {
        self.log = log;
        self
    }

    /// Scene host the driver publishes through.
    pub fn host(&self) -> &SceneEcsHost<'world, P> {
        &self.host
    }

    /// Mutable scene host access, for host-side setup between ticks.
    pub fn host_mut(&mut self) -> &mut SceneEcsHost<'world, P> {
        &mut self.host
    }

    /// Tree ledger the driver commits into.
    pub fn ledger(&self) -> &SceneTreeLedger {
        self.ledger
    }

    /// Mutable tree ledger access, for host-side setup between ticks.
    pub fn ledger_mut(&mut self) -> &mut SceneTreeLedger {
        self.ledger
    }

    /// Nested-tree provider phase ④ stages candidates with.
    pub fn trees(&self) -> &T {
        &self.trees
    }

    /// Mutable nested-tree provider access.
    pub fn trees_mut(&mut self) -> &mut T {
        &mut self.trees
    }

    /// Cell IO provider.
    pub fn io(&self) -> &I {
        &self.io
    }

    /// Mutable cell IO provider access.
    pub fn io_mut(&mut self) -> &mut I {
        &mut self.io
    }

    /// Current config.
    pub fn config(&self) -> StreamingTickConfig {
        self.config
    }

    /// Replaces the config; takes effect on the next tick.
    pub fn set_config(&mut self, config: StreamingTickConfig) {
        self.config = config;
    }

    /// Moves the observer, which re-derives the lanes of the next tick.
    pub fn set_observer(&mut self, observer: ObserverPose) {
        self.config.observer = observer;
    }

    /// Restricts every read of `sector` to `range` from now on.
    ///
    /// The range is caller intent, not per-tick input: a demand that is
    /// deferred, retried after a failure or re-admitted after leaving the
    /// demand set keeps the same interval, which is exactly what a
    /// restart-after-preemption needs. `ByteRange::whole()` restores the
    /// default whole-cell read.
    pub fn set_read_range(&mut self, sector: SectorId, range: ByteRange) {
        if range.is_whole() {
            self.read_ranges.remove(&sector);
        } else {
            self.read_ranges.insert(sector, range);
        }
    }

    /// Removes the read-range restriction of `sector`, if any.
    pub fn clear_read_range(&mut self, sector: SectorId) -> Option<ByteRange> {
        self.read_ranges.remove(&sector)
    }

    /// Returns the read-range restriction currently set for `sector`.
    #[must_use]
    pub fn read_range(&self, sector: SectorId) -> Option<ByteRange> {
        self.read_ranges.get(&sector).copied()
    }

    /// Number of ticks run so far.
    pub fn tick_index(&self) -> u64 {
        self.tick
    }

    /// Number of currently demanded sectors.
    pub fn demand_count(&self) -> usize {
        self.demands.len()
    }

    /// Observable snapshot of every demand, ordered by sector.
    pub fn demands(&self) -> Vec<StreamingSectorDemand> {
        self.demands
            .iter()
            .map(|(sector, entry)| StreamingSectorDemand {
                sector: *sector,
                lane: entry.lane,
                distance: entry.distance,
                age_ticks: entry.age_ticks,
                priority_score: entry.priority_score,
                promoted: entry.promoted,
                state: entry.state,
                failures: entry.failures,
            })
            .collect()
    }

    /// Runs one fixed five-phase tick.
    ///
    /// Phases ①–③ record their failures per sector and never abort the tick.
    /// Phase ④ aborts the tick on error, because the unified transaction
    /// published nothing; the report still lists every deferred sector so the
    /// next tick can retry. Phase ⑤ aborts the tick on error without rolling
    /// back the commit.
    pub fn tick<H>(
        &mut self,
        demanded: &[SectorId],
        candidates: &[SceneTreeKey],
        limits: NestedSpawnLimits,
        hook: &mut H,
    ) -> StreamingTickResult<P::Error, H::Error>
    where
        H: StreamingPhysicsHook,
    {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        let mut stats = StreamingTickStats {
            tick,
            ..StreamingTickStats::default()
        };

        self.derive_demands(demanded, tick, &mut stats);
        stats.phases.push(StreamingTickPhase::Demand);

        self.admit_io(tick, &mut stats);
        stats.phases.push(StreamingTickPhase::IoAdmission);

        self.backfill(tick, &mut stats);
        self.count_queues(&mut stats);
        stats.phases.push(StreamingTickPhase::Completion);

        let mut report = StreamingTickReport {
            stats,
            committed: None,
            commit_error: None,
            physics_error: None,
        };
        match self.commit(tick, candidates, limits, &mut report.stats) {
            Ok(outcome) => report.committed = outcome,
            Err(error) => {
                report.stats.phases.push(StreamingTickPhase::Commit);
                report.commit_error = Some(error);
                return Err(StreamingTickFailure {
                    phase: StreamingTickPhase::Commit,
                    report: Box::new(report),
                });
            }
        }
        report.stats.phases.push(StreamingTickPhase::Commit);

        let hook_result = hook.after_commit(
            self.host.world(),
            tick,
            &report.stats.committed,
            &report.stats.committed_trees,
        );
        report.stats.phases.push(StreamingTickPhase::Physics);
        if let Err(error) = hook_result {
            report.physics_error = Some(error);
            return Err(StreamingTickFailure {
                phase: StreamingTickPhase::Physics,
                report: Box::new(report),
            });
        }
        Ok(report)
    }

    /// Phase ①: derive lanes and scores, age the queue and evict stale demands.
    fn derive_demands(&mut self, demanded: &[SectorId], tick: u64, stats: &mut StreamingTickStats) {
        let unique: BTreeSet<SectorId> = demanded.iter().copied().collect();
        let deadline = self.config.rules.starvation_deadline;

        // Age advances for every entry that was already queued last tick, so a
        // freshly inserted demand starts at age zero and cannot be promoted by
        // a stale counter.
        for entry in self.demands.values_mut() {
            entry.age_ticks = entry.age_ticks.saturating_add(1);
            entry.promoted = entry.age_ticks >= deadline;
        }

        let evicted: Vec<SectorId> = self
            .demands
            .keys()
            .copied()
            .filter(|sector| !unique.contains(sector))
            .collect();
        for sector in evicted {
            if let Some(entry) = self.demands.remove(&sector) {
                if let Some(token) = entry.token {
                    self.io.cancel(token);
                }
                // A ready entry already holds provider capacity; evicting it
                // has to give that capacity back, not just forget the sector.
                if let Some(handle) = entry.handle {
                    self.io.release(handle);
                }
                stats.evicted.push(sector);
            }
        }

        let observer = self.config.observer.sector;
        let rules = self.config.rules;
        for sector in unique {
            let distance = observer.distance(sector);
            let lane = rules.lane_for(distance);
            match self.demands.get_mut(&sector) {
                Some(entry) => {
                    entry.distance = distance;
                    entry.lane = lane;
                    entry.priority_score = rules.priority_score(lane, entry.age_ticks);
                }
                None => {
                    let entry = DemandEntry::new(&rules, lane, distance, tick);
                    self.demands.insert(sector, entry);
                }
            }
        }

        stats.demanded_sectors = self.demands.len();
        for entry in self.demands.values() {
            stats.lane_counts[entry.lane.index()] =
                stats.lane_counts[entry.lane.index()].saturating_add(1);
        }
    }

    /// Phase ②: submit at most one budget of reads in scheduler order.
    fn admit_io(&mut self, tick: u64, stats: &mut StreamingTickStats) {
        for sector in self.eligible(StreamingSectorState::Pending, tick) {
            let request = self.cell_request(sector);
            match self.io.submit(request) {
                Ok(token) => {
                    if let Some(entry) = self.demands.get_mut(&sector) {
                        entry.state = StreamingSectorState::InFlight;
                        entry.token = Some(token);
                        entry.failures = 0;
                    }
                    stats.submitted.push(sector);
                }
                Err(error) => {
                    let reason = format!("{error:?}");
                    self.defer_pending(
                        sector,
                        tick,
                        StreamingTickPhase::IoAdmission,
                        reason,
                        stats,
                    );
                }
            }
        }
    }

    /// Builds the submission of `sector` from this tick's lane and score plus
    /// the caller's read-range restriction.
    ///
    /// Lane and score are read from the demand entry, so they are re-derived
    /// every tick rather than frozen when the demand was first admitted.
    fn cell_request(&self, sector: SectorId) -> StreamingCellRequest {
        let Some(entry) = self.demands.get(&sector) else {
            return StreamingCellRequest::new(sector);
        };
        let request = StreamingCellRequest::new(sector)
            .with_lane(entry.lane)
            .with_priority_score(entry.priority_score);
        match self.read_ranges.get(&sector) {
            Some(range) => request.with_range(*range),
            None => request,
        }
    }

    /// Phase ③: poll every in-flight read once and backfill finished payloads.
    fn backfill(&mut self, tick: u64, stats: &mut StreamingTickStats) {
        let requests: Vec<(SectorId, u64)> = self
            .demands
            .iter()
            .filter_map(|(sector, entry)| entry.token.map(|token| (*sector, token)))
            .collect();
        for (sector, token) in requests {
            let Some(result) = self.io.poll(token) else {
                continue;
            };
            if let Some(entry) = self.demands.get_mut(&sector) {
                entry.token = None;
                entry.state = StreamingSectorState::Pending;
            }
            match result {
                Ok(completion) if completion.sector == sector => {
                    if let Some(entry) = self.demands.get_mut(&sector) {
                        entry.state = StreamingSectorState::Ready;
                        entry.handle = Some(completion.handle);
                        entry.retry_at = tick;
                        entry.failures = 0;
                    }
                    stats.completed.push(sector);
                }
                Ok(completion) => {
                    let reason = format!(
                        "payload sector {:?} does not match request {:?}",
                        completion.sector, sector
                    );
                    // Bytes of a mismatched completion are never published.
                    self.io.release(completion.handle);
                    self.defer_pending(sector, tick, StreamingTickPhase::Completion, reason, stats);
                }
                Err(error) => {
                    let reason = format!("{error:?}");
                    self.defer_pending(sector, tick, StreamingTickPhase::Completion, reason, stats);
                }
            }
        }
    }

    /// Phase ④: publish the admitted cells and trees through one transaction.
    fn commit(
        &mut self,
        tick: u64,
        candidates: &[SceneTreeKey],
        limits: NestedSpawnLimits,
        stats: &mut StreamingTickStats,
    ) -> Result<Option<SceneReloadOutcome>, SceneReloadError<P::Error>> {
        let mut sectors = self.eligible(StreamingSectorState::Ready, tick);
        let mut trees = candidates.to_vec();
        trees.sort_unstable();
        trees.truncate(self.config.budget.max_tree_commits);
        if sectors.is_empty() && trees.is_empty() {
            return Ok(None);
        }
        // Bytes are read out of the provider before the transaction: a payload
        // the provider can no longer resolve defers its sector here, so a
        // published cell is never left without its byte accounting.
        let measured = self.measure_ready_payloads(&mut sectors, tick, stats);
        if sectors.is_empty() && trees.is_empty() {
            return Ok(None);
        }
        stats.commit_attempted = true;
        let result = self.host.reload_cells_and_trees_atomic(
            &sectors,
            &mut *self.ledger,
            &trees,
            &self.trees,
            limits,
            self.log,
        );
        match result {
            Ok(outcome) => {
                for sector in &sectors {
                    let Some(entry) = self.demands.remove(sector) else {
                        continue;
                    };
                    // Committed bytes are released, so provider capacity
                    // follows publication instead of the tick lifetime.
                    if let Some(handle) = entry.handle {
                        self.io.release(handle);
                    }
                }
                stats.payload_bytes = stats.payload_bytes.saturating_add(measured.bytes);
                if let Some(checksum) = measured.checksum {
                    stats.payload_checksum = Some(checksum);
                }
                stats.committed = outcome.cells.clone();
                stats.committed_trees = outcome.trees.clone();
                stats.persistence_snapshot = outcome.persistence_snapshot;
                Ok(Some(outcome))
            }
            Err(error) => {
                // The unified transaction already discarded everything it
                // staged, so the ready payloads stay valid for the retry.
                let reason = format!("{error:?}");
                for sector in &sectors {
                    self.defer_ready(
                        *sector,
                        tick,
                        StreamingTickPhase::Commit,
                        reason.clone(),
                        stats,
                    );
                }
                Err(error)
            }
        }
    }

    /// Resolves and measures the payload of every ready sector, deferring the
    /// sectors whose bytes the provider can no longer serve.
    ///
    /// Runs before the commit transaction, so a payload that disappeared cannot
    /// leave a published cell without byte accounting. The fold reproduces the
    /// historical checksum exactly: one FNV-1a continuation per payload, in
    /// commit order, seeded by whatever the previous commits left in the stats.
    fn measure_ready_payloads(
        &mut self,
        sectors: &mut Vec<SectorId>,
        tick: u64,
        stats: &mut StreamingTickStats,
    ) -> PayloadMeasure {
        let mut seed = stats.payload_checksum;
        let mut bytes = 0usize;
        let mut kept = Vec::with_capacity(sectors.len());
        for sector in sectors.iter().copied() {
            let measured = match self.demands.get(&sector).and_then(|entry| entry.handle) {
                Some(handle) => match self.io.payload(handle) {
                    Ok(payload) if payload.sector == sector => {
                        let len = payload.bytes.len();
                        let folded =
                            fnv1a64(seed.unwrap_or(FNV_OFFSET_BASIS), payload.bytes.as_ref());
                        Ok((len, folded))
                    }
                    Ok(_) => Err(String::from(
                        "payload sector does not match the ready sector",
                    )),
                    Err(error) => Err(format!("{error:?}")),
                },
                None => Err(String::from("ready sector has no payload handle")),
            };
            match measured {
                Ok((len, folded)) => {
                    bytes = bytes.saturating_add(len);
                    seed = Some(folded);
                    kept.push(sector);
                }
                Err(reason) => {
                    // Release before the entry is dropped: a deferred sector must
                    // not leave a payload slot behind.
                    if let Some(handle) = self.demands.get(&sector).and_then(|entry| entry.handle) {
                        self.io.release(handle);
                    }
                    self.defer_ready(sector, tick, StreamingTickPhase::Commit, reason, stats);
                }
            }
        }
        *sectors = kept;
        PayloadMeasure {
            bytes,
            checksum: seed,
        }
    }

    /// Sectors of `state` that are eligible this tick, in scheduler order.
    fn eligible(&self, state: StreamingSectorState, tick: u64) -> Vec<SectorId> {
        let limit = match state {
            StreamingSectorState::Pending => self.config.budget.max_io_submissions,
            StreamingSectorState::Ready => self.config.budget.max_cell_commits,
            StreamingSectorState::InFlight => 0,
        };
        if limit == 0 {
            return Vec::new();
        }
        let mut keys: Vec<_> = self
            .demands
            .iter()
            .filter(|(_, entry)| entry.state == state && entry.retry_at <= tick)
            .map(|(sector, entry)| (entry.sort_key(*sector), *sector))
            .collect();
        keys.sort_unstable_by_key(|entry| entry.0);
        keys.into_iter()
            .take(limit)
            .map(|(_, sector)| sector)
            .collect()
    }

    /// Records a retryable failure and puts the sector back into the IO queue.
    fn defer_pending(
        &mut self,
        sector: SectorId,
        tick: u64,
        phase: StreamingTickPhase,
        reason: String,
        stats: &mut StreamingTickStats,
    ) {
        let (retry_at, released) = {
            let Some(entry) = self.demands.get_mut(&sector) else {
                return;
            };
            entry.failures = entry.failures.saturating_add(1);
            entry.retry_at = tick.saturating_add(retry_backoff(entry.failures));
            entry.state = StreamingSectorState::Pending;
            entry.token = None;
            (entry.retry_at, entry.handle.take())
        };
        // A deferred read never keeps bytes around: the retry re-reads them.
        if let Some(handle) = released {
            self.io.release(handle);
        }
        stats.deferrals.push(StreamingSectorDeferral {
            sector,
            phase,
            reason,
            retry_at,
        });
    }

    /// Records a commit failure, keeping the payload that failed to publish.
    fn defer_ready(
        &mut self,
        sector: SectorId,
        tick: u64,
        phase: StreamingTickPhase,
        reason: String,
        stats: &mut StreamingTickStats,
    ) {
        let Some(entry) = self.demands.get_mut(&sector) else {
            return;
        };
        entry.failures = entry.failures.saturating_add(1);
        entry.retry_at = tick.saturating_add(retry_backoff(entry.failures));
        entry.state = StreamingSectorState::Ready;
        stats.deferrals.push(StreamingSectorDeferral {
            sector,
            phase,
            reason,
            retry_at: entry.retry_at,
        });
    }

    /// Snapshots the queue at the end of phase ③.
    fn count_queues(&self, stats: &mut StreamingTickStats) {
        for entry in self.demands.values() {
            match entry.state {
                StreamingSectorState::Pending => {
                    stats.queued_pending = stats.queued_pending.saturating_add(1);
                }
                StreamingSectorState::InFlight => {
                    stats.queued_in_flight = stats.queued_in_flight.saturating_add(1);
                }
                StreamingSectorState::Ready => {
                    stats.queued_ready = stats.queued_ready.saturating_add(1);
                }
            }
        }
    }
}

/// Folds `bytes` into a running FNV-1a hash.
fn fnv1a64(seed: u64, bytes: &[u8]) -> u64 {
    let mut hash = seed;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Retry delay after `failures` consecutive failures, bounded by
/// [`MAX_RETRY_BACKOFF`].
///
/// The bound is what keeps a permanently failing sector from consuming a whole
/// tick budget every tick, which in turn keeps the no-starvation bound finite.
fn retry_backoff(failures: u32) -> u64 {
    u64::from(failures).clamp(1, MAX_RETRY_BACKOFF)
}
