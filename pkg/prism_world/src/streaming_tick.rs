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
//! # Speculative prefetch
//!
//! Phase ① also derives a speculative queue when
//! [`StreamingPrefetchConfig::enabled`] is set. The driver keeps the last
//! [`StreamingPrefetchConfig::trend_window`] observer poses and reduces them to
//! a per-axis sign, so the trend of this tick is `sign(latest - oldest)` on
//! `x`, `y` and `z`. The candidates are `observer + k * trend` for
//! `k in 1..=depth`, skipping every sector that is already demanded or already
//! queued. A motionless observer has a zero trend and therefore prefetches
//! nothing.
//!
//! The queue has its own budget — `max_submissions_per_tick`, `max_in_flight`,
//! `max_bytes_per_tick` and `max_queued` — and its own scheduler key
//! `(promoted, age, distance, sector)`. A prefetch therefore never consumes a
//! submission slot the demand lanes were promised, which is what makes the
//! no-starvation argument above hold *independently* of prefetch pressure: the
//! demand proof only ever talks about one budget.
//!
//! Yielding is explicit. `yield_prefetch_to_demands` runs before phase ② and
//! cancels at most one in-flight prefetch read per waiting real demand,
//! farthest candidate first with the sector as tie break. A candidate is
//! *promoted* once it reaches its own
//! [`StreamingPrefetchConfig::starvation_deadline`] and is exempt from
//! preemption from then on. Because each preemption increments a saturating
//! counter, one candidate is preempted at most `starvation_deadline` times;
//! afterwards it competes only inside the prefetch quota, which admits at least
//! one submission per tick, so it is served within
//! `starvation_deadline + ceil(max_queued / max_submissions_per_tick)` ticks.
//! A candidate that stays unclaimed for `max(hit_window_ticks,
//! starvation_deadline)` ticks is evicted as *waste* instead, and waste, hit
//! and preemption are all counted, so misprediction is visible rather than
//! silently queued.
//!
//! # Determinism
//!
//! Every queue is a [`BTreeMap`] or a sorted slice and every comparator is a
//! total order ending in the sector identity or the tree key, so two runs of
//! the same input sequence produce field-for-field identical
//! [`StreamingTickStats`] values, including every prefetch counter. No hash
//! iteration order is ever observed.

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
use prism_world_residency::HlodStreamingPlan;
use prism_world_stream::SectorId;

use crate::hlod_tick::{
    HlodDraft, HlodLoadEntry, HlodLoadState, HlodTickConfig, HlodTickInput, HlodTickSection,
    HlodTickStats, HlodTickTotals, Offer, TickAdmission, TickAdmissionBudget,
    TickAdmissionDecision, TickAdmissionRecord, TickDeferralTotals, TickPool, TickPoolSnapshot,
    TickRequestId,
};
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
    prefetch: bool,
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
            prefetch: false,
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

    /// Marks the read as speculative prefetch rather than a real demand.
    ///
    /// A provider uses this to keep speculative bytes out of the demand
    /// accounting: an adapter maps a prefetched read onto the lowest priority
    /// band and reserves it from the independent prefetch pool.
    #[must_use]
    pub const fn with_prefetch(mut self, prefetch: bool) -> Self {
        self.prefetch = prefetch;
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

    /// Whether this read is speculative prefetch instead of a real demand.
    #[must_use]
    pub const fn prefetch(self) -> bool {
        self.prefetch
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

    /// Classifies a submission the provider rejected.
    ///
    /// The default is [`StreamingIoDenial::Other`], which is right for a
    /// provider that only fails: a provider backed by a lane share ledger
    /// overrides this so the driver can tell a *share* denial from a *failure*
    /// and keep its own frame budget accounting out of the ledger's counters.
    fn classify_submit_error(&self, _error: &Self::Error) -> StreamingIoDenial {
        StreamingIoDenial::Other
    }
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

/// One dimension of the per-frame work budget.
///
/// A frame budget is expressed in *estimated work units* and never in
/// wall-clock time: a millisecond ceiling cannot be replayed, and the whole
/// tick is specified to be a pure function of its inputs, so a budget that is
/// itself timing-dependent would make the driver non-deterministic. Each
/// dimension is priced in the units the corresponding phase can actually
/// consume, and [`StreamingWorkDimension::Total`] is the weighted sum of the
/// other five.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum StreamingWorkDimension {
    /// Weighted total of every dimension, against
    /// [`StreamingFrameBudget::max_work_units`].
    Total,
    /// One unit per read submitted in phase ②, demand or speculative.
    Io,
    /// One unit per payload byte published by phase ④.
    Bytes,
    /// One unit per cell published by phase ④.
    Cells,
    /// One unit per tree stage instance admitted into the phase ④ transaction.
    Trees,
    /// One physics contact per committed cell and per committed tree.
    Physics,
}

impl StreamingWorkDimension {
    /// Every dimension, in the order the budget checks them.
    pub const ALL: [Self; 6] = [
        Self::Total,
        Self::Io,
        Self::Bytes,
        Self::Cells,
        Self::Trees,
        Self::Physics,
    ];

    /// Index of this dimension in [`Self::ALL`].
    pub const fn index(self) -> usize {
        match self {
            Self::Total => 0,
            Self::Io => 1,
            Self::Bytes => 2,
            Self::Cells => 3,
            Self::Trees => 4,
            Self::Physics => 5,
        }
    }

    /// Stable label, used in deferral reasons and in host-side reporting.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Total => "total",
            Self::Io => "io",
            Self::Bytes => "bytes",
            Self::Cells => "cells",
            Self::Trees => "trees",
            Self::Physics => "physics",
        }
    }
}

/// Payload bytes that weigh one unit of [`StreamingWorkDimension::Total`].
///
/// Decoding is the expensive part of a streamed cell, so a byte contributes to
/// the pooled ceiling at one unit per 64 KiB. The per-dimension
/// [`StreamingFrameBudget::max_decode_bytes`] ceiling stays in bytes, so a host
/// can also cap publication directly.
pub const DECODE_BYTES_PER_UNIT: u64 = 64 * 1024;

/// Estimated work one frame performs, dimension by dimension.
///
/// The units are estimates by construction: only the provider knows how long a
/// decode really takes, so the driver prices work in units it can count exactly
/// (submissions, bytes, cells, tree stages, hook contacts) instead of guessing
/// a duration.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StreamingWorkUnits {
    /// Reads submitted in phase ②.
    pub io_units: u64,
    /// Payload bytes published by phase ④.
    pub decode_bytes: u64,
    /// Cells published by phase ④.
    pub cell_commits: u64,
    /// Tree stage instances admitted into the phase ④ transaction.
    pub tree_units: u64,
    /// Physics hook contacts caused by the phase ④ commit.
    pub physics_touches: u64,
}

impl StreamingWorkUnits {
    /// No work at all.
    pub const ZERO: Self = Self {
        io_units: 0,
        decode_bytes: 0,
        cell_commits: 0,
        tree_units: 0,
        physics_touches: 0,
    };

    /// Builds a work amount from its five dimensions.
    pub const fn new(
        io_units: u64,
        decode_bytes: u64,
        cell_commits: u64,
        tree_units: u64,
        physics_touches: u64,
    ) -> Self {
        Self {
            io_units,
            decode_bytes,
            cell_commits,
            tree_units,
            physics_touches,
        }
    }

    /// Cost of submitting one read.
    pub const fn io_read() -> Self {
        Self {
            io_units: 1,
            ..Self::ZERO
        }
    }

    /// Cost of publishing one cell with `bytes` of payload plus the physics
    /// contact the publication causes.
    pub const fn cell_commit(bytes: u64) -> Self {
        Self {
            decode_bytes: bytes,
            cell_commits: 1,
            physics_touches: 1,
            ..Self::ZERO
        }
    }

    /// Cost of staging one tree plus the physics contact the publication
    /// causes.
    pub const fn tree_stage() -> Self {
        Self {
            tree_units: 1,
            physics_touches: 1,
            ..Self::ZERO
        }
    }

    /// Payload bytes expressed in pooled work units, rounded up.
    ///
    /// Rounding up keeps a single byte from being free, so a frame budget of
    /// zero really admits no publication at all.
    pub const fn decode_units(&self) -> u64 {
        let unit = DECODE_BYTES_PER_UNIT;
        self.decode_bytes.saturating_add(unit - 1) / unit
    }

    /// Weighted total of this amount in [`StreamingWorkDimension::Total`] units.
    pub const fn total_weight(&self) -> u64 {
        self.io_units
            .saturating_add(self.decode_units())
            .saturating_add(self.cell_commits)
            .saturating_add(self.tree_units)
            .saturating_add(self.physics_touches)
    }

    /// Amount of one dimension.
    pub const fn dimension(&self, dimension: StreamingWorkDimension) -> u64 {
        match dimension {
            StreamingWorkDimension::Total => self.total_weight(),
            StreamingWorkDimension::Io => self.io_units,
            StreamingWorkDimension::Bytes => self.decode_bytes,
            StreamingWorkDimension::Cells => self.cell_commits,
            StreamingWorkDimension::Trees => self.tree_units,
            StreamingWorkDimension::Physics => self.physics_touches,
        }
    }

    /// Sum of two amounts without wrapping.
    pub const fn saturating_add(&self, other: Self) -> Self {
        Self {
            io_units: self.io_units.saturating_add(other.io_units),
            decode_bytes: self.decode_bytes.saturating_add(other.decode_bytes),
            cell_commits: self.cell_commits.saturating_add(other.cell_commits),
            tree_units: self.tree_units.saturating_add(other.tree_units),
            physics_touches: self.physics_touches.saturating_add(other.physics_touches),
        }
    }

    /// Difference of two amounts, saturating at zero.
    pub const fn saturating_sub(&self, other: Self) -> Self {
        Self {
            io_units: self.io_units.saturating_sub(other.io_units),
            decode_bytes: self.decode_bytes.saturating_sub(other.decode_bytes),
            cell_commits: self.cell_commits.saturating_sub(other.cell_commits),
            tree_units: self.tree_units.saturating_sub(other.tree_units),
            physics_touches: self.physics_touches.saturating_sub(other.physics_touches),
        }
    }

    /// Whether this amount is exactly [`Self::ZERO`].
    pub const fn is_zero(&self) -> bool {
        self.io_units == 0
            && self.decode_bytes == 0
            && self.cell_commits == 0
            && self.tree_units == 0
            && self.physics_touches == 0
    }
}

/// Deterministic per-frame ceiling on the work one tick may perform.
///
/// Every field is a *work* ceiling, checked before the work happens: the driver
/// never relies on aborting a submission or on rolling a commit back. The
/// [`Self::DEFAULT`] is [`Self::UNBOUNDED`], so a driver that never sets a frame
/// budget behaves exactly like one built before this budget existed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingFrameBudget {
    /// Weighted ceiling over every dimension together.
    pub max_work_units: u64,
    /// Maximum reads submitted in one frame, demand and speculative.
    pub max_io_units: u64,
    /// Maximum payload bytes published in one frame.
    pub max_decode_bytes: u64,
    /// Maximum cells published in one frame.
    pub max_cell_commits: u64,
    /// Maximum tree stage instances admitted in one frame.
    pub max_tree_units: u64,
    /// Maximum physics contacts of one frame.
    pub max_physics_touches: u64,
}

impl StreamingFrameBudget {
    /// No ceiling on any dimension.
    pub const UNBOUNDED: Self = Self {
        max_work_units: u64::MAX,
        max_io_units: u64::MAX,
        max_decode_bytes: u64::MAX,
        max_cell_commits: u64::MAX,
        max_tree_units: u64::MAX,
        max_physics_touches: u64::MAX,
    };

    /// No work at all: every unit is deferred, nothing is dropped.
    pub const ZERO: Self = Self {
        max_work_units: 0,
        max_io_units: 0,
        max_decode_bytes: 0,
        max_cell_commits: 0,
        max_tree_units: 0,
        max_physics_touches: 0,
    };

    /// Builds a budget from its six ceilings.
    pub const fn new(
        max_work_units: u64,
        max_io_units: u64,
        max_decode_bytes: u64,
        max_cell_commits: u64,
        max_tree_units: u64,
        max_physics_touches: u64,
    ) -> Self {
        Self {
            max_work_units,
            max_io_units,
            max_decode_bytes,
            max_cell_commits,
            max_tree_units,
            max_physics_touches,
        }
    }

    /// Ceiling of one dimension.
    ///
    /// [`StreamingWorkDimension::Total`] reports
    /// [`Self::max_work_units`]; every other dimension reports its own field.
    pub const fn limit_of(&self, dimension: StreamingWorkDimension) -> u64 {
        match dimension {
            StreamingWorkDimension::Total => self.max_work_units,
            StreamingWorkDimension::Io => self.max_io_units,
            StreamingWorkDimension::Bytes => self.max_decode_bytes,
            StreamingWorkDimension::Cells => self.max_cell_commits,
            StreamingWorkDimension::Trees => self.max_tree_units,
            StreamingWorkDimension::Physics => self.max_physics_touches,
        }
    }

    /// Whether no dimension is bounded at all.
    pub const fn is_unbounded(&self) -> bool {
        let mut index = 0;
        while index < StreamingWorkDimension::ALL.len() {
            if self.limit_of(StreamingWorkDimension::ALL[index]) != u64::MAX {
                return false;
            }
            index += 1;
        }
        true
    }
}

impl Default for StreamingFrameBudget {
    fn default() -> Self {
        Self::UNBOUNDED
    }
}

/// Budget usage and deterministic degradation of one frame.
///
/// The snapshot is plain data so that two frames can be compared with `==`,
/// which is how the determinism evidence compares whole tick sequences: the
/// deferral counters are part of the frame's *output*, not a debugging aid, so
/// identical inputs must produce identical counters.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StreamingFrameSnapshot {
    /// One-based tick index this record describes.
    pub tick: u64,
    /// Ceilings the frame ran under.
    pub budget: StreamingFrameBudget,
    /// Work the frame actually performed.
    pub used: StreamingWorkUnits,
    /// Demand reads the frame budget deferred to a later frame.
    pub deferred_demand_reads: usize,
    /// Speculative reads the frame budget deferred to a later frame.
    pub deferred_prefetch_reads: usize,
    /// Cells the frame budget deferred to a later frame.
    pub deferred_commit_cells: usize,
    /// Tree stages the frame budget deferred to a later frame.
    pub deferred_commit_trees: usize,
}

impl StreamingFrameSnapshot {
    /// Work used in one dimension.
    pub const fn used_of(&self, dimension: StreamingWorkDimension) -> u64 {
        self.used.dimension(dimension)
    }

    /// Ceiling of one dimension.
    pub const fn limit_of(&self, dimension: StreamingWorkDimension) -> u64 {
        self.budget.limit_of(dimension)
    }

    /// Deferred units attributed to one dimension.
    ///
    /// Bytes and physics have no queue of their own: a byte ceiling is only
    /// ever hit by a cell commit, and a physics ceiling is only ever hit by the
    /// commit that causes the contact, so both report the commit backlog they
    /// are bound to. [`StreamingWorkDimension::Total`] reports every deferred
    /// unit once.
    pub const fn deferred_of(&self, dimension: StreamingWorkDimension) -> u64 {
        let counts = match dimension {
            StreamingWorkDimension::Total => self.deferred(),
            StreamingWorkDimension::Io => self
                .deferred_demand_reads
                .saturating_add(self.deferred_prefetch_reads),
            StreamingWorkDimension::Bytes | StreamingWorkDimension::Cells => {
                self.deferred_commit_cells
            }
            StreamingWorkDimension::Trees => self.deferred_commit_trees,
            StreamingWorkDimension::Physics => self
                .deferred_commit_cells
                .saturating_add(self.deferred_commit_trees),
        };
        counts as u64
    }

    /// Every deferred unit of the frame.
    pub const fn deferred(&self) -> usize {
        self.deferred_demand_reads
            .saturating_add(self.deferred_prefetch_reads)
            .saturating_add(self.deferred_commit_cells)
            .saturating_add(self.deferred_commit_trees)
    }

    /// Usage of one dimension in basis points; `None` for an unbounded or empty
    /// ceiling.
    pub fn saturation(&self, dimension: StreamingWorkDimension) -> Option<u32> {
        let limit = self.limit_of(dimension);
        if limit == u64::MAX {
            return None;
        }
        basis_points(self.used_of(dimension), limit)
    }

    /// Derived per-frame pressure, `0` (idle) to `100` (everything deferred).
    ///
    /// A dimension that deferred anything reports full pressure, because a
    /// deferral is exactly the signal the ladder could not fit the work. A
    /// dimension that fits reports its usage percentage, and an unbounded
    /// dimension is never under pressure. The value is the maximum over every
    /// dimension, so a host can gate its own frame pacing on one number.
    pub fn budget_pressure(&self) -> u8 {
        let mut pressure = 0u32;
        for dimension in StreamingWorkDimension::ALL {
            let limit = self.limit_of(dimension);
            let candidate = if self.deferred_of(dimension) > 0 {
                100
            } else if limit == 0 || limit == u64::MAX {
                0
            } else {
                let used = self.used_of(dimension);
                u32::try_from(used.saturating_mul(100) / limit).unwrap_or(100)
            };
            pressure = pressure.max(candidate.min(100));
        }
        pressure as u8
    }

    /// Whether the frame performed no work and deferred none.
    pub const fn is_idle(&self) -> bool {
        self.used.is_zero() && self.deferred() == 0
    }
}

/// Why one sector was deferred, in machine-checkable form.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamingDeferralCause {
    /// The IO provider rejected the submission, poll, or payload.
    Provider,
    /// The lane share ledger refused the bytes the lane asked for.
    LaneShare,
    /// A completion reported a sector that did not match its request.
    PayloadMismatch,
    /// The per-frame work budget could not fit the unit; the dimension names
    /// the ceiling that blocked it.
    FrameBudget(StreamingWorkDimension),
    /// The shared admission pool had less credit than the request cost.
    ///
    /// A frame budget is a per-dimension ceiling that only ever sees one
    /// domain; this is the *shared* pool a cell read and a cluster load draw
    /// from together, so a cell can be deferred because an HLOD load took the
    /// last unit of the frame.
    SharedPool,
    /// The unified transaction failed; nothing of it was published.
    Commit,
}

/// How the IO provider classifies a rejected submission.
///
/// The driver needs this distinction to keep its own degradation counters and
/// the lane share ledger's counters independent: a lane share denial is not a
/// frame budget deferral, and refunding its frame unit must not look like a
/// leak to either side.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum StreamingIoDenial {
    /// The lane share ledger denied the reservation.
    LaneShare,
    /// Anything else: the provider failed, or the request was malformed.
    #[default]
    Other,
}

impl StreamingIoDenial {
    /// Deferral cause this denial maps to.
    pub const fn deferral_cause(self) -> StreamingDeferralCause {
        match self {
            Self::LaneShare => StreamingDeferralCause::LaneShare,
            Self::Other => StreamingDeferralCause::Provider,
        }
    }
}

/// Sizing and admission rules of the speculative prefetch layer.
///
/// The whole layer is off by [`Self::DEFAULT`], so a driver that never asks for
/// prefetch behaves exactly like one built before this layer existed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingPrefetchConfig {
    /// Whether phase ① derives candidates and phase ② submits them at all.
    pub enabled: bool,
    /// How many sectors ahead of the observer the trend is followed.
    pub depth: u64,
    /// How many observer poses the trend is reduced over; `0` disables it.
    pub trend_window: usize,
    /// Maximum prefetch reads submitted in one tick.
    pub max_submissions_per_tick: usize,
    /// Maximum prefetch reads in flight at once, across ticks.
    pub max_in_flight: usize,
    /// Maximum prefetched sectors queued at once.
    pub max_queued: usize,
    /// Maximum declared prefetch bytes submitted in one tick.
    pub max_bytes_per_tick: u64,
    /// Declared byte cost of one prefetched sector without an explicit range.
    pub bytes_per_sector: u64,
    /// Ticks an unclaimed candidate may wait before it is evicted as waste.
    pub hit_window_ticks: u64,
    /// Ticks after which a candidate is promoted and becomes unpreemptable.
    pub starvation_deadline: u64,
}

impl StreamingPrefetchConfig {
    /// Three sectors deep, two-pose trend, two submissions and four reads in
    /// flight per tick, twelve queued candidates, a 512 KiB tick budget, a
    /// 64 KiB per-sector estimate, a twelve tick hit window and a four tick
    /// starvation deadline. Prefetch is **disabled**; a host enables it with
    /// [`Self::new`].
    pub const DEFAULT: Self = Self {
        enabled: false,
        depth: 3,
        trend_window: 2,
        max_submissions_per_tick: 2,
        max_in_flight: 4,
        max_queued: 12,
        max_bytes_per_tick: 512 * 1024,
        bytes_per_sector: 64 * 1024,
        hit_window_ticks: 12,
        starvation_deadline: 4,
    };

    /// Enables prefetch and sets the four sizing knobs a host always picks.
    #[must_use]
    pub const fn new(
        depth: u64,
        trend_window: usize,
        max_submissions_per_tick: usize,
        max_in_flight: usize,
    ) -> Self {
        Self {
            enabled: true,
            depth,
            trend_window,
            max_submissions_per_tick,
            max_in_flight,
            ..Self::DEFAULT
        }
    }

    /// Sets the per-tick declared prefetch byte budget.
    #[must_use]
    pub const fn with_max_bytes_per_tick(mut self, max_bytes_per_tick: u64) -> Self {
        self.max_bytes_per_tick = max_bytes_per_tick;
        self
    }

    /// Sets the declared byte cost of one prefetched sector.
    #[must_use]
    pub const fn with_bytes_per_sector(mut self, bytes_per_sector: u64) -> Self {
        self.bytes_per_sector = bytes_per_sector;
        self
    }

    /// Sets the maximum number of queued candidates.
    #[must_use]
    pub const fn with_max_queued(mut self, max_queued: usize) -> Self {
        self.max_queued = max_queued;
        self
    }

    /// Sets how long an unclaimed candidate is kept.
    #[must_use]
    pub const fn with_hit_window(mut self, hit_window_ticks: u64) -> Self {
        self.hit_window_ticks = hit_window_ticks;
        self
    }

    /// Sets when a candidate stops being preemptable.
    #[must_use]
    pub const fn with_starvation_deadline(mut self, starvation_deadline: u64) -> Self {
        self.starvation_deadline = starvation_deadline;
        self
    }

    /// Hit window actually used, floored by the starvation deadline.
    ///
    /// The floor is what keeps the published service bound honest: a candidate
    /// that is promoted at `starvation_deadline` is never evicted before it had
    /// its unpreemptable turn, whatever window the caller configured.
    #[must_use]
    pub const fn effective_hit_window(&self) -> u64 {
        if self.hit_window_ticks > self.starvation_deadline {
            self.hit_window_ticks
        } else {
            self.starvation_deadline
        }
    }

    /// Ticks within which a queued candidate is either served or evicted.
    ///
    /// `starvation_deadline + ceil(max_queued / max_submissions_per_tick)`; the
    /// per-tick cap is floored at one so the ceiling is always finite.
    #[must_use]
    pub const fn service_bound_ticks(&self) -> u64 {
        let per_tick = if self.max_submissions_per_tick == 0 {
            1
        } else {
            self.max_submissions_per_tick as u64
        };
        let queued = self.max_queued as u64;
        let bursts = if queued.is_multiple_of(per_tick) {
            queued / per_tick
        } else {
            queued / per_tick + 1
        };
        self.starvation_deadline.saturating_add(bursts)
    }
}

impl Default for StreamingPrefetchConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Cumulative counters and gauges of the speculative prefetch layer.
///
/// Every field is a plain number so that two ticks compare with `==`, which is
/// how the determinism test compares whole tick sequences.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StreamingPrefetchSnapshot {
    /// Whether the layer was enabled for the tick that produced this snapshot.
    pub enabled: bool,
    /// Prefetch reads submitted since the driver was created.
    pub issued: u64,
    /// Prefetched sectors a real demand adopted.
    pub hits: u64,
    /// Hits whose read was still in flight when the demand adopted it.
    pub adopted_in_flight: u64,
    /// Hits whose payload was already backfilled when the demand adopted it.
    pub adopted_ready: u64,
    /// Candidates evicted unclaimed after the hit window.
    pub wasted: u64,
    /// In-flight prefetch reads cancelled to yield to a real demand.
    pub preempted: u64,
    /// Candidates dropped because the provider rejected the read.
    pub failed: u64,
    /// Candidates not queued because the queue was already full.
    pub skipped: u64,
    /// Declared bytes of every submitted prefetch read.
    pub bytes_issued: u64,
    /// Declared bytes of every evicted candidate.
    pub bytes_wasted: u64,
    /// Candidates waiting for a submission slot.
    pub pending: usize,
    /// Prefetch reads in flight.
    pub in_flight: usize,
    /// Prefetched payloads waiting to be claimed by a demand.
    pub ready: usize,
    /// Prefetch submissions of the tick that produced this snapshot.
    pub submissions_this_tick: u64,
    /// Declared prefetch bytes of the tick that produced this snapshot.
    pub bytes_this_tick: u64,
    /// Per-tick submission share in force.
    pub max_submissions_per_tick: usize,
    /// In-flight share in force.
    pub max_in_flight: usize,
    /// Per-tick byte share in force.
    pub max_bytes_per_tick: u64,
}

impl StreamingPrefetchSnapshot {
    /// Shares of `issued` that were adopted by a real demand, in basis points.
    ///
    /// `None` means nothing was prefetched yet, which is different from a zero
    /// hit rate.
    #[must_use]
    pub fn hit_rate_basis_points(&self) -> Option<u32> {
        basis_points(self.hits, self.issued)
    }

    /// Shares of `issued` that were evicted unclaimed, in basis points.
    #[must_use]
    pub fn waste_rate_basis_points(&self) -> Option<u32> {
        basis_points(self.wasted, self.issued)
    }

    /// Whether any prefetch read is still owned by the layer.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.pending == 0 && self.in_flight == 0 && self.ready == 0
    }
}

/// `part / whole` in basis points, saturating instead of wrapping.
fn basis_points(part: u64, whole: u64) -> Option<u32> {
    if whole == 0 {
        return None;
    }
    let scaled = u64::from(u32::MAX).min(part.saturating_mul(10_000) / whole);
    Some(scaled as u32)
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
    /// Deterministic per-frame work budget.
    pub frame: StreamingFrameBudget,
    /// Shared per-frame admission pool both request domains draw from.
    pub admission: TickAdmissionBudget,
    /// Speculative prefetch rules.
    pub prefetch: StreamingPrefetchConfig,
}

impl StreamingTickConfig {
    /// Builds a config from its three parts, with an unbounded frame budget.
    pub const fn new(
        observer: ObserverPose,
        rules: StreamingDemandRules,
        budget: StreamingTickBudget,
    ) -> Self {
        Self {
            observer,
            rules,
            budget,
            frame: StreamingFrameBudget::UNBOUNDED,
            admission: TickAdmissionBudget::UNBOUNDED,
            prefetch: StreamingPrefetchConfig::DEFAULT,
        }
    }

    /// Replaces the per-frame work budget.
    #[must_use]
    pub const fn with_frame(mut self, frame: StreamingFrameBudget) -> Self {
        self.frame = frame;
        self
    }

    /// Replaces the prefetch rules.
    #[must_use]
    pub const fn with_prefetch(mut self, prefetch: StreamingPrefetchConfig) -> Self {
        self.prefetch = prefetch;
        self
    }

    /// Replaces the shared admission pool.
    ///
    /// The pool is the only ceiling that spans both request domains: a
    /// [`TickAdmissionBudget::UNBOUNDED`] pool (the default) makes a driver
    /// behave exactly as if HLOD were not wired in at all.
    #[must_use]
    pub const fn with_admission(mut self, admission: TickAdmissionBudget) -> Self {
        self.admission = admission;
        self
    }
}

impl Default for StreamingTickConfig {
    fn default() -> Self {
        Self {
            observer: ObserverPose::new(SectorId::new(0, 0, 0, 0)),
            rules: StreamingDemandRules::DEFAULT,
            budget: StreamingTickBudget::DEFAULT,
            frame: StreamingFrameBudget::UNBOUNDED,
            admission: TickAdmissionBudget::UNBOUNDED,
            prefetch: StreamingPrefetchConfig::DEFAULT,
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
    /// Machine-checkable cause of the deferral.
    pub cause: StreamingDeferralCause,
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
    /// Prefetch candidates queued in phase ①, ascending.
    pub prefetch_candidates: Vec<SectorId>,
    /// Prefetch reads submitted in phase ②, in submission order.
    pub prefetch_submitted: Vec<SectorId>,
    /// Prefetch payloads backfilled in phase ③, ascending.
    pub prefetch_completed: Vec<SectorId>,
    /// Prefetched sectors a real demand adopted in phase ①, ascending.
    pub prefetch_hits: Vec<SectorId>,
    /// Prefetched sectors evicted unclaimed in phase ①, ascending.
    pub prefetch_wasted: Vec<SectorId>,
    /// In-flight prefetch reads cancelled to yield to a demand, in cancel order.
    pub prefetch_preempted: Vec<SectorId>,
    /// Candidates waiting for a submission slot when phase ③ ended.
    pub prefetch_pending: usize,
    /// Prefetch reads in flight when phase ③ ended.
    pub prefetch_in_flight: usize,
    /// Prefetched payloads waiting to be claimed when phase ③ ended.
    pub prefetch_ready: usize,
    /// Cumulative prefetch counters plus the share usage of this tick.
    pub prefetch: StreamingPrefetchSnapshot,
    /// Frame budget usage and deterministic degradation of this tick.
    pub frame: StreamingFrameSnapshot,
    /// Submissions the IO provider refused because the lane share ledger denied
    /// them.
    ///
    /// Counted apart from [`StreamingFrameSnapshot::deferred_demand_reads`]:
    /// the ledger and the frame budget explain different ceilings, and a host
    /// that tunes one must be able to see the other's refusals.
    pub lane_share_denied: usize,
    /// Unified admission decision list of this tick, in priority order.
    ///
    /// Both request domains appear here: a cell read and an HLOD cluster load
    /// are ranked by the same key, and the entry order *is* the order the pool
    /// considered them in. A deferred entry carries the cause that explains it.
    pub admission: Vec<TickAdmissionRecord>,
    /// How many requests of each class the shared pool deferred this tick.
    pub admission_deferrals: TickDeferralTotals,
    /// Shared admission pool usage and outcome of this tick.
    pub pool: TickPoolSnapshot,
    /// HLOD half of this tick: plan, switches, queue and deferrals.
    pub hlod: HlodTickStats,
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

/// Driver-local queue entry of one speculative prefetch candidate.
#[derive(Debug)]
struct PrefetchEntry {
    /// Distance to the observer when the candidate was derived.
    distance: u64,
    /// Tick the candidate was derived in; only used for the hit window.
    issued_tick: u64,
    /// Ticks the candidate has been queued.
    age_ticks: u64,
    /// Times an in-flight read of this candidate was cancelled for a demand.
    preemptions: u32,
    /// Whether the candidate reached its own starvation deadline.
    promoted: bool,
    /// Queue state.
    state: StreamingSectorState,
    /// Token of the in-flight read, if any.
    token: Option<u64>,
    /// Handle of the backfilled payload, if any.
    handle: Option<StreamingCellHandle>,
    /// Declared byte cost of the read.
    bytes: u64,
    /// Consecutive failures recorded for this candidate.
    failures: u32,
    /// First tick the candidate is eligible again.
    retry_at: u64,
}

impl PrefetchEntry {
    fn new(distance: u64, bytes: u64, tick: u64) -> Self {
        Self {
            distance,
            issued_tick: tick,
            age_ticks: 0,
            preemptions: 0,
            promoted: false,
            state: StreamingSectorState::Pending,
            token: None,
            handle: None,
            bytes,
            failures: 0,
            retry_at: tick,
        }
    }

    /// Scheduler key: promoted candidates first, then the oldest, then the
    /// nearest, then the sector identity as the final tie break.
    ///
    /// Nearest-first inside the prefetch quota is deliberate: a nearer candidate
    /// is the one the observer is about to demand, so the same quota buys more
    /// real hits.
    fn sort_key(&self, sector: SectorId) -> (Reverse<bool>, Reverse<u64>, u64, SectorId) {
        (
            Reverse(self.promoted),
            Reverse(self.age_ticks),
            self.distance,
            sector,
        )
    }
}

/// Cumulative counters of the prefetch layer, kept on the driver.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PrefetchTotals {
    issued: u64,
    hits: u64,
    adopted_in_flight: u64,
    adopted_ready: u64,
    wasted: u64,
    preempted: u64,
    failed: u64,
    skipped: u64,
    bytes_issued: u64,
    bytes_wasted: u64,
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
    prefetch: BTreeMap<SectorId, PrefetchEntry>,
    prefetch_totals: PrefetchTotals,
    prefetch_tick_submissions: u64,
    prefetch_tick_bytes: u64,
    trend: Vec<SectorId>,
    read_ranges: BTreeMap<SectorId, ByteRange>,
    tick: u64,
    frame: FrameLedger,
    pool: TickPool,
    hlod: HlodTickSection,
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
            prefetch: BTreeMap::new(),
            prefetch_totals: PrefetchTotals::default(),
            prefetch_tick_submissions: 0,
            prefetch_tick_bytes: 0,
            trend: Vec::new(),
            read_ranges: BTreeMap::new(),
            tick: 0,
            frame: FrameLedger::new(config.frame),
            pool: TickPool::new(config.admission),
            hlod: HlodTickSection::new(HlodTickConfig::DISABLED),
        }
    }

    /// Attaches the persistence log phase ④ replays, if the host has one.
    pub fn with_log(mut self, log: Option<&'state AppendOnlyLog>) -> Self {
        self.log = log;
        self
    }

    /// Enables the HLOD half of the tick.
    ///
    /// Without this call the driver only streams cell sectors, which is
    /// exactly what [`Self::tick`] did before HLOD existed: the section starts
    /// disabled and [`HlodTickInput::EMPTY`] is its input.
    #[must_use]
    pub fn with_hlod(mut self, config: HlodTickConfig) -> Self {
        self.hlod = HlodTickSection::new(config);
        self
    }

    /// Returns the HLOD half's published ledger and queue.
    pub fn hlod(&self) -> &HlodTickSection {
        &self.hlod
    }

    /// Mutable HLOD access, for seeding and completion reports between ticks.
    pub fn hlod_mut(&mut self) -> &mut HlodTickSection {
        &mut self.hlod
    }

    /// Returns the cumulative HLOD totals, which only advanced on published
    /// frames.
    pub fn hlod_totals(&self) -> HlodTickTotals {
        self.hlod.totals()
    }

    /// Returns the published HLOD display level of `cluster_id`.
    pub fn hlod_display_level(&self, cluster_id: u64) -> Option<u32> {
        self.hlod.display_level(cluster_id)
    }

    /// Returns the published HLOD load queue, in stable `(cluster, level)`
    /// order.
    pub fn hlod_queue(&self) -> Vec<HlodLoadEntry> {
        self.hlod.queue()
    }

    /// Returns the shared admission pool of the last tick.
    pub const fn pool(&self) -> TickPool {
        self.pool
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

    /// Prefetch rules currently in force.
    pub fn prefetch_config(&self) -> StreamingPrefetchConfig {
        self.config.prefetch
    }

    /// Replaces the config; takes effect on the next tick.
    pub fn set_config(&mut self, config: StreamingTickConfig) {
        self.config = config;
        if !self.config.prefetch.enabled {
            // A disabled layer owns neither a read nor a queue entry, so
            // switching it off must not leak a provider slot.
            self.clear_prefetch();
        }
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

    /// Queued prefetch candidates, ascending.
    pub fn prefetch_sectors(&self) -> Vec<SectorId> {
        self.prefetch.keys().copied().collect()
    }

    /// Number of queued prefetch candidates.
    pub fn prefetch_count(&self) -> usize {
        self.prefetch.len()
    }

    /// Cumulative prefetch counters plus the current queue gauges.
    pub fn prefetch_snapshot(&self) -> StreamingPrefetchSnapshot {
        let totals = self.prefetch_totals;
        let mut pending = 0usize;
        let mut in_flight = 0usize;
        let mut ready = 0usize;
        for entry in self.prefetch.values() {
            match entry.state {
                StreamingSectorState::Pending => pending = pending.saturating_add(1),
                StreamingSectorState::InFlight => in_flight = in_flight.saturating_add(1),
                StreamingSectorState::Ready => ready = ready.saturating_add(1),
            }
        }
        let config = self.config.prefetch;
        StreamingPrefetchSnapshot {
            enabled: config.enabled,
            issued: totals.issued,
            hits: totals.hits,
            adopted_in_flight: totals.adopted_in_flight,
            adopted_ready: totals.adopted_ready,
            wasted: totals.wasted,
            preempted: totals.preempted,
            failed: totals.failed,
            skipped: totals.skipped,
            bytes_issued: totals.bytes_issued,
            bytes_wasted: totals.bytes_wasted,
            pending,
            in_flight,
            ready,
            submissions_this_tick: self.prefetch_tick_submissions,
            bytes_this_tick: self.prefetch_tick_bytes,
            max_submissions_per_tick: config.max_submissions_per_tick,
            max_in_flight: config.max_in_flight,
            max_bytes_per_tick: config.max_bytes_per_tick,
        }
    }

    /// Drops the whole prefetch queue, cancelling reads and releasing payloads.
    ///
    /// An explicit drop is a policy change, not a misprediction, so it is not
    /// booked as waste.
    pub fn clear_prefetch(&mut self) {
        let entries: Vec<PrefetchEntry> =
            core::mem::take(&mut self.prefetch).into_values().collect();
        for entry in entries {
            if let Some(token) = entry.token {
                self.io.cancel(token);
            }
            if let Some(handle) = entry.handle {
                self.io.release(handle);
            }
        }
        self.trend.clear();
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
    ///
    /// This is [`Self::tick_with_hlod`] with no cluster input: a driver that
    /// never calls that method streams exactly the cell sectors it always did.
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
        self.tick_with_hlod(demanded, candidates, HlodTickInput::EMPTY, limits, hook)
    }

    /// Runs one fixed five-phase tick over both request domains.
    ///
    /// No phase is added. HLOD rides the five that exist, because the phase
    /// order is the published contract of this driver and every phase already
    /// has exactly the responsibility the cluster path needs:
    ///
    /// * **① Demand** — the selector plans on a *draft* clone of the published
    ///   ledger, so nothing it decides is visible yet.
    /// * **② IO admission** — cell reads and cluster loads are merged into one
    ///   priority order and admitted from one shared pool.
    /// * **③ Completion** — the published (previous) ledger is counted, which
    ///   is the state the renderer is actually displaying this frame.
    /// * **④ Unified commit** — the cell/tree transaction runs first; only if
    ///   it returned `Ok` does the HLOD draft reach the published ledger, so a
    ///   failed transaction cannot advance a displayed level.
    /// * **⑤ Physics** — unchanged; it observes the already published frame.
    pub fn tick_with_hlod<H>(
        &mut self,
        demanded: &[SectorId],
        candidates: &[SceneTreeKey],
        hlod: HlodTickInput<'_>,
        limits: NestedSpawnLimits,
        hook: &mut H,
    ) -> StreamingTickResult<P::Error, H::Error>
    where
        H: StreamingPhysicsHook,
    {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        // The ledger is per frame: a budget is a ceiling on *this* tick, so it
        // starts empty and never carries usage across frames.
        self.frame = FrameLedger::new(self.config.frame);
        self.pool = TickPool::new(self.config.admission);
        let mut stats = StreamingTickStats {
            tick,
            ..StreamingTickStats::default()
        };

        self.track_trend();
        self.derive_demands(demanded, tick, &mut stats);
        self.derive_prefetch(tick, &mut stats);
        self.yield_prefetch_to_demands(tick, &mut stats);
        // Derived, not published: the draft only becomes visible in phase ④.
        let mut draft = self.hlod.draft(tick, hlod);
        stats.hlod = HlodTickStats {
            tracked_clusters: draft.present.len(),
            switches: draft.switches,
            loads_requested: draft
                .plan
                .as_ref()
                .map_or(0, |plan| plan.requests.len() as u32)
                .saturating_sub(draft.releases),
            releases: draft.releases,
            plan_digest: draft.plan.as_ref().map(HlodStreamingPlan::digest),
            work_used: draft.plan.as_ref().map_or(0, |plan| plan.work_used),
            plan_error: draft.error,
            stale_completions: draft.stale_completions,
            completed: draft.applied_completions,
            queued: draft.queue.len(),
            ..HlodTickStats::default()
        };
        stats.phases.push(StreamingTickPhase::Demand);

        // Planning runs between phase ① and phase ② and is not a phase: the
        // canonical order stays five phases long. It reserves the commit rung
        // before any read can spend the same units.
        let plan = self.plan_frame(tick, candidates, &mut stats);

        // Unified admission happens before the first submission, which is what
        // makes a strict overflow fail closed with nothing submitted.
        let Ok(admission) = self.admit_unified(tick, &draft, &mut stats) else {
            stats.phases.push(StreamingTickPhase::IoAdmission);
            stats.frame = self.frame.snapshot(tick);
            stats.pool = self.pool.snapshot(tick);
            let report = StreamingTickReport {
                stats,
                committed: None,
                commit_error: None,
                physics_error: None,
            };
            return Err(StreamingTickFailure {
                phase: StreamingTickPhase::IoAdmission,
                report: Box::new(report),
            });
        };
        self.admit_io(tick, &admission.sectors, &mut stats);
        self.admit_prefetch(tick, &mut stats);
        self.hand_off_hlod(&mut draft, &admission, &mut stats);
        stats.phases.push(StreamingTickPhase::IoAdmission);

        self.backfill(tick, &mut stats);
        self.count_queues(&mut stats);
        self.count_hlod(hlod, &mut stats);
        stats.phases.push(StreamingTickPhase::Completion);

        let mut report = StreamingTickReport {
            stats,
            committed: None,
            commit_error: None,
            physics_error: None,
        };
        let outcome = self.commit(tick, plan, limits, &mut report.stats);
        if outcome.is_ok() {
            self.publish_hlod(draft, &admission, &mut report.stats);
        } else {
            // Nothing was published, so the HLOD draft is discarded and its
            // switch reservation returns to the frame pool.
            self.release_hlod_switch(&admission, &mut report.stats);
        }
        // Snapshot after the commit so `used` reflects the work that was really
        // published, refunds included; the failing path gets the same snapshot.
        report.stats.frame = self.frame.snapshot(tick);
        report.stats.pool = self.pool.snapshot(tick);
        match outcome {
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

    /// Reserves this frame's commit rung, between phase ① and phase ②.
    ///
    /// The degradation ladder is fixed, and this is where it is applied:
    ///
    /// 1. cells already ready to commit (phase ④ work),
    /// 2. the tree stages and the physics contacts that commit causes,
    /// 3. demand reads (phase ② work),
    /// 4. speculative prefetch (phase ② work, lowest rung).
    ///
    /// Rungs 3 and 4 are charged later, while they run, so planning only has to
    /// claim rungs 1 and 2 first. That is exactly what keeps a commit from
    /// losing its units to a speculative read in the same frame: the commit
    /// reserves before any submission, and a read that does not fit is deferred
    /// instead of starving the commit.
    ///
    /// Nothing is dropped. A blocked unit is counted as deferred, stays queued,
    /// and is eligible again next frame; an item that is larger than its whole
    /// dimension ceiling stalls that dimension (its deferral counter and
    /// [`StreamingFrameSnapshot::budget_pressure`] report it) rather than being
    /// silently skipped forever.
    fn plan_frame(
        &mut self,
        tick: u64,
        candidates: &[SceneTreeKey],
        stats: &mut StreamingTickStats,
    ) -> FramePlan {
        let mut cells = Vec::new();
        for sector in self.eligible(StreamingSectorState::Ready, tick) {
            let bytes = match self.demands.get(&sector).and_then(|entry| entry.handle) {
                Some(handle) => match self.io.payload(handle) {
                    Ok(payload) if payload.sector == sector => payload.len() as u64,
                    // The payload cannot be measured right now. Charge only the
                    // countable part: phase ④ re-reads it and defers the sector
                    // with the real reason, refunding this reservation.
                    _ => 0,
                },
                None => 0,
            };
            match self
                .frame
                .try_charge(StreamingWorkUnits::cell_commit(bytes))
            {
                Ok(()) => cells.push((sector, bytes)),
                Err(dimension) => self.defer_commit_cell(sector, tick, dimension, stats),
            }
        }

        let mut ordered = candidates.to_vec();
        ordered.sort_unstable();
        ordered.truncate(self.config.budget.max_tree_commits);
        let mut trees = Vec::new();
        for tree in ordered {
            match self.frame.try_charge(StreamingWorkUnits::tree_stage()) {
                Ok(()) => trees.push(tree),
                Err(_dimension) => {
                    // A tree key has no sector of its own, so the batch counter
                    // is the only place the deferral can be recorded; the key is
                    // supplied again next frame by the host.
                    self.frame.deferred_commit_trees =
                        self.frame.deferred_commit_trees.saturating_add(1);
                }
            }
        }
        FramePlan { cells, trees }
    }

    /// Records a demand read the frame budget could not fit.
    fn defer_demand_read(
        &mut self,
        sector: SectorId,
        tick: u64,
        dimension: StreamingWorkDimension,
        stats: &mut StreamingTickStats,
    ) {
        self.frame.deferred_demand_reads = self.frame.deferred_demand_reads.saturating_add(1);
        // A budget deferral is not a failure: the sector keeps its state and its
        // failure counter, and is simply eligible again next frame.
        let retry_at = tick.saturating_add(1);
        if let Some(entry) = self.demands.get_mut(&sector) {
            entry.retry_at = retry_at;
        }
        stats.deferrals.push(StreamingSectorDeferral {
            sector,
            phase: StreamingTickPhase::IoAdmission,
            cause: StreamingDeferralCause::FrameBudget(dimension),
            reason: format!(
                "frame budget deferred this read: {} limit reached",
                dimension.label()
            ),
            retry_at,
        });
    }

    /// Records a cell commit the frame budget could not fit.
    fn defer_commit_cell(
        &mut self,
        sector: SectorId,
        tick: u64,
        dimension: StreamingWorkDimension,
        stats: &mut StreamingTickStats,
    ) {
        self.frame.deferred_commit_cells = self.frame.deferred_commit_cells.saturating_add(1);
        let retry_at = tick.saturating_add(1);
        if let Some(entry) = self.demands.get_mut(&sector) {
            entry.retry_at = retry_at;
        }
        stats.deferrals.push(StreamingSectorDeferral {
            sector,
            phase: StreamingTickPhase::Commit,
            cause: StreamingDeferralCause::FrameBudget(dimension),
            reason: format!(
                "frame budget deferred this cell: {} limit reached",
                dimension.label()
            ),
            retry_at,
        });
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

        // A prefetched sector that a real demand now asks for is transferred
        // instead of re-read: the queue entry, its token or its payload move
        // over, so an in-flight prefetch becomes a demand read without a second
        // submission and a backfilled prefetch can even commit in this tick.
        let hits: Vec<SectorId> = unique
            .iter()
            .copied()
            .filter(|sector| self.prefetch.contains_key(sector))
            .collect();
        for sector in hits {
            let Some(entry) = self.prefetch.remove(&sector) else {
                continue;
            };
            let distance = observer.distance(sector);
            let lane = rules.lane_for(distance);
            self.prefetch_totals.hits = self.prefetch_totals.hits.saturating_add(1);
            if entry.token.is_some() {
                self.prefetch_totals.adopted_in_flight =
                    self.prefetch_totals.adopted_in_flight.saturating_add(1);
            }
            if entry.handle.is_some() {
                self.prefetch_totals.adopted_ready =
                    self.prefetch_totals.adopted_ready.saturating_add(1);
            }
            stats.prefetch_hits.push(sector);
            let mut demand = DemandEntry::new(&rules, lane, distance, tick);
            demand.state = entry.state;
            demand.token = entry.token;
            demand.handle = entry.handle;
            demand.failures = entry.failures;
            demand.age_ticks = entry.age_ticks;
            demand.priority_score = rules.priority_score(lane, demand.age_ticks);
            demand.promoted = false;
            self.demands.insert(sector, demand);
        }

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

    /// Phase ②, first half: one admission pass over both request domains.
    ///
    /// Cell reads and cluster loads are put in one order — promoted first,
    /// then priority (`HlodUrgency::priority` for loads, lane rank for reads),
    /// then deadline, then identity, where a sector identity sorts before a
    /// cluster identity because a cell read that is already in the IO pipeline
    /// costs a cancel round trip to drop — and then offered the same credit
    /// from one pool. The pool is what makes the two budgets one budget: a load
    /// that takes the last unit is visible in the report of the read it
    /// deferred, and vice versa.
    ///
    /// Under [`TickAdmission::Strict`] the first refusal fails the frame: the
    /// reservation set is rolled back before this returns, so the caller can
    /// return a failure with nothing submitted and nothing retained.
    fn admit_unified(
        &mut self,
        tick: u64,
        draft: &HlodDraft,
        stats: &mut StreamingTickStats,
    ) -> Result<AdmissionOutcome, ()> {
        let budget = self.config.admission;
        let mut offers = Vec::new();
        for sector in self.eligible(StreamingSectorState::Pending, tick) {
            let Some(entry) = self.demands.get(&sector) else {
                continue;
            };
            offers.push(Offer {
                id: TickRequestId::Sector(sector),
                priority: entry.lane.rank() as u8,
                promoted: entry.promoted,
                deadline_tick: entry.retry_at,
                units: budget.sector_read_units,
            });
        }
        let (mut cluster_offers, mut settled) = self.hlod.offers(draft, tick);

        // A displayed-level switch is the frame's publication act, so its credit
        // is taken before any load competes: the cluster keeps its level instead
        // of half-loading the next one. Losing that credit drops the whole plan
        // and is reported against every load it would have requested.
        let mut switch_credit = self.hlod_switch_credit(draft);
        if switch_credit > 0 {
            match self.pool.try_reserve(switch_credit) {
                Ok(()) => {}
                Err(cause) => {
                    switch_credit = 0;
                    for offer in cluster_offers.drain(..) {
                        settled.push((offer, cause));
                    }
                }
            }
        }
        offers.append(&mut cluster_offers);
        offers.sort_unstable_by_key(|offer| offer.sort_key());

        let mut outcome = AdmissionOutcome {
            sectors: Vec::new(),
            clusters: Vec::new(),
            switch_credit,
        };
        let mut records = Vec::with_capacity(offers.len());
        let mut refused = false;
        for offer in &offers {
            match self.pool.try_reserve(offer.units) {
                Ok(()) => {
                    match offer.id {
                        TickRequestId::Sector(sector) => outcome.sectors.push(sector),
                        TickRequestId::Cluster { .. } => outcome.clusters.push(offer.id),
                    }
                    records.push(offer.record(TickAdmissionDecision::Admitted));
                }
                Err(cause) => {
                    refused = true;
                    stats.admission_deferrals.record(cause);
                    records.push(offer.record(TickAdmissionDecision::Deferred(cause)));
                    if let TickRequestId::Sector(sector) = offer.id {
                        self.defer_pool_sector(sector, tick, stats);
                    }
                    if matches!(budget.admission, TickAdmission::Strict) {
                        // Fail closed. The rollback is what makes the refusal
                        // inert: the pool returns to zero retained and zero
                        // spent, and no request below was ever offered credit.
                        self.pool.rollback();
                        outcome.switch_credit = 0;
                        break;
                    }
                }
            }
        }
        for (offer, cause) in settled {
            stats.admission_deferrals.record(cause);
            records.push(offer.record(TickAdmissionDecision::Deferred(cause)));
        }
        stats.admission = records;
        stats.hlod.deferred = stats.admission_deferrals;
        if refused && matches!(budget.admission, TickAdmission::Strict) {
            return Err(());
        }
        Ok(outcome)
    }

    /// Defers a pending sector because the shared pool refused its read.
    ///
    /// The read is not counted as a failure: the sector was fit to submit and
    /// only lost the credit to a higher-priority request, so it retries on the
    /// next tick without paying an exponential backoff it did not earn.
    fn defer_pool_sector(&mut self, sector: SectorId, tick: u64, stats: &mut StreamingTickStats) {
        let retry_at = tick.saturating_add(1);
        if let Some(entry) = self.demands.get_mut(&sector) {
            entry.state = StreamingSectorState::Pending;
            entry.retry_at = retry_at;
        }
        stats.deferrals.push(StreamingSectorDeferral {
            sector,
            phase: StreamingTickPhase::IoAdmission,
            cause: StreamingDeferralCause::SharedPool,
            reason: String::from("shared admission pool exhausted"),
            retry_at,
        });
    }

    /// Units the displayed-level switches of `draft` reserve from the pool.
    fn hlod_switch_credit(&self, draft: &HlodDraft) -> u64 {
        (draft.switches as u64).saturating_mul(self.config.admission.switch_units)
    }

    /// Phase ②, second half: hands the admitted cluster loads to the queue.
    ///
    /// The hand-off is the cluster twin of `io.submit`: it happens in phase ②
    /// and is not undone by a phase ④ failure, because a load the host started
    /// is an IO fact, exactly like a read it already served. The draft's queue
    /// carries the in-flight mark into the ledger, so the next frame reports the
    /// load as settled instead of offering it again.
    fn hand_off_hlod(
        &mut self,
        draft: &mut HlodDraft,
        outcome: &AdmissionOutcome,
        stats: &mut StreamingTickStats,
    ) {
        stats.hlod.loads_admitted = outcome.clusters.len() as u32;
        if outcome.clusters.is_empty() {
            return;
        }
        self.hlod.mark_admitted(draft, &outcome.clusters);
    }

    /// Phase ③: counts the *published* HLOD ledger, which is what the renderer
    /// is displaying during this frame.
    fn count_hlod(&mut self, input: HlodTickInput<'_>, stats: &mut StreamingTickStats) {
        let (tracked, displayed, ready, gapped) = self.hlod.count(input);
        stats.hlod.tracked_clusters = tracked;
        stats.hlod.displayed_clusters = displayed;
        stats.hlod.ready_levels = ready;
        stats.hlod.gap_frames = u32::from(gapped);
        let queued = self.hlod.queue();
        let pending = queued
            .iter()
            .filter(|entry| entry.state == HlodLoadState::Pending)
            .count();
        stats.hlod.queued = pending;
        stats.hlod.in_flight = queued.len().saturating_sub(pending);
    }

    /// Phase ④: adopts the draft, its switch charge and its counters.
    ///
    /// Called only after the unified cell/tree transaction returned `Ok`, so
    /// the displayed-level advance is published in the same phase as the cells
    /// it crossfades with — one frame, one publication point.
    fn publish_hlod(
        &mut self,
        draft: HlodDraft,
        outcome: &AdmissionOutcome,
        stats: &mut StreamingTickStats,
    ) {
        if outcome.switch_credit > 0 {
            self.pool.consume();
        }
        let completed = stats.hlod.completed;
        self.hlod.note_completed(completed);
        self.hlod.note_admitted(outcome.clusters.len() as u64);
        self.hlod.note_deferred(stats.admission_deferrals);
        self.hlod.note_gap(stats.hlod.gap_frames > 0);
        stats.hlod.plan_adopted = true;
        self.hlod.publish(draft);
    }

    /// Returns the switch charge of a discarded plan to the frame pool.
    ///
    /// A failed phase ④ published nothing, so the reservation that bought the
    /// displayed-level advance is refunded: the ledger, the queue, the totals
    /// and the pool all end the frame exactly as they began it.
    fn release_hlod_switch(&mut self, outcome: &AdmissionOutcome, stats: &mut StreamingTickStats) {
        stats.hlod.plan_adopted = false;
        if outcome.switch_credit > 0 {
            self.pool.release(outcome.switch_credit);
        }
    }

    /// Phase ②: submit at most one budget of reads in scheduler order.
    ///
    /// Only sectors `admitted` cleared are submitted; the rest were deferred by
    /// the shared pool and already have their explanation in the report.
    fn admit_io(&mut self, tick: u64, admitted: &[SectorId], stats: &mut StreamingTickStats) {
        let units = self.config.admission.sector_read_units;
        for sector in admitted.iter().copied() {
            let charge = StreamingWorkUnits::io_read();
            if let Err(dimension) = self.frame.try_charge(charge) {
                self.defer_demand_read(sector, tick, dimension, stats);
                // The read will not happen, so its pool credit goes back.
                self.pool.release(units);
                continue;
            }
            let request = self.cell_request(sector);
            match self.io.submit(request) {
                Ok(token) => {
                    if let Some(entry) = self.demands.get_mut(&sector) {
                        entry.state = StreamingSectorState::InFlight;
                        entry.token = Some(token);
                        entry.failures = 0;
                    }
                    stats.submitted.push(sector);
                    self.pool.consume();
                }
                Err(error) => {
                    // Nothing was submitted, so the unit goes back to the frame
                    // budget: a refused read must not consume the ceiling that
                    // a later read could have used.
                    self.frame.release(charge);
                    self.pool.release(units);
                    let denial = self.io.classify_submit_error(&error);
                    if matches!(denial, StreamingIoDenial::LaneShare) {
                        stats.lane_share_denied = stats.lane_share_denied.saturating_add(1);
                    }
                    let reason = format!("{error:?}");
                    self.defer_pending(
                        sector,
                        tick,
                        StreamingTickPhase::IoAdmission,
                        denial.deferral_cause(),
                        reason,
                        stats,
                    );
                }
            }
        }
    }

    /// Records the observer pose of this tick in the bounded trend history.
    fn track_trend(&mut self) {
        let window = self.config.prefetch.trend_window;
        if window == 0 {
            self.trend.clear();
            return;
        }
        self.trend.push(self.config.observer.sector);
        while self.trend.len() > window {
            self.trend.remove(0);
        }
    }

    /// Signed observer movement over the trend window, one sign per axis.
    ///
    /// A motionless window yields `(0, 0, 0)`, and such a trend produces no
    /// candidate at all: the layer never guesses without evidence.
    fn trend_vector(&self) -> (i64, i64, i64) {
        let (Some(first), Some(last)) = (self.trend.first(), self.trend.last()) else {
            return (0, 0, 0);
        };
        (
            axis_sign(last.x.saturating_sub(first.x)),
            axis_sign(last.y.saturating_sub(first.y)),
            axis_sign(last.z.saturating_sub(first.z)),
        )
    }

    /// Declared byte cost of prefetching `sector`.
    ///
    /// A caller-supplied read range is the exact cost; without one the driver
    /// falls back to the configured per-sector estimate, because only the
    /// provider knows the real cell size and the policy layer must stay
    /// provider-agnostic.
    fn prefetch_bytes(&self, sector: SectorId) -> u64 {
        match self.read_ranges.get(&sector).and_then(|range| range.len()) {
            Some(len) => len,
            None => self.config.prefetch.bytes_per_sector,
        }
    }

    /// Phase ①: expire unclaimed candidates, then queue this tick's candidates.
    fn derive_prefetch(&mut self, tick: u64, stats: &mut StreamingTickStats) {
        let config = self.config.prefetch;
        self.prefetch_tick_submissions = 0;
        self.prefetch_tick_bytes = 0;

        let window = config.effective_hit_window();
        let expired: Vec<SectorId> = self
            .prefetch
            .iter()
            .filter(|(_, entry)| tick.saturating_sub(entry.issued_tick) >= window)
            .map(|(sector, _)| *sector)
            .collect();
        for sector in expired {
            self.drop_prefetch(sector, stats);
        }

        for entry in self.prefetch.values_mut() {
            entry.age_ticks = entry.age_ticks.saturating_add(1);
            entry.promoted = entry.age_ticks >= config.starvation_deadline;
        }

        if !config.enabled || config.depth == 0 {
            return;
        }
        let trend = self.trend_vector();
        if trend == (0, 0, 0) {
            return;
        }
        let observer = self.config.observer.sector;
        for step in 1..=config.depth {
            if self.prefetch.len() >= config.max_queued {
                self.prefetch_totals.skipped = self.prefetch_totals.skipped.saturating_add(1);
                break;
            }
            let offset = i64::try_from(step).unwrap_or(i64::MAX);
            let sector = SectorId::new(
                observer.level,
                observer.x.saturating_add(trend.0.saturating_mul(offset)),
                observer.y.saturating_add(trend.1.saturating_mul(offset)),
                observer.z.saturating_add(trend.2.saturating_mul(offset)),
            );
            if self.demands.contains_key(&sector) || self.prefetch.contains_key(&sector) {
                continue;
            }
            let distance = observer.distance(sector);
            let bytes = self.prefetch_bytes(sector);
            self.prefetch
                .insert(sector, PrefetchEntry::new(distance, bytes, tick));
            stats.prefetch_candidates.push(sector);
        }
    }

    /// Phase ①: cancels in-flight prefetch reads so waiting demands can use the
    /// provider.
    ///
    /// At most one read is cancelled per waiting demand, farthest candidate
    /// first with the sector as tie break. A promoted candidate — one that
    /// already waited its own starvation deadline — is never a victim, which is
    /// what turns "prefetch yields" into a bounded, countable event instead of
    /// an unbounded one.
    fn yield_prefetch_to_demands(&mut self, tick: u64, stats: &mut StreamingTickStats) {
        let waiting = self
            .demands
            .values()
            .filter(|entry| entry.state == StreamingSectorState::Pending && entry.retry_at <= tick)
            .count();
        if waiting == 0 {
            return;
        }
        let deadline = self.config.prefetch.starvation_deadline;
        let mut victims: Vec<(Reverse<u64>, SectorId, u64)> = self
            .prefetch
            .iter()
            .filter(|(_, entry)| !entry.promoted && u64::from(entry.preemptions) < deadline)
            .filter_map(|(sector, entry)| {
                entry
                    .token
                    .map(|token| (Reverse(entry.distance), *sector, token))
            })
            .collect();
        victims.sort_unstable();
        victims.truncate(waiting);
        for (_, sector, token) in victims {
            if !self.io.cancel(token) {
                continue;
            }
            if let Some(entry) = self.prefetch.get_mut(&sector) {
                entry.state = StreamingSectorState::Pending;
                entry.preemptions = entry.preemptions.saturating_add(1);
                entry.retry_at = tick;
            }
            self.prefetch_totals.preempted = self.prefetch_totals.preempted.saturating_add(1);
            stats.prefetch_preempted.push(sector);
        }
    }

    /// Evicts one queued candidate and books it as speculative waste.
    fn drop_prefetch(&mut self, sector: SectorId, stats: &mut StreamingTickStats) {
        let Some(entry) = self.prefetch.remove(&sector) else {
            return;
        };
        if let Some(token) = entry.token {
            self.io.cancel(token);
        }
        if let Some(handle) = entry.handle {
            self.io.release(handle);
        }
        self.prefetch_totals.wasted = self.prefetch_totals.wasted.saturating_add(1);
        self.prefetch_totals.bytes_wasted = self
            .prefetch_totals
            .bytes_wasted
            .saturating_add(entry.bytes);
        stats.prefetch_wasted.push(sector);
    }

    /// Phase ②: submits prefetch reads from the independent prefetch budget.
    ///
    /// Runs after the demand submission, so even a misconfigured prefetch quota
    /// can only ever take what the demand lanes left over in the *same* tick.
    fn admit_prefetch(&mut self, tick: u64, stats: &mut StreamingTickStats) {
        let config = self.config.prefetch;
        if !config.enabled {
            return;
        }
        let in_flight = self
            .prefetch
            .values()
            .filter(|entry| entry.state == StreamingSectorState::InFlight)
            .count();
        let mut slots = config
            .max_submissions_per_tick
            .min(config.max_in_flight.saturating_sub(in_flight));
        if slots == 0 {
            return;
        }
        let mut bytes_left = config.max_bytes_per_tick;
        let mut keys: Vec<_> = self
            .prefetch
            .iter()
            .filter(|(_, entry)| {
                entry.state == StreamingSectorState::Pending && entry.retry_at <= tick
            })
            .map(|(sector, entry)| (entry.sort_key(*sector), *sector))
            .collect();
        keys.sort_unstable_by_key(|entry| entry.0);
        for (_, sector) in keys {
            if slots == 0 {
                break;
            }
            let bytes = self.prefetch.get(&sector).map_or(0, |entry| entry.bytes);
            if bytes > bytes_left {
                // Too large for what is left of the byte share: the next
                // candidate may still fit, and the order is a total order, so
                // skipping instead of stopping stays deterministic.
                continue;
            }
            let charge = StreamingWorkUnits::io_read();
            if let Err(_dimension) = self.frame.try_charge(charge) {
                // Speculative work is the lowest rung of the ladder: once the
                // frame cannot fit one speculative read, every remaining
                // candidate waits. They are still counted one by one, so the
                // reported backlog is the whole queue and not just its head.
                self.frame.deferred_prefetch_reads =
                    self.frame.deferred_prefetch_reads.saturating_add(1);
                continue;
            }
            match self.io.submit(self.prefetch_request(sector)) {
                Ok(token) => {
                    if let Some(entry) = self.prefetch.get_mut(&sector) {
                        entry.state = StreamingSectorState::InFlight;
                        entry.token = Some(token);
                        entry.failures = 0;
                    }
                    slots -= 1;
                    bytes_left = bytes_left.saturating_sub(bytes);
                    self.prefetch_tick_submissions =
                        self.prefetch_tick_submissions.saturating_add(1);
                    self.prefetch_tick_bytes = self.prefetch_tick_bytes.saturating_add(bytes);
                    self.prefetch_totals.issued = self.prefetch_totals.issued.saturating_add(1);
                    self.prefetch_totals.bytes_issued =
                        self.prefetch_totals.bytes_issued.saturating_add(bytes);
                    stats.prefetch_submitted.push(sector);
                }
                Err(_) => {
                    // A refused submission never spent its unit.
                    self.frame.release(charge);
                    // Fail-closed: a rejected prefetch gives its slot back
                    // immediately and is dropped instead of retried forever.
                    self.prefetch.remove(&sector);
                    self.prefetch_totals.failed = self.prefetch_totals.failed.saturating_add(1);
                }
            }
        }
    }

    /// Builds the submission of one speculative candidate.
    fn prefetch_request(&self, sector: SectorId) -> StreamingCellRequest {
        let request = StreamingCellRequest::new(sector)
            .with_lane(StreamingLane::Speculative)
            .with_priority_score(0)
            .with_prefetch(true);
        match self.read_ranges.get(&sector) {
            Some(range) => request.with_range(*range),
            None => request,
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
                    self.defer_pending(
                        sector,
                        tick,
                        StreamingTickPhase::Completion,
                        StreamingDeferralCause::PayloadMismatch,
                        reason,
                        stats,
                    );
                }
                Err(error) => {
                    let reason = format!("{error:?}");
                    self.defer_pending(
                        sector,
                        tick,
                        StreamingTickPhase::Completion,
                        StreamingDeferralCause::Provider,
                        reason,
                        stats,
                    );
                }
            }
        }

        let prefetched: Vec<(SectorId, u64)> = self
            .prefetch
            .iter()
            .filter_map(|(sector, entry)| entry.token.map(|token| (*sector, token)))
            .collect();
        for (sector, token) in prefetched {
            let Some(result) = self.io.poll(token) else {
                continue;
            };
            if let Some(entry) = self.prefetch.get_mut(&sector) {
                entry.token = None;
                entry.state = StreamingSectorState::Pending;
            }
            match result {
                Ok(completion) if completion.sector == sector => {
                    if let Some(entry) = self.prefetch.get_mut(&sector) {
                        entry.state = StreamingSectorState::Ready;
                        entry.handle = Some(completion.handle);
                        entry.retry_at = tick;
                        entry.failures = 0;
                    }
                    stats.prefetch_completed.push(sector);
                }
                Ok(completion) => {
                    // A speculative payload that does not belong to its sector
                    // is dropped instead of published: guessing wrong must
                    // never widen the write set of the world.
                    self.io.release(completion.handle);
                    self.prefetch.remove(&sector);
                    self.prefetch_totals.failed = self.prefetch_totals.failed.saturating_add(1);
                }
                Err(_) => {
                    self.prefetch.remove(&sector);
                    self.prefetch_totals.failed = self.prefetch_totals.failed.saturating_add(1);
                }
            }
        }
    }

    /// Phase ④: publish the admitted cells and trees through one transaction.
    ///
    /// The cells planned before phase ② keep their reservation, and cells that
    /// only became ready in phase ③ of this very tick join them while the frame
    /// still has units: the count cap of [`StreamingTickBudget`] and the frame
    /// budget both have to admit them. Every unit is refunded if the work then
    /// does not happen (a payload that vanished, a transaction that failed), so
    /// the frame reports published work and not attempted work.
    fn commit(
        &mut self,
        tick: u64,
        plan: FramePlan,
        limits: NestedSpawnLimits,
        stats: &mut StreamingTickStats,
    ) -> Result<Option<SceneReloadOutcome>, SceneReloadError<P::Error>> {
        let FramePlan {
            cells: charged,
            trees,
        } = plan;
        let mut charged = charged;
        let mut sectors: Vec<SectorId> = charged.iter().map(|(sector, _)| *sector).collect();
        // Cells whose payload arrived in phase ③ of this tick were not visible
        // when the frame was planned, and an unbounded budget used to commit
        // them in the same tick. They join in scheduler order while both the
        // count cap and the frame budget admit them.
        let cap = self.config.budget.max_cell_commits;
        for sector in self.eligible(StreamingSectorState::Ready, tick) {
            if sectors.contains(&sector) {
                continue;
            }
            if sectors.len() >= cap {
                break;
            }
            let bytes = match self.demands.get(&sector).and_then(|entry| entry.handle) {
                Some(handle) => match self.io.payload(handle) {
                    Ok(payload) if payload.sector == sector => payload.len() as u64,
                    _ => 0,
                },
                None => 0,
            };
            match self
                .frame
                .try_charge(StreamingWorkUnits::cell_commit(bytes))
            {
                Ok(()) => {
                    charged.push((sector, bytes));
                    sectors.push(sector);
                }
                Err(dimension) => self.defer_commit_cell(sector, tick, dimension, stats),
            }
        }
        if sectors.is_empty() && trees.is_empty() {
            return Ok(None);
        }
        // Bytes are read out of the provider before the transaction: a payload
        // the provider can no longer resolve defers its sector here, so a
        // published cell is never left without its byte accounting.
        let measured = self.measure_ready_payloads(&mut sectors, tick, stats);
        // Refund the cells the measurement dropped: their units go back to the
        // frame so they cannot look consumed by work that never happened.
        for (sector, bytes) in &charged {
            if !sectors.contains(sector) {
                self.frame.release(StreamingWorkUnits::cell_commit(*bytes));
            }
        }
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
                // Refund the whole attempt: the frame published nothing.
                for (sector, bytes) in &charged {
                    if sectors.contains(sector) {
                        self.frame.release(StreamingWorkUnits::cell_commit(*bytes));
                    }
                }
                for _tree in &trees {
                    self.frame.release(StreamingWorkUnits::tree_stage());
                }
                let reason = format!("{error:?}");
                for sector in &sectors {
                    self.defer_ready(
                        *sector,
                        tick,
                        StreamingTickPhase::Commit,
                        StreamingDeferralCause::Commit,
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
                    Ok(_) => Err((
                        StreamingDeferralCause::PayloadMismatch,
                        String::from("payload sector does not match the ready sector"),
                    )),
                    Err(error) => Err((StreamingDeferralCause::Provider, format!("{error:?}"))),
                },
                None => Err((
                    StreamingDeferralCause::Commit,
                    String::from("ready sector has no payload handle"),
                )),
            };
            match measured {
                Ok((len, folded)) => {
                    bytes = bytes.saturating_add(len);
                    seed = Some(folded);
                    kept.push(sector);
                }
                Err((cause, reason)) => {
                    // Release before the entry is dropped: a deferred sector must
                    // not leave a payload slot behind.
                    if let Some(handle) = self.demands.get(&sector).and_then(|entry| entry.handle) {
                        self.io.release(handle);
                    }
                    self.defer_ready(
                        sector,
                        tick,
                        StreamingTickPhase::Commit,
                        cause,
                        reason,
                        stats,
                    );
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
        cause: StreamingDeferralCause,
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
            cause,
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
        cause: StreamingDeferralCause,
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
            cause,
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
        for entry in self.prefetch.values() {
            match entry.state {
                StreamingSectorState::Pending => {
                    stats.prefetch_pending = stats.prefetch_pending.saturating_add(1);
                }
                StreamingSectorState::InFlight => {
                    stats.prefetch_in_flight = stats.prefetch_in_flight.saturating_add(1);
                }
                StreamingSectorState::Ready => {
                    stats.prefetch_ready = stats.prefetch_ready.saturating_add(1);
                }
            }
        }
        stats.prefetch = self.prefetch_snapshot();
    }
}

/// Per-frame work accounting, charged before the work happens.
///
/// The ledger is reset at the start of every tick and only holds work the frame
/// really performs: a charge is refunded when the work it paid for turns out not
/// to happen (a refused submission, a payload that vanished before the
/// transaction, a transaction that failed). Without the refund the frame would
/// report work it never did, and a host pacing on
/// [`StreamingFrameSnapshot::budget_pressure`] would slow down for nothing.
struct FrameLedger {
    budget: StreamingFrameBudget,
    used: StreamingWorkUnits,
    deferred_demand_reads: usize,
    deferred_prefetch_reads: usize,
    deferred_commit_cells: usize,
    deferred_commit_trees: usize,
}

impl FrameLedger {
    /// An empty ledger under `budget`.
    const fn new(budget: StreamingFrameBudget) -> Self {
        Self {
            budget,
            used: StreamingWorkUnits::ZERO,
            deferred_demand_reads: 0,
            deferred_prefetch_reads: 0,
            deferred_commit_cells: 0,
            deferred_commit_trees: 0,
        }
    }

    /// Charges `delta`, or reports the first dimension that blocks it.
    ///
    /// The check is `used + delta <= limit` in saturating arithmetic and covers
    /// the pooled ceiling and every individual dimension, so `used <= limit`
    /// holds by construction for every accepted charge.
    fn try_charge(&mut self, delta: StreamingWorkUnits) -> Result<(), StreamingWorkDimension> {
        if let Some(blocked) = self.blocking_dimension(delta) {
            return Err(blocked);
        }
        self.used = self.used.saturating_add(delta);
        Ok(())
    }

    /// First dimension, in [`StreamingWorkDimension::ALL`] order, that has no
    /// room for `delta`.
    fn blocking_dimension(&self, delta: StreamingWorkUnits) -> Option<StreamingWorkDimension> {
        StreamingWorkDimension::ALL.into_iter().find(|dimension| {
            let limit = self.budget.limit_of(*dimension);
            if limit == u64::MAX {
                return false;
            }
            self.used
                .dimension(*dimension)
                .saturating_add(delta.dimension(*dimension))
                > limit
        })
    }

    /// Returns charged units to the frame.
    fn release(&mut self, delta: StreamingWorkUnits) {
        self.used = self.used.saturating_sub(delta);
    }

    /// Observable view of the frame.
    fn snapshot(&self, tick: u64) -> StreamingFrameSnapshot {
        StreamingFrameSnapshot {
            tick,
            budget: self.budget,
            used: self.used,
            deferred_demand_reads: self.deferred_demand_reads,
            deferred_prefetch_reads: self.deferred_prefetch_reads,
            deferred_commit_cells: self.deferred_commit_cells,
            deferred_commit_trees: self.deferred_commit_trees,
        }
    }
}

/// Work the frame budget reserved before phase ② ran.
///
/// Planned between phase ① and phase ② so the commit rung owns its units before
/// any read can spend them; the phase order itself is untouched and stays five
/// phases long.
struct FramePlan {
    /// Cells reserved for phase ④, in scheduler order, with their charged
    /// payload bytes.
    cells: Vec<(SectorId, u64)>,
    /// Tree stages reserved for phase ④, ascending.
    trees: Vec<SceneTreeKey>,
}

/// What unified admission granted for one frame.
///
/// The outcome is the only thing phases ②–④ need from the admission pass: the
/// set of reads cleared to submit, the cluster loads cleared for hand-off, and
/// the units the displayed-level switch already holds. Keeping it a value
/// instead of driver fields is what lets a failed frame be indistinguishable
/// from a frame that never ran.
struct AdmissionOutcome {
    /// Sector reads cleared to submit in phase ②, in admission order.
    sectors: Vec<SectorId>,
    /// Cluster loads cleared for hand-off, in admission order.
    clusters: Vec<TickRequestId>,
    /// Units the displayed-level switch reserved, `0` when it was refused.
    switch_credit: u64,
}

/// Sign of one axis of the observed movement.
fn axis_sign(delta: i64) -> i64 {
    delta.signum()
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
