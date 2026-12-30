//! Preemptive, starvation-free admission in front of a [`CellIo`] backend.
//!
//! The existing shared-priority scheduler orders queued work by live lane, then
//! by static stream score, then by request identity, but it never preempts an
//! admitted read and it makes no cross-lane progress promise: a continuous
//! `Critical` stream can keep lower lanes waiting forever. This module adds the
//! missing layer without touching the provider contract:
//!
//! * [`PreemptiveCellIo`] owns a bounded *window* of backend legs. Requests
//!   beyond the window wait in three lanes ordered by effective urgency, so the
//!   facade, not the backend, decides which requests may run concurrently.
//! * When a waiting request is strictly more urgent than the least urgent leg
//!   in flight, the facade cancels that leg through [`CellIo::cancel`] and
//!   restarts the request on its next admission. The backend observes a
//!   cancellation only at a provider chunk boundary, which is what makes the
//!   yield boundary safe: no chunk is torn in half, and the abandoned leg still
//!   retires through the existing cancellation path, so its identity and bytes
//!   leave the accounting exactly as before.
//! * Every `aging_quantum`-th admission is a *reservation* that admits the head
//!   of the least urgent non-empty lane, which bounds the admission delay of a
//!   waiting request by `K = aging_quantum * (queued_ahead + 1)` admissions
//!   (see [`PreemptPolicy::admission_bound`]). Waiting time additionally raises
//!   the effective lane, and a preempted request carries *credits* that keep it
//!   from being preempted again by the same flood.
//!
//! Admission costs `O(lanes + log n)` with three lanes, so no admission path
//! scans the waiting set, and every ordering key is a `BTreeMap`/`BTreeSet`
//! key, which keeps the admission sequence reproducible for identical input.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(feature = "tasks")]
use alloc::string::String;
#[cfg(feature = "tasks")]
use alloc::sync::Arc;
use core::num::NonZeroU64;
use core::task::{Context, Poll};

#[cfg(feature = "tasks")]
use crate::PriorityCellIo;
use crate::{CellIo, CellReadRequest, IoCompletion, RequestId, SubmitError};
#[cfg(feature = "tasks")]
use prism_tasks::PriorityCell;

/// Number of admission lanes.
const LANE_COUNT: usize = 3;

/// Bits reserved per field of the packed waiting key.
const KEY_ORDER_MASK: u64 = 0x3FFF_FFFF;

/// Maximum promotion credits that fit in the packed waiting key.
const MAX_KEY_CREDITS: u8 = 3;

/// Wait state: the request is queued for its first or next leg.
const STATE_QUEUED: u8 = 0;
/// Wait state: a backend leg is running and may be preempted.
const STATE_ACTIVE: u8 = 1;
/// Wait state: the running leg was cancelled by this facade and is retiring.
const STATE_PREEMPTING: u8 = 2;
/// Wait state: cancelled by the caller before any leg started.
const STATE_CANCELLED_QUEUED: u8 = 3;
/// Wait state: cancelled by the caller while a leg was running.
const STATE_CANCELLED_ACTIVE: u8 = 4;

/// Lane of one world IO request, ordered from most to least urgent.
///
/// The lanes are a *bucket* view of the two existing priority axes; they never
/// replace the numeric static score or the live [`PriorityCell`] value.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum IoLane {
    /// Load-bearing work for the current frame or a blocking hand-off.
    Critical = 0,
    /// Work needed inside the current prediction window.
    Urgent = 1,
    /// Prefetch and background residency work.
    #[default]
    Normal = 2,
}

impl IoLane {
    /// All lanes, most urgent first.
    pub const ALL: [Self; 3] = [Self::Critical, Self::Urgent, Self::Normal];

    /// Returns the zero-based lane position, most urgent first.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Rebuilds a lane from a position produced by [`Self::index`].
    #[must_use]
    pub const fn from_index(index: u8) -> Option<Self> {
        match index {
            0 => Some(Self::Critical),
            1 => Some(Self::Urgent),
            2 => Some(Self::Normal),
            _ => None,
        }
    }

    /// Returns whether this lane is strictly more urgent than `other`.
    #[must_use]
    pub const fn is_more_urgent_than(self, other: Self) -> bool {
        (self as u8) < (other as u8)
    }

    /// Raises urgency by `steps` lanes, saturating at [`Self::Critical`].
    #[must_use]
    pub const fn promoted(self, steps: u32) -> Self {
        let capped = if steps > 2 { 2 } else { steps };
        match (self as u8).saturating_sub(capped as u8) {
            0 => Self::Critical,
            1 => Self::Urgent,
            _ => Self::Normal,
        }
    }
}

/// Rebuilds a lane from a stored index without an `Option` on the hot path.
const fn lane_from_index(index: u8) -> IoLane {
    match index {
        0 => IoLane::Critical,
        1 => IoLane::Urgent,
        _ => IoLane::Normal,
    }
}

/// Static stream-score thresholds that promote a request one lane.
///
/// A threshold of `u32::MAX` disables that step, so
/// [`LaneThresholds::static_scores_ignored`] keeps the static axis out of lane
/// selection entirely. The default follows the streaming planner's real score
/// scale, `DemandSource::priority + (load_radius - distance)`; deployments that
/// use a different scale override it instead of relying on the default.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaneThresholds {
    urgent_at_least: u32,
    critical_at_least: u32,
}

impl LaneThresholds {
    /// Creates thresholds, clamping `urgent` down to `critical`.
    #[must_use]
    pub const fn new(urgent_at_least: u32, critical_at_least: u32) -> Self {
        if urgent_at_least > critical_at_least {
            Self {
                urgent_at_least: critical_at_least,
                critical_at_least,
            }
        } else {
            Self {
                urgent_at_least,
                critical_at_least,
            }
        }
    }

    /// Creates thresholds that never promote a request, whatever its score.
    #[must_use]
    pub const fn static_scores_ignored() -> Self {
        Self {
            urgent_at_least: u32::MAX,
            critical_at_least: u32::MAX,
        }
    }

    /// Returns the score at which a request becomes [`IoLane::Urgent`].
    #[must_use]
    pub const fn urgent_at_least(self) -> u32 {
        self.urgent_at_least
    }

    /// Returns the score at which a request becomes [`IoLane::Critical`].
    #[must_use]
    pub const fn critical_at_least(self) -> u32 {
        self.critical_at_least
    }

    /// Maps one static stream score to its lane.
    #[must_use]
    pub const fn lane_of(self, score: u32) -> IoLane {
        if self.critical_at_least != u32::MAX && score >= self.critical_at_least {
            IoLane::Critical
        } else if self.urgent_at_least != u32::MAX && score >= self.urgent_at_least {
            IoLane::Urgent
        } else {
            IoLane::Normal
        }
    }
}

impl Default for LaneThresholds {
    fn default() -> Self {
        Self::new(32, 64)
    }
}

/// Admission policy of a [`PreemptiveCellIo`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreemptPolicy {
    lane_thresholds: LaneThresholds,
    aging_quantum: u32,
    max_credits: u8,
}

impl PreemptPolicy {
    /// Default distance between reservations, in admissions.
    pub const DEFAULT_AGING_QUANTUM: u32 = 8;
    /// Default number of preemption credits granted per preemption.
    pub const DEFAULT_MAX_CREDITS: u8 = 2;

    /// Creates a policy.
    ///
    /// A zero quantum becomes `1`, and credits are clamped into `1..=3`: at
    /// least one credit is required so that a preempted request cannot be
    /// preempted forever by a continuous flood, and three is the widest
    /// promotion the packed waiting key can express.
    #[must_use]
    pub fn new(lane_thresholds: LaneThresholds, aging_quantum: u32, max_credits: u8) -> Self {
        Self {
            lane_thresholds,
            aging_quantum: if aging_quantum == 0 { 1 } else { aging_quantum },
            max_credits: max_credits.clamp(1, MAX_KEY_CREDITS),
        }
    }

    /// Returns the static score thresholds.
    #[must_use]
    pub const fn lane_thresholds(self) -> LaneThresholds {
        self.lane_thresholds
    }

    /// Returns the distance between two reservations, in admissions.
    #[must_use]
    pub const fn aging_quantum(self) -> u32 {
        self.aging_quantum
    }

    /// Returns the credit ceiling of one request, in promotion steps.
    #[must_use]
    pub const fn max_credits(self) -> u8 {
        self.max_credits
    }

    /// Bounds the admission delay of one waiting request, in admissions.
    ///
    /// `queued_ahead` counts the requests ordered before it in its own lane.
    /// The bound is `K = aging_quantum * (queued_ahead + 1)`: one reservation
    /// per quantum serves the head of the least urgent non-empty lane, and a
    /// more urgent lane always wins a normal decision, so the same bound is
    /// valid for every lane. Aging shrinks the real delay further but is not
    /// needed for the bound.
    #[must_use]
    pub const fn admission_bound(self, queued_ahead: u32) -> u64 {
        (self.aging_quantum as u64) * ((queued_ahead as u64) + 1)
    }

    /// Bounds the admission delay of one waiting request once preemption is
    /// active, in admissions.
    ///
    /// [`Self::admission_bound`] counts only reservation decisions. Under a
    /// preemptive policy a request that is *ahead* of the target can also be
    /// preempted and requeued, and each of its `max_credits + 1` admissions
    /// consumes one reservation slot, so the published bound is
    /// `K = (max_credits + 1) * aging_quantum * (queued_ahead + 1)`. The credits
    /// ceiling is what keeps the factor finite: a request at the ceiling is as
    /// urgent as [`IoLane::Critical`] and can no longer be a victim.
    #[must_use]
    pub const fn admission_bound_with_restarts(self, queued_ahead: u32) -> u64 {
        ((self.max_credits as u64) + 1) * self.admission_bound(queued_ahead)
    }

    /// Bounds the admission delay until one preempted request may run to its
    /// last chunk, in admissions and chunks.
    ///
    /// Every preemption grants one credit, and a request whose credits reach
    /// [`Self::max_credits`] is as urgent as [`IoLane::Critical`], so it cannot
    /// be the victim of a strictly more urgent arrival again. A request is
    /// therefore admitted at most `max_credits + 1` times before it runs to
    /// completion, which gives `K_run = (max_credits + 1) * K + chunks` with
    /// `K = admission_bound(queued_ahead)` and, with restarts of the requests
    /// ahead, `K_run = admission_bound_with_restarts(queued_ahead) + chunks`.
    #[must_use]
    pub const fn completion_bound(self, queued_ahead: u32, chunks: u64) -> u64 {
        self.admission_bound_with_restarts(queued_ahead) + chunks
    }
}

impl Default for PreemptPolicy {
    fn default() -> Self {
        Self::new(
            LaneThresholds::default(),
            Self::DEFAULT_AGING_QUANTUM,
            Self::DEFAULT_MAX_CREDITS,
        )
    }
}

/// Capacity and preemption window of a [`PreemptiveCellIo`].
///
/// `capacity` bounds outstanding logical requests, matching the backend's own
/// admission budget. `window` bounds concurrently running backend legs; the
/// window must be smaller than the capacity for preemption to have a waiting
/// request to act on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreemptLimits {
    capacity: usize,
    window: usize,
}

impl PreemptLimits {
    /// Creates limits, clamping both fields to at least one and `window` to
    /// `capacity`.
    #[must_use]
    pub const fn new(capacity: usize, window: usize) -> Self {
        let capacity = if capacity == 0 { 1 } else { capacity };
        let window = if window == 0 { 1 } else { window };
        Self {
            capacity,
            window: if window > capacity { capacity } else { window },
        }
    }

    /// Returns the outstanding-request capacity.
    #[must_use]
    pub const fn capacity(self) -> usize {
        self.capacity
    }

    /// Returns the number of concurrently running backend legs.
    #[must_use]
    pub const fn window(self) -> usize {
        self.window
    }

    /// Returns these limits with a different preemption window.
    #[must_use]
    pub const fn with_window(self, window: usize) -> Self {
        Self::new(self.capacity, window)
    }
}

impl Default for PreemptLimits {
    fn default() -> Self {
        Self::new(32, 2)
    }
}

/// Counters of a [`PreemptiveCellIo`], all monotone.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PreemptStats {
    /// Windows in which the backend accepted one logical request.
    pub admissions: u64,
    /// Admitted requests that were reserved for the least urgent lane.
    pub reservations: u64,
    /// Running legs cancelled to make room for a more urgent request.
    pub preemptions: u64,
    /// Preempted requests queued again after their leg retired.
    pub restarts: u64,
    /// Backend submissions rejected by the backend; the request stays queued.
    pub rejected_legs: u64,
    /// Backend terminals that matched no live leg and were dropped.
    pub unattributed_terminals: u64,
}

/// One backend leg plus the ordering key that makes it preemptible.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct LaneKey {
    /// Base lane, most urgent first.
    lane: u8,
    /// Decision index at which the leg started; larger means newer.
    order: u32,
    /// Backend leg identity.
    leg: u64,
}

/// One entry of a lane queue; the first 64 bits pack the ordering prefix.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct WaitKey {
    /// `(credits descending, static score descending, enqueue order ascending)`.
    packed: u64,
    /// Request identity, the final tie-break.
    id: RequestId,
}

/// Fixed-size policy record of one outstanding request.
///
/// This is the *only* per-request state the admission policy adds; it is 16
/// bytes and is asserted by a test.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Slot {
    /// Running backend leg, or `0` while the request waits.
    leg: u64,
    /// Decision index of the current wait, or the leg's start index.
    order: u32,
    /// Base lane index derived from the static stream score.
    lane: u8,
    /// Preemption credits granted by earlier preemptions.
    credits: u8,
    /// One of the `STATE_*` values.
    state: u8,
}

/// One outstanding logical request.
struct Entry {
    /// Policy record.
    slot: Slot,
    /// Original caller metadata, reused for every restart and terminal.
    request: CellReadRequest,
    /// Retained shared priority, if the request was submitted with one.
    #[cfg(feature = "tasks")]
    priority: Option<Arc<PriorityCell>>,
}

/// Starts one backend leg without a shared priority cell.
type StartFn<I> = fn(&mut I, CellReadRequest) -> Result<RequestId, SubmitError>;

/// Starts one backend leg while retaining the caller's shared priority cell.
#[cfg(feature = "tasks")]
type CellStartFn<I> =
    fn(&mut I, CellReadRequest, &Arc<PriorityCell>) -> Result<RequestId, SubmitError>;

/// Forwards a plain submission.
fn plain_start<I: CellIo>(io: &mut I, request: CellReadRequest) -> Result<RequestId, SubmitError> {
    io.submit(request)
}

/// Forwards a submission that keeps the caller's shared priority cell.
#[cfg(feature = "tasks")]
fn shared_start<I: PriorityCellIo>(
    io: &mut I,
    request: CellReadRequest,
    priority: &Arc<PriorityCell>,
) -> Result<RequestId, SubmitError> {
    io.submit_with_priority(request, Arc::clone(priority))
}

/// Rejects a shared submission on a facade that does not retain priorities.
#[cfg(feature = "tasks")]
fn unretained_start<I: CellIo>(
    _io: &mut I,
    _request: CellReadRequest,
    _priority: &Arc<PriorityCell>,
) -> Result<RequestId, SubmitError> {
    Err(SubmitError::Provider {
        message: String::from("preemptive facade was built without shared priority retention"),
    })
}

/// Maps a live task priority onto an admission lane.
///
/// The mapping only ever moves work *up*: `Normal` and anything below it stay
/// on the `Normal` floor, which is exactly how the shared-priority scheduler
/// already treats a request without a cell.
#[cfg(feature = "tasks")]
fn lane_of_priority(priority: prism_tasks::Priority) -> IoLane {
    match priority {
        prism_tasks::Priority::Critical | prism_tasks::Priority::High => IoLane::Critical,
        prism_tasks::Priority::Normal
        | prism_tasks::Priority::Low
        | prism_tasks::Priority::Background => IoLane::Normal,
    }
}

/// Preemptive, starvation-free admission in front of any [`CellIo`] backend.
///
/// The facade owns at most [`PreemptLimits::window`] backend legs and queues
/// the rest in three lanes. Terminals are re-associated with the caller's
/// identity, so a preemption restart is invisible above this layer except for
/// the extra admission it costs.
pub struct PreemptiveCellIo<I: CellIo> {
    /// Backend that actually reads cells.
    io: I,
    /// Capacity and preemption window.
    limits: PreemptLimits,
    /// Admission policy.
    policy: PreemptPolicy,
    /// Outstanding logical requests, keyed by the caller-visible identity.
    entries: BTreeMap<RequestId, Entry>,
    /// Waiting requests per lane, ordered by the packed key.
    queues: [BTreeSet<WaitKey>; LANE_COUNT],
    /// Running legs, keyed by the raw backend identity.
    by_leg: BTreeMap<u64, RequestId>,
    /// Preemptible legs, least urgent and newest last.
    lanes: BTreeMap<LaneKey, RequestId>,
    /// Terminals produced by the facade itself, in production order.
    ready: VecDeque<IoCompletion<I::Error>>,
    /// Counters.
    stats: PreemptStats,
    /// Number of admission decisions taken so far.
    decisions: u32,
    /// Running backend legs, including legs that are retiring after preemption.
    legs: usize,
    /// Legs currently retiring after a preemption.
    dying: usize,
    /// Last assigned caller-visible identity.
    assigned: u64,
    /// Plain backend submission.
    start: StartFn<I>,
    /// Shared-priority backend submission.
    #[cfg(feature = "tasks")]
    cell_start: CellStartFn<I>,
    /// Whether this facade was built to retain shared priority cells.
    #[cfg(feature = "tasks")]
    retains_priority: bool,
}

impl<I: CellIo> PreemptiveCellIo<I> {
    /// Wraps `io`, queueing everything beyond `limits.window()` legs.
    #[must_use]
    pub fn new(io: I, limits: PreemptLimits) -> Self {
        Self {
            io,
            limits,
            policy: PreemptPolicy::default(),
            entries: BTreeMap::new(),
            queues: [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()],
            by_leg: BTreeMap::new(),
            lanes: BTreeMap::new(),
            ready: VecDeque::new(),
            stats: PreemptStats::default(),
            decisions: 0,
            legs: 0,
            dying: 0,
            assigned: 0,
            start: plain_start::<I>,
            #[cfg(feature = "tasks")]
            cell_start: unretained_start::<I>,
            #[cfg(feature = "tasks")]
            retains_priority: false,
        }
    }

    /// Replaces the admission policy.
    #[must_use]
    pub fn with_policy(mut self, policy: PreemptPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Returns the configured limits.
    #[must_use]
    pub const fn limits(&self) -> PreemptLimits {
        self.limits
    }

    /// Returns the active policy.
    #[must_use]
    pub const fn policy(&self) -> PreemptPolicy {
        self.policy
    }

    /// Returns the counters.
    #[must_use]
    pub const fn stats(&self) -> PreemptStats {
        self.stats
    }

    /// Returns the number of admission decisions taken so far.
    #[must_use]
    pub const fn decisions(&self) -> u32 {
        self.decisions
    }

    /// Returns the number of outstanding logical requests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether no request is outstanding.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of requests waiting for a leg, in `O(lanes)`.
    #[must_use]
    pub fn waiting_len(&self) -> usize {
        self.queues.iter().map(BTreeSet::len).sum()
    }

    /// Returns how many requests wait in each lane, most urgent first.
    #[must_use]
    pub fn waiting_per_lane(&self) -> [usize; LANE_COUNT] {
        let mut counts = [0; LANE_COUNT];
        let mut index = 0;
        while index < LANE_COUNT {
            counts[index] = self.queues[index].len();
            index += 1;
        }
        counts
    }

    /// Returns the base lane of one outstanding request.
    #[must_use]
    pub fn base_lane_of(&self, id: RequestId) -> Option<IoLane> {
        self.entries
            .get(&id)
            .map(|entry| lane_from_index(entry.slot.lane))
    }

    /// Returns the effective lane of one outstanding request, aging included.
    #[must_use]
    pub fn effective_lane_of(&self, id: RequestId) -> Option<IoLane> {
        let entry = self.entries.get(&id)?;
        Some(self.effective_lane(entry))
    }

    /// Returns the wrapped backend.
    #[must_use]
    pub fn into_inner(self) -> I {
        self.io
    }

    /// Returns the effective lane, joining the static bucket, the live shared
    /// priority, age and credits.
    fn effective_lane(&self, entry: &Entry) -> IoLane {
        let mut lane = lane_from_index(entry.slot.lane);
        if let Some(dynamic) = self.dynamic_lane(entry)
            && dynamic.is_more_urgent_than(lane)
        {
            lane = dynamic;
        }
        let age = self.decisions.saturating_sub(entry.slot.order) / self.policy.aging_quantum;
        lane.promoted(age.saturating_add(u32::from(entry.slot.credits)))
    }

    /// Returns the live lane of the retained shared priority cell.
    #[cfg(feature = "tasks")]
    fn dynamic_lane(&self, entry: &Entry) -> Option<IoLane> {
        entry
            .priority
            .as_ref()
            .map(|cell| lane_of_priority(cell.get()))
    }

    /// Returns the live lane of the retained shared priority cell.
    #[cfg(not(feature = "tasks"))]
    fn dynamic_lane(&self, _entry: &Entry) -> Option<IoLane> {
        None
    }

    /// Packs the waiting key of one slot.
    ///
    /// The key orders by more credits first, then by higher static score, then
    /// by earlier enqueue order; `WaitKey.id` is the final tie-break, so the
    /// queue order is a total order that never depends on a hash seed.
    fn wait_key(&self, id: RequestId, slot: &Slot, score: u32) -> WaitKey {
        let credits = u64::from(MAX_KEY_CREDITS - slot.credits.min(MAX_KEY_CREDITS));
        let packed = (credits << 62)
            | (u64::from(u32::MAX - score) << 30)
            | u64::from(slot.order & (KEY_ORDER_MASK as u32));
        WaitKey { packed, id }
    }

    /// Queues one request in its base lane.
    fn push_waiting(&mut self, id: RequestId) {
        let Some(entry) = self.entries.get(&id) else {
            return;
        };
        let key = self.wait_key(id, &entry.slot, entry.request.priority());
        let lane = (entry.slot.lane as usize).min(LANE_COUNT - 1);
        self.queues[lane].insert(key);
    }

    /// Removes one request from its lane queue.
    fn pop_waiting(&mut self, id: RequestId) -> bool {
        let Some(entry) = self.entries.get(&id) else {
            return false;
        };
        let key = self.wait_key(id, &entry.slot, entry.request.priority());
        let lane = (entry.slot.lane as usize).min(LANE_COUNT - 1);
        self.queues[lane].remove(&key)
    }

    /// Returns whether the next decision must be a reservation.
    fn reservation_due(&self) -> bool {
        self.decisions % self.policy.aging_quantum == self.policy.aging_quantum - 1
    }

    /// Returns the least urgent lane that has a waiting request.
    fn least_urgent_lane(&self) -> Option<usize> {
        let mut index = LANE_COUNT;
        while index > 0 {
            index -= 1;
            if !self.queues[index].is_empty() {
                return Some(index);
            }
        }
        None
    }

    /// Chooses the next request to admit, in `O(lanes)`, with its lane.
    ///
    /// The key is `(effective lane, lane, enqueue order, identity)`, so the
    /// choice is a stable total order. A due reservation overrides the key with
    /// the head of the least urgent non-empty lane; the returned flag is `true`
    /// only when that head actually belongs to a less urgent lane, which is what
    /// makes a reservation observable as a lower-lane admission.
    fn next_candidate(&self) -> Option<(RequestId, IoLane, bool)> {
        let mut best: Option<(IoLane, u8, u32, RequestId)> = None;
        let mut index = 0;
        while index < LANE_COUNT {
            if let Some(key) = self.queues[index].first()
                && let Some(entry) = self.entries.get(&key.id)
            {
                let candidate = (
                    self.effective_lane(entry),
                    index as u8,
                    entry.slot.order,
                    key.id,
                );
                let take = match best {
                    Some(current) => candidate < current,
                    None => true,
                };
                if take {
                    best = Some(candidate);
                }
            }
            index += 1;
        }
        let normal = best?;
        if self.reservation_due()
            && let Some(lane) = self.least_urgent_lane()
            && let Some(key) = self.queues[lane].first()
        {
            let promoted = lane as u8 != normal.1;
            return Some((key.id, lane_from_index(lane as u8), promoted));
        }
        Some((normal.3, normal.0, false))
    }

    /// Starts every request that fits in the window.
    fn admit(&mut self) {
        while self.legs < self.limits.window {
            let Some((id, _, reserved)) = self.next_candidate() else {
                break;
            };
            if !self.start_leg(id, reserved) {
                break;
            }
        }
    }

    /// Starts one backend leg, or restores the queue entry when the backend
    /// rejects the request.
    fn start_leg(&mut self, id: RequestId, reserved: bool) -> bool {
        let Some(entry) = self.entries.get(&id) else {
            return false;
        };
        let request = entry.request;
        let lane = entry.slot.lane;
        #[cfg(feature = "tasks")]
        let priority = entry.priority.clone();
        self.pop_waiting(id);
        #[cfg(feature = "tasks")]
        let started = match priority {
            Some(cell) => (self.cell_start)(&mut self.io, request, &cell),
            None => (self.start)(&mut self.io, request),
        };
        #[cfg(not(feature = "tasks"))]
        let started = (self.start)(&mut self.io, request);
        match started {
            Ok(leg) => {
                let order = self.decisions;
                self.decisions = self.decisions.saturating_add(1);
                self.stats.admissions = self.stats.admissions.saturating_add(1);
                if reserved {
                    self.stats.reservations = self.stats.reservations.saturating_add(1);
                }
                self.legs = self.legs.saturating_add(1);
                self.by_leg.insert(leg.get(), id);
                self.lanes.insert(
                    LaneKey {
                        lane,
                        order,
                        leg: leg.get(),
                    },
                    id,
                );
                if let Some(entry) = self.entries.get_mut(&id) {
                    entry.slot.leg = leg.get();
                    entry.slot.order = order;
                    entry.slot.state = STATE_ACTIVE;
                }
                true
            }
            Err(_) => {
                self.stats.rejected_legs = self.stats.rejected_legs.saturating_add(1);
                self.push_waiting(id);
                false
            }
        }
    }

    /// Returns the least urgent running leg, comparing *effective* lanes.
    ///
    /// The scan is `O(window)`: `lanes` only ever holds running legs and the
    /// window is a policy constant, never the size of the waiting set. Credits
    /// and aging are recomputed here, which is what stops a promoted request
    /// from being preempted again once it reaches the credit ceiling.
    fn least_urgent_active_leg(&self) -> Option<(LaneKey, RequestId, IoLane)> {
        let mut best: Option<(LaneKey, RequestId, IoLane)> = None;
        for (&key, &id) in &self.lanes {
            let Some(entry) = self.entries.get(&id) else {
                continue;
            };
            let lane = self.effective_lane(entry);
            let take = match best {
                None => true,
                Some((best_key, _, best_lane)) => {
                    lane.index() > best_lane.index()
                        || (lane.index() == best_lane.index()
                            && (key.order, key.leg) > (best_key.order, best_key.leg))
                }
            };
            if take {
                best = Some((key, id, lane));
            }
        }
        best
    }

    /// Cancels the least urgent running leg when a more urgent request waits.
    fn evaluate_preemption(&mut self) -> bool {
        if self.dying > 0 || self.legs < self.limits.window {
            return false;
        }
        let Some((_, lane, _)) = self.next_candidate() else {
            return false;
        };
        let Some((key, victim, victim_lane)) = self.least_urgent_active_leg() else {
            return false;
        };
        if !lane.is_more_urgent_than(victim_lane) {
            return false;
        }
        let Some(leg) = NonZeroU64::new(key.leg).map(RequestId::new) else {
            return false;
        };
        self.lanes.remove(&key);
        if let Some(entry) = self.entries.get_mut(&victim) {
            entry.slot.state = STATE_PREEMPTING;
        }
        self.dying = self.dying.saturating_add(1);
        self.stats.preemptions = self.stats.preemptions.saturating_add(1);
        let _ = self.io.cancel(leg);
        true
    }

    /// Cancels a leg and queues it again for a later admission.
    fn requeue_preempted(&mut self, id: RequestId) {
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        let credits = entry
            .slot
            .credits
            .saturating_add(1)
            .min(self.policy.max_credits);
        entry.slot.credits = credits;
        entry.slot.state = STATE_QUEUED;
        entry.slot.leg = 0;
        entry.slot.order = self.decisions;
        self.stats.restarts = self.stats.restarts.saturating_add(1);
        self.push_waiting(id);
    }

    /// Maps one backend terminal onto the caller-visible completion.
    ///
    /// Returns `None` when the terminal belongs to a preempted leg: that leg's
    /// request is queued again and the terminal must not reach the caller.
    fn absorb(&mut self, completion: IoCompletion<I::Error>) -> Option<IoCompletion<I::Error>> {
        let leg = completion.request_id().get();
        let Some(id) = self.by_leg.remove(&leg) else {
            self.stats.unattributed_terminals = self.stats.unattributed_terminals.saturating_add(1);
            return None;
        };
        self.legs = self.legs.saturating_sub(1);
        let Some(entry) = self.entries.get(&id) else {
            self.stats.unattributed_terminals = self.stats.unattributed_terminals.saturating_add(1);
            return None;
        };
        let request = entry.request;
        let state = entry.slot.state;
        if state == STATE_PREEMPTING {
            self.dying = self.dying.saturating_sub(1);
        }
        match completion {
            IoCompletion::Completed { bytes, .. } => {
                if state == STATE_CANCELLED_ACTIVE {
                    return Some(IoCompletion::Cancelled {
                        request_id: id,
                        request,
                    });
                }
                Some(IoCompletion::Completed {
                    request_id: id,
                    request,
                    bytes,
                })
            }
            IoCompletion::Cancelled { .. } => {
                if state == STATE_PREEMPTING {
                    self.requeue_preempted(id);
                    None
                } else {
                    Some(IoCompletion::Cancelled {
                        request_id: id,
                        request,
                    })
                }
            }
            IoCompletion::Failed { error, .. } => Some(IoCompletion::Failed {
                request_id: id,
                request,
                error,
            }),
        }
    }

    /// Runs the owned admission and returns the next caller-visible terminal.
    fn poll_shared(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<IoCompletion<I::Error>, I::Error>> {
        loop {
            if let Some(completion) = self.ready.pop_front() {
                self.entries.remove(&completion.request_id());
                return Poll::Ready(Ok(completion));
            }
            let _ = self.evaluate_preemption();
            self.admit();
            match self.io.poll_completion(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
                Poll::Ready(Ok(completion)) => {
                    if let Some(completion) = self.absorb(completion) {
                        self.entries.remove(&completion.request_id());
                        return Poll::Ready(Ok(completion));
                    }
                }
            }
        }
    }

    /// Returns a fresh caller-visible identity.
    fn next_request_id(&mut self) -> Option<RequestId> {
        let next = self.assigned.checked_add(1)?;
        let id = NonZeroU64::new(next).map(RequestId::new)?;
        self.assigned = next;
        Some(id)
    }

    /// Inserts one logical request and runs the admission step.
    fn admit_request(
        &mut self,
        request: CellReadRequest,
        #[cfg(feature = "tasks")] priority: Option<Arc<PriorityCell>>,
    ) -> Result<RequestId, SubmitError> {
        if self.entries.len() >= self.limits.capacity {
            return Err(SubmitError::Backpressure {
                capacity: self.limits.capacity,
            });
        }
        let Some(id) = self.next_request_id() else {
            return Err(SubmitError::RequestIdExhausted);
        };
        let lane = self.policy.lane_thresholds.lane_of(request.priority());
        let entry = Entry {
            slot: Slot {
                leg: 0,
                order: self.decisions,
                lane: lane.index() as u8,
                credits: 0,
                state: STATE_QUEUED,
            },
            request,
            #[cfg(feature = "tasks")]
            priority,
        };
        self.entries.insert(id, entry);
        self.push_waiting(id);
        self.admit();
        let _ = self.evaluate_preemption();
        Ok(id)
    }

    /// Cancels one request, returning whether it was outstanding.
    fn cancel_request(&mut self, id: RequestId) -> bool {
        let Some(entry) = self.entries.get(&id) else {
            return false;
        };
        let slot = entry.slot;
        let request = entry.request;
        match slot.state {
            STATE_QUEUED => {
                self.pop_waiting(id);
                if let Some(entry) = self.entries.get_mut(&id) {
                    entry.slot.state = STATE_CANCELLED_QUEUED;
                }
                self.ready.push_back(IoCompletion::Cancelled {
                    request_id: id,
                    request,
                });
                true
            }
            STATE_ACTIVE => {
                if let Some(entry) = self.entries.get_mut(&id) {
                    entry.slot.state = STATE_CANCELLED_ACTIVE;
                }
                self.lanes.remove(&LaneKey {
                    lane: slot.lane,
                    order: slot.order,
                    leg: slot.leg,
                });
                match NonZeroU64::new(slot.leg).map(RequestId::new) {
                    Some(leg) => self.io.cancel(leg),
                    None => false,
                }
            }
            STATE_PREEMPTING => {
                if let Some(entry) = self.entries.get_mut(&id) {
                    entry.slot.state = STATE_CANCELLED_ACTIVE;
                }
                true
            }
            _ => false,
        }
    }
}

#[cfg(feature = "tasks")]
impl<I: PriorityCellIo> PreemptiveCellIo<I> {
    /// Wraps a backend that can retain a shared [`PriorityCell`] per request.
    ///
    /// The retained `Arc` is passed back on every admission, including the one
    /// that follows a preemption, so a later `boost_to` keeps being observed
    /// exactly as the shared-priority contract requires.
    #[must_use]
    pub fn with_shared_priority(io: I, limits: PreemptLimits) -> Self {
        let mut io = Self::new(io, limits);
        io.cell_start = shared_start::<I>;
        io.retains_priority = true;
        io
    }

    /// Returns whether this facade retains shared priority cells.
    #[must_use]
    pub const fn retains_priority(&self) -> bool {
        self.retains_priority
    }
}

impl<I: CellIo> CellIo for PreemptiveCellIo<I> {
    type Error = I::Error;

    fn submit(&mut self, request: CellReadRequest) -> Result<RequestId, SubmitError> {
        #[cfg(feature = "tasks")]
        {
            self.admit_request(request, None)
        }
        #[cfg(not(feature = "tasks"))]
        {
            self.admit_request(request)
        }
    }

    fn cancel(&mut self, id: RequestId) -> bool {
        self.cancel_request(id)
    }

    fn in_flight(&self) -> usize {
        self.entries.len()
    }

    fn poll_completion(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<IoCompletion<Self::Error>, Self::Error>> {
        self.poll_shared(cx)
    }
}

#[cfg(feature = "tasks")]
impl<I: PriorityCellIo> PriorityCellIo for PreemptiveCellIo<I> {
    fn submit_with_priority(
        &mut self,
        request: CellReadRequest,
        priority: Arc<PriorityCell>,
    ) -> Result<RequestId, SubmitError> {
        if !self.retains_priority {
            return Err(SubmitError::Provider {
                message: String::from(
                    "preemptive facade requires with_shared_priority for shared submissions",
                ),
            });
        }
        self.admit_request(request, Some(priority))
    }
}
