//! HLOD level selection wired into the world-streaming tick.
//!
//! [`crate::StreamingTickDriver`] owns two request domains that used to be
//! independent: cell-sector refreshes and HLOD level loads. This module holds
//! the half of that unification which is pure policy:
//!
//! * [`TickAdmissionBudget`] / [`TickPool`] — the shared per-frame credit that
//!   both domains draw from, so a switch, a cluster load and a cell read can no
//!   longer be admitted by two independent ceilings that each look affordable.
//! * [`TickAdmissionRecord`] / [`TickDeferralCause`] — the unified admission
//!   decision and the reason a request was not admitted.
//! * [`HlodTickSection`] — the driver-owned HLOD ledger, its cross-frame load
//!   queue and the frame draft that becomes visible only in phase ④.
//!
//! Everything is a sorted map or a statically ordered [`Vec`]; no map is ever
//! iterated for a decision without a total order, so the same input in any
//! order produces bit-identical output.
//!
//! # Accounting rules
//!
//! The pool is a *frame* ledger: it starts empty every tick, charges credit in
//! a total order, and never carries usage into the next tick. One successful
//! [`TickPool::try_reserve`] takes `units` out of the frame credit
//! (`spent`) and records one outstanding reservation (`retained`). A
//! reservation is later either
//!
//! * `consume`d — the work it paid for was really submitted or published, so
//!   the credit stays spent and only `retained` drops, or
//! * `release`d — the work did not happen, so the credit returns to the frame.
//!
//! A rejected strict pass calls [`TickPool::rollback`], which returns every
//! outstanding reservation: `retained()` is then `0` and `spent()` is `0`, so
//! the ledger is bit-identical to its state before the pass.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::cmp::Reverse;

use prism_world_residency::{
    HlodAssetState, HlodRequestKind, HlodStreamingCluster, HlodStreamingConfig, HlodStreamingError,
    HlodStreamingPlan, HlodStreamingSelector, HlodStreamingState, HlodSwitchDirection, HlodUrgency,
    HlodView,
};
use prism_world_stream::SectorId;

/// How a frame reacts to a request that does not fit the shared pool.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TickAdmission {
    /// Keep the frame, defer the request and report why.
    Defer,
    /// Abort the frame before any IO is submitted.
    Strict,
}

/// The shared per-frame admission pool both domains draw from.
///
/// The three `*_units` costs are the exchange rates that let one ceiling cover
/// heterogeneous work: a cluster level load, a displayed-level switch and a
/// cell read all buy a number of units from the same pool. Their sum, not any
/// single domain budget, is what a frame may spend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TickAdmissionBudget {
    /// Total units the pool grants in one frame.
    pub capacity_units: u64,
    /// Units one cell-sector read costs.
    pub sector_read_units: u64,
    /// Units one HLOD level load costs.
    pub load_units: u64,
    /// Units one HLOD displayed-level switch costs.
    pub switch_units: u64,
    /// Reaction to a request that does not fit.
    pub admission: TickAdmission,
}

impl TickAdmissionBudget {
    /// A pool that never rejects and never changes a driver that does not use
    /// HLOD: one unit per request against an effectively unbounded capacity.
    pub const UNBOUNDED: Self = Self {
        capacity_units: u64::MAX,
        sector_read_units: 1,
        load_units: 1,
        switch_units: 1,
        admission: TickAdmission::Defer,
    };

    /// Creates a pool with an explicit capacity and the default unit costs.
    #[must_use]
    pub const fn new(capacity_units: u64, admission: TickAdmission) -> Self {
        Self {
            capacity_units,
            admission,
            ..Self::UNBOUNDED
        }
    }

    /// Replaces the per-request unit costs.
    #[must_use]
    pub const fn with_unit_costs(
        mut self,
        sector_read_units: u64,
        load_units: u64,
        switch_units: u64,
    ) -> Self {
        self.sector_read_units = sector_read_units;
        self.load_units = load_units;
        self.switch_units = switch_units;
        self
    }

    /// Returns whether this pool can ever reject a request.
    pub const fn is_unbounded(self) -> bool {
        self.capacity_units == u64::MAX
    }
}

impl Default for TickAdmissionBudget {
    fn default() -> Self {
        Self::UNBOUNDED
    }
}

/// Why one request was not admitted this frame.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TickDeferralCause {
    /// The shared pool had less credit than the request costs.
    PoolExhausted {
        /// Units the request costs.
        required: u64,
        /// Units the pool still had when the request was considered.
        remaining: u64,
    },
    /// The request is already being serviced and is not re-issued.
    InFlight,
    /// A previous attempt failed and the request is in retry backoff.
    Backoff {
        /// Tick the request becomes eligible again.
        retry_at: u64,
    },
}

impl TickDeferralCause {
    /// Returns the stable label used in reasons and reports.
    pub const fn label(self) -> &'static str {
        match self {
            Self::PoolExhausted { .. } => "shared pool exhausted",
            Self::InFlight => "already in flight",
            Self::Backoff { .. } => "retry backoff",
        }
    }
}

/// Which domain a unified admission entry came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TickRequestSource {
    /// A cell-sector refresh owned by the streaming demand queue.
    Sector,
    /// An HLOD level load owned by the cluster queue.
    Cluster,
}

impl TickRequestSource {
    /// Returns the stable label used in reasons and reports.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sector => "sector",
            Self::Cluster => "cluster",
        }
    }
}

/// Stable identity of one unified admission entry.
///
/// The variant order doubles as the cross-domain tie-break: at equal priority
/// and equal deadline a cell read is considered before a cluster load, because
/// the cell read is already inside the IO pipeline and dropping it costs a
/// cancel round trip while a cluster load only costs a queue slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum TickRequestId {
    /// A cell-sector read.
    Sector(SectorId),
    /// One level of one HLOD cluster.
    Cluster {
        /// Stable cluster identity.
        cluster_id: u64,
        /// Level index inside the cluster.
        level: u32,
    },
}

impl TickRequestId {
    /// Returns the domain this identity belongs to.
    pub const fn source(self) -> TickRequestSource {
        match self {
            Self::Sector(_) => TickRequestSource::Sector,
            Self::Cluster { .. } => TickRequestSource::Cluster,
        }
    }
}

/// The unified admission decision for one request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TickAdmissionDecision {
    /// The request may proceed this frame.
    Admitted,
    /// The request stays queued and is eligible again later.
    Deferred(TickDeferralCause),
}

impl TickAdmissionDecision {
    /// Returns whether the request was admitted.
    pub const fn is_admitted(self) -> bool {
        matches!(self, Self::Admitted)
    }

    /// Returns the deferral cause, if the request was deferred.
    pub const fn cause(self) -> Option<TickDeferralCause> {
        match self {
            Self::Admitted => None,
            Self::Deferred(cause) => Some(cause),
        }
    }
}

/// One entry of the unified, priority-ordered admission decision list.
///
/// The list is emitted in the exact order the pool considered the entries, so
/// a host can read the frame's admission order straight off the report instead
/// of reproducing the sort.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TickAdmissionRecord {
    /// Domain of the request.
    pub source: TickRequestSource,
    /// Stable identity of the request.
    pub id: TickRequestId,
    /// Priority class, larger wins. Sector lanes and HLOD urgencies share the
    /// same three top values, so a critical demand and a critical cluster load
    /// compete at the same rank.
    pub priority: u8,
    /// Whether starvation promotion raised this request above its class.
    pub promoted: bool,
    /// Tick the request should be serviced by.
    pub deadline_tick: u64,
    /// Units this request costs.
    pub units: u64,
    /// The decision.
    pub decision: TickAdmissionDecision,
}

/// How many requests of each class were deferred.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TickDeferralTotals {
    /// Requests the shared pool could not afford.
    pub pool: u64,
    /// Requests already in flight.
    pub in_flight: u64,
    /// Requests waiting out a retry backoff.
    pub backoff: u64,
}

impl TickDeferralTotals {
    /// Records one deferral.
    pub fn record(&mut self, cause: TickDeferralCause) {
        match cause {
            TickDeferralCause::PoolExhausted { .. } => {
                self.pool = self.pool.saturating_add(1);
            }
            TickDeferralCause::InFlight => {
                self.in_flight = self.in_flight.saturating_add(1);
            }
            TickDeferralCause::Backoff { .. } => {
                self.backoff = self.backoff.saturating_add(1);
            }
        }
    }

    /// Returns the number of deferred requests.
    pub const fn total(&self) -> u64 {
        self.pool
            .saturating_add(self.in_flight)
            .saturating_add(self.backoff)
    }
}

/// Immutable view of the shared pool, captured once per frame.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TickPoolSnapshot {
    /// Tick the snapshot describes.
    pub tick: u64,
    /// The pool this frame used.
    pub budget: TickAdmissionBudget,
    /// Units charged to the frame.
    pub spent: u64,
    /// Reservations still held when the frame ended.
    pub retained: u64,
    /// Requests the pool admitted.
    pub granted: u64,
    /// Requests the pool refused.
    pub denied: u64,
    /// Reservations a rejection rolled back.
    pub rolled_back: u64,
}

/// The shared per-frame admission pool.
///
/// See the [module documentation](self) for the accounting rules.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TickPool {
    budget: TickAdmissionBudget,
    spent: u64,
    retained: u64,
    granted: u64,
    denied: u64,
    rolled_back: u64,
}

impl TickPool {
    /// Creates an empty pool for one frame.
    pub const fn new(budget: TickAdmissionBudget) -> Self {
        Self {
            budget,
            spent: 0,
            retained: 0,
            granted: 0,
            denied: 0,
            rolled_back: 0,
        }
    }

    /// Returns the pool budget.
    pub const fn budget(&self) -> TickAdmissionBudget {
        self.budget
    }

    /// Returns the units charged to the frame so far.
    pub const fn spent(&self) -> u64 {
        self.spent
    }

    /// Returns the units the frame can still spend.
    pub const fn remaining(&self) -> u64 {
        self.budget.capacity_units.saturating_sub(self.spent)
    }

    /// Returns the number of reservations still held.
    pub const fn retained(&self) -> u64 {
        self.retained
    }

    /// Returns how many requests the pool admitted.
    pub const fn granted(&self) -> u64 {
        self.granted
    }

    /// Returns how many requests the pool refused.
    pub const fn denied(&self) -> u64 {
        self.denied
    }

    /// Returns how many reservations a rejection rolled back.
    pub const fn rolled_back(&self) -> u64 {
        self.rolled_back
    }

    /// Reserves `units` for one request.
    ///
    /// # Errors
    ///
    /// Returns [`TickDeferralCause::PoolExhausted`] when the frame has less
    /// credit left than the request costs. A refused request changes no field
    /// of the pool except `denied`, so a failed reserve never silently spends.
    pub fn try_reserve(&mut self, units: u64) -> Result<(), TickDeferralCause> {
        let remaining = self.remaining();
        if units > remaining {
            self.denied = self.denied.saturating_add(1);
            return Err(TickDeferralCause::PoolExhausted {
                required: units,
                remaining,
            });
        }
        self.spent = self.spent.saturating_add(units);
        self.retained = self.retained.saturating_add(1);
        self.granted = self.granted.saturating_add(1);
        Ok(())
    }

    /// Consumes one reservation: its work really happened, so the credit stays
    /// spent and only the outstanding reservation is dropped.
    pub fn consume(&mut self) {
        self.retained = self.retained.saturating_sub(1);
    }

    /// Releases one reservation: its work did not happen, so the credit returns.
    pub fn release(&mut self, units: u64) {
        self.retained = self.retained.saturating_sub(1);
        self.spent = self.spent.saturating_sub(units);
    }

    /// Releases every outstanding reservation and counts them.
    pub fn rollback(&mut self) {
        self.rolled_back = self.rolled_back.saturating_add(self.retained);
        self.retained = 0;
        self.spent = 0;
    }

    /// Captures the pool for one frame report.
    pub const fn snapshot(&self, tick: u64) -> TickPoolSnapshot {
        TickPoolSnapshot {
            tick,
            budget: self.budget,
            spent: self.spent,
            retained: self.retained,
            granted: self.granted,
            denied: self.denied,
            rolled_back: self.rolled_back,
        }
    }
}

/// One request in the frame's unified admission order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Offer {
    pub(crate) id: TickRequestId,
    pub(crate) priority: u8,
    pub(crate) promoted: bool,
    pub(crate) deadline_tick: u64,
    pub(crate) units: u64,
}

impl Offer {
    /// Total order over both domains: starvation promotion, then priority
    /// class, then deadline, then the stable identity as a final tie-break.
    /// Because the key ends in a stable identity the order is total, so the
    /// input order can never influence the result.
    pub(crate) fn sort_key(self) -> (Reverse<bool>, Reverse<u8>, u64, TickRequestId) {
        (
            Reverse(self.promoted),
            Reverse(self.priority),
            self.deadline_tick,
            self.id,
        )
    }

    pub(crate) fn record(self, decision: TickAdmissionDecision) -> TickAdmissionRecord {
        TickAdmissionRecord {
            source: self.id.source(),
            id: self.id,
            priority: self.priority,
            promoted: self.promoted,
            deadline_tick: self.deadline_tick,
            units: self.units,
            decision,
        }
    }
}

/// Queue state of one HLOD level the driver admitted but has not published.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodLoadState {
    /// Admitted by nobody yet: waiting for pool credit.
    Pending,
    /// Handed to the host's asset service this frame or in an earlier frame.
    InFlight,
}

/// One outstanding HLOD level load tracked across frames.
///
/// The residency ledger only remembers that a level is `Requested`. The
/// selector never re-issues an identical request, so a request an outer gate
/// dropped would never be retried. This queue is that retry: it is the only
/// reason a deferred cluster load is still serviced on a later frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodLoadEntry {
    /// Stable cluster identity.
    pub cluster_id: u64,
    /// Level index inside the cluster.
    pub level: u32,
    /// Stable asset handle of the level.
    pub asset_key: u64,
    /// Urgency class the request carried when it was first admitted.
    pub urgency: HlodUrgency,
    /// Earliest deadline seen for this level; later frames never push it back.
    pub deadline_tick: u64,
    /// Units one attempt at this level costs.
    pub units: u64,
    /// Tick the level was first requested.
    pub requested_tick: u64,
    /// Whether starvation promotion raised this entry above its class.
    pub promoted: bool,
    /// Queue state.
    pub state: HlodLoadState,
    /// Failed attempts so far.
    pub failures: u32,
    /// Tick the entry becomes eligible again.
    pub retry_at: u64,
}

impl HlodLoadEntry {
    /// Returns the admission priority. Larger wins.
    pub const fn priority(&self) -> u8 {
        self.urgency.priority()
    }

    /// Returns the stable identity of this entry.
    pub const fn id(&self) -> TickRequestId {
        TickRequestId::Cluster {
            cluster_id: self.cluster_id,
            level: self.level,
        }
    }

    fn offer(&self) -> Offer {
        Offer {
            id: self.id(),
            priority: self.priority(),
            promoted: self.promoted,
            deadline_tick: self.deadline_tick,
            units: self.units,
        }
    }
}

/// Per-tick HLOD half of the unified tick report.
///
/// These numbers describe what the tick *attempted*. Cumulative facts that
/// only move when something is really published live in [`HlodTickTotals`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HlodTickStats {
    /// Clusters the frame's input declared.
    pub tracked_clusters: usize,
    /// Clusters with a published display level.
    pub displayed_clusters: usize,
    /// Published ready levels across all clusters.
    pub ready_levels: usize,
    /// Displayed-level switches the plan committed.
    pub switches: u32,
    /// Load requests the plan produced.
    pub loads_requested: u32,
    /// Load requests the shared pool admitted.
    pub loads_admitted: u32,
    /// Release requests the plan produced.
    pub releases: u32,
    /// Digest of the plan, for replay comparison.
    pub plan_digest: Option<u64>,
    /// Work the selector charged for the plan.
    pub work_used: u64,
    /// Whether the plan reached the published ledger in phase ④.
    pub plan_adopted: bool,
    /// Selector error that suppressed the plan this frame.
    pub plan_error: Option<HlodStreamingError>,
    /// Completion reports that matched no requested level.
    pub stale_completions: u32,
    /// Frames in which a live cluster had no ready level to display.
    pub gap_frames: u32,
    /// Loads queued when the frame ended.
    pub queued: usize,
    /// Loads in flight when the frame ended.
    pub in_flight: usize,
    /// Loads the host completed into the published ledger this frame.
    pub completed: u32,
    /// Cluster loads the frame deferred, by cause.
    pub deferred: TickDeferralTotals,
}

/// Cumulative HLOD totals that only advance when a plan is published.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HlodTickTotals {
    /// Ticks whose plan reached the published ledger.
    pub adopted_ticks: u64,
    /// Displayed-level switches published.
    pub switches: u64,
    /// Cluster level loads handed to the host.
    pub loads_admitted: u64,
    /// Cluster level loads the host completed.
    pub loads_completed: u64,
    /// Levels released from the published ledger.
    pub releases: u64,
    /// Frames a live cluster spent without a ready level.
    pub gap_frames: u64,
    /// Cluster loads deferred, by cause.
    pub deferred: TickDeferralTotals,
}

/// One frame of HLOD input: where the view is and which clusters exist.
#[derive(Clone, Copy, Debug)]
pub struct HlodTickInput<'a> {
    /// View origin in HLOD distance units.
    pub view: HlodView,
    /// Clusters eligible for selection this frame.
    pub clusters: &'a [HlodStreamingCluster],
}

impl HlodTickInput<'static> {
    /// The empty input: no cluster exists, so the HLOD half of the tick is a
    /// no-op. [`crate::StreamingTickDriver::tick`] uses this.
    pub const EMPTY: Self = Self {
        view: HlodView::new([0, 0, 0]),
        clusters: &[],
    };
}

/// Static HLOD policy for a driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodTickConfig {
    /// Whether the driver runs the HLOD half of the tick at all.
    pub enabled: bool,
    /// Level-selection policy handed to the residency selector.
    pub selector: HlodStreamingConfig,
    /// Units one level load costs in the shared pool.
    pub load_units: u64,
    /// Ticks a queued load may wait before it is promoted to unpreemptable.
    pub starvation_deadline: u64,
}

impl HlodTickConfig {
    /// Selection policy plus per-request pool costs, enabled.
    #[must_use]
    pub const fn new(selector: HlodStreamingConfig) -> Self {
        Self {
            enabled: true,
            selector,
            load_units: 1,
            starvation_deadline: 4,
        }
    }

    /// A disabled HLOD half, which is what a driver starts with.
    pub const DISABLED: Self = Self {
        enabled: false,
        selector: HlodStreamingConfig::new(
            prism_world_residency::HlodStreamingBudget::new(1, 1, 1, 1),
            0,
            0,
            0,
        ),
        load_units: 1,
        starvation_deadline: 4,
    };

    /// Replaces the per-load pool cost.
    #[must_use]
    pub const fn with_load_units(mut self, load_units: u64) -> Self {
        self.load_units = load_units;
        self
    }

    /// Replaces the starvation deadline.
    #[must_use]
    pub const fn with_starvation_deadline(mut self, starvation_deadline: u64) -> Self {
        self.starvation_deadline = starvation_deadline;
        self
    }
}

impl Default for HlodTickConfig {
    fn default() -> Self {
        Self::DISABLED
    }
}

/// One frame's HLOD draft: derived, admitted, not yet published.
///
/// Every field is a *proposal*. The driver replaces its published ledger with
/// this draft only inside phase ④, after the unified cell/tree transaction
/// returned `Ok`, so a failed frame leaves the published HLOD ledger, the load
/// queue and the cumulative totals bit-identical.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HlodDraft {
    /// Ledger state after this frame's completions and plan.
    pub state: HlodStreamingState,
    /// The selector's plan, when it produced one.
    pub plan: Option<HlodStreamingPlan>,
    /// Selector error that suppressed the plan.
    pub error: Option<HlodStreamingError>,
    /// Clusters the frame's input declared.
    pub present: BTreeSet<u64>,
    /// Displayed-level switches the plan committed.
    pub switches: u32,
    /// Release requests the plan produced.
    pub releases: u32,
    /// The queue this frame would publish.
    pub queue: BTreeMap<(u64, u32), HlodLoadEntry>,
    /// Completions that could not be applied because the cluster was absent.
    pub unresolved_completions: Vec<(u64, u32)>,
    /// Completion reports that matched no requested level.
    pub stale_completions: u32,
    /// Completions this frame actually applied to the ledger.
    pub applied_completions: u32,
}

impl HlodDraft {
    /// Returns the display change of one cluster in this plan, if any.
    pub fn switch_of(&self, cluster_id: u64) -> Option<(Option<u32>, u32, HlodSwitchDirection)> {
        let plan = self.plan.as_ref()?;
        plan.switches().find_map(|decision| {
            if decision.cluster_id != cluster_id {
                return None;
            }
            match decision.reason {
                prism_world_residency::HlodDecisionReason::Switched {
                    from,
                    to,
                    direction,
                } => Some((from, to, direction)),
                _ => None,
            }
        })
    }
}

/// The driver-owned HLOD half of the unified tick.
#[derive(Clone, Debug)]
pub struct HlodTickSection {
    config: HlodTickConfig,
    selector: Option<HlodStreamingSelector>,
    config_error: Option<HlodStreamingError>,
    state: HlodStreamingState,
    queue: BTreeMap<(u64, u32), HlodLoadEntry>,
    completions: Vec<(u64, u32)>,
    totals: HlodTickTotals,
    epoch: u64,
}

impl HlodTickSection {
    /// Builds the section for `config`.
    pub fn new(config: HlodTickConfig) -> Self {
        let (selector, config_error) = if config.enabled {
            match HlodStreamingSelector::new(config.selector) {
                Ok(selector) => (Some(selector), None),
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };
        Self {
            config,
            selector,
            config_error,
            state: HlodStreamingState::new(),
            queue: BTreeMap::new(),
            completions: Vec::new(),
            totals: HlodTickTotals::default(),
            epoch: 0,
        }
    }

    /// Returns the section configuration.
    pub const fn config(&self) -> HlodTickConfig {
        self.config
    }

    /// Returns the published ledger.
    pub const fn state(&self) -> &HlodStreamingState {
        &self.state
    }

    /// Returns the published load queue in stable order.
    pub fn queue(&self) -> Vec<HlodLoadEntry> {
        self.queue.values().copied().collect()
    }

    /// Returns the cumulative totals.
    pub const fn totals(&self) -> HlodTickTotals {
        self.totals
    }

    /// Returns the configuration error that disables selection, if any.
    pub const fn config_error(&self) -> Option<HlodStreamingError> {
        self.config_error
    }

    /// Returns whether the section takes part in ticks.
    pub const fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Returns the published display level of one cluster.
    pub fn display_level(&self, cluster_id: u64) -> Option<u32> {
        self.state.display_level(cluster_id)
    }

    /// Returns the published ready levels of one cluster in ascending order.
    pub fn ready_levels(&self, cluster_id: u64) -> Vec<u32> {
        match self.state.cluster(cluster_id) {
            Some(residency) => residency.ready_levels().collect(),
            None => Vec::new(),
        }
    }

    /// Seeds a level the host already has resident, before the first tick.
    ///
    /// A cluster that is never seeded has no display level, so the no-gap rule
    /// has nothing to preserve; seeding level `0` from the coarsest available
    /// representation is how a host establishes the first non-empty state.
    ///
    /// # Errors
    ///
    /// Returns [`HlodStreamingError::UnexpectedCompletion`] when the level is
    /// outside the cluster's declaration.
    pub fn seed_ready(
        &mut self,
        cluster: &HlodStreamingCluster,
        level: u32,
    ) -> Result<(), HlodStreamingError> {
        self.state.insert_ready(cluster, level)
    }

    /// Queues one completed level load for the next tick to publish.
    ///
    /// The host's asset service calls this after it finishes a load it was
    /// handed through [`HlodTickStats::loads_admitted`]. Nothing is published
    /// here: the completion is applied to the draft in phase ① and reaches the
    /// ledger only through a successful phase ④.
    pub fn complete(&mut self, cluster_id: u64, level: u32) {
        let key = (cluster_id, level);
        // Keep this frame's completion list sorted and duplicate-free so the
        // published state cannot depend on the order the host reported them.
        match self.completions.binary_search(&key) {
            Ok(_) => {}
            Err(index) => self.completions.insert(index, key),
        }
    }

    /// Derives this frame's draft without touching any published state.
    pub fn draft(&self, tick: u64, input: HlodTickInput<'_>) -> HlodDraft {
        let mut state = self.state.clone();
        let present: BTreeSet<u64> = input
            .clusters
            .iter()
            .map(HlodStreamingCluster::id)
            .collect();
        let mut unresolved = Vec::new();
        let mut stale = 0u32;
        let mut applied = 0u32;
        for key in &self.completions {
            match input.clusters.iter().find(|cluster| cluster.id() == key.0) {
                None => unresolved.push(*key),
                Some(cluster) => {
                    if state.mark_ready(cluster, key.1).is_err() {
                        stale = stale.saturating_add(1);
                    } else {
                        applied = applied.saturating_add(1);
                    }
                }
            }
        }

        let mut error = self.config_error;
        let mut plan = None;
        if let Some(selector) = &self.selector {
            match selector.plan(tick, input.view, input.clusters, &mut state) {
                Ok(derived) => plan = Some(derived),
                Err(failure) => error = Some(failure),
            }
        }

        let mut queue = self.queue.clone();
        let mut switches = 0u32;
        let mut releases = 0u32;
        if let Some(derived) = &plan {
            switches = derived.switches().count() as u32;
            for request in &derived.requests {
                if request.kind == HlodRequestKind::Release {
                    releases = releases.saturating_add(1);
                    queue.remove(&(request.cluster_id, request.level));
                    continue;
                }
                let key = (request.cluster_id, request.level);
                let units = self.config.load_units;
                match queue.get_mut(&key) {
                    // A queued level keeps its original deadline: a later frame
                    // must never be able to push a starving load backwards.
                    Some(entry) => {
                        entry.deadline_tick = entry.deadline_tick.min(request.deadline_tick);
                        entry.urgency = request.urgency;
                        entry.asset_key = request.asset_key;
                    }
                    None => {
                        queue.insert(
                            key,
                            HlodLoadEntry {
                                cluster_id: request.cluster_id,
                                level: request.level,
                                asset_key: request.asset_key,
                                urgency: request.urgency,
                                deadline_tick: request.deadline_tick,
                                units,
                                requested_tick: tick,
                                promoted: false,
                                state: HlodLoadState::Pending,
                                failures: 0,
                                retry_at: tick,
                            },
                        );
                    }
                }
            }
        }

        // The published ledger is the authority on what is still wanted: a
        // level that is no longer `Requested` either completed or was released,
        // so its queue entry is moot either way.
        queue.retain(|key, _| match state.cluster(key.0) {
            // A cluster the frame did not declare cannot be judged by the
            // selector, so its entry is parked instead of resolved.
            None if !present.contains(&key.0) => true,
            None => false,
            Some(residency) => residency.state_of(key.1) == Some(HlodAssetState::Requested),
        });
        // Promotion is a pure function of age, so it must be recomputed every
        // frame instead of being latched into the entry.
        for entry in queue.values_mut() {
            entry.promoted =
                tick.saturating_sub(entry.requested_tick) >= self.config.starvation_deadline;
        }

        HlodDraft {
            state,
            plan,
            error,
            present,
            switches,
            releases,
            queue,
            unresolved_completions: unresolved,
            stale_completions: stale,
            applied_completions: applied,
        }
    }

    /// Builds this frame's cluster offers in the unified admission order.
    ///
    /// Entries that cannot be offered at all come back in the second list with
    /// the cause that already decides them, so every queued load has an
    /// explanation in the report: either it is competing for pool credit or it
    /// is waiting on a load that is already in flight, or on its own backoff.
    pub(crate) fn offers(
        &self,
        draft: &HlodDraft,
        tick: u64,
    ) -> (Vec<Offer>, Vec<(Offer, TickDeferralCause)>) {
        let mut offers = Vec::new();
        let mut settled = Vec::new();
        for entry in draft.queue.values() {
            if !draft.present.contains(&entry.cluster_id) {
                continue;
            }
            if entry.state == HlodLoadState::InFlight {
                settled.push((entry.offer(), TickDeferralCause::InFlight));
                continue;
            }
            if entry.retry_at > tick {
                settled.push((
                    entry.offer(),
                    TickDeferralCause::Backoff {
                        retry_at: entry.retry_at,
                    },
                ));
                continue;
            }
            offers.push(entry.offer());
        }
        offers.sort_unstable_by_key(|offer| offer.sort_key());
        settled.sort_unstable_by_key(|(offer, cause)| (offer.sort_key(), *cause));
        (offers, settled)
    }

    /// Marks `admitted` entries in the draft's queue as handed to the host.
    pub fn mark_admitted(&self, draft: &mut HlodDraft, admitted: &[TickRequestId]) {
        for id in admitted {
            let TickRequestId::Cluster { cluster_id, level } = id else {
                continue;
            };
            if let Some(entry) = draft.queue.get_mut(&(*cluster_id, *level)) {
                entry.state = HlodLoadState::InFlight;
            }
        }
    }

    /// Publishes a successful draft into the driver's ledger.
    pub fn publish(&mut self, draft: HlodDraft) {
        let switches = draft.switches;
        let releases = draft.releases;
        self.state = draft.state;
        self.queue = draft.queue;
        self.completions = draft.unresolved_completions;
        self.epoch = self.epoch.saturating_add(1);
        self.totals.adopted_ticks = self.totals.adopted_ticks.saturating_add(1);
        self.totals.switches = self.totals.switches.saturating_add(switches as u64);
        self.totals.releases = self.totals.releases.saturating_add(releases as u64);
    }

    /// Returns how many times a draft reached the published ledger.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Records how many completions the frame applied.
    pub fn note_completed(&mut self, completed: u32) {
        self.totals.loads_completed = self.totals.loads_completed.saturating_add(completed as u64);
    }

    /// Records how many loads the pool admitted for the published frame.
    pub fn note_admitted(&mut self, admitted: u64) {
        self.totals.loads_admitted = self.totals.loads_admitted.saturating_add(admitted);
    }

    /// Records the frame's deferrals in the cumulative totals.
    pub fn note_deferred(&mut self, deferred: TickDeferralTotals) {
        self.totals.deferred.pool = self.totals.deferred.pool.saturating_add(deferred.pool);
        self.totals.deferred.in_flight = self
            .totals
            .deferred
            .in_flight
            .saturating_add(deferred.in_flight);
        self.totals.deferred.backoff = self
            .totals
            .deferred
            .backoff
            .saturating_add(deferred.backoff);
    }

    /// Records whether the frame left a live cluster without a ready level.
    pub fn note_gap(&mut self, gapped: bool) {
        if gapped {
            self.totals.gap_frames = self.totals.gap_frames.saturating_add(1);
        }
    }

    /// Counts the published state for the frame report.
    pub fn count(&self, input: HlodTickInput<'_>) -> (usize, usize, usize, bool) {
        let mut displayed = 0usize;
        let mut ready = 0usize;
        let mut gapped = false;
        for cluster in input.clusters {
            if let Some(residency) = self.state.cluster(cluster.id()) {
                let levels = residency.ready_levels().count();
                ready = ready.saturating_add(levels);
                if residency.display_level().is_some() {
                    displayed = displayed.saturating_add(1);
                    if levels == 0 {
                        gapped = true;
                    }
                }
            }
        }
        (input.clusters.len(), displayed, ready, gapped)
    }
}
