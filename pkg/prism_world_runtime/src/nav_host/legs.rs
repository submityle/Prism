//! Multi-leg requests: waypoint lists, per-leg records, and the leg cache.
//!
//! A waypoint list is not a path with extra corners. Each leg is a separate point-to-point
//! query against the same resident window, and the legs are only stitched after every one
//! of them has been answered, so a mover never consumes a prefix the host cannot finish.
//! Two properties follow from that and are load-bearing here:
//!
//! * a leg that needs tiles stops nothing — the request keeps planning the remaining legs
//!   so the demands of the whole request are registered in one call, and the legs already
//!   solved are reported back instead of being thrown away;
//! * a leg that fails outright is reported on its own ([`super::NavHostError::Leg`]), with
//!   the leg index, because "which span is impossible" is the only thing that tells the
//!   caller whether a different waypoint would help.
//!
//! # The leg cache
//!
//! The cache is keyed by the two endpoint cells and validated against the `(tile, source)`
//! pairs the leg actually touched, so a leg whose grids were invalidated or rebuilt at a
//! different source is never served from the cache. Its byte accounting is deliberately
//! separate from the query budget: a hit spends nothing, which is the entire point of
//! keeping it, while a miss is charged exactly like an uncached leg.
//!
//! Source lists are stored rather than hashed so two runs over the same host compare
//! equal field by field: the cache is part of the deterministic state.

use alloc::vec::Vec;

use prism_world_terrain::{NavCell, NavQueryLimits, NavSource, TileKey};

use super::contract::NavSeamContract;
use super::{
    NavHostError, NavHostPath, NavSeamCrossing, NavTileCell, NavTileNeed, NavTileSegment,
    NAV_HOST_LEG_RECORD_BYTES, NAV_HOST_LEG_SEGMENT_BYTES, NAV_PATH_CELL_BYTES,
};

/// Whether a route request asks the host to shortcut its legs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NavSmoothing {
    /// Return the grids' own paths unchanged.
    #[default]
    Off,
    /// Shortcut each in-tile segment through its own grid.
    PerSegment,
}

impl NavSmoothing {
    /// True when the caller asked for any smoothing at all.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::PerSegment)
    }
}

/// What a route request did about smoothing.
///
/// A degraded leg is not a failed request: the leg keeps its unsmoothed path and the
/// counters say why the shortcut was refused. That asymmetry is deliberate — smoothing is
/// an optimisation, so it must never be able to refuse a route that exists.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NavSmoothingReport {
    pub(crate) requested: NavSmoothing,
    pub(crate) smoothed: u32,
    pub(crate) degraded_budget: u32,
    pub(crate) degraded_refused: u32,
    pub(crate) probes: usize,
    pub(crate) work_units: usize,
    pub(crate) cost_before: u64,
    pub(crate) cost_after: u64,
}

impl NavSmoothingReport {
    /// The smoothing the request asked for.
    #[must_use]
    pub const fn requested(&self) -> NavSmoothing {
        self.requested
    }

    /// Segments that were shortened.
    #[must_use]
    pub const fn smoothed(&self) -> u32 {
        self.smoothed
    }

    /// Segments kept unsmoothed because a budget ran out.
    #[must_use]
    pub const fn degraded_budget(&self) -> u32 {
        self.degraded_budget
    }

    /// Segments kept unsmoothed because the result failed an invariant.
    #[must_use]
    pub const fn degraded_refused(&self) -> u32 {
        self.degraded_refused
    }

    /// Segments kept unsmoothed, for any reason.
    #[must_use]
    pub const fn degraded(&self) -> u32 {
        self.degraded_budget.saturating_add(self.degraded_refused)
    }

    /// Path cells the successful smoothing passes expanded.
    #[must_use]
    pub const fn probes(&self) -> usize {
        self.probes
    }

    /// Work units the successful smoothing passes spent.
    #[must_use]
    pub const fn work_units(&self) -> usize {
        self.work_units
    }

    /// Route cost before smoothing.
    #[must_use]
    pub const fn cost_before(&self) -> u64 {
        self.cost_before
    }

    /// Route cost after smoothing, never larger than [`Self::cost_before`].
    #[must_use]
    pub const fn cost_after(&self) -> u64 {
        self.cost_after
    }
}

/// One served leg of a multi-leg route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavRouteLeg {
    index: u32,
    start: NavTileCell,
    goal: NavTileCell,
    cost: u64,
    cells: u32,
    cached: bool,
}

impl NavRouteLeg {
    pub(crate) const fn new(
        index: u32,
        start: NavTileCell,
        goal: NavTileCell,
        cost: u64,
        cells: u32,
        cached: bool,
    ) -> Self {
        Self {
            index,
            start,
            goal,
            cost,
            cells,
            cached,
        }
    }

    /// Zero-based position of this leg in the request.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// First endpoint of the leg.
    #[must_use]
    pub const fn start(self) -> NavTileCell {
        self.start
    }

    /// Second endpoint of the leg.
    #[must_use]
    pub const fn goal(self) -> NavTileCell {
        self.goal
    }

    /// Cost of the leg alone.
    #[must_use]
    pub const fn cost(self) -> u64 {
        self.cost
    }

    /// Cells the leg occupies, counted with its shared endpoints.
    #[must_use]
    pub const fn cells(self) -> u32 {
        self.cells
    }

    /// True when the leg came from the cache instead of a fresh search.
    #[must_use]
    pub const fn cached(self) -> bool {
        self.cached
    }
}

/// A route through a list of waypoints.
///
/// Legs are point-to-point spans between consecutive waypoints: with `w` waypoints the
/// request asks for `w + 1` legs. Consecutive duplicate waypoints are folded first, so a
/// list that repeats a cell does not ask for a zero-length leg.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NavHostRouteRequest {
    start: NavTileCell,
    waypoints: Vec<NavTileCell>,
    goal: NavTileCell,
    limits: NavQueryLimits,
    smoothing: NavSmoothing,
    contracts: Vec<NavSeamContract>,
}

impl NavHostRouteRequest {
    /// Builds a direct request: no waypoints, no smoothing, no seam contracts.
    #[must_use]
    pub fn new(start: NavTileCell, goal: NavTileCell, limits: NavQueryLimits) -> Self {
        Self {
            start,
            waypoints: Vec::new(),
            goal,
            limits,
            smoothing: NavSmoothing::Off,
            contracts: Vec::new(),
        }
    }

    /// Appends one waypoint, in visit order.
    #[must_use]
    pub fn with_waypoint(mut self, waypoint: NavTileCell) -> Self {
        self.waypoints.push(waypoint);
        self
    }

    /// Appends several waypoints, in visit order.
    #[must_use]
    pub fn with_waypoints(mut self, waypoints: &[NavTileCell]) -> Self {
        self.waypoints.extend_from_slice(waypoints);
        self
    }

    /// Replaces the smoothing mode.
    #[must_use]
    pub fn with_smoothing(mut self, smoothing: NavSmoothing) -> Self {
        self.smoothing = smoothing;
        self
    }

    /// Declares the relation between one pair of neighbours sampled at different levels.
    #[must_use]
    pub fn with_contract(mut self, contract: NavSeamContract) -> Self {
        self.contracts.push(contract);
        self
    }

    /// Declares several resampling contracts.
    #[must_use]
    pub fn with_contracts(mut self, contracts: &[NavSeamContract]) -> Self {
        self.contracts.extend_from_slice(contracts);
        self
    }

    /// First endpoint.
    #[must_use]
    pub const fn start(&self) -> NavTileCell {
        self.start
    }

    /// Waypoints, in visit order.
    #[must_use]
    pub fn waypoints(&self) -> &[NavTileCell] {
        &self.waypoints
    }

    /// Final endpoint.
    #[must_use]
    pub const fn goal(&self) -> NavTileCell {
        self.goal
    }

    /// In-tile limits for each leg.
    #[must_use]
    pub const fn limits(&self) -> NavQueryLimits {
        self.limits
    }

    /// Requested smoothing.
    #[must_use]
    pub const fn smoothing(&self) -> NavSmoothing {
        self.smoothing
    }

    /// Declared resampling contracts.
    #[must_use]
    pub fn contracts(&self) -> &[NavSeamContract] {
        &self.contracts
    }

    /// Legs this request asks for, before duplicate folding.
    #[must_use]
    pub fn leg_count(&self) -> usize {
        self.waypoints.len().saturating_add(1)
    }

    /// The endpoint pairs the request asks for, with duplicates folded and zero-length
    /// legs dropped.
    pub(crate) fn legs(&self) -> Vec<(NavTileCell, NavTileCell)> {
        let mut legs: Vec<(NavTileCell, NavTileCell)> = Vec::new();
        let mut previous = self.start;
        for waypoint in self.waypoints.iter().copied() {
            if waypoint != previous {
                legs.push((previous, waypoint));
                previous = waypoint;
            }
        }
        if self.goal != previous {
            legs.push((previous, self.goal));
        }
        if legs.is_empty() {
            // A request that starts and ends at the same cell is still one leg: the caller
            // asked for a path, and the answer is the single cell it already stands on.
            legs.push((self.start, self.goal));
        }
        legs
    }
}

/// A served multi-leg route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NavRoutePath {
    path: NavHostPath,
    legs: Vec<NavRouteLeg>,
    smoothing: NavSmoothingReport,
}

impl NavRoutePath {
    pub(crate) fn new(
        path: NavHostPath,
        legs: Vec<NavRouteLeg>,
        smoothing: NavSmoothingReport,
    ) -> Self {
        Self {
            path,
            legs,
            smoothing,
        }
    }

    /// Tiles the stitched route passes through, in visit order and deduplicated.
    #[must_use]
    pub fn tiles(&self) -> &[TileKey] {
        self.path.tiles()
    }

    /// In-tile segments, one per distinct tile visit.
    #[must_use]
    pub fn segments(&self) -> &[NavTileSegment] {
        self.path.segments()
    }

    /// Seam crossings, one fewer than the segments.
    #[must_use]
    pub fn crossings(&self) -> &[NavSeamCrossing] {
        self.path.crossings()
    }

    /// Total cost.
    #[must_use]
    pub const fn cost(&self) -> u64 {
        self.path.cost()
    }

    /// Expansions charged to the request.
    #[must_use]
    pub const fn expanded(&self) -> usize {
        self.path.expanded()
    }

    /// Work units charged to the request.
    #[must_use]
    pub const fn work_units(&self) -> usize {
        self.path.work_units()
    }

    /// High-level nodes the request materialised.
    #[must_use]
    pub const fn nodes(&self) -> usize {
        self.path.nodes()
    }

    /// Grid resolutions served from the resident window.
    #[must_use]
    pub const fn cache_hits(&self) -> usize {
        self.path.cache_hits()
    }

    /// Grid resolutions that found no grid.
    #[must_use]
    pub const fn cache_misses(&self) -> usize {
        self.path.cache_misses()
    }

    /// Bytes charged to the request.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.path.bytes()
    }

    /// Path cells across all segments.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.path.cell_count()
    }

    /// Per-leg records, in visit order.
    #[must_use]
    pub fn legs(&self) -> &[NavRouteLeg] {
        &self.legs
    }

    /// What smoothing did.
    #[must_use]
    pub const fn smoothing(&self) -> NavSmoothingReport {
        self.smoothing
    }

    /// Legs served from the cache.
    #[must_use]
    pub fn cached_legs(&self) -> usize {
        self.legs.iter().filter(|leg| leg.cached()).count()
    }
}

/// What one multi-leg request produced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NavRouteAnswer {
    /// Every leg was served and stitched.
    Ready(NavRoutePath),
    /// At least one leg needs tiles before the request can be served.
    ///
    /// The legs solved so far are reported, not discarded: a retry after the demanded
    /// tiles arrive reuses their cache entries instead of searching them again.
    NeedsTiles {
        /// Tiles the request needs, deduplicated across legs and in tile order.
        tiles: Vec<NavTileNeed>,
        /// Legs that were served before the request could not continue.
        legs: Vec<NavRouteLeg>,
        /// Zero-based indices of the legs still pending, in ascending order.
        pending: Vec<u32>,
    },
}

impl NavRouteAnswer {
    /// The served route, if every leg was served.
    #[must_use]
    pub const fn path(&self) -> Option<&NavRoutePath> {
        match self {
            Self::Ready(path) => Some(path),
            Self::NeedsTiles { .. } => None,
        }
    }

    /// The tiles the request still needs.
    #[must_use]
    pub fn needs(&self) -> &[NavTileNeed] {
        match self {
            Self::Ready(_) => &[],
            Self::NeedsTiles { tiles, .. } => tiles,
        }
    }

    /// The legs served so far, whether the request completed or not.
    #[must_use]
    pub fn legs(&self) -> &[NavRouteLeg] {
        match self {
            Self::Ready(path) => path.legs(),
            Self::NeedsTiles { legs, .. } => legs,
        }
    }

    /// The legs still pending, in ascending order.
    #[must_use]
    pub fn pending(&self) -> &[u32] {
        match self {
            Self::Ready(_) => &[],
            Self::NeedsTiles { pending, .. } => pending,
        }
    }

    /// True when the answer is a complete route.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }
}

/// What the leg cache has done so far.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NavLegCacheStats {
    /// Legs served from the cache.
    pub hits: u64,
    /// Legs whose key was absent.
    pub misses: u64,
    /// Cached legs that were found but could not be used.
    ///
    /// A record is rejected when a grid it touched was invalidated or rebuilt at a
    /// different source, or when its path exceeds the limits of the current request.
    /// Rejected legs are planned again, so they are counted twice: once here and once as
    /// a miss.
    pub rejected: u64,
    /// Records currently held.
    pub entries: u64,
    /// Bytes those records account for.
    pub bytes: u64,
    /// Records dropped to stay inside the cache budgets.
    pub evicted: u64,
}

impl NavLegCacheStats {
    /// Hits divided by lookups, in tenths of a percent, or `None` before any lookup.
    #[must_use]
    pub fn hit_rate_permille(&self) -> Option<u64> {
        let lookups = self.hits.saturating_add(self.misses);
        if lookups == 0 {
            return None;
        }
        Some(self.hits.saturating_mul(1000) / lookups)
    }
}

/// Cache key: the two endpoint cells, each with its owning tile.
///
/// Spelled as a tuple of ordered parts because [`NavTileCell`] is not `Ord`; the tile
/// first keeps the ordering stable and readable.
pub(crate) type NavLegKey = (TileKey, NavCell, TileKey, NavCell);

/// Builds the cache key of a leg.
pub(crate) const fn leg_key(start: NavTileCell, goal: NavTileCell) -> NavLegKey {
    (start.tile(), start.cell(), goal.tile(), goal.cell())
}

/// One cached leg.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NavLegRecord {
    path: NavHostPath,
    touches: Vec<(TileKey, NavSource)>,
    seq: u64,
    bytes: usize,
}

impl NavLegRecord {
    /// The cached, unsmoothed leg path.
    pub(crate) fn path(&self) -> &NavHostPath {
        &self.path
    }

    /// The `(tile, source)` pairs this leg read, in ascending tile order.
    pub(crate) fn touches(&self) -> &[(TileKey, NavSource)] {
        &self.touches
    }

    /// Bytes this record accounts for.
    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Insertion order, used to evict the oldest record first.
    pub(crate) const fn seq(&self) -> u64 {
        self.seq
    }
}

/// One leg record a plan wants committed to the cache.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NavLegInsert {
    /// Cache key of the leg.
    pub(crate) key: NavLegKey,
    /// The unsmoothed leg path, exactly as the search produced it.
    pub(crate) path: NavHostPath,
    /// The `(tile, source)` pairs the leg read.
    pub(crate) touches: Vec<(TileKey, NavSource)>,
}

/// What a plan did to the cache, waiting to be committed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct NavLegHint {
    /// Hits to add.
    pub(crate) hits: u64,
    /// Lookups that found nothing.
    pub(crate) misses: u64,
    /// Lookups that found a record they could not use.
    pub(crate) rejected: u64,
}

/// Single-flight counters that the host owns.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct NavLegCounters {
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) rejected: u64,
    pub(crate) evicted: u64,
}

/// Bounded leg cache.
#[derive(Clone, Debug, Default)]
pub(crate) struct NavLegCache {
    records: alloc::collections::BTreeMap<NavLegKey, NavLegRecord>,
    next_seq: u64,
    bytes: usize,
    counters: NavLegCounters,
}

impl NavLegCache {
    /// Current statistics.
    pub(crate) fn stats(&self) -> NavLegCacheStats {
        NavLegCacheStats {
            hits: self.counters.hits,
            misses: self.counters.misses,
            rejected: self.counters.rejected,
            entries: self.records.len() as u64,
            bytes: self.bytes as u64,
            evicted: self.counters.evicted,
        }
    }

    /// Reads a record without touching the counters; the caller decides whether the
    /// record is usable and reports a hit or a rejection.
    pub(crate) fn lookup(&self, key: &NavLegKey) -> Option<&NavLegRecord> {
        self.records.get(key)
    }

    /// Adds a plan's lookups to the counters.
    pub(crate) fn absorb(&mut self, hint: NavLegHint) {
        self.counters.hits = self.counters.hits.saturating_add(hint.hits);
        self.counters.misses = self.counters.misses.saturating_add(hint.misses);
        self.counters.rejected = self.counters.rejected.saturating_add(hint.rejected);
    }

    /// Inserts one record and evicts the oldest records until the cache fits its budgets.
    ///
    /// The budgets are a pressure valve, not a refusal: a leg that cannot be kept is
    /// simply not cached, and the query it belongs to is unaffected.
    pub(crate) fn insert(
        &mut self,
        key: NavLegKey,
        path: NavHostPath,
        touches: Vec<(TileKey, NavSource)>,
        max_legs: usize,
        max_bytes: usize,
    ) {
        let cells = path.cell_count();
        let segments = path.segments().len();
        let bytes = NAV_HOST_LEG_RECORD_BYTES
            .saturating_add(cells.saturating_mul(NAV_PATH_CELL_BYTES))
            .saturating_add(segments.saturating_mul(NAV_HOST_LEG_SEGMENT_BYTES));
        if bytes > max_bytes || max_legs == 0 {
            // Keeping a record that cannot fit would make every later insert evict it
            // again; refusing it here keeps the accounting honest.
            return;
        }
        let seq = self.next_seq;
        self.next_seq = seq.saturating_add(1);
        if let Some(previous) = self.records.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.bytes());
        }
        let record = NavLegRecord {
            path,
            touches,
            seq,
            bytes,
        };
        self.bytes = self.bytes.saturating_add(bytes);
        self.records.insert(key, record);
        while self.records.len() > max_legs || self.bytes > max_bytes {
            let Some(oldest) = self
                .records
                .iter()
                .min_by_key(|(_, record)| record.seq())
                .map(|(key, _)| *key)
            else {
                break;
            };
            if let Some(record) = self.records.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(record.bytes());
                self.counters.evicted = self.counters.evicted.saturating_add(1);
            }
        }
    }
}

/// Refuses a route request that asks for more legs than the budget allows.
pub(crate) fn check_leg_budget(needed: usize, limit: usize) -> Result<(), NavHostError> {
    if needed > limit {
        return Err(NavHostError::RouteLegLimit { needed, limit });
    }
    Ok(())
}
