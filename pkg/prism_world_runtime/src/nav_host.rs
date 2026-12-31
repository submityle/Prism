//! Cross-tile navigation hosting for the world runtime.
//!
//! A [`NavGrid`] describes exactly one tile: its cells, its criteria, and its
//! components stop at that tile's edge. A mover request, however, is stated in world
//! terms and may begin in one tile and end in another, so *something* has to own the
//! tile set, decide which tiles are resident enough to search, and chain the per-tile
//! searches into one route. This module is that owner.
//!
//! Three properties shape the design.
//!
//! * **Residency is borrowed, never owned by navigation.** The host caches grids by
//!   tile, but it never builds and never loads one. A query that touches a tile with
//!   no grid answers [`NavHostAnswer::NeedsTiles`] and records a demand, so the
//!   streaming layer can satisfy it inside its own tick. Repeating the request merges
//!   into the existing demand record instead of growing a queue, and
//!   [`NavHost::retry`] is the re-entry point for once the tiles have arrived.
//! * **Every budget is checked before the first mutation.** A query first runs as a
//!   read-only plan; only a complete, affordable plan is committed. A refusal
//!   therefore leaves the host byte-for-byte unchanged, which [`NavHost::state`]
//!   makes testable rather than merely claimed.
//! * **Determinism is part of the contract.** Tie-breaking is written down, every
//!   iteration runs over an ordered container, and the same call sequence on the same
//!   host produces the same answer, the same counters, and the same route.
//!
//! Boundary connectivity is *measured*, never assumed: a port exists only when both
//! cells are walkable, both carry a component, and the samples either side of the
//! seam pass the grid's own rise criteria. The seam module documents why that test is
//! the rise rule rather than [`NavGrid::step_traversable`].
//!
//! Nothing here starts a phase, spawns a thread, or wakes itself: all progress happens
//! inside an explicit [`NavHost::query`] or [`NavHost::retry`] call, matching the
//! crate-wide convention that a host only moves when it is stepped.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::fmt;

use prism_world_terrain::{
    path_on_grid, smooth_path, NavCell, NavError, NavGrid, NavPath, NavQueryLimits, NavRequest,
    NavSource, TileEdge, TileKey, NAV_EXPAND_WORK, NAV_PATH_CELL_BYTES,
};

pub(crate) mod contract;
pub(crate) mod resample;
pub(crate) mod seam;

mod chain;
mod legs;
mod route;

pub use contract::{NavSampleReduction, NavSeamContract, NavSeamSide};
pub use legs::{
    NavHostRouteRequest, NavLegCacheStats, NavRouteAnswer, NavRouteLeg, NavRoutePath, NavSmoothing,
    NavSmoothingReport,
};
use route::{PlannedRoute, RouteNode};

/// Version of the cross-tile navigation host contract.
pub const NAV_HOST_VERSION: u32 = 1;

/// Bytes charged for one seam port pair while a query plans.
pub const NAV_HOST_SEAM_PAIR_BYTES: usize = 32;

/// Bytes charged for one high-level route node while a query plans.
pub const NAV_HOST_NODE_BYTES: usize = 24;

/// Work units charged per boundary port scanned while deriving a seam.
pub const NAV_HOST_SEAM_PORT_WORK: usize = 12;

/// Work units charged per high-level node expansion.
pub const NAV_HOST_NODE_WORK: usize = NAV_EXPAND_WORK;

/// Work units charged per fine sample probed while reducing a resampled seam.
pub const NAV_HOST_RESAMPLE_PROBE_WORK: usize = 4;

/// Bytes charged to the leg cache for one cached leg record's own bookkeeping.
pub const NAV_HOST_LEG_RECORD_BYTES: usize = 32;

/// Bytes charged to the leg cache for one cached in-tile segment.
pub const NAV_HOST_LEG_SEGMENT_BYTES: usize = 24;

/// Legs one route request may ask for when nothing else is configured.
pub const NAV_HOST_DEFAULT_ROUTE_LEGS: usize = 64;

/// Leg records the cache may hold when nothing else is configured.
pub const NAV_HOST_DEFAULT_CACHED_LEGS: usize = 8;

/// Bytes the leg cache may hold when nothing else is configured.
pub const NAV_HOST_DEFAULT_LEG_CACHE_BYTES: usize = 16 * 1024;

/// Budgets the host enforces before it changes anything.
///
/// Every field is checked against a closed-form requirement, so a budget that is one
/// unit short refuses the request instead of degrading it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavHostConfig {
    /// Maximum registered tiles: expectations, resident grids, and pending demands.
    pub max_tiles: usize,
    /// Maximum distinct `(tile, component)` nodes one query may discover.
    pub max_high_level_nodes: usize,
    /// Maximum node expansions one query may perform, across high-level and in-tile
    /// searches together.
    pub max_expanded_nodes: usize,
    /// Maximum bytes: resident grids plus one query's planning peak.
    pub max_bytes: usize,
    /// Maximum work units one query may spend on seams, nodes, and in-tile searches.
    pub max_work_units: usize,
    max_route_legs: usize,
    max_cached_legs: usize,
    max_leg_cache_bytes: usize,
}

impl NavHostConfig {
    /// Builds a budget set.
    pub const fn new(
        max_tiles: usize,
        max_high_level_nodes: usize,
        max_expanded_nodes: usize,
        max_bytes: usize,
        max_work_units: usize,
    ) -> Self {
        Self {
            max_tiles,
            max_high_level_nodes,
            max_expanded_nodes,
            max_bytes,
            max_work_units,
            max_route_legs: NAV_HOST_DEFAULT_ROUTE_LEGS,
            max_cached_legs: NAV_HOST_DEFAULT_CACHED_LEGS,
            max_leg_cache_bytes: NAV_HOST_DEFAULT_LEG_CACHE_BYTES,
        }
    }

    /// Replaces the maximum number of legs one route request may ask for.
    ///
    /// A leg is the span between two consecutive waypoints, so a request with `n`
    /// waypoints asks for `n + 1` legs. The default is
    /// [`NAV_HOST_DEFAULT_ROUTE_LEGS`].
    #[must_use]
    pub const fn with_route_legs(mut self, max_route_legs: usize) -> Self {
        self.max_route_legs = max_route_legs;
        self
    }

    /// Replaces the leg cache capacity.
    ///
    /// A zero capacity disables caching without disabling routing: every leg is then
    /// planned from scratch and counted as a miss.
    #[must_use]
    pub const fn with_leg_cache(
        mut self,
        max_cached_legs: usize,
        max_leg_cache_bytes: usize,
    ) -> Self {
        self.max_cached_legs = max_cached_legs;
        self.max_leg_cache_bytes = max_leg_cache_bytes;
        self
    }

    /// Maximum legs one route request may ask for.
    #[must_use]
    pub const fn max_route_legs(&self) -> usize {
        self.max_route_legs
    }

    /// Maximum leg records the cache may hold.
    #[must_use]
    pub const fn max_cached_legs(&self) -> usize {
        self.max_cached_legs
    }

    /// Maximum bytes the leg cache may hold.
    #[must_use]
    pub const fn max_leg_cache_bytes(&self) -> usize {
        self.max_leg_cache_bytes
    }

    /// True when every budget can admit at least one unit of work.
    ///
    /// The leg cache is the exception: a zero capacity means "do not cache", which is a
    /// valid configuration and not a zero budget.
    pub const fn is_valid(&self) -> bool {
        self.max_tiles > 0
            && self.max_high_level_nodes > 0
            && self.max_expanded_nodes > 0
            && self.max_bytes > 0
            && self.max_work_units > 0
            && self.max_route_legs > 0
    }
}

/// Which published grid criterion made two neighbouring tiles incomparable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavSeamField {
    /// Level of detail differs, so the two lattices do not share sample positions.
    Level,
    /// Lattice spacing differs, so the rise-per-run test is not comparable.
    Spacing,
    /// Largest walkable rise differs.
    Step,
    /// Largest walkable slope differs.
    Slope,
}

impl fmt::Display for NavSeamField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Level => "level",
            Self::Spacing => "spacing",
            Self::Step => "maximum step",
            Self::Slope => "maximum slope",
        };
        formatter.write_str(name)
    }
}

/// A refusal from the navigation host.
///
/// Budget variants always carry both sides so a caller can size the next attempt
/// without guessing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NavHostError {
    /// At least one configured budget is zero.
    BudgetInvalid,
    /// The request's own [`NavQueryLimits`] are internally inconsistent.
    LimitsInvalid,
    /// Registering the tile would exceed the tile budget.
    TileLimit {
        /// Tiles the attempt needs.
        needed: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Discovering the node would exceed the high-level node budget.
    HighLevelNodeLimit {
        /// Nodes the attempt needs.
        needed: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Expanding the node would exceed the expansion budget.
    ExpandedLimit {
        /// Expansions the attempt needs.
        needed: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Planning would exceed the byte budget.
    ByteLimit {
        /// Bytes the attempt needs.
        needed: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Planning would exceed the work budget.
    WorkLimit {
        /// Work units the attempt needs.
        needed: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Sizing arithmetic overflowed.
    SizeOverflow,
    /// A bounded reservation was refused by the allocator.
    AllocationFailed,
    /// Two neighbouring grids publish different criteria, so no seam is defined.
    ///
    /// Cross-level seams are refused rather than resampled: the navigation design
    /// forbids resampling a lattice, so a mismatched pair has to be rebuilt, not
    /// guessed at.
    SeamCriteriaMismatch {
        /// Tile whose edge was being traversed.
        from: TileKey,
        /// Neighbouring tile on the other side.
        to: TileKey,
        /// The criterion that differs.
        field: NavSeamField,
    },
    /// The tile geometry could not pair the two sides of a boundary one-to-one.
    SeamIndexMismatch {
        /// Tile whose edge was being traversed.
        from: TileKey,
        /// Neighbouring tile on the other side.
        to: TileKey,
    },
    /// A tile the plan had already accepted lost its grid mid-plan.
    ///
    /// This cannot happen while the host is used through `&mut self`; the variant
    /// exists so the plan never silently skips a tile it promised to search.
    GridMissing {
        /// Tile whose grid is gone.
        tile: TileKey,
    },
    /// An internal route record was inconsistent (node and crossing counts disagree).
    RouteShapeInvalid {
        /// Nodes the broken record held.
        nodes: usize,
    },
    /// An endpoint cell lies outside its tile's grid.
    CellOutOfBounds {
        /// Tile owning the grid.
        tile: TileKey,
        /// Offending cell.
        cell: NavCell,
        /// Cells per axis of that grid.
        cells: u32,
    },
    /// An endpoint cell is not walkable.
    CellBlocked {
        /// Tile owning the grid.
        tile: TileKey,
        /// Offending cell.
        cell: NavCell,
    },
    /// The two endpoints of a single-tile request are in different components.
    Disconnected {
        /// Tile owning both endpoints.
        tile: TileKey,
        /// Component of the start cell.
        start_component: u32,
        /// Component of the goal cell.
        goal_component: u32,
    },
    /// The search exhausted the registered window without reaching the goal.
    NoRoute {
        /// High-level nodes the query materialised.
        nodes: usize,
    },
    /// A retry was asked for while some demanded tiles still have no grid.
    DemandPending {
        /// Tiles still missing, in tile order.
        missing: Vec<TileKey>,
    },
    /// A retry named no tiles, which is not a meaningful call.
    DemandEmpty,
    /// A seam between grids of different levels was declared, but the declaration does
    /// not describe the two resident grids.
    SeamContractMismatch {
        /// Leaving tile.
        from: TileKey,
        /// Entering tile.
        to: TileKey,
        /// First criterion the declaration got wrong.
        field: NavSeamField,
    },
    /// A seam contract asked for a reduction the host does not accept.
    SeamContractUnconservative {
        /// Leaving tile.
        from: TileKey,
        /// Entering tile.
        to: TileKey,
    },
    /// A seam contract's fine/coarse pair is not a whole-number sample ratio.
    SeamContractRatio {
        /// Leaving tile.
        from: TileKey,
        /// Entering tile.
        to: TileKey,
    },
    /// One leg of a route failed; the request as a whole cannot be served.
    Leg {
        /// Zero-based leg that failed.
        leg: u32,
        /// Why that leg failed.
        error: Box<NavHostError>,
    },
    /// A route request asked for more legs than the budget allows.
    RouteLegLimit {
        /// Legs the request asks for.
        needed: usize,
        /// Legs the budget allows.
        limit: usize,
    },
    /// Two consecutive legs do not meet at the cell their shared waypoint names.
    LegJoinMismatch {
        /// Zero-based leg whose first cell is not the previous leg's last cell.
        leg: u32,
    },
    /// A stitched route's segment, tile, and crossing counts disagree.
    ChainShapeInvalid {
        /// Segments the chain holds.
        segments: usize,
        /// Tiles the chain holds.
        tiles: usize,
        /// Crossings the chain holds.
        crossings: usize,
    },
    /// An in-tile search refused the request.
    Tile {
        /// Tile whose grid refused.
        tile: TileKey,
        /// The underlying refusal.
        error: NavError,
    },
}

impl fmt::Display for NavHostError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetInvalid => formatter.write_str("nav host budget has a zero field"),
            Self::LimitsInvalid => formatter.write_str("nav host query limits are inconsistent"),
            Self::TileLimit { needed, limit } => write!(
                formatter,
                "nav host needs {needed} tile entries, budget allows {limit}"
            ),
            Self::HighLevelNodeLimit { needed, limit } => write!(
                formatter,
                "nav host needs {needed} high-level nodes, budget allows {limit}"
            ),
            Self::ExpandedLimit { needed, limit } => write!(
                formatter,
                "nav host needs {needed} expansions, budget allows {limit}"
            ),
            Self::ByteLimit { needed, limit } => write!(
                formatter,
                "nav host needs {needed} bytes, budget allows {limit}"
            ),
            Self::WorkLimit { needed, limit } => write!(
                formatter,
                "nav host needs {needed} work units, budget allows {limit}"
            ),
            Self::SizeOverflow => formatter.write_str("nav host sizing arithmetic overflowed"),
            Self::AllocationFailed => formatter.write_str("nav host allocation was refused"),
            Self::SeamCriteriaMismatch { from, to, field } => write!(
                formatter,
                "nav host seam {from:?}->{to:?} mismatches {field}"
            ),
            Self::SeamIndexMismatch { from, to } => write!(
                formatter,
                "nav host seam {from:?}->{to:?} has no one-to-one sample pairing"
            ),
            Self::GridMissing { tile } => {
                write!(formatter, "nav host lost the grid of {tile:?} mid-plan")
            }
            Self::RouteShapeInvalid { nodes } => {
                write!(formatter, "nav host route record with {nodes} nodes is inconsistent")
            }
            Self::CellOutOfBounds { tile, cell, cells } => write!(
                formatter,
                "nav host cell {cell:?} in {tile:?} lies outside {cells}x{cells}"
            ),
            Self::CellBlocked { tile, cell } => {
                write!(formatter, "nav host cell {cell:?} in {tile:?} is blocked")
            }
            Self::Disconnected {
                tile,
                start_component,
                goal_component,
            } => write!(
                formatter,
                "nav host endpoints in {tile:?} sit in components {start_component} and {goal_component}"
            ),
            Self::NoRoute { nodes } => {
                write!(formatter, "nav host window of {nodes} nodes holds no route")
            }
            Self::DemandPending { missing } => write!(
                formatter,
                "nav host retry still waits for {} tiles",
                missing.len()
            ),
            Self::DemandEmpty => formatter.write_str("nav host retry named no tiles"),
            Self::SeamContractMismatch { from, to, field } => write!(
                formatter,
                "nav host seam contract {from:?}->{to:?} disagrees with {field}"
            ),
            Self::SeamContractUnconservative { from, to } => write!(
                formatter,
                "nav host seam contract {from:?}->{to:?} asks for an unconservative reduction"
            ),
            Self::SeamContractRatio { from, to } => write!(
                formatter,
                "nav host seam contract {from:?}->{to:?} has no whole-number sample ratio"
            ),
            Self::Leg { leg, error } => {
                write!(formatter, "nav host route leg {leg} failed: {error}")
            }
            Self::RouteLegLimit { needed, limit } => write!(
                formatter,
                "nav host route needs {needed} legs, budget allows {limit}"
            ),
            Self::LegJoinMismatch { leg } => write!(
                formatter,
                "nav host route leg {leg} does not start at the previous leg's last cell"
            ),
            Self::ChainShapeInvalid {
                segments,
                tiles,
                crossings,
            } => write!(
                formatter,
                "nav host route chain of {segments} segments, {tiles} tiles, {crossings} crossings is inconsistent"
            ),
            Self::Tile { tile, error } => write!(formatter, "nav host tile {tile:?}: {error}"),
        }
    }
}

impl core::error::Error for NavHostError {}

/// One endpoint cell named together with the tile whose grid owns it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavTileCell {
    tile: TileKey,
    cell: NavCell,
}

impl NavTileCell {
    /// Builds a tile-qualified cell.
    pub const fn new(tile: TileKey, cell: NavCell) -> Self {
        Self { tile, cell }
    }

    /// Tile owning the cell.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// The cell inside that tile.
    #[must_use]
    pub const fn cell(self) -> NavCell {
        self.cell
    }
}

/// A cross-tile navigation request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavHostRequest {
    start: NavTileCell,
    goal: NavTileCell,
    limits: NavQueryLimits,
}

impl NavHostRequest {
    /// Builds a request from two tile-qualified cells and a per-segment limit set.
    ///
    /// `limits` bounds each individual in-tile search (expansions, work, path cells,
    /// path bytes, scratch); the host's [`NavHostConfig`] bounds the query as a whole.
    pub const fn new(start: NavTileCell, goal: NavTileCell, limits: NavQueryLimits) -> Self {
        Self {
            start,
            goal,
            limits,
        }
    }

    /// Where the move begins.
    #[must_use]
    pub const fn start(self) -> NavTileCell {
        self.start
    }

    /// Where the move ends.
    #[must_use]
    pub const fn goal(self) -> NavTileCell {
        self.goal
    }

    /// Per-segment budgets.
    #[must_use]
    pub const fn limits(self) -> NavQueryLimits {
        self.limits
    }
}

/// One in-tile leg of a cross-tile route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NavTileSegment {
    tile: TileKey,
    source: NavSource,
    cells: Vec<NavCell>,
    cost: u64,
    expanded: usize,
    work_units: usize,
}

impl NavTileSegment {
    /// Rebuilds a segment from its parts, used when legs are stitched.
    pub(crate) fn from_parts(
        tile: TileKey,
        source: NavSource,
        cells: &[NavCell],
        cost: u64,
        expanded: usize,
        work_units: usize,
    ) -> Self {
        Self {
            tile,
            source,
            cells: cells.to_vec(),
            cost,
            expanded,
            work_units,
        }
    }

    /// Appends another segment's cells to this one and folds its accounting in.
    ///
    /// Only used when two consecutive legs stay inside the same grid and therefore
    /// describe one visit; the caller has already dropped the shared cell.
    pub(crate) fn extend(
        &mut self,
        cells: &[NavCell],
        cost: u64,
        expanded: usize,
        work_units: usize,
    ) {
        self.cells.extend_from_slice(cells);
        self.cost = self.cost.saturating_add(cost);
        self.expanded = self.expanded.saturating_add(expanded);
        self.work_units = self.work_units.saturating_add(work_units);
    }

    fn from_path(tile: TileKey, path: &NavPath) -> Self {
        Self {
            tile,
            source: path.source(),
            cells: path.cells().to_vec(),
            cost: path.cost(),
            expanded: path.expanded(),
            work_units: path.work_units(),
        }
    }

    /// Tile this leg stays inside.
    #[must_use]
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// Collision source the leg was searched on.
    #[must_use]
    pub const fn source(&self) -> NavSource {
        self.source
    }

    /// Every cell of the leg, endpoints first.
    #[must_use]
    pub fn cells(&self) -> &[NavCell] {
        &self.cells
    }

    /// Cost of the leg, priced by the grid that owns it.
    #[must_use]
    pub const fn cost(&self) -> u64 {
        self.cost
    }

    /// Cells the in-tile search closed.
    #[must_use]
    pub const fn expanded(&self) -> usize {
        self.expanded
    }

    /// Work units the in-tile search charged.
    #[must_use]
    pub const fn work_units(&self) -> usize {
        self.work_units
    }
}

/// One traversed tile boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavSeamCrossing {
    from: TileKey,
    to: TileKey,
    edge: TileEdge,
    from_cell: NavCell,
    to_cell: NavCell,
    cost: u64,
}

impl NavSeamCrossing {
    /// Builds a crossing record.
    pub(crate) const fn new(
        from: TileKey,
        to: TileKey,
        edge: TileEdge,
        from_cell: NavCell,
        to_cell: NavCell,
        cost: u64,
    ) -> Self {
        Self {
            from,
            to,
            edge,
            from_cell,
            to_cell,
            cost,
        }
    }

    /// Tile being left.
    #[must_use]
    pub const fn from(self) -> TileKey {
        self.from
    }

    /// Tile being entered.
    #[must_use]
    pub const fn to(self) -> TileKey {
        self.to
    }

    /// Edge of the tile being left.
    #[must_use]
    pub const fn edge(self) -> TileEdge {
        self.edge
    }

    /// Cell on the leaving side.
    #[must_use]
    pub const fn from_cell(self) -> NavCell {
        self.from_cell
    }

    /// Cell on the entering side.
    #[must_use]
    pub const fn to_cell(self) -> NavCell {
        self.to_cell
    }

    /// Cost of the single boundary step.
    #[must_use]
    pub const fn cost(self) -> u64 {
        self.cost
    }
}

/// A complete cross-tile route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NavHostPath {
    tiles: Vec<TileKey>,
    segments: Vec<NavTileSegment>,
    crossings: Vec<NavSeamCrossing>,
    cost: u64,
    expanded: usize,
    work_units: usize,
    nodes: usize,
    cache_hits: usize,
    cache_misses: usize,
    bytes: usize,
}

impl NavHostPath {
    /// Tiles the route visits, in traversal order.
    #[must_use]
    pub fn tiles(&self) -> &[TileKey] {
        &self.tiles
    }

    /// One leg per visited tile, in traversal order.
    #[must_use]
    pub fn segments(&self) -> &[NavTileSegment] {
        &self.segments
    }

    /// One crossing per boundary the route steps over, in traversal order.
    #[must_use]
    pub fn crossings(&self) -> &[NavSeamCrossing] {
        &self.crossings
    }

    /// Total cost: every leg plus every crossing.
    #[must_use]
    pub const fn cost(&self) -> u64 {
        self.cost
    }

    /// Node expansions this query spent, high-level and in-tile together.
    #[must_use]
    pub const fn expanded(&self) -> usize {
        self.expanded
    }

    /// Work units this query charged.
    #[must_use]
    pub const fn work_units(&self) -> usize {
        self.work_units
    }

    /// High-level nodes this query discovered.
    #[must_use]
    pub const fn nodes(&self) -> usize {
        self.nodes
    }

    /// Distinct tiles this query found resident.
    #[must_use]
    pub const fn cache_hits(&self) -> usize {
        self.cache_hits
    }

    /// Distinct registered tiles this query wanted but found without a grid.
    ///
    /// A tile outside the resident window is counted in neither counter: the loader is not
    /// responsible for it, and counting it would make the statistic depend on how many
    /// neighbours a blocked corridor happens to have.
    #[must_use]
    pub const fn cache_misses(&self) -> usize {
        self.cache_misses
    }

    /// Planning bytes this query charged: seam reservations, node records, and legs.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Total cells across every leg, a cheap upper bound on the mover's work.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.segments
            .iter()
            .map(|segment| segment.cells.len())
            .sum()
    }
}

/// One tile the host needs resident before the request can be served.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavTileNeed {
    tile: TileKey,
    requests: usize,
}

impl NavTileNeed {
    const fn new(tile: TileKey, requests: usize) -> Self {
        Self { tile, requests }
    }

    /// Tile that needs a grid.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// How many queries have asked for this tile so far, counting this one.
    #[must_use]
    pub const fn requests(self) -> usize {
        self.requests
    }
}

/// The host's answer to one request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NavHostAnswer {
    /// The window already held a route.
    Ready(NavHostPath),
    /// At least one involved tile has no grid; the demand is now registered.
    NeedsTiles {
        /// Tiles to load, in tile order.
        tiles: Vec<NavTileNeed>,
    },
}

impl NavHostAnswer {
    /// The route, when the answer is [`NavHostAnswer::Ready`].
    #[must_use]
    pub const fn path(&self) -> Option<&NavHostPath> {
        match self {
            Self::Ready(path) => Some(path),
            Self::NeedsTiles { .. } => None,
        }
    }

    /// The demanded tiles, empty when the answer is ready.
    #[must_use]
    pub fn needs(&self) -> &[NavTileNeed] {
        match self {
            Self::Ready(_) => &[],
            Self::NeedsTiles { tiles } => tiles,
        }
    }

    /// True when the window already held a route.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }
}

/// One tile's outstanding load request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavTileDemand {
    seq: u64,
    requests: usize,
    satisfied: bool,
}

impl NavTileDemand {
    const fn new(seq: u64) -> Self {
        Self {
            seq,
            requests: 1,
            satisfied: false,
        }
    }

    /// Registration order of this demand; repeated requests keep the first value.
    #[must_use]
    pub const fn seq(self) -> u64 {
        self.seq
    }

    /// Queries that asked for this tile.
    #[must_use]
    pub const fn requests(self) -> usize {
        self.requests
    }

    /// True once a retry served a route after the tile arrived.
    #[must_use]
    pub const fn satisfied(self) -> bool {
        self.satisfied
    }
}

/// A demand as reported by [`NavHost::demands`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavTileDemandRecord {
    tile: TileKey,
    demand: NavTileDemand,
}

impl NavTileDemandRecord {
    /// Tile that needs a grid.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// The outstanding demand.
    #[must_use]
    pub const fn demand(self) -> NavTileDemand {
        self.demand
    }

    /// Registration order of the demand.
    #[must_use]
    pub const fn seq(self) -> u64 {
        self.demand.seq
    }

    /// Queries that asked for the tile.
    #[must_use]
    pub const fn requests(self) -> usize {
        self.demand.requests
    }

    /// True once a retry served a route after the tile arrived.
    #[must_use]
    pub const fn satisfied(self) -> bool {
        self.demand.satisfied
    }
}

/// Cumulative accounting of one host.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NavHostStats {
    /// Registered tiles: expectations, grids, and pending demands.
    pub tile_entries: usize,
    /// Registered tiles that hold a grid.
    pub grids: usize,
    /// Bytes held by the resident grids.
    pub resident_bytes: usize,
    /// Demands no retry has served yet.
    pub pending_demands: usize,
    /// Demands a retry has served.
    pub satisfied_demands: usize,
    /// Grids accepted by [`NavHost::install`].
    pub installs: usize,
    /// Grids dropped by an invalidation or a replacing install.
    pub invalidations: usize,
    /// Queries answered with a route.
    pub queries: usize,
    /// Queries answered with a demand.
    pub needs: usize,
    /// Resident tiles served to a query, across every query.
    pub cache_hits: usize,
    /// Registered tiles still without a grid when a query wanted them.
    pub cache_misses: usize,
    /// Node expansions, across every query.
    pub expanded: usize,
    /// Work units, across every query.
    pub work_units: usize,
    /// High-level nodes discovered, across every query.
    pub nodes: usize,
}

/// Every observable field of a host, for equality checks.
///
/// A refusal must leave this unchanged; a deterministic host must reproduce it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NavHostState {
    /// Cumulative counters and residency totals.
    pub stats: NavHostStats,
    /// Resident tile and the source each grid was built from, in tile order.
    pub grid_sources: Vec<(TileKey, NavSource)>,
    /// Outstanding and satisfied demands, in tile order.
    pub demands: Vec<NavTileDemandRecord>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct NavHostCounters {
    installs: usize,
    invalidations: usize,
    queries: usize,
    needs: usize,
    cache_hits: usize,
    cache_misses: usize,
    expanded: usize,
    work_units: usize,
    nodes: usize,
}

/// What the host knows about one tile.
#[derive(Default)]
struct NavTileEntry {
    expected: Option<NavSource>,
    grid: Option<NavGrid>,
    demand: Option<NavTileDemand>,
}

/// Receipt of an accepted expectation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavExpectReceipt {
    tile: TileKey,
    previous: Option<NavSource>,
    expected: NavSource,
    invalidated: bool,
    entries: usize,
}

impl NavExpectReceipt {
    /// Tile whose expectation changed.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Expectation in force before the call.
    #[must_use]
    pub const fn previous(self) -> Option<NavSource> {
        self.previous
    }

    /// Expectation now in force.
    #[must_use]
    pub const fn expected(self) -> NavSource {
        self.expected
    }

    /// True when the cached grid was dropped because its source moved.
    #[must_use]
    pub const fn invalidated(self) -> bool {
        self.invalidated
    }

    /// Registered tiles after the call.
    #[must_use]
    pub const fn entries(self) -> usize {
        self.entries
    }
}

/// Receipt of an accepted grid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavHostInstallReceipt {
    tile: TileKey,
    previous: Option<NavSource>,
    active: NavSource,
    grids: usize,
    resident_bytes: usize,
}

impl NavHostInstallReceipt {
    /// Tile that received the grid.
    #[must_use]
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Source of the grid this install replaced, if any.
    #[must_use]
    pub const fn previous(self) -> Option<NavSource> {
        self.previous
    }

    /// Source of the grid now resident.
    #[must_use]
    pub const fn active(self) -> NavSource {
        self.active
    }

    /// Resident grids after the call.
    #[must_use]
    pub const fn grids(self) -> usize {
        self.grids
    }

    /// Resident bytes after the call.
    #[must_use]
    pub const fn resident_bytes(self) -> usize {
        self.resident_bytes
    }
}

/// Tiles cached grids by tile, records load demands, and serves cross-tile routes.
pub struct NavHost {
    config: NavHostConfig,
    tiles: BTreeMap<TileKey, NavTileEntry>,
    counters: NavHostCounters,
    legs: legs::NavLegCache,
    next_demand_seq: u64,
}

impl NavHost {
    /// Builds an empty host.
    ///
    /// # Errors
    ///
    /// [`NavHostError::BudgetInvalid`] when any budget is zero.
    pub fn new(config: NavHostConfig) -> Result<Self, NavHostError> {
        if !config.is_valid() {
            return Err(NavHostError::BudgetInvalid);
        }
        Ok(Self {
            config,
            tiles: BTreeMap::new(),
            counters: NavHostCounters::default(),
            legs: legs::NavLegCache::default(),
            next_demand_seq: 0,
        })
    }

    /// The budget set this host enforces.
    #[must_use]
    pub const fn config(&self) -> NavHostConfig {
        self.config
    }

    /// Declares which source a tile's grid must have, dropping a stale grid.
    ///
    /// This is the pre-emptive half of invalidation: when the collision surface of a
    /// tile changes, the caller announces the new source before the replacement grid
    /// exists. The old grid is dropped immediately, so no query can answer from a
    /// surface that has already moved; a request that needs the tile then answers
    /// [`NavHostAnswer::NeedsTiles`] instead of returning a stale route.
    ///
    /// # Errors
    ///
    /// [`NavHostError::BudgetInvalid`] when the host budget is inconsistent, and
    /// [`NavHostError::TileLimit`] when the tile is new and the tile budget is full.
    pub fn expect(&mut self, source: NavSource) -> Result<NavExpectReceipt, NavHostError> {
        if !self.config.is_valid() {
            return Err(NavHostError::BudgetInvalid);
        }
        let tile = source.tile();
        if !self.tiles.contains_key(&tile) && self.tiles.len() + 1 > self.config.max_tiles {
            return Err(NavHostError::TileLimit {
                needed: self.tiles.len() + 1,
                limit: self.config.max_tiles,
            });
        }
        let previous = self.tiles.get(&tile).and_then(|entry| entry.expected);
        let mut invalidated = false;
        let stale = self
            .tiles
            .get(&tile)
            .and_then(|entry| entry.grid.as_ref())
            .is_some_and(|grid| grid.source() != source);
        if stale {
            if let Some(entry) = self.tiles.get_mut(&tile) {
                entry.grid = None;
            }
            invalidated = true;
            self.counters.invalidations = self.counters.invalidations.saturating_add(1);
        }
        let entry = self.tiles.entry(tile).or_default();
        entry.expected = Some(source);
        Ok(NavExpectReceipt {
            tile,
            previous,
            expected: source,
            invalidated,
            entries: self.tiles.len(),
        })
    }

    /// Installs a grid, replacing whatever the tile held before.
    ///
    /// Installing is itself a valid invalidation: the replacement's source becomes the
    /// tile's expectation, so a grid built from an older surface can never be reused
    /// after a newer one arrives.
    ///
    /// # Errors
    ///
    /// [`NavHostError::TileLimit`] when the tile is new and the tile budget is full,
    /// [`NavHostError::ByteLimit`] when residency would exceed the byte budget, and
    /// [`NavHostError::SizeOverflow`] when the totals do not fit in `usize`.
    pub fn install(&mut self, grid: NavGrid) -> Result<NavHostInstallReceipt, NavHostError> {
        let source = grid.source();
        let tile = source.tile();
        let known = self.tiles.contains_key(&tile);
        if !known && self.tiles.len() + 1 > self.config.max_tiles {
            return Err(NavHostError::TileLimit {
                needed: self.tiles.len() + 1,
                limit: self.config.max_tiles,
            });
        }
        let replaced = self
            .tiles
            .get(&tile)
            .and_then(|entry| entry.grid.as_ref())
            .map_or(0, |current| current.stats().bytes);
        let resident = self
            .resident_bytes()
            .saturating_sub(replaced)
            .checked_add(grid.stats().bytes)
            .ok_or(NavHostError::SizeOverflow)?;
        if resident > self.config.max_bytes {
            return Err(NavHostError::ByteLimit {
                needed: resident,
                limit: self.config.max_bytes,
            });
        }
        let previous = self
            .tiles
            .get(&tile)
            .and_then(|entry| entry.grid.as_ref())
            .map(|current| current.source());
        if previous.is_some() {
            self.counters.invalidations = self.counters.invalidations.saturating_add(1);
        }
        let entry = self.tiles.entry(tile).or_default();
        entry.grid = Some(grid);
        entry.expected = Some(source);
        self.counters.installs = self.counters.installs.saturating_add(1);
        Ok(NavHostInstallReceipt {
            tile,
            previous,
            active: source,
            grids: self.grid_count(),
            resident_bytes: self.resident_bytes(),
        })
    }

    /// Drops one tile's grid, keeping its expectation and any demand.
    ///
    /// Returns whether a grid was actually dropped. Queries that need the tile then
    /// answer [`NavHostAnswer::NeedsTiles`].
    pub fn invalidate(&mut self, tile: TileKey) -> bool {
        let had_grid = self
            .tiles
            .get(&tile)
            .is_some_and(|entry| entry.grid.is_some());
        if !had_grid {
            return false;
        }
        if let Some(entry) = self.tiles.get_mut(&tile) {
            entry.grid = None;
        }
        self.counters.invalidations = self.counters.invalidations.saturating_add(1);
        true
    }

    /// Forgets one tile completely: grid, expectation, and demand.
    ///
    /// Returns whether the tile was registered. This is how a caller shrinks the
    /// window, which is also how it recovers tile budget.
    pub fn retire(&mut self, tile: TileKey) -> bool {
        self.tiles.remove(&tile).is_some()
    }

    /// Resident grid of one tile.
    #[must_use]
    pub fn grid(&self, tile: TileKey) -> Option<&NavGrid> {
        self.tiles.get(&tile).and_then(|entry| entry.grid.as_ref())
    }

    /// Source the tile's grid was built from.
    #[must_use]
    pub fn source(&self, tile: TileKey) -> Option<NavSource> {
        self.tiles
            .get(&tile)
            .and_then(|entry| entry.grid.as_ref())
            .map(|grid| grid.source())
    }

    /// Source the tile is expected to have, whether or not a grid is resident.
    #[must_use]
    pub fn expectation(&self, tile: TileKey) -> Option<NavSource> {
        self.tiles.get(&tile).and_then(|entry| entry.expected)
    }

    /// Bytes held by resident grids.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.tiles
            .values()
            .filter_map(|entry| entry.grid.as_ref())
            .map(|grid| grid.stats().bytes)
            .sum()
    }

    /// Number of resident grids.
    #[must_use]
    pub fn grid_count(&self) -> usize {
        self.tiles
            .values()
            .filter(|entry| entry.grid.is_some())
            .count()
    }

    /// Outstanding demand of one tile.
    #[must_use]
    pub fn demand(&self, tile: TileKey) -> Option<NavTileDemand> {
        self.tiles.get(&tile).and_then(|entry| entry.demand)
    }

    /// Every recorded demand, in tile order.
    #[must_use]
    pub fn demands(&self) -> Vec<NavTileDemandRecord> {
        self.tiles
            .iter()
            .filter_map(|(tile, entry)| {
                entry.demand.map(|demand| NavTileDemandRecord {
                    tile: *tile,
                    demand,
                })
            })
            .collect()
    }

    /// Tiles that still need a grid, in tile order.
    #[must_use]
    pub fn pending_demands(&self) -> Vec<TileKey> {
        self.tiles
            .iter()
            .filter(|(_, entry)| entry.demand.is_some_and(|demand| !demand.satisfied))
            .map(|(tile, _)| *tile)
            .collect()
    }

    /// Cumulative accounting.
    #[must_use]
    pub fn stats(&self) -> NavHostStats {
        let mut grids = 0;
        let mut resident_bytes = 0usize;
        let mut pending = 0;
        let mut satisfied = 0;
        for entry in self.tiles.values() {
            if let Some(grid) = entry.grid.as_ref() {
                grids += 1;
                resident_bytes = resident_bytes.saturating_add(grid.stats().bytes);
            }
            if let Some(demand) = entry.demand {
                if demand.satisfied {
                    satisfied += 1;
                } else {
                    pending += 1;
                }
            }
        }
        NavHostStats {
            tile_entries: self.tiles.len(),
            grids,
            resident_bytes,
            pending_demands: pending,
            satisfied_demands: satisfied,
            installs: self.counters.installs,
            invalidations: self.counters.invalidations,
            queries: self.counters.queries,
            needs: self.counters.needs,
            cache_hits: self.counters.cache_hits,
            cache_misses: self.counters.cache_misses,
            expanded: self.counters.expanded,
            work_units: self.counters.work_units,
            nodes: self.counters.nodes,
        }
    }

    /// Every observable field, for equality checks.
    #[must_use]
    pub fn state(&self) -> NavHostState {
        NavHostState {
            stats: self.stats(),
            grid_sources: self
                .tiles
                .iter()
                .filter_map(|(tile, entry)| entry.grid.as_ref().map(|grid| (*tile, grid.source())))
                .collect(),
            demands: self.demands(),
        }
    }

    /// Serves one request from the resident window.
    ///
    /// A route that already exists is preferred: the query only registers demands when
    /// it cannot answer, so a satisfied caller never accumulates load work it did not
    /// ask for.
    ///
    /// # Errors
    ///
    /// Any [`NavHostError`]; a refusal leaves [`NavHost::state`] unchanged.
    pub fn query(&mut self, request: &NavHostRequest) -> Result<NavHostAnswer, NavHostError> {
        let plan = self.plan(request)?;
        self.apply(plan)
    }

    /// Retries a request once the caller has loaded the demanded tiles.
    ///
    /// `demanded` is the tile list the caller acted on. Every named tile must hold a
    /// grid, otherwise the call refuses with [`NavHostError::DemandPending`] and
    /// changes nothing. A served retry marks the matching demand records satisfied;
    /// repeating it is idempotent and does not inflate the request counts.
    ///
    /// # Errors
    ///
    /// [`NavHostError::DemandEmpty`] when `demanded` is empty,
    /// [`NavHostError::DemandPending`] when a named tile is still missing, plus every
    /// error [`NavHost::query`] can raise.
    pub fn retry(
        &mut self,
        request: &NavHostRequest,
        demanded: &[TileKey],
    ) -> Result<NavHostAnswer, NavHostError> {
        self.check_demanded(demanded)?;
        let answer = self.query(request)?;
        if answer.is_ready() {
            self.mark_satisfied(demanded);
        }
        Ok(answer)
    }

    /// Checks the host budget and one request's own limits, touching no state.
    fn check_budget(&self, limits: NavQueryLimits) -> Result<(), NavHostError> {
        if !self.config.is_valid() {
            return Err(NavHostError::BudgetInvalid);
        }
        if !limits.is_valid() {
            return Err(NavHostError::LimitsInvalid);
        }
        let resident = self.resident_bytes();
        if resident > self.config.max_bytes {
            return Err(NavHostError::ByteLimit {
                needed: resident,
                limit: self.config.max_bytes,
            });
        }
        Ok(())
    }

    /// Verifies that every tile a retry names now holds a grid.
    fn check_demanded(&self, demanded: &[TileKey]) -> Result<(), NavHostError> {
        if demanded.is_empty() {
            return Err(NavHostError::DemandEmpty);
        }
        let mut missing: Vec<TileKey> = Vec::new();
        for tile in demanded {
            let resident = self
                .tiles
                .get(tile)
                .is_some_and(|entry| entry.grid.is_some());
            if !resident {
                missing.push(*tile);
            }
        }
        if !missing.is_empty() {
            missing.sort_unstable();
            missing.dedup();
            return Err(NavHostError::DemandPending { missing });
        }
        Ok(())
    }

    /// Marks the demand records a served retry acted on.
    fn mark_satisfied(&mut self, demanded: &[TileKey]) {
        for tile in demanded {
            if let Some(demand) = self
                .tiles
                .get_mut(tile)
                .and_then(|entry| entry.demand.as_mut())
            {
                demand.satisfied = true;
            }
        }
    }

    /// Refuses a plan whose demands would not fit the tile budget, before any counter moves.
    fn reserve_tiles(&self, needs: &[NavTileNeed]) -> Result<(), NavHostError> {
        let mut fresh = 0;
        for need in needs {
            if !self.tiles.contains_key(&need.tile) {
                fresh += 1;
            }
        }
        let needed = self.tiles.len().saturating_add(fresh);
        if needed > self.config.max_tiles {
            return Err(NavHostError::TileLimit {
                needed,
                limit: self.config.max_tiles,
            });
        }
        Ok(())
    }

    /// Folds one plan's spend into the host counters.
    fn record_work(&mut self, work: &NavWork) {
        self.counters.cache_hits = self.counters.cache_hits.saturating_add(work.cache_hits);
        self.counters.cache_misses = self.counters.cache_misses.saturating_add(work.cache_misses);
        self.counters.expanded = self.counters.expanded.saturating_add(work.expanded);
        self.counters.work_units = self.counters.work_units.saturating_add(work.work_units);
        self.counters.nodes = self.counters.nodes.saturating_add(work.nodes);
    }

    /// Registers one plan's demands, reusing the tile entries that already exist.
    fn register_needs(&mut self, needs: &[NavTileNeed]) {
        for need in needs {
            let tile = need.tile;
            let existing = self
                .tiles
                .get(&tile)
                .and_then(|entry| entry.demand)
                .is_some();
            if existing {
                if let Some(demand) = self
                    .tiles
                    .get_mut(&tile)
                    .and_then(|entry| entry.demand.as_mut())
                {
                    demand.requests = demand.requests.saturating_add(1);
                    demand.satisfied = false;
                }
            } else {
                let seq = self.next_demand_seq;
                self.next_demand_seq = seq.saturating_add(1);
                let entry = self.tiles.entry(tile).or_default();
                entry.demand = Some(NavTileDemand::new(seq));
            }
        }
    }

    fn plan(&self, request: &NavHostRequest) -> Result<NavHostPlan, NavHostError> {
        self.check_budget(request.limits)?;
        let mut session = QuerySession::new(self, request.limits, &[]);
        let answer = session.plan_leg(request.start, request.goal)?;
        Ok(NavHostPlan {
            answer,
            work: session.work(),
        })
    }

    fn apply(&mut self, plan: NavHostPlan) -> Result<NavHostAnswer, NavHostError> {
        self.reserve_tiles(plan.answer.needs())?;
        self.record_work(&plan.work);
        if plan.answer.is_ready() {
            self.counters.queries = self.counters.queries.saturating_add(1);
            return Ok(plan.answer);
        }
        self.counters.needs = self.counters.needs.saturating_add(1);
        let needs = plan.answer.needs().to_vec();
        self.register_needs(&needs);
        Ok(plan.answer)
    }

    /// Serves a request that names waypoints, smoothing, or resampling contracts.
    ///
    /// Each leg is planned as its own point-to-point query against the same resident
    /// window, so a waypoint list costs what its legs cost and nothing more. Three
    /// outcomes are distinct on purpose:
    ///
    /// * every leg served — one stitched path;
    /// * some leg needs tiles — the demands of *every* leg are registered, and the legs
    ///   already served are returned and cached so the retry does not search them again;
    /// * a leg cannot be served and no leg is waiting for tiles — [`NavHostError::Leg`]
    ///   naming the span, with no state change at all.
    ///
    /// Demands win over failures because loading the missing tiles is the only thing the
    /// caller can do that might fix both, and because a demand is not an error: the
    /// window is simply not there yet.
    ///
    /// # Errors
    ///
    /// [`NavHostError::RouteLegLimit`] when the request asks for more legs than
    /// [`NavHostConfig::max_route_legs`], [`NavHostError::Leg`] for a refused leg, plus
    /// every budget error [`NavHost::query`] can raise. Any refusal leaves
    /// [`NavHost::state`] and the leg cache unchanged.
    pub fn query_route(
        &mut self,
        request: &NavHostRouteRequest,
    ) -> Result<NavRouteAnswer, NavHostError> {
        let plan = self.plan_route(request)?;
        self.apply_route(plan)
    }

    /// Retries a multi-leg request once the caller has loaded the demanded tiles.
    ///
    /// Same contract as [`NavHost::retry`]: every named tile must now hold a grid, and a
    /// served retry marks the matching demand records satisfied. The legs the first
    /// attempt already solved come from the leg cache, so the retry pays only for what
    /// was missing.
    ///
    /// # Errors
    ///
    /// [`NavHostError::DemandEmpty`], [`NavHostError::DemandPending`], plus every error
    /// [`NavHost::query_route`] can raise.
    pub fn retry_route(
        &mut self,
        request: &NavHostRouteRequest,
        demanded: &[TileKey],
    ) -> Result<NavRouteAnswer, NavHostError> {
        self.check_demanded(demanded)?;
        let answer = self.query_route(request)?;
        if answer.is_ready() {
            self.mark_satisfied(demanded);
        }
        Ok(answer)
    }

    /// What the leg cache has done so far.
    #[must_use]
    pub fn leg_cache_stats(&self) -> NavLegCacheStats {
        self.legs.stats()
    }

    fn plan_route(&self, request: &NavHostRouteRequest) -> Result<RoutePlan, NavHostError> {
        self.check_budget(request.limits())?;
        legs::check_leg_budget(request.leg_count(), self.config.max_route_legs())?;
        let endpoints = request.legs();
        legs::check_leg_budget(endpoints.len(), self.config.max_route_legs())?;
        let mut session = QuerySession::new(self, request.limits(), request.contracts());
        session.smoothing = request.smoothing();
        let mut report = NavSmoothingReport {
            requested: request.smoothing(),
            ..NavSmoothingReport::default()
        };
        let mut paths: Vec<NavHostPath> = Vec::new();
        let mut records: Vec<NavRouteLeg> = Vec::new();
        let mut all_needs: BTreeSet<TileKey> = BTreeSet::new();
        let mut pending: Vec<u32> = Vec::new();
        let mut hint = legs::NavLegHint::default();
        let mut inserts: Vec<legs::NavLegInsert> = Vec::new();
        let mut failure: Option<(u32, NavHostError)> = None;
        for (position, (start, goal)) in endpoints.iter().enumerate() {
            let index = position as u32;
            let key = legs::leg_key(*start, *goal);
            let mut cached: Option<NavHostPath> = None;
            if let Some(record) = self.legs.lookup(&key) {
                if self.leg_is_usable(record, request.limits()) {
                    hint.hits = hint.hits.saturating_add(1);
                    cached = Some(record.path().clone());
                } else {
                    hint.rejected = hint.rejected.saturating_add(1);
                    hint.misses = hint.misses.saturating_add(1);
                }
            } else {
                hint.misses = hint.misses.saturating_add(1);
            }
            let served_from_cache = cached.is_some();
            let mut path = match cached {
                Some(path) => path,
                None => match session.plan_leg(*start, *goal) {
                    Ok(NavHostAnswer::Ready(path)) => {
                        inserts.push(legs::NavLegInsert {
                            key,
                            path: path.clone(),
                            touches: touches_of(&path),
                        });
                        path
                    }
                    Ok(NavHostAnswer::NeedsTiles { tiles }) => {
                        for need in tiles {
                            all_needs.insert(need.tile());
                        }
                        pending.push(index);
                        continue;
                    }
                    Err(error) => {
                        failure = Some((index, error));
                        pending.push(index);
                        break;
                    }
                },
            };
            if request.smoothing().is_enabled() {
                session.smooth_leg(&mut path, &mut report)?;
            }
            records.push(NavRouteLeg::new(
                index,
                *start,
                *goal,
                path.cost(),
                path.cell_count() as u32,
                served_from_cache,
            ));
            paths.push(path);
        }
        let work = session.work();
        let answer = if !all_needs.is_empty() {
            let tiles = session.needs_answer(all_needs);
            NavRouteAnswer::NeedsTiles {
                tiles,
                legs: records,
                pending,
            }
        } else if let Some((leg, error)) = failure {
            return Err(NavHostError::Leg {
                leg,
                error: Box::new(error),
            });
        } else {
            let chain = chain::join(&paths)?;
            let path = NavHostPath {
                tiles: chain.tiles,
                segments: chain.segments,
                crossings: chain.crossings,
                cost: chain.cost,
                expanded: work.expanded,
                work_units: work.work_units,
                nodes: work.nodes,
                cache_hits: work.cache_hits,
                cache_misses: work.cache_misses,
                bytes: session.bytes,
            };
            NavRouteAnswer::Ready(NavRoutePath::new(path, records, report))
        };
        Ok(RoutePlan {
            answer,
            work,
            hint,
            inserts,
        })
    }

    fn apply_route(&mut self, plan: RoutePlan) -> Result<NavRouteAnswer, NavHostError> {
        self.reserve_tiles(plan.answer.needs())?;
        self.record_work(&plan.work);
        self.legs.absorb(plan.hint);
        let max_legs = self.config.max_cached_legs();
        let max_bytes = self.config.max_leg_cache_bytes();
        for insert in plan.inserts {
            self.legs
                .insert(insert.key, insert.path, insert.touches, max_legs, max_bytes);
        }
        if plan.answer.is_ready() {
            self.counters.queries = self.counters.queries.saturating_add(1);
            return Ok(plan.answer);
        }
        self.counters.needs = self.counters.needs.saturating_add(1);
        let needs = plan.answer.needs().to_vec();
        self.register_needs(&needs);
        Ok(plan.answer)
    }

    /// True when a cached leg may be served for a request with these limits.
    ///
    /// Two things can invalidate a record: a grid it read was invalidated or rebuilt at a
    /// different source, or the record was planned under limits this request would not
    /// have allowed. Both are checked against the request, never against a stored copy of
    /// the configuration, so the cache cannot drift from the window it was built from.
    fn leg_is_usable(&self, record: &legs::NavLegRecord, limits: NavQueryLimits) -> bool {
        let cells = record.path().cell_count();
        if cells > limits.max_path_cells {
            return false;
        }
        if cells.saturating_mul(NAV_PATH_CELL_BYTES) > limits.max_path_bytes {
            return false;
        }
        record.touches().iter().all(|(tile, source)| {
            self.tiles
                .get(tile)
                .and_then(|entry| entry.grid.as_ref())
                .is_some_and(|grid| grid.source() == *source)
        })
    }
}

/// A completed, affordable plan waiting to be committed.
struct NavHostPlan {
    answer: NavHostAnswer,
    work: NavWork,
}

/// One plan's spend, waiting to be folded into the host counters.
#[derive(Clone, Copy, Debug, Default)]
struct NavWork {
    cache_hits: usize,
    cache_misses: usize,
    expanded: usize,
    work_units: usize,
    nodes: usize,
}

/// A completed multi-leg plan waiting to be committed.
struct RoutePlan {
    answer: NavRouteAnswer,
    work: NavWork,
    hint: legs::NavLegHint,
    inserts: Vec<legs::NavLegInsert>,
}

/// The `(tile, source)` pairs a leg read, deduplicated and in tile order.
///
/// The leg cache revalidates against these pairs, so the list has to be canonical: two
/// runs over the same window must produce the same record byte for byte.
fn touches_of(path: &NavHostPath) -> Vec<(TileKey, NavSource)> {
    let mut touches: Vec<(TileKey, NavSource)> = path
        .segments
        .iter()
        .map(|segment| (segment.tile, segment.source))
        .collect();
    touches.sort_by_key(|(tile, _)| *tile);
    touches.dedup();
    touches
}

/// True when a smoothed path is still a path the caller can trust.
///
/// The checks are the caller's contract, not paranoia: a shortcut that moved an endpoint,
/// left the walkable surface, changed component, grew, or cost more than the path it
/// replaces is not a shorter version of that path at all. Refusing it keeps the unsmoothed
/// leg and counts a degradation, which is why this returns a boolean and never an error.
fn smooth_is_acceptable(grid: &NavGrid, adopted: &NavPath, smoothed: &NavPath) -> bool {
    let cells = smoothed.cells();
    if cells.len() > adopted.cells().len() {
        return false;
    }
    if cells.first() != adopted.cells().first() || cells.last() != adopted.cells().last() {
        return false;
    }
    if smoothed.cost() > adopted.cost() {
        return false;
    }
    let Some(first) = cells.first().copied() else {
        return false;
    };
    let Some(component) = grid.component_of(first) else {
        return false;
    };
    cells
        .iter()
        .all(|cell| grid.component_of(*cell) == Some(component))
}

/// Read-only planning state of one query.
///
/// Counters and budget consumption live here rather than on the host, which is what
/// makes "a refusal changes nothing" true by construction: the only writer is
/// [`NavHost::apply`], and it runs only after planning succeeded.
///
/// One session serves every leg of a multi-leg request, so the budgets are shared across
/// the whole request and the seam cache is shared too — a boundary between the same two
/// tiles is derived once no matter how many legs cross it.
struct QuerySession<'a> {
    host: &'a NavHost,
    config: NavHostConfig,
    limits: NavQueryLimits,
    contracts: &'a [NavSeamContract],
    smoothing: NavSmoothing,
    resident_bytes: usize,
    seen: BTreeMap<TileKey, bool>,
    seams: BTreeMap<(TileKey, u8), seam::NavSeam>,
    needs: BTreeSet<TileKey>,
    cache_hits: usize,
    cache_misses: usize,
    expanded: usize,
    work_units: usize,
    nodes: usize,
    bytes: usize,
}

impl<'a> QuerySession<'a> {
    fn new(host: &'a NavHost, limits: NavQueryLimits, contracts: &'a [NavSeamContract]) -> Self {
        Self {
            host,
            config: host.config,
            limits,
            contracts,
            smoothing: NavSmoothing::Off,
            resident_bytes: host.resident_bytes(),
            seen: BTreeMap::new(),
            seams: BTreeMap::new(),
            needs: BTreeSet::new(),
            cache_hits: 0,
            cache_misses: 0,
            expanded: 0,
            work_units: 0,
            nodes: 0,
            bytes: 0,
        }
    }

    /// The spend this session has accumulated.
    fn work(&self) -> NavWork {
        NavWork {
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            expanded: self.expanded,
            work_units: self.work_units,
            nodes: self.nodes,
        }
    }

    /// Resolves one tile, counting every tile at most once per query.
    fn lookup(&mut self, tile: TileKey) -> Option<&'a NavGrid> {
        let host = self.host;
        if let Some(present) = self.seen.get(&tile) {
            return if *present {
                host.tiles.get(&tile).and_then(|entry| entry.grid.as_ref())
            } else {
                None
            };
        }
        let entry = host.tiles.get(&tile);
        let grid = entry.and_then(|entry| entry.grid.as_ref());
        self.seen.insert(tile, grid.is_some());
        if grid.is_some() {
            self.cache_hits = self.cache_hits.saturating_add(1);
        } else if entry.is_some() {
            // A tile outside the resident window is not a cache statistic: the loader has
            // no obligation for it. A registered tile without a grid is, because the
            // window asked for that grid already.
            self.cache_misses = self.cache_misses.saturating_add(1);
        }
        grid
    }

    /// Records that a registered tile needs a grid.
    fn note_missing(&mut self, tile: TileKey) {
        if self.host.tiles.contains_key(&tile) {
            self.needs.insert(tile);
        }
    }

    /// Plans one point-to-point leg.
    ///
    /// Endpoint tiles that hold no grid answer `NeedsTiles` rather than an error: a leg is
    /// not impossible just because the window has not loaded it yet, and for a multi-leg
    /// request that distinction decides whether the caller gets demands or a refusal.
    fn plan_leg(
        &mut self,
        start: NavTileCell,
        goal: NavTileCell,
    ) -> Result<NavHostAnswer, NavHostError> {
        // A leg owns its demand set: the caller merges the legs it wants, so a satisfied
        // leg never inherits the tiles a previous leg happened to miss.
        self.needs.clear();
        let mut absent: BTreeSet<TileKey> = BTreeSet::new();
        if self.lookup(start.tile()).is_none() {
            absent.insert(start.tile());
        }
        if self.lookup(goal.tile()).is_none() {
            absent.insert(goal.tile());
        }
        if !absent.is_empty() {
            let tiles = self.needs_answer(absent);
            return Ok(NavHostAnswer::NeedsTiles { tiles });
        }
        let start_grid = self
            .lookup(start.tile())
            .ok_or(NavHostError::GridMissing { tile: start.tile() })?;
        let goal_grid = self
            .lookup(goal.tile())
            .ok_or(NavHostError::GridMissing { tile: goal.tile() })?;
        check_bounds(start_grid, start.tile(), start.cell())?;
        check_bounds(goal_grid, goal.tile(), goal.cell())?;
        check_walkable(start_grid, start.tile(), start.cell())?;
        check_walkable(goal_grid, goal.tile(), goal.cell())?;
        let start_component = component_of(start_grid, start.tile(), start.cell())?;
        let goal_component = component_of(goal_grid, goal.tile(), goal.cell())?;
        if start.tile() == goal.tile() {
            return self.plan_single(start_grid, start, goal, start_component, goal_component);
        }
        let mut route = route::search(
            self,
            RouteNode::new(start.tile(), start_component),
            RouteNode::new(goal.tile(), goal_component),
            goal.cell(),
        )?;
        match route.take() {
            Some(planned) => self.stitch(planned, start, goal),
            None => {
                if self.needs.is_empty() {
                    return Err(NavHostError::NoRoute { nodes: self.nodes });
                }
                let needs = core::mem::take(&mut self.needs);
                let tiles = self.needs_answer(needs);
                Ok(NavHostAnswer::NeedsTiles { tiles })
            }
        }
    }

    fn plan_single(
        &mut self,
        grid: &'a NavGrid,
        start: NavTileCell,
        goal: NavTileCell,
        start_component: u32,
        goal_component: u32,
    ) -> Result<NavHostAnswer, NavHostError> {
        if start_component != goal_component {
            return Err(NavHostError::Disconnected {
                tile: start.tile(),
                start_component,
                goal_component,
            });
        }
        let limits = self.segment_limits()?;
        let path = path_on_grid(
            grid,
            &NavRequest::new(start.cell(), goal.cell(), limits, grid.source()),
        )
        .map_err(|error| lift_nav(start.tile(), error))?;
        self.charge_expanded(path.expanded())?;
        self.charge_work(path.work_units())?;
        self.charge_bytes(path.bytes())?;
        self.charge_node()?;
        let segment = NavTileSegment::from_path(start.tile(), &path);
        let tiles: Vec<TileKey> = alloc::vec![start.tile()];
        let segments: Vec<NavTileSegment> = alloc::vec![segment];
        Ok(NavHostAnswer::Ready(NavHostPath {
            tiles,
            segments,
            crossings: Vec::new(),
            cost: path.cost(),
            expanded: self.expanded,
            work_units: self.work_units,
            nodes: self.nodes,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            bytes: self.bytes,
        }))
    }

    fn stitch(
        &mut self,
        planned: PlannedRoute,
        start: NavTileCell,
        goal: NavTileCell,
    ) -> Result<NavHostAnswer, NavHostError> {
        if planned.nodes.len() != planned.crossings.len() + 1 {
            return Err(NavHostError::RouteShapeInvalid {
                nodes: planned.nodes.len(),
            });
        }
        let mut tiles: Vec<TileKey> = Vec::new();
        let mut segments: Vec<NavTileSegment> = Vec::new();
        tiles
            .try_reserve(planned.nodes.len())
            .map_err(|_| NavHostError::AllocationFailed)?;
        segments
            .try_reserve(planned.nodes.len())
            .map_err(|_| NavHostError::AllocationFailed)?;
        let mut cost = planned.cost;
        let mut from_cell = start.cell();
        for (index, node) in planned.nodes.iter().enumerate() {
            let to_cell = match planned.crossings.get(index) {
                Some(crossing) => crossing.from_cell(),
                None => goal.cell(),
            };
            let grid = self
                .lookup(node.tile())
                .ok_or(NavHostError::GridMissing { tile: node.tile() })?;
            let limits = self.segment_limits()?;
            let path = path_on_grid(
                grid,
                &NavRequest::new(from_cell, to_cell, limits, grid.source()),
            )
            .map_err(|error| lift_nav(node.tile(), error))?;
            self.charge_expanded(path.expanded())?;
            self.charge_work(path.work_units())?;
            self.charge_bytes(path.bytes())?;
            cost = cost.saturating_add(path.cost());
            tiles.push(node.tile());
            segments.push(NavTileSegment::from_path(node.tile(), &path));
            if let Some(crossing) = planned.crossings.get(index) {
                from_cell = crossing.to_cell();
            }
        }
        Ok(NavHostAnswer::Ready(NavHostPath {
            tiles,
            segments,
            crossings: planned.crossings,
            cost,
            expanded: self.expanded,
            work_units: self.work_units,
            nodes: self.nodes,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            bytes: self.bytes,
        }))
    }

    fn needs_answer(&mut self, tiles: impl IntoIterator<Item = TileKey>) -> Vec<NavTileNeed> {
        let mut needs: Vec<NavTileNeed> = Vec::new();
        for tile in tiles {
            let previous = self.host.demand(tile).map_or(0, |demand| demand.requests);
            needs.push(NavTileNeed::new(tile, previous.saturating_add(1)));
        }
        needs
    }

    /// Shortcuts every in-tile segment of one leg, degrading segment by segment.
    ///
    /// Smoothing is per segment rather than per leg on purpose: [`smooth_path`] works on a
    /// single grid, and a shortcut across a boundary would be a shortcut across two
    /// latices, which is exactly the resampling the host refuses to do without a declared
    /// contract. Segment endpoints also have to stay put — they are the seam cells the
    /// crossings were derived for — so a whole-leg smoothing pass could not be applied
    /// anyway without re-deriving the seams around it.
    ///
    /// A segment that cannot be shortened keeps its path and is counted, never failed: a
    /// route that exists must not be refused because an optimisation ran out of budget.
    fn smooth_leg(
        &mut self,
        path: &mut NavHostPath,
        report: &mut NavSmoothingReport,
    ) -> Result<(), NavHostError> {
        report.cost_before = report.cost_before.saturating_add(path.cost);
        for segment in &mut path.segments {
            let Some(grid) = self.host.grid(segment.tile) else {
                report.degraded_refused = report.degraded_refused.saturating_add(1);
                continue;
            };
            let Ok(adopted) = NavPath::adopt(grid, &segment.cells) else {
                report.degraded_refused = report.degraded_refused.saturating_add(1);
                continue;
            };
            // The smoothing pass may spend what the query has left, nothing more; asking
            // for more would make it fail for a reason the caller did not cause.
            let Ok(limits) = self.segment_limits() else {
                report.degraded_budget = report.degraded_budget.saturating_add(1);
                continue;
            };
            let smoothed = match smooth_path(grid, &adopted, limits) {
                Ok(smoothed) => smoothed,
                Err(NavError::ExpandedLimit { .. } | NavError::WorkLimit { .. }) => {
                    report.degraded_budget = report.degraded_budget.saturating_add(1);
                    continue;
                }
                Err(_) => {
                    report.degraded_refused = report.degraded_refused.saturating_add(1);
                    continue;
                }
            };
            if !smooth_is_acceptable(grid, &adopted, &smoothed) {
                report.degraded_refused = report.degraded_refused.saturating_add(1);
                continue;
            }
            self.charge_expanded(smoothed.expanded())?;
            self.charge_work(smoothed.work_units())?;
            segment.cells = smoothed.cells().to_vec();
            segment.cost = smoothed.cost();
            segment.expanded = smoothed.expanded();
            segment.work_units = smoothed.work_units();
            report.smoothed = report.smoothed.saturating_add(1);
            report.probes = report.probes.saturating_add(smoothed.expanded());
            report.work_units = report.work_units.saturating_add(smoothed.work_units());
        }
        // Re-price the leg from the parts it now holds. Crossings are part of the price
        // (a seam is a step the mover pays for), so they are summed back in; leaving them
        // out would quietly refund a boundary the path still crosses.
        let crossings = path.crossings.iter().fold(0u64, |total, crossing| {
            total.saturating_add(crossing.cost())
        });
        path.cost = path.segments.iter().fold(crossings, |total, segment| {
            total.saturating_add(segment.cost)
        });
        report.cost_after = report.cost_after.saturating_add(path.cost);
        Ok(())
    }

    fn charge_node(&mut self) -> Result<(), NavHostError> {
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > self.config.max_high_level_nodes {
            return Err(NavHostError::HighLevelNodeLimit {
                needed: self.nodes,
                limit: self.config.max_high_level_nodes,
            });
        }
        self.charge_work(NAV_HOST_NODE_WORK)?;
        self.charge_bytes(NAV_HOST_NODE_BYTES)
    }

    fn charge_expanded(&mut self, amount: usize) -> Result<(), NavHostError> {
        self.expanded = self.expanded.saturating_add(amount);
        if self.expanded > self.config.max_expanded_nodes {
            return Err(NavHostError::ExpandedLimit {
                needed: self.expanded,
                limit: self.config.max_expanded_nodes,
            });
        }
        Ok(())
    }

    fn charge_work(&mut self, amount: usize) -> Result<(), NavHostError> {
        self.work_units = self.work_units.saturating_add(amount);
        if self.work_units > self.config.max_work_units {
            return Err(NavHostError::WorkLimit {
                needed: self.work_units,
                limit: self.config.max_work_units,
            });
        }
        Ok(())
    }

    fn charge_bytes(&mut self, amount: usize) -> Result<(), NavHostError> {
        self.bytes = self
            .bytes
            .checked_add(amount)
            .ok_or(NavHostError::SizeOverflow)?;
        let total = self.resident_bytes.saturating_add(self.bytes);
        if total > self.config.max_bytes {
            return Err(NavHostError::ByteLimit {
                needed: total,
                limit: self.config.max_bytes,
            });
        }
        Ok(())
    }

    /// Per-segment limits, clamped to what the query has left.
    fn segment_limits(&self) -> Result<NavQueryLimits, NavHostError> {
        let expanded = self.config.max_expanded_nodes.saturating_sub(self.expanded);
        if expanded == 0 {
            return Err(NavHostError::ExpandedLimit {
                needed: self.expanded.saturating_add(1),
                limit: self.config.max_expanded_nodes,
            });
        }
        let work = self.config.max_work_units.saturating_sub(self.work_units);
        if work == 0 {
            return Err(NavHostError::WorkLimit {
                needed: self.work_units.saturating_add(1),
                limit: self.config.max_work_units,
            });
        }
        let remaining = self
            .config
            .max_bytes
            .saturating_sub(self.resident_bytes)
            .saturating_sub(self.bytes);
        let base = self.limits;
        Ok(NavQueryLimits::new(
            expanded.min(base.max_expanded_nodes),
            work.min(base.max_work_units),
            base.max_path_cells,
            base.max_path_bytes.min(remaining.max(NAV_PATH_CELL_BYTES)),
            base.max_scratch_bytes,
        ))
    }

    /// Derives and caches the seam leaving `from` over `edge`, charging for it first.
    ///
    /// A boundary whose two grids disagree on level or spacing is refused exactly as
    /// before unless the request declared a contract for that tile pair, in which case the
    /// declaration is checked against the resident grids and then used to reduce the finer
    /// side. The refusal stays the default because it needs no caller input and cannot be
    /// wrong; a contract is the caller taking responsibility for a specific pair.
    fn ensure_seam(
        &mut self,
        from: TileKey,
        to: TileKey,
        edge: TileEdge,
    ) -> Result<(), NavHostError> {
        let key = (from, edge_ordinal(edge));
        if self.seams.contains_key(&key) {
            return Ok(());
        }
        let from_grid = self
            .lookup(from)
            .ok_or(NavHostError::GridMissing { tile: from })?;
        let to_grid = self
            .lookup(to)
            .ok_or(NavHostError::GridMissing { tile: to })?;
        if !seam::criteria_match(from_grid, to_grid) {
            return self.ensure_resampled_seam(from, to, edge, from_grid, to_grid, key);
        }
        let cells = from_grid.cells() as usize;
        let reservation = cells
            .checked_mul(NAV_HOST_SEAM_PAIR_BYTES)
            .ok_or(NavHostError::SizeOverflow)?;
        let scan_work = cells
            .checked_mul(NAV_HOST_SEAM_PORT_WORK)
            .ok_or(NavHostError::SizeOverflow)?;
        self.charge_bytes(reservation)?;
        self.charge_work(scan_work)?;
        let derived = seam::derive_seam(from_grid, to_grid, edge)?;
        self.seams.insert(key, derived);
        Ok(())
    }

    /// Derives a seam between grids of different levels under a declared contract.
    ///
    /// The port reservation is the same upper bound as an equal-spacing seam (ports never
    /// outnumber the coarser side's cells), while the work adds one probe per fine sample:
    /// the reduction has to look at every sample it is about to skip, and that is the cost
    /// the declaration buys.
    fn ensure_resampled_seam(
        &mut self,
        from: TileKey,
        to: TileKey,
        edge: TileEdge,
        from_grid: &'a NavGrid,
        to_grid: &'a NavGrid,
        key: (TileKey, u8),
    ) -> Result<(), NavHostError> {
        let Some(contract) = self
            .contracts
            .iter()
            .find(|contract| contract.covers(from, to))
            .copied()
        else {
            return Err(seam::criteria_mismatch_error(from_grid, to_grid));
        };
        let plan = contract.resolve(from_grid, to_grid)?;
        let cells = from_grid.cells() as usize;
        let reservation = cells
            .checked_mul(NAV_HOST_SEAM_PAIR_BYTES)
            .ok_or(NavHostError::SizeOverflow)?;
        let fine_cells = if plan.fine_is_from {
            from_grid.cells() as usize
        } else {
            to_grid.cells() as usize
        };
        let scan_work = cells
            .checked_mul(NAV_HOST_SEAM_PORT_WORK)
            .and_then(|work| {
                fine_cells
                    .checked_mul(NAV_HOST_RESAMPLE_PROBE_WORK)
                    .map(|probes| work.saturating_add(probes))
            })
            .ok_or(NavHostError::SizeOverflow)?;
        self.charge_bytes(reservation)?;
        self.charge_work(scan_work)?;
        let derived = resample::derive_resampled_seam(from_grid, to_grid, edge, plan)?;
        self.seams.insert(key, derived);
        Ok(())
    }

    fn seam(&self, from: TileKey, edge: TileEdge) -> Option<&seam::NavSeam> {
        self.seams.get(&(from, edge_ordinal(edge)))
    }
}

/// Stable ordinal of a tile edge, used to key the seam cache.
///
/// [`TileEdge`] is compared and hashed but not ordered, so the cache cannot use it as a
/// `BTreeMap` key directly; the ordinal is that missing total order, spelled out.
const fn edge_ordinal(edge: TileEdge) -> u8 {
    match edge {
        TileEdge::West => 0,
        TileEdge::East => 1,
        TileEdge::South => 2,
        TileEdge::North => 3,
    }
}

fn check_bounds(grid: &NavGrid, tile: TileKey, cell: NavCell) -> Result<(), NavHostError> {
    if cell.x() >= grid.cells() || cell.z() >= grid.cells() {
        return Err(NavHostError::CellOutOfBounds {
            tile,
            cell,
            cells: grid.cells(),
        });
    }
    Ok(())
}

fn check_walkable(grid: &NavGrid, tile: TileKey, cell: NavCell) -> Result<(), NavHostError> {
    if !grid.is_walkable(cell) {
        return Err(NavHostError::CellBlocked { tile, cell });
    }
    Ok(())
}

fn component_of(grid: &NavGrid, tile: TileKey, cell: NavCell) -> Result<u32, NavHostError> {
    grid.component_of(cell)
        .ok_or(NavHostError::CellBlocked { tile, cell })
}

/// Lifts an in-tile refusal, promoting the budgets the host shares with the grid.
fn lift_nav(tile: TileKey, error: NavError) -> NavHostError {
    match error {
        NavError::ExpandedLimit { needed, limit } => NavHostError::ExpandedLimit { needed, limit },
        NavError::WorkLimit { needed, limit } => NavHostError::WorkLimit { needed, limit },
        other => NavHostError::Tile { tile, error: other },
    }
}
