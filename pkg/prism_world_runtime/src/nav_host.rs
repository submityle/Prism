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
    path_on_grid, NavCell, NavError, NavGrid, NavPath, NavQueryLimits, NavRequest, NavSource,
    TileEdge, TileKey, NAV_EXPAND_WORK, NAV_PATH_CELL_BYTES,
};

pub(crate) mod seam;

mod route;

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
        }
    }

    /// True when every budget can admit at least one unit of work.
    pub const fn is_valid(&self) -> bool {
        self.max_tiles > 0
            && self.max_high_level_nodes > 0
            && self.max_expanded_nodes > 0
            && self.max_bytes > 0
            && self.max_work_units > 0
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
        let answer = self.query(request)?;
        if answer.is_ready() {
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
        Ok(answer)
    }

    fn plan(&self, request: &NavHostRequest) -> Result<NavHostPlan, NavHostError> {
        if !self.config.is_valid() {
            return Err(NavHostError::BudgetInvalid);
        }
        if !request.limits.is_valid() {
            return Err(NavHostError::LimitsInvalid);
        }
        let resident = self.resident_bytes();
        if resident > self.config.max_bytes {
            return Err(NavHostError::ByteLimit {
                needed: resident,
                limit: self.config.max_bytes,
            });
        }
        let mut session = QuerySession::new(self, request);
        let answer = session.plan()?;
        Ok(NavHostPlan {
            answer,
            cache_hits: session.cache_hits,
            cache_misses: session.cache_misses,
            expanded: session.expanded,
            work_units: session.work_units,
            nodes: session.nodes,
        })
    }

    fn apply(&mut self, plan: NavHostPlan) -> Result<NavHostAnswer, NavHostError> {
        let mut fresh = 0;
        for need in plan.answer.needs() {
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
        self.counters.cache_hits = self.counters.cache_hits.saturating_add(plan.cache_hits);
        self.counters.cache_misses = self.counters.cache_misses.saturating_add(plan.cache_misses);
        self.counters.expanded = self.counters.expanded.saturating_add(plan.expanded);
        self.counters.work_units = self.counters.work_units.saturating_add(plan.work_units);
        self.counters.nodes = self.counters.nodes.saturating_add(plan.nodes);
        if plan.answer.is_ready() {
            self.counters.queries = self.counters.queries.saturating_add(1);
            return Ok(plan.answer);
        }
        self.counters.needs = self.counters.needs.saturating_add(1);
        let needs = plan.answer.needs().to_vec();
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
        Ok(plan.answer)
    }
}

/// A completed, affordable plan waiting to be committed.
struct NavHostPlan {
    answer: NavHostAnswer,
    cache_hits: usize,
    cache_misses: usize,
    expanded: usize,
    work_units: usize,
    nodes: usize,
}

/// Read-only planning state of one query.
///
/// Counters and budget consumption live here rather than on the host, which is what
/// makes "a refusal changes nothing" true by construction: the only writer is
/// [`NavHost::apply`], and it runs only after planning succeeded.
struct QuerySession<'a> {
    host: &'a NavHost,
    config: NavHostConfig,
    request: &'a NavHostRequest,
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
    fn new(host: &'a NavHost, request: &'a NavHostRequest) -> Self {
        Self {
            host,
            config: host.config,
            request,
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

    fn plan(&mut self) -> Result<NavHostAnswer, NavHostError> {
        let request = self.request;
        let start = request.start;
        let goal = request.goal;
        let mut absent: BTreeSet<TileKey> = BTreeSet::new();
        if self.lookup(start.tile).is_none() {
            absent.insert(start.tile);
        }
        if self.lookup(goal.tile).is_none() {
            absent.insert(goal.tile);
        }
        if !absent.is_empty() {
            return Ok(self.needs_answer(absent));
        }
        let start_grid = self
            .lookup(start.tile)
            .ok_or(NavHostError::GridMissing { tile: start.tile })?;
        let goal_grid = self
            .lookup(goal.tile)
            .ok_or(NavHostError::GridMissing { tile: goal.tile })?;
        check_bounds(start_grid, start.tile, start.cell)?;
        check_bounds(goal_grid, goal.tile, goal.cell)?;
        check_walkable(start_grid, start.tile, start.cell)?;
        check_walkable(goal_grid, goal.tile, goal.cell)?;
        let start_component = component_of(start_grid, start.tile, start.cell)?;
        let goal_component = component_of(goal_grid, goal.tile, goal.cell)?;
        if start.tile == goal.tile {
            return self.plan_single(start_grid, start_component, goal_component);
        }
        let mut route = route::search(
            self,
            RouteNode::new(start.tile, start_component),
            RouteNode::new(goal.tile, goal_component),
            goal.cell,
        )?;
        match route.take() {
            Some(planned) => self.stitch(planned),
            None => {
                if self.needs.is_empty() {
                    return Err(NavHostError::NoRoute { nodes: self.nodes });
                }
                let needs = core::mem::take(&mut self.needs);
                Ok(self.needs_answer(needs))
            }
        }
    }

    fn plan_single(
        &mut self,
        grid: &'a NavGrid,
        start_component: u32,
        goal_component: u32,
    ) -> Result<NavHostAnswer, NavHostError> {
        let request = self.request;
        if start_component != goal_component {
            return Err(NavHostError::Disconnected {
                tile: request.start.tile,
                start_component,
                goal_component,
            });
        }
        let limits = self.segment_limits()?;
        let path = path_on_grid(
            grid,
            &NavRequest::new(request.start.cell, request.goal.cell, limits, grid.source()),
        )
        .map_err(|error| lift_nav(request.start.tile, error))?;
        self.charge_expanded(path.expanded())?;
        self.charge_work(path.work_units())?;
        self.charge_bytes(path.bytes())?;
        self.charge_node()?;
        let segment = NavTileSegment::from_path(request.start.tile, &path);
        let tiles: Vec<TileKey> = alloc::vec![request.start.tile];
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

    fn stitch(&mut self, planned: PlannedRoute) -> Result<NavHostAnswer, NavHostError> {
        let request = self.request;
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
        let mut from_cell = request.start.cell;
        for (index, node) in planned.nodes.iter().enumerate() {
            let to_cell = match planned.crossings.get(index) {
                Some(crossing) => crossing.from_cell(),
                None => request.goal.cell,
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

    fn needs_answer(&mut self, tiles: impl IntoIterator<Item = TileKey>) -> NavHostAnswer {
        let mut needs: Vec<NavTileNeed> = Vec::new();
        for tile in tiles {
            let previous = self.host.demand(tile).map_or(0, |demand| demand.requests);
            needs.push(NavTileNeed::new(tile, previous.saturating_add(1)));
        }
        NavHostAnswer::NeedsTiles { tiles: needs }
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
        let base = self.request.limits;
        Ok(NavQueryLimits::new(
            expanded.min(base.max_expanded_nodes),
            work.min(base.max_work_units),
            base.max_path_cells,
            base.max_path_bytes.min(remaining.max(NAV_PATH_CELL_BYTES)),
            base.max_scratch_bytes,
        ))
    }

    /// Derives and caches the seam leaving `from` over `edge`, charging for it first.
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
