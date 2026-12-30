//! Deterministic walkable grids and grid routing over the terrain lattice.
//!
//! This module turns a collision surface into the two things higher-level movement
//! logic actually consumes: a walkability grid with stable component labels, and a
//! deterministic, interruptible path query over that grid.
//!
//! # Coordinate system and lattice alignment
//!
//! A [`NavLattice`] is addressed in *lattice* coordinates: sample `(x, z)` sits at
//! the corner shared by cells `(x - 1, z - 1)`, `(x, z - 1)`, `(x - 1, z)` and
//! `(x, z)`, with `x` and `z` in `0 ..= 2^level`. Cell `(x, z)` therefore covers the
//! sample rectangle `[x, x + 1] x [z, z + 1]`, exactly the rectangle the terrain
//! lattice cell covers. The walkable grid is *derived* from that lattice and never
//! resampled: the constructor rejects any height or region stream whose length is
//! not the level-derived sample or cell count, and the build rejects a lattice whose
//! level differs from the collision representation's LOD, so a caller cannot
//! silently hand in a differently-sampled surface.
//!
//! # Walkability criteria
//!
//! Everything is integer millimetres and Q10 slopes; there is no division, no
//! rounding, and no floating point on the criteria path. For one lattice edge with
//! sample heights `h0` and `h1`:
//!
//! * step: `|h1 - h0| <= max_step_mm`;
//! * slope: `|h1 - h0| * NAV_SLOPE_SCALE <= max_slope_q10 * spacing_mm`;
//!
//! and a cell is walkable only when its region flags carry no blocking bit and all
//! four of its bounding lattice edges pass both tests. Diagonal moves additionally
//! require both orthogonal neighbours to be walkable (the corner-cut rule: a
//! diagonal may never squeeze between two blocked cells) and the two lattice
//! diagonals through the shared corner to pass the same rise test.
//!
//! # Determinism
//!
//! Cell index is `z * cells + x`. Components are numbered by first appearance in
//! that order, so the same lattice always produces the same labels. The search uses
//! a binary heap whose tie-break is written down (`f` ascending, then `g`
//! descending, then cell index ascending) and a fixed neighbour order, so the same
//! request always produces the same path and the same counters.
//!
//! # Fail-closed budgets
//!
//! Build budgets (cells, samples, bytes, work) are checked before the first
//! allocation. Query budgets (expanded nodes, work, path cells, path bytes, scratch
//! bytes) are checked before allocation and, for the two open-ended ones, before
//! each expansion and each path append. A refusal returns an error and leaves every
//! externally visible state byte-identical.
//!
//! # Representation changes and LOD morphs
//!
//! [`NavRuntime`] never upgrades a grid incrementally: a component label is a
//! global property of the whole grid, and a single changed edge can renumber every
//! component, so an incremental relabel would be a full rebuild wearing a cheaper
//! name. Instead the runtime either rebuilds wholesale ([`NavRuntime::rebuild`], the
//! new grid replaces the old one in one assignment) or is invalidated explicitly
//! ([`NavRuntime::invalidate`]). While no grid is installed, and while the installed
//! grid's [`NavSource`] does not match the caller's expectation, every query is
//! refused with [`NavError::GridUnavailable`] or [`NavError::SourceMismatch`]: the
//! conservative answer during a morph or a heightfield/dual-contouring switch is "no
//! path", never "path through the old surface".

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cell::Cell;
use core::cmp::Ordering;
use core::fmt;

use crate::terrain_collision_lod::{fold, FNV_OFFSET};
use crate::terrain_collision_switch::{CollisionRepresentationKind, RegionCollisionRepresentation};
use crate::tile::TileKey;

/// Version of the walkability grid and path query contracts.
pub const NAV_VERSION: u32 = 1;

/// Deepest lattice level this module will materialise (`1024 x 1024` cells).
pub const NAV_MAX_LEVEL: u8 = 10;

/// Largest lattice spacing accepted, in millimetres (one hundred metres).
pub const NAV_MAX_SPACING_MM: u32 = 100_000;

/// Largest absolute sample height accepted, in millimetres (one hundred kilometres).
pub const NAV_MAX_ABS_HEIGHT_MM: i32 = 100_000_000;

/// Fixed-point scale of [`NavBuildLimits::max_slope_q10`]: rise per 1024 mm of run.
pub const NAV_SLOPE_SCALE: u32 = 1024;

/// Largest accepted slope, in Q10 units: `4096` is roughly 76 degrees.
pub const NAV_MAX_SLOPE_Q10: u32 = 4096;

/// Cost of one orthogonal grid step, in Q10 cost units.
pub const NAV_STRAIGHT_COST: u64 = 10;

/// Cost of one diagonal grid step, in Q10 cost units.
pub const NAV_DIAGONAL_COST: u64 = 14;

/// Multiplier applied to a step that enters a [`NavRegion`] marked rough.
pub const NAV_ROUGH_MULTIPLIER: u64 = 2;

/// Resident bytes per walkable-grid cell: walkable flag, region byte, component id.
pub const NAV_CELL_BYTES: usize = 6;

/// Bytes per lattice sample copied into the grid.
pub const NAV_SAMPLE_BYTES: usize = 4;

/// Bytes per union-find slot during the build (peak scratch, not resident).
pub const NAV_UNION_BYTES: usize = 4;

/// Bytes per path cell.
pub const NAV_PATH_CELL_BYTES: usize = 4;

/// Bytes per search scratch slot: `g` score (8) plus parent index (4).
pub const NAV_NODE_BYTES: usize = 12;

/// Component id of a cell that cannot be stood on.
pub const NAV_NO_COMPONENT: u32 = u32::MAX;

/// Parent marker meaning "no predecessor recorded".
pub const NAV_NO_PARENT: u32 = u32::MAX;

/// Work charged per lattice sample during a build.
pub const NAV_BUILD_WORK_PER_SAMPLE: usize = 1;

/// Work charged per grid cell during a build:
/// 4 bounding-edge tests, 1 region write, 8 neighbour probes, 2 label writes.
pub const NAV_BUILD_WORK_PER_CELL: usize = 15;

/// Work charged per expanded node during a query: 8 neighbour probes plus 1 close.
pub const NAV_EXPAND_WORK: usize = 9;

/// Fixed neighbour probe order: orthogonal first, then diagonals, always `+` before `-`.
const NAV_NEIGHBOUR_OFFSETS: [(i64, i64); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

/// Every refusal this module can produce.
///
/// Each variant names the quantity that failed and both sides of the comparison so
/// a caller can log the number without re-deriving it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavError {
    /// A [`NavRegion`] word used a bit outside [`NavRegion::ALL_BITS`].
    RegionFlagsOutOfRange {
        /// Offending bit word.
        bits: u8,
    },
    /// A lattice level exceeded [`NAV_MAX_LEVEL`].
    LevelOutOfRange {
        /// Requested level.
        level: u32,
        /// Largest accepted level.
        limit: u32,
    },
    /// A lattice spacing was zero or exceeded [`NAV_MAX_SPACING_MM`].
    SpacingOutOfRange {
        /// Requested spacing in millimetres.
        spacing_mm: u32,
        /// Largest accepted spacing in millimetres.
        limit: u32,
    },
    /// The height stream length was not the level-derived sample count.
    HeightStreamMismatch {
        /// Sample count implied by the level.
        expected: usize,
        /// Sample count actually supplied.
        found: usize,
    },
    /// The region stream length was neither empty nor the cell count.
    RegionStreamMismatch {
        /// Cell count implied by the level.
        expected: usize,
        /// Region entries actually supplied.
        found: usize,
    },
    /// A sample height magnitude exceeded [`NAV_MAX_ABS_HEIGHT_MM`].
    HeightOutOfRange {
        /// Sample index that failed.
        index: usize,
        /// Offending height in millimetres.
        height_mm: i32,
    },
    /// A height input was not finite, or was not representable in millimetres.
    HeightNotFinite,
    /// A limit set was internally inconsistent (negative step, absurd slope).
    LimitsInvalid,
    /// An intermediate size overflowed `usize`.
    SizeOverflow,
    /// An allocation was refused by the global allocator.
    AllocationFailed,
    /// The lattice level did not equal the collision representation's LOD.
    LodMismatch {
        /// Lattice level supplied.
        lattice: u32,
        /// LOD carried by the source token.
        source: u32,
    },
    /// The installed grid was built from a different collision surface.
    SourceMismatch {
        /// Fingerprint of the installed source.
        installed: u64,
        /// Fingerprint the caller expected.
        requested: u64,
    },
    /// No grid is installed, so walkability is unknown.
    GridUnavailable,
    /// The cell budget was below the level-derived cell count.
    CellLimit {
        /// Cell count the level requires.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// The sample budget was below the level-derived sample count.
    SampleLimit {
        /// Sample count the level requires.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// The byte budget was below the closed-form peak requirement.
    ByteLimit {
        /// Peak bytes the build needs.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// The work budget was below the closed-form requirement.
    WorkLimit {
        /// Work units already spent plus the unit that would overflow the budget.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// The expansion budget would be exceeded by one more node.
    ExpandedLimit {
        /// Expansions already performed plus one.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// The path would grow past the cell budget.
    PathCellLimit {
        /// Path length that would be written.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// The path would grow past the byte budget.
    PathByteLimit {
        /// Path bytes that would be written.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// The query scratch requirement exceeded the scratch budget.
    ScratchLimit {
        /// Scratch bytes the query needs.
        needed: usize,
        /// Budget supplied.
        limit: usize,
    },
    /// A cell coordinate lay outside the grid.
    CellOutOfBounds {
        /// Offending cell.
        cell: NavCell,
        /// Cells per axis in the grid.
        cells: u32,
    },
    /// A cell that must be stood on is not walkable.
    CellBlocked {
        /// Offending cell.
        cell: NavCell,
    },
    /// Start and goal live in different components, so no path exists.
    Disconnected {
        /// Component of the start cell.
        start_component: u32,
        /// Component of the goal cell.
        goal_component: u32,
    },
    /// The open set drained without reaching the goal.
    SearchExhausted,
    /// A supplied path contained a step the grid does not allow.
    PathNotLegal {
        /// Index of the step that failed.
        index: usize,
    },
    /// A path had no cells at all.
    EmptyPath,
}

impl fmt::Display for NavError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RegionFlagsOutOfRange { bits } => {
                write!(formatter, "nav region flags {bits:#04x} use undefined bits")
            }
            Self::LevelOutOfRange { level, limit } => {
                write!(
                    formatter,
                    "nav lattice level {level} exceeds maximum {limit}"
                )
            }
            Self::SpacingOutOfRange { spacing_mm, limit } => {
                write!(formatter, "nav spacing {spacing_mm} mm outside 1..={limit}")
            }
            Self::HeightStreamMismatch { expected, found } => {
                write!(
                    formatter,
                    "nav height stream has {found} samples, level needs {expected}"
                )
            }
            Self::RegionStreamMismatch { expected, found } => {
                write!(
                    formatter,
                    "nav region stream has {found} entries, level needs {expected}"
                )
            }
            Self::HeightOutOfRange { index, height_mm } => {
                write!(
                    formatter,
                    "nav sample {index} height {height_mm} mm out of range"
                )
            }
            Self::HeightNotFinite => {
                write!(formatter, "nav height input is not a finite number")
            }
            Self::LimitsInvalid => {
                write!(formatter, "nav limits are internally inconsistent")
            }
            Self::SizeOverflow => {
                write!(formatter, "nav sizing arithmetic overflowed")
            }
            Self::AllocationFailed => {
                write!(formatter, "nav allocation was refused")
            }
            Self::LodMismatch { lattice, source } => {
                write!(
                    formatter,
                    "nav lattice level {lattice} differs from source LOD {source}"
                )
            }
            Self::SourceMismatch {
                installed,
                requested,
            } => {
                write!(
                    formatter,
                    "nav grid source {installed:016x} differs from request {requested:016x}"
                )
            }
            Self::GridUnavailable => {
                write!(
                    formatter,
                    "nav grid is not installed, so walkability is unknown"
                )
            }
            Self::CellLimit { needed, limit } => {
                write!(
                    formatter,
                    "nav build needs {needed} cells but budget is {limit}"
                )
            }
            Self::SampleLimit { needed, limit } => {
                write!(
                    formatter,
                    "nav build needs {needed} samples but budget is {limit}"
                )
            }
            Self::ByteLimit { needed, limit } => {
                write!(
                    formatter,
                    "nav build needs {needed} bytes but budget is {limit}"
                )
            }
            Self::WorkLimit { needed, limit } => {
                write!(formatter, "nav work {needed} exceeds budget {limit}")
            }
            Self::ExpandedLimit { needed, limit } => {
                write!(formatter, "nav expansion {needed} exceeds budget {limit}")
            }
            Self::PathCellLimit { needed, limit } => {
                write!(
                    formatter,
                    "nav path would hold {needed} cells but budget is {limit}"
                )
            }
            Self::PathByteLimit { needed, limit } => {
                write!(
                    formatter,
                    "nav path would hold {needed} bytes but budget is {limit}"
                )
            }
            Self::ScratchLimit { needed, limit } => {
                write!(
                    formatter,
                    "nav query needs {needed} scratch bytes but budget is {limit}"
                )
            }
            Self::CellOutOfBounds { cell, cells } => {
                write!(
                    formatter,
                    "nav cell ({}, {}) outside grid of {cells}",
                    cell.x, cell.z
                )
            }
            Self::CellBlocked { cell } => {
                write!(
                    formatter,
                    "nav cell ({}, {}) is not walkable",
                    cell.x, cell.z
                )
            }
            Self::Disconnected {
                start_component,
                goal_component,
            } => {
                write!(
                    formatter,
                    "nav start component {start_component} cannot reach {goal_component}"
                )
            }
            Self::SearchExhausted => {
                write!(formatter, "nav open set drained before reaching the goal")
            }
            Self::PathNotLegal { index } => {
                write!(formatter, "nav path step {index} is not traversable")
            }
            Self::EmptyPath => {
                write!(formatter, "nav path contains no cells")
            }
        }
    }
}

impl core::error::Error for NavError {}

/// Integer millimetres from a metre height.
///
/// This is the only floating-point touchpoint in the module, and it exists solely to
/// cross the collision surfaces' `f32`/`f64` boundary. It rounds half away from zero
/// via `roundf` and rejects anything whose millimetre form leaves
/// `+/- NAV_MAX_ABS_HEIGHT_MM`, so the fixed-point twin downstream never sees a value
/// it cannot represent. Callers that already own integer millimetres should not go
/// through this function.
pub fn nav_height_mm_from_metres(height_m: f32) -> Result<i32, NavError> {
    if !height_m.is_finite() {
        return Err(NavError::HeightNotFinite);
    }
    let scaled = height_m * 1000.0_f32;
    if !scaled.is_finite() {
        return Err(NavError::HeightOutOfRange {
            index: 0,
            height_mm: NAV_MAX_ABS_HEIGHT_MM,
        });
    }
    let rounded = libm::roundf(scaled);
    let limit = NAV_MAX_ABS_HEIGHT_MM as f32;
    if rounded < -limit || rounded > limit {
        return Err(NavError::HeightOutOfRange {
            index: 0,
            height_mm: rounded as i32,
        });
    }
    Ok(rounded as i32)
}

/// Region classification of one grid cell.
///
/// The blocking bits are water, cliff, and structure; rough terrain stays walkable
/// but every step into it costs [`NAV_ROUGH_MULTIPLIER`] times the base cost.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavRegion(u8);

impl NavRegion {
    /// No blocking bit and no cost penalty.
    pub const OPEN: Self = Self(0);
    /// Water: never walkable.
    pub const WATER: Self = Self(1);
    /// Cliff face: never walkable.
    pub const CLIFF: Self = Self(2);
    /// Structure (building, wall, prop): never walkable.
    pub const STRUCTURE: Self = Self(4);
    /// Rough ground: walkable at double step cost.
    pub const ROUGH: Self = Self(8);
    /// Union of every defined bit.
    pub const ALL_BITS: u8 = 15;
    /// Union of every blocking bit.
    pub const BLOCKING_BITS: u8 = 7;

    /// Builds a region word, rejecting undefined bits.
    pub const fn from_bits(bits: u8) -> Result<Self, NavError> {
        if bits & !Self::ALL_BITS != 0 {
            return Err(NavError::RegionFlagsOutOfRange { bits });
        }
        Ok(Self(bits))
    }

    /// Raw bit word.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// True when the cell cannot be stood on at all.
    pub const fn is_blocked(self) -> bool {
        self.0 & Self::BLOCKING_BITS != 0
    }

    /// True when the cell is walkable but penalised.
    pub const fn is_rough(self) -> bool {
        !self.is_blocked() && self.0 & Self::ROUGH.0 != 0
    }
}

/// One walkable-grid cell, addressed in lattice coordinates.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct NavCell {
    x: u32,
    z: u32,
}

impl NavCell {
    /// Builds a cell coordinate. Bounds are checked when the cell is used.
    pub const fn new(x: u32, z: u32) -> Self {
        Self { x, z }
    }

    /// Column index.
    pub const fn x(self) -> u32 {
        self.x
    }

    /// Row index.
    pub const fn z(self) -> u32 {
        self.z
    }
}

/// Identity of the collision surface a grid was derived from.
///
/// A grid is only valid for the exact surface it was built from, so every query
/// names the source it expects and the runtime refuses a mismatch instead of
/// answering from a surface that has since moved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavSource {
    kind: CollisionRepresentationKind,
    tile: TileKey,
    lod: u32,
    fingerprint: u64,
}

impl NavSource {
    /// Builds a source token from an explicit identity.
    pub const fn new(
        kind: CollisionRepresentationKind,
        tile: TileKey,
        lod: u32,
        fingerprint: u64,
    ) -> Self {
        Self {
            kind,
            tile,
            lod,
            fingerprint,
        }
    }

    /// Copies the identity out of an installed collision representation.
    pub fn from_representation(representation: &RegionCollisionRepresentation) -> Self {
        Self {
            kind: representation.kind(),
            tile: representation.tile(),
            lod: representation.lod(),
            fingerprint: representation.fingerprint(),
        }
    }

    /// Collision representation kind.
    pub const fn kind(self) -> CollisionRepresentationKind {
        self.kind
    }

    /// Tile the surface belongs to.
    pub const fn tile(self) -> TileKey {
        self.tile
    }

    /// Level of detail the surface was built at.
    pub const fn lod(self) -> u32 {
        self.lod
    }

    /// Fingerprint of the surface payload.
    pub const fn fingerprint(self) -> u64 {
        self.fingerprint
    }
}

/// A borrowed, already-aligned view of the collision lattice.
///
/// Heights are integer millimetres in `z * side + x` order with `side = 2^level + 1`;
/// regions are one word per cell in `z * cells + x` order with `cells = 2^level`, and
/// an empty region stream means "every cell open". Both lengths are enforced here so
/// the build never has to guess or resample.
#[derive(Clone, Copy, Debug)]
pub struct NavLattice<'a> {
    level: u8,
    spacing_mm: u32,
    heights_mm: &'a [i32],
    regions: &'a [NavRegion],
}

impl<'a> NavLattice<'a> {
    /// Validates the alignment of a lattice view.
    pub fn new(
        level: u8,
        spacing_mm: u32,
        heights_mm: &'a [i32],
        regions: &'a [NavRegion],
    ) -> Result<Self, NavError> {
        let side = lattice_side(level)?;
        let cells = lattice_cells(level)?;
        if spacing_mm == 0 || spacing_mm > NAV_MAX_SPACING_MM {
            return Err(NavError::SpacingOutOfRange {
                spacing_mm,
                limit: NAV_MAX_SPACING_MM,
            });
        }
        let samples = side.checked_mul(side).ok_or(NavError::SizeOverflow)?;
        if heights_mm.len() != samples {
            return Err(NavError::HeightStreamMismatch {
                expected: samples,
                found: heights_mm.len(),
            });
        }
        let cell_count = cells.checked_mul(cells).ok_or(NavError::SizeOverflow)?;
        if !regions.is_empty() && regions.len() != cell_count {
            return Err(NavError::RegionStreamMismatch {
                expected: cell_count,
                found: regions.len(),
            });
        }
        Ok(Self {
            level,
            spacing_mm,
            heights_mm,
            regions,
        })
    }

    /// Level of detail of the lattice.
    pub const fn level(&self) -> u8 {
        self.level
    }

    /// Uniform lattice spacing in millimetres.
    pub const fn spacing_mm(&self) -> u32 {
        self.spacing_mm
    }

    /// Samples per axis (`2^level + 1`).
    pub fn side(&self) -> usize {
        (1_usize << self.level) + 1
    }

    /// Cells per axis (`2^level`).
    pub fn cells(&self) -> usize {
        1_usize << self.level
    }

    /// Borrowed height stream in millimetres.
    pub const fn heights_mm(&self) -> &'a [i32] {
        self.heights_mm
    }

    /// Borrowed region stream; empty means every cell open.
    pub const fn regions(&self) -> &'a [NavRegion] {
        self.regions
    }

    /// Height of one lattice sample, or `None` when out of range.
    pub fn height_mm(&self, x: usize, z: usize) -> Option<i32> {
        if x >= self.side() || z >= self.side() {
            return None;
        }
        self.heights_mm.get(z * self.side() + x).copied()
    }
}

/// Build budgets plus the two walkability criteria.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavBuildLimits {
    /// Maximum cell count (`4^level`) the build may materialise.
    pub max_cells: usize,
    /// Maximum lattice sample count (`(2^level + 1)^2`) the build may copy.
    pub max_samples: usize,
    /// Maximum peak bytes: resident grid plus union-find scratch.
    pub max_bytes: usize,
    /// Maximum closed-form work units.
    pub max_work_units: usize,
    /// Largest walkable rise between two neighbouring samples, in millimetres.
    pub max_step_mm: i32,
    /// Largest walkable slope as rise per [`NAV_SLOPE_SCALE`] of run.
    pub max_slope_q10: u32,
}

impl NavBuildLimits {
    /// Builds a limit set.
    pub const fn new(
        max_cells: usize,
        max_samples: usize,
        max_bytes: usize,
        max_work_units: usize,
        max_step_mm: i32,
        max_slope_q10: u32,
    ) -> Self {
        Self {
            max_cells,
            max_samples,
            max_bytes,
            max_work_units,
            max_step_mm,
            max_slope_q10,
        }
    }

    /// True when the criteria are physically meaningful.
    pub const fn is_valid(&self) -> bool {
        self.max_step_mm >= 0 && self.max_slope_q10 <= NAV_MAX_SLOPE_Q10
    }
}

/// Closed-form accounting of one build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavBuildStats {
    /// Lattice samples copied into the grid.
    pub samples: usize,
    /// Grid cells in the square grid.
    pub cells: usize,
    /// Cells that passed every criterion.
    pub walkable_cells: usize,
    /// Cells that failed at least one criterion.
    pub blocked_cells: usize,
    /// Number of distinct walkable components.
    pub components: u32,
    /// Peak bytes: samples plus resident cells plus union-find scratch.
    pub bytes: usize,
    /// Closed-form work units of the whole build.
    pub work_units: usize,
}

/// Peak bytes a build at `level` needs, for planning a byte budget.
pub fn nav_build_bytes(level: u8) -> Result<usize, NavError> {
    let cells = lattice_cells(level)?;
    let cell_count = cells.checked_mul(cells).ok_or(NavError::SizeOverflow)?;
    let samples = cells
        .checked_add(1)
        .and_then(|side| side.checked_mul(side))
        .ok_or(NavError::SizeOverflow)?;
    cells
        .checked_mul(cells)
        .and_then(|_| samples.checked_mul(NAV_SAMPLE_BYTES))
        .and_then(|base| {
            let cell_bytes = cell_count.checked_mul(NAV_CELL_BYTES + NAV_UNION_BYTES)?;
            base.checked_add(cell_bytes)
        })
        .ok_or(NavError::SizeOverflow)
}

/// Closed-form work units a build at `level` costs.
pub fn nav_build_work(level: u8) -> Result<usize, NavError> {
    let cells = lattice_cells(level)?;
    let cell_count = cells.checked_mul(cells).ok_or(NavError::SizeOverflow)?;
    let samples = cells
        .checked_add(1)
        .and_then(|side| side.checked_mul(side))
        .ok_or(NavError::SizeOverflow)?;
    samples
        .checked_mul(NAV_BUILD_WORK_PER_SAMPLE)
        .and_then(|base| {
            let cell_work = cell_count.checked_mul(NAV_BUILD_WORK_PER_CELL)?;
            base.checked_add(cell_work)
        })
        .ok_or(NavError::SizeOverflow)
}

/// Scratch bytes a query over a grid at `level` needs before it can search.
pub fn nav_query_scratch_bytes(level: u8) -> Result<usize, NavError> {
    let cells = lattice_cells(level)?;
    let cell_count = cells.checked_mul(cells).ok_or(NavError::SizeOverflow)?;
    cell_count
        .checked_mul(NAV_NODE_BYTES)
        .ok_or(NavError::SizeOverflow)
}

/// A built, immutable walkability grid.
///
/// The grid owns its sample heights, so it outlives the collision surface it was
/// derived from and a query never has to re-read a surface that may have changed.
#[derive(Clone, Debug)]
pub struct NavGrid {
    source: NavSource,
    level: u8,
    cells: u32,
    spacing_mm: u32,
    max_step_mm: i32,
    max_slope_q10: u32,
    heights_mm: Vec<i32>,
    region: Vec<NavRegion>,
    walkable: Vec<u8>,
    component: Vec<u32>,
    component_count: u32,
    stats: NavBuildStats,
    fingerprint: u64,
}

/// Borrowed view of the grid arrays a criteria check needs.
struct GridCore<'a> {
    heights: &'a [i32],
    walkable: &'a [u8],
    cells: usize,
    spacing_mm: u32,
    max_step_mm: i32,
    max_slope_q10: u32,
}

impl GridCore<'_> {
    fn sample(&self, x: usize, z: usize) -> i32 {
        let side = self.cells + 1;
        self.heights[z * side + x]
    }

    fn index(&self, cell: NavCell) -> Option<usize> {
        if cell.x >= self.cells as u32 || cell.z >= self.cells as u32 {
            return None;
        }
        Some(cell.z as usize * self.cells + cell.x as usize)
    }

    fn walkable_at(&self, cell: NavCell) -> bool {
        self.index(cell)
            .and_then(|index| self.walkable.get(index))
            .is_some_and(|flag| *flag != 0)
    }

    fn rise_ok(&self, first: i32, second: i32) -> bool {
        let difference = i64::from(second) - i64::from(first);
        let rise = if difference < 0 {
            -difference
        } else {
            difference
        };
        if rise > i64::from(self.max_step_mm) {
            return false;
        }
        let scaled = rise.saturating_mul(i64::from(NAV_SLOPE_SCALE));
        let allowed = i64::from(self.max_slope_q10).saturating_mul(i64::from(self.spacing_mm));
        scaled <= allowed
    }

    fn cell_criteria(&self, x: usize, z: usize) -> bool {
        let south_west = self.sample(x, z);
        let south_east = self.sample(x + 1, z);
        let north_west = self.sample(x, z + 1);
        let north_east = self.sample(x + 1, z + 1);
        self.rise_ok(south_west, south_east)
            && self.rise_ok(south_east, north_east)
            && self.rise_ok(north_west, north_east)
            && self.rise_ok(south_west, north_west)
    }

    fn diagonal_rises_ok(&self, from: NavCell, to: NavCell) -> bool {
        let x1 = i64::from(from.x);
        let z1 = i64::from(from.z);
        let x2 = i64::from(to.x);
        let z2 = i64::from(to.z);
        let step_x = if x2 > x1 { 1 } else { -1 };
        let step_z = if z2 > z1 { 1 } else { -1 };
        let corner_x = x1 + if step_x > 0 { 1 } else { 0 };
        let corner_z = z1 + if step_z > 0 { 1 } else { 0 };
        let far_from_x = x1 + if step_x > 0 { 0 } else { 1 };
        let far_from_z = z1 + if step_z > 0 { 0 } else { 1 };
        let far_to_x = x2 + if step_x > 0 { 1 } else { 0 };
        let far_to_z = z2 + if step_z > 0 { 1 } else { 0 };
        let corner = self.sample(corner_x as usize, corner_z as usize);
        let far_from = self.sample(far_from_x as usize, far_from_z as usize);
        let far_to = self.sample(far_to_x as usize, far_to_z as usize);
        // The two waist pairs: the corners each cell owns exclusively. Testing both
        // makes the rule symmetric, so a diagonal is refused in either direction.
        let from_a = self.sample(corner_x as usize, z1 as usize);
        let from_b = self.sample(x1 as usize, corner_z as usize);
        let to_a = self.sample(corner_x as usize, z2 as usize);
        let to_b = self.sample(x2 as usize, corner_z as usize);
        self.rise_ok(far_from, corner)
            && self.rise_ok(corner, far_to)
            && self.rise_ok(from_a, from_b)
            && self.rise_ok(to_a, to_b)
    }

    fn step_traversable(&self, from: NavCell, to: NavCell) -> bool {
        let Some(from_index) = self.index(from) else {
            return false;
        };
        let Some(to_index) = self.index(to) else {
            return false;
        };
        if self.walkable[from_index] == 0 || self.walkable[to_index] == 0 {
            return false;
        }
        let delta_x = i64::from(to.x) - i64::from(from.x);
        let delta_z = i64::from(to.z) - i64::from(from.z);
        if delta_x.abs() > 1 || delta_z.abs() > 1 || (delta_x == 0 && delta_z == 0) {
            return false;
        }
        if delta_x != 0 && delta_z != 0 {
            let side_x = NavCell::new(to.x, from.z);
            let side_z = NavCell::new(from.x, to.z);
            if !self.walkable_at(side_x) || !self.walkable_at(side_z) {
                return false;
            }
            return self.diagonal_rises_ok(from, to);
        }
        true
    }
}

impl NavGrid {
    /// Collision surface the grid was derived from.
    pub const fn source(&self) -> NavSource {
        self.source
    }

    /// Level of detail of the grid.
    pub const fn level(&self) -> u8 {
        self.level
    }

    /// Cells per axis.
    pub const fn cells(&self) -> u32 {
        self.cells
    }

    /// Samples per axis.
    pub const fn side(&self) -> u32 {
        self.cells + 1
    }

    /// Uniform lattice spacing in millimetres.
    pub const fn spacing_mm(&self) -> u32 {
        self.spacing_mm
    }

    /// Largest walkable rise between two neighbouring samples, in millimetres.
    pub const fn max_step_mm(&self) -> i32 {
        self.max_step_mm
    }

    /// Largest walkable slope, as rise per [`NAV_SLOPE_SCALE`] of run.
    pub const fn max_slope_q10(&self) -> u32 {
        self.max_slope_q10
    }

    /// Closed-form accounting of the build that produced this grid.
    pub const fn stats(&self) -> NavBuildStats {
        self.stats
    }

    /// Fingerprint over the level, criteria, source, heights, flags, and components.
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Number of distinct walkable components.
    pub const fn component_count(&self) -> u32 {
        self.component_count
    }

    /// Number of cells that passed every criterion.
    pub const fn walkable_cells(&self) -> usize {
        self.stats.walkable_cells
    }

    fn core(&self) -> GridCore<'_> {
        GridCore {
            heights: &self.heights_mm,
            walkable: &self.walkable,
            cells: self.cells as usize,
            spacing_mm: self.spacing_mm,
            max_step_mm: self.max_step_mm,
            max_slope_q10: self.max_slope_q10,
        }
    }

    /// True when the cell lies inside the grid and passed every criterion.
    pub fn is_walkable(&self, cell: NavCell) -> bool {
        self.core().walkable_at(cell)
    }

    /// Component id of a cell, or `None` when it is blocked or out of bounds.
    pub fn component_of(&self, cell: NavCell) -> Option<u32> {
        let core = self.core();
        let index = core.index(cell)?;
        let component = *self.component.get(index)?;
        if component == NAV_NO_COMPONENT {
            return None;
        }
        Some(component)
    }

    /// Region word of a cell, or `None` when out of bounds.
    pub fn region_of(&self, cell: NavCell) -> Option<NavRegion> {
        let index = self.core().index(cell)?;
        self.region.get(index).copied()
    }

    /// Height of one lattice sample, or `None` when out of bounds.
    pub fn sample_height_mm(&self, x: u32, z: u32) -> Option<i32> {
        let side = self.side();
        if x >= side || z >= side {
            return None;
        }
        self.heights_mm
            .get(z as usize * side as usize + x as usize)
            .copied()
    }

    /// Lowest corner of a cell: the surface a standee rests on.
    pub fn cell_floor_mm(&self, cell: NavCell) -> Option<i32> {
        let corners = self.cell_corners(cell)?;
        let mut floor = corners[0];
        for value in corners.iter().skip(1) {
            if *value < floor {
                floor = *value;
            }
        }
        Some(floor)
    }

    /// Highest corner of a cell: the surface a standee's span must clear.
    pub fn cell_ceiling_mm(&self, cell: NavCell) -> Option<i32> {
        let corners = self.cell_corners(cell)?;
        let mut ceiling = corners[0];
        for value in corners.iter().skip(1) {
            if *value > ceiling {
                ceiling = *value;
            }
        }
        Some(ceiling)
    }

    fn cell_corners(&self, cell: NavCell) -> Option<[i32; 4]> {
        self.core().index(cell)?;
        let south_west = self.sample_height_mm(cell.x, cell.z)?;
        let south_east = self.sample_height_mm(cell.x + 1, cell.z)?;
        let north_west = self.sample_height_mm(cell.x, cell.z + 1)?;
        let north_east = self.sample_height_mm(cell.x + 1, cell.z + 1)?;
        Some([south_west, south_east, north_west, north_east])
    }

    /// True when a move between two neighbouring cells is allowed by the criteria.
    pub fn step_traversable(&self, from: NavCell, to: NavCell) -> bool {
        self.core().step_traversable(from, to)
    }

    /// Cost of one allowed step, including the rough-terrain penalty.
    pub fn step_cost(&self, from: NavCell, to: NavCell) -> Option<u64> {
        if !self.step_traversable(from, to) {
            return None;
        }
        let base = if from.x != to.x && from.z != to.z {
            NAV_DIAGONAL_COST
        } else {
            NAV_STRAIGHT_COST
        };
        let penalty = self
            .region_of(to)
            .filter(|region| region.is_rough())
            .map_or(1, |_| NAV_ROUGH_MULTIPLIER);
        base.checked_mul(penalty)
    }

    /// Cost of walking the integer line between two cells, or `None` when that
    /// line is not traversable.
    ///
    /// A smoothed path [`NavPath`] lists waypoints whose consecutive cells are
    /// joined by exactly this line, so an upper layer can price a smoothed path
    /// segment by segment without re-deriving the geometry.
    pub fn line_cost(&self, from: NavCell, to: NavCell) -> Option<u64> {
        let mut work = 0_usize;
        self.line_cost_clear(from, to, &mut work, usize::MAX)
            .unwrap_or(None)
    }

    /// Expands the integer line between two cells into the full cell chain.
    ///
    /// The result starts at `from`, ends at `to`, and every consecutive pair is a
    /// step [`NavGrid::step_traversable`] allows, so it is directly consumable by a
    /// mover. This is the same line [`NavGrid::line_cost`] prices and
    /// [`smooth_path`] accepts, which is what makes a smoothed waypoint list
    /// walkable rather than merely plausible.
    ///
    /// # Errors
    ///
    /// [`NavError::CellOutOfBounds`] when either endpoint lies outside the grid,
    /// [`NavError::CellBlocked`] when an endpoint is not walkable, and
    /// [`NavError::PathNotLegal`] with the index of the failing step when the line
    /// crosses a cell or a corner the criteria refuse.
    pub fn line_cells(&self, from: NavCell, to: NavCell) -> Result<Vec<NavCell>, NavError> {
        let core = self.core();
        for endpoint in [from, to] {
            if core.index(endpoint).is_none() {
                return Err(NavError::CellOutOfBounds {
                    cell: endpoint,
                    cells: self.cells(),
                });
            }
            if !core.walkable_at(endpoint) {
                return Err(NavError::CellBlocked { cell: endpoint });
            }
        }
        let walker = LineWalker::new(from, to);
        let capacity = walker
            .steps()
            .checked_add(1)
            .ok_or(NavError::SizeOverflow)?;
        let mut out: Vec<NavCell> = Vec::new();
        out.try_reserve(capacity)
            .map_err(|_| NavError::AllocationFailed)?;
        out.push(from);
        let mut walker = walker;
        while !walker.finished() {
            let (previous, next) = walker.advance();
            if self.step_cost(previous, next).is_none() {
                return Err(NavError::PathNotLegal {
                    index: out.len() - 1,
                });
            }
            out.push(next);
        }
        Ok(out)
    }

    /// Number of cells carrying a component id, for cross-checking the labels.
    pub fn component_cells(&self, component: u32) -> usize {
        self.component
            .iter()
            .filter(|value| **value == component)
            .count()
    }
}

/// Builds a walkability grid from an aligned lattice view.
///
/// Every budget is checked against closed-form totals before the first allocation.
/// The grid copies the lattice heights, materialises the regions, flags walkable
/// cells, and labels components by first appearance in `z * cells + x` order.
pub fn build_nav_grid(
    lattice: &NavLattice<'_>,
    source: NavSource,
    limits: NavBuildLimits,
) -> Result<NavGrid, NavError> {
    if !limits.is_valid() {
        return Err(NavError::LimitsInvalid);
    }
    let level = lattice.level();
    if u32::from(level) != source.lod() {
        return Err(NavError::LodMismatch {
            lattice: u32::from(level),
            source: source.lod(),
        });
    }
    let side = lattice.side();
    let cells = lattice.cells();
    let samples = side.checked_mul(side).ok_or(NavError::SizeOverflow)?;
    let cell_count = cells.checked_mul(cells).ok_or(NavError::SizeOverflow)?;
    if cell_count > limits.max_cells {
        return Err(NavError::CellLimit {
            needed: cell_count,
            limit: limits.max_cells,
        });
    }
    if samples > limits.max_samples {
        return Err(NavError::SampleLimit {
            needed: samples,
            limit: limits.max_samples,
        });
    }
    let peak_bytes = nav_build_bytes(level)?;
    if peak_bytes > limits.max_bytes {
        return Err(NavError::ByteLimit {
            needed: peak_bytes,
            limit: limits.max_bytes,
        });
    }
    let required_work = nav_build_work(level)?;
    if required_work > limits.max_work_units {
        return Err(NavError::WorkLimit {
            needed: required_work,
            limit: limits.max_work_units,
        });
    }
    for (index, height) in lattice.heights_mm().iter().enumerate() {
        if *height < -NAV_MAX_ABS_HEIGHT_MM || *height > NAV_MAX_ABS_HEIGHT_MM {
            return Err(NavError::HeightOutOfRange {
                index,
                height_mm: *height,
            });
        }
    }

    let mut heights_mm: Vec<i32> = Vec::new();
    heights_mm
        .try_reserve(samples)
        .map_err(|_| NavError::AllocationFailed)?;
    heights_mm.extend_from_slice(lattice.heights_mm());

    let mut region: Vec<NavRegion> = Vec::new();
    region
        .try_reserve(cell_count)
        .map_err(|_| NavError::AllocationFailed)?;
    let supplied_regions = lattice.regions();
    for index in 0..cell_count {
        let value = if supplied_regions.is_empty() {
            NavRegion::OPEN
        } else {
            supplied_regions[index]
        };
        region.push(value);
    }

    let mut walkable: Vec<u8> = Vec::new();
    walkable
        .try_reserve(cell_count)
        .map_err(|_| NavError::AllocationFailed)?;
    let core = GridCore {
        heights: &heights_mm,
        walkable: &[],
        cells,
        spacing_mm: lattice.spacing_mm(),
        max_step_mm: limits.max_step_mm,
        max_slope_q10: limits.max_slope_q10,
    };
    for z in 0..cells {
        for x in 0..cells {
            let index = z * cells + x;
            let allowed = !region[index].is_blocked() && core.cell_criteria(x, z);
            walkable.push(u8::from(allowed));
        }
    }

    let search_core = GridCore {
        heights: &heights_mm,
        walkable: &walkable,
        cells,
        spacing_mm: lattice.spacing_mm(),
        max_step_mm: limits.max_step_mm,
        max_slope_q10: limits.max_slope_q10,
    };
    let mut union_find = UnionFind::new(cell_count)?;
    for z in 0..cells {
        for x in 0..cells {
            let index = z * cells + x;
            if walkable[index] == 0 {
                continue;
            }
            let from = NavCell::new(x as u32, z as u32);
            for (offset_x, offset_z) in NAV_NEIGHBOUR_OFFSETS {
                let neighbour_x = x as i64 + offset_x;
                let neighbour_z = z as i64 + offset_z;
                if neighbour_x < 0 || neighbour_z < 0 {
                    continue;
                }
                let neighbour_x = neighbour_x as usize;
                let neighbour_z = neighbour_z as usize;
                if neighbour_x >= cells || neighbour_z >= cells {
                    continue;
                }
                let neighbour_index = neighbour_z * cells + neighbour_x;
                if neighbour_index >= index {
                    continue;
                }
                let to = NavCell::new(neighbour_x as u32, neighbour_z as u32);
                if !search_core.step_traversable(from, to) {
                    continue;
                }
                union_find.union(index as u32, neighbour_index as u32);
            }
        }
    }

    let mut component: Vec<u32> = Vec::new();
    component
        .try_reserve(cell_count)
        .map_err(|_| NavError::AllocationFailed)?;
    component.resize(cell_count, NAV_NO_COMPONENT);
    let mut root_label: Vec<u32> = Vec::new();
    root_label
        .try_reserve(cell_count)
        .map_err(|_| NavError::AllocationFailed)?;
    root_label.resize(cell_count, NAV_NO_COMPONENT);
    let mut next_label = 0_u32;
    let mut walkable_cells = 0_usize;
    for index in 0..cell_count {
        if walkable[index] == 0 {
            continue;
        }
        walkable_cells += 1;
        let root = union_find.find(index as u32);
        let slot = root_label[root as usize];
        let label = if slot == NAV_NO_COMPONENT {
            let assigned = next_label;
            next_label = next_label.checked_add(1).ok_or(NavError::SizeOverflow)?;
            root_label[root as usize] = assigned;
            assigned
        } else {
            slot
        };
        component[index] = label;
    }

    let mut hash = FNV_OFFSET;
    hash = fold(hash, u64::from(NAV_VERSION));
    hash = fold(hash, u64::from(level));
    hash = fold(hash, u64::from(lattice.spacing_mm()));
    hash = fold(hash, source_component(source));
    hash = fold(hash, u64::from(source.lod()));
    hash = fold(hash, height_bits(limits.max_step_mm));
    hash = fold(hash, u64::from(limits.max_slope_q10));
    for height in &heights_mm {
        hash = fold(hash, height_bits(*height));
    }
    for value in &region {
        hash = fold(hash, u64::from(value.bits()));
    }
    for (flag, label) in walkable.iter().zip(component.iter()) {
        hash = fold(hash, u64::from(*flag));
        hash = fold(hash, u64::from(*label));
    }

    let stats = NavBuildStats {
        samples,
        cells: cell_count,
        walkable_cells,
        blocked_cells: cell_count - walkable_cells,
        components: next_label,
        bytes: peak_bytes,
        work_units: required_work,
    };
    Ok(NavGrid {
        source,
        level,
        cells: cells as u32,
        spacing_mm: lattice.spacing_mm(),
        max_step_mm: limits.max_step_mm,
        max_slope_q10: limits.max_slope_q10,
        heights_mm,
        region,
        walkable,
        component,
        component_count: next_label,
        stats,
        fingerprint: hash,
    })
}

/// Non-zero discriminant of a representation kind, folded into the grid fingerprint.
fn source_component(source: NavSource) -> u64 {
    let tag = match source.kind() {
        CollisionRepresentationKind::Heightfield => 1_u64,
        CollisionRepresentationKind::DualContouring => 2_u64,
    };
    tag ^ (source.fingerprint().rotate_left(17))
}

/// Sign-preserving bit image of a millimetre height, for fingerprinting.
fn height_bits(value: i32) -> u64 {
    u64::from(u32::from_ne_bytes(value.to_ne_bytes()))
}

/// Samples per axis for a level, rejecting levels beyond [`NAV_MAX_LEVEL`].
fn lattice_side(level: u8) -> Result<usize, NavError> {
    if level > NAV_MAX_LEVEL {
        return Err(NavError::LevelOutOfRange {
            level: u32::from(level),
            limit: u32::from(NAV_MAX_LEVEL),
        });
    }
    Ok((1_usize << level) + 1)
}

/// Cells per axis for a level, rejecting levels beyond [`NAV_MAX_LEVEL`].
fn lattice_cells(level: u8) -> Result<usize, NavError> {
    if level > NAV_MAX_LEVEL {
        return Err(NavError::LevelOutOfRange {
            level: u32::from(level),
            limit: u32::from(NAV_MAX_LEVEL),
        });
    }
    Ok(1_usize << level)
}

/// Union-find with path halving, deterministic and allocation-checked up front.
struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(len: usize) -> Result<Self, NavError> {
        let mut parent: Vec<u32> = Vec::new();
        parent
            .try_reserve(len)
            .map_err(|_| NavError::AllocationFailed)?;
        parent.resize(len, 0);
        for (index, slot) in parent.iter_mut().enumerate() {
            *slot = index as u32;
        }
        Ok(Self { parent })
    }

    fn find(&mut self, mut index: u32) -> u32 {
        while self.parent[index as usize] != index {
            let grand = self.parent[self.parent[index as usize] as usize];
            self.parent[index as usize] = grand;
            index = grand;
        }
        index
    }

    fn union(&mut self, first: u32, second: u32) {
        let first_root = self.find(first);
        let second_root = self.find(second);
        if first_root != second_root {
            self.parent[second_root as usize] = first_root;
        }
    }
}

/// Query budgets for one path search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavQueryLimits {
    /// Maximum closed nodes; also the maximum shortcut probes during smoothing.
    pub max_expanded_nodes: usize,
    /// Maximum work units; every expansion costs [`NAV_EXPAND_WORK`].
    pub max_work_units: usize,
    /// Maximum cells in the returned path, including both endpoints.
    pub max_path_cells: usize,
    /// Maximum bytes in the returned path (`cells * NAV_PATH_CELL_BYTES`).
    pub max_path_bytes: usize,
    /// Maximum scratch bytes the search may reserve before it starts.
    pub max_scratch_bytes: usize,
}

impl NavQueryLimits {
    /// Builds a query limit set.
    pub const fn new(
        max_expanded_nodes: usize,
        max_work_units: usize,
        max_path_cells: usize,
        max_path_bytes: usize,
        max_scratch_bytes: usize,
    ) -> Self {
        Self {
            max_expanded_nodes,
            max_work_units,
            max_path_cells,
            max_path_bytes,
            max_scratch_bytes,
        }
    }

    /// True when every budget is non-zero.
    pub const fn is_valid(&self) -> bool {
        self.max_expanded_nodes > 0
            && self.max_work_units > 0
            && self.max_path_cells > 0
            && self.max_path_bytes >= NAV_PATH_CELL_BYTES
            && self.max_scratch_bytes > 0
    }
}

/// One path request: endpoints, budgets, and the source the caller believes in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavRequest {
    start: NavCell,
    goal: NavCell,
    limits: NavQueryLimits,
    expect: NavSource,
}

impl NavRequest {
    /// Builds a request.
    pub const fn new(
        start: NavCell,
        goal: NavCell,
        limits: NavQueryLimits,
        expect: NavSource,
    ) -> Self {
        Self {
            start,
            goal,
            limits,
            expect,
        }
    }

    /// First cell of the requested path.
    pub const fn start(&self) -> NavCell {
        self.start
    }

    /// Last cell of the requested path.
    pub const fn goal(&self) -> NavCell {
        self.goal
    }

    /// Budgets the search must respect.
    pub const fn limits(&self) -> NavQueryLimits {
        self.limits
    }

    /// Source the caller expects the grid to have been built from.
    pub const fn expect(&self) -> NavSource {
        self.expect
    }
}

/// A resolved path with its cost and the work it took.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NavPath {
    cells: Vec<NavCell>,
    cost: u64,
    expanded: usize,
    work_units: usize,
    smoothed: bool,
    source: NavSource,
}

impl NavPath {
    /// Cells from the start endpoint to the goal endpoint, inclusive.
    pub fn cells(&self) -> &[NavCell] {
        &self.cells
    }

    /// Number of cells in the path.
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// True when the path carries no cells.
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Sum of the step costs along the path, in Q10 cost units.
    pub const fn cost(&self) -> u64 {
        self.cost
    }

    /// Closed nodes for a search, or shortcut probes for a smoothed path.
    pub const fn expanded(&self) -> usize {
        self.expanded
    }

    /// Work units the search or the smoothing pass spent.
    pub const fn work_units(&self) -> usize {
        self.work_units
    }

    /// True when the path came out of [`smooth_path`].
    pub const fn smoothed(&self) -> bool {
        self.smoothed
    }

    /// Source the grid had when the path was produced.
    pub const fn source(&self) -> NavSource {
        self.source
    }

    /// Bytes the path occupies.
    pub fn bytes(&self) -> usize {
        self.cells.len() * NAV_PATH_CELL_BYTES
    }

    /// Adopts an externally produced cell chain after validating every step.
    ///
    /// Every consecutive pair must satisfy [`NavGrid::step_traversable`], so an
    /// adopted path is exactly as legal as a searched one; the cost is the closed-form
    /// sum of its step costs. Use this to hand a stitched or authored chain to
    /// [`smooth_path`].
    pub fn adopt(grid: &NavGrid, cells: &[NavCell]) -> Result<Self, NavError> {
        if cells.is_empty() {
            return Err(NavError::EmptyPath);
        }
        let mut owned: Vec<NavCell> = Vec::new();
        owned
            .try_reserve(cells.len())
            .map_err(|_| NavError::AllocationFailed)?;
        owned.push(cells[0]);
        let mut cost = 0_u64;
        for (index, cell) in cells.iter().enumerate().skip(1) {
            let step = grid
                .step_cost(owned[index - 1], *cell)
                .ok_or(NavError::PathNotLegal { index: index - 1 })?;
            cost = cost.saturating_add(step);
            owned.push(*cell);
        }
        Ok(Self {
            cells: owned,
            cost,
            expanded: 0,
            work_units: cells.len() - 1,
            smoothed: false,
            source: grid.source(),
        })
    }
}

/// One open-set entry; ordering is the documented determinism contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct OpenNode {
    f: u64,
    g: u64,
    index: u32,
}

impl Ord for OpenNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .cmp(&self.f)
            .then_with(|| self.g.cmp(&other.g))
            .then_with(|| other.index.cmp(&self.index))
    }
}

impl PartialOrd for OpenNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Searches `grid` for a path between the request endpoints.
///
/// The search is A* over the eight-neighbour grid with the octile heuristic
/// `14 * min + 10 * (max - min)`, which is admissible and consistent. Ties are
/// broken by the [`OpenNode`] ordering, so the same grid and request always produce
/// the same path and the same counters.
pub fn path_on_grid(grid: &NavGrid, request: &NavRequest) -> Result<NavPath, NavError> {
    let limits = request.limits();
    if !limits.is_valid() {
        return Err(NavError::LimitsInvalid);
    }
    if grid.source() != request.expect() {
        return Err(NavError::SourceMismatch {
            installed: grid.source().fingerprint(),
            requested: request.expect().fingerprint(),
        });
    }
    let core = grid.core();
    let cells = grid.cells() as usize;
    let cell_count = cells.checked_mul(cells).ok_or(NavError::SizeOverflow)?;
    let Some(start_index) = core.index(request.start()) else {
        return Err(NavError::CellOutOfBounds {
            cell: request.start(),
            cells: grid.cells(),
        });
    };
    let Some(goal_index) = core.index(request.goal()) else {
        return Err(NavError::CellOutOfBounds {
            cell: request.goal(),
            cells: grid.cells(),
        });
    };
    if !core.walkable_at(request.start()) {
        return Err(NavError::CellBlocked {
            cell: request.start(),
        });
    }
    if !core.walkable_at(request.goal()) {
        return Err(NavError::CellBlocked {
            cell: request.goal(),
        });
    }
    let start_component = grid
        .component_of(request.start())
        .unwrap_or(NAV_NO_COMPONENT);
    let goal_component = grid
        .component_of(request.goal())
        .unwrap_or(NAV_NO_COMPONENT);
    if start_component != goal_component {
        return Err(NavError::Disconnected {
            start_component,
            goal_component,
        });
    }
    let scratch = cell_count
        .checked_mul(NAV_NODE_BYTES)
        .ok_or(NavError::SizeOverflow)?;
    if scratch > limits.max_scratch_bytes {
        return Err(NavError::ScratchLimit {
            needed: scratch,
            limit: limits.max_scratch_bytes,
        });
    }

    let mut g_score: Vec<u64> = Vec::new();
    g_score
        .try_reserve(cell_count)
        .map_err(|_| NavError::AllocationFailed)?;
    g_score.resize(cell_count, u64::MAX);
    let mut parent: Vec<u32> = Vec::new();
    parent
        .try_reserve(cell_count)
        .map_err(|_| NavError::AllocationFailed)?;
    parent.resize(cell_count, NAV_NO_PARENT);
    g_score[start_index] = 0;

    let mut open: BinaryHeap<OpenNode> = BinaryHeap::new();
    let initial = OpenNode {
        f: heuristic(request.start(), request.goal()),
        g: 0,
        index: start_index as u32,
    };
    open.try_reserve(1)
        .map_err(|_| NavError::AllocationFailed)?;
    open.push(initial);

    let mut expanded = 0_usize;
    let mut work = 0_usize;
    let mut reached = false;
    while let Some(node) = open.pop() {
        if node.g > g_score[node.index as usize] {
            continue;
        }
        expanded = expanded.checked_add(1).ok_or(NavError::SizeOverflow)?;
        if expanded > limits.max_expanded_nodes {
            return Err(NavError::ExpandedLimit {
                needed: expanded,
                limit: limits.max_expanded_nodes,
            });
        }
        work = work
            .checked_add(NAV_EXPAND_WORK)
            .ok_or(NavError::SizeOverflow)?;
        if work > limits.max_work_units {
            return Err(NavError::WorkLimit {
                needed: work,
                limit: limits.max_work_units,
            });
        }
        if node.index == goal_index as u32 {
            reached = true;
            break;
        }
        let current = NavCell::new(
            (node.index as usize % cells) as u32,
            (node.index as usize / cells) as u32,
        );
        for (offset_x, offset_z) in NAV_NEIGHBOUR_OFFSETS {
            let neighbour_x = i64::from(current.x) + offset_x;
            let neighbour_z = i64::from(current.z) + offset_z;
            if neighbour_x < 0 || neighbour_z < 0 {
                continue;
            }
            let neighbour = NavCell::new(neighbour_x as u32, neighbour_z as u32);
            let Some(neighbour_index) = core.index(neighbour) else {
                continue;
            };
            if !core.step_traversable(current, neighbour) {
                continue;
            }
            let Some(step) = grid.step_cost(current, neighbour) else {
                continue;
            };
            let candidate = node.g.saturating_add(step);
            if candidate >= g_score[neighbour_index] {
                continue;
            }
            g_score[neighbour_index] = candidate;
            parent[neighbour_index] = node.index;
            let node_f = candidate.saturating_add(heuristic(neighbour, request.goal()));
            open.try_reserve(1)
                .map_err(|_| NavError::AllocationFailed)?;
            open.push(OpenNode {
                f: node_f,
                g: candidate,
                index: neighbour_index as u32,
            });
        }
    }
    if !reached {
        return Err(NavError::SearchExhausted);
    }

    let cost = g_score[goal_index];
    let mut reversed: Vec<NavCell> = Vec::new();
    let mut cursor = goal_index;
    loop {
        let length = reversed
            .len()
            .checked_add(1)
            .ok_or(NavError::SizeOverflow)?;
        if length > limits.max_path_cells {
            return Err(NavError::PathCellLimit {
                needed: length,
                limit: limits.max_path_cells,
            });
        }
        let path_bytes = length
            .checked_mul(NAV_PATH_CELL_BYTES)
            .ok_or(NavError::SizeOverflow)?;
        if path_bytes > limits.max_path_bytes {
            return Err(NavError::PathByteLimit {
                needed: path_bytes,
                limit: limits.max_path_bytes,
            });
        }
        reversed
            .try_reserve(1)
            .map_err(|_| NavError::AllocationFailed)?;
        reversed.push(NavCell::new(
            (cursor % cells) as u32,
            (cursor / cells) as u32,
        ));
        if cursor == start_index {
            break;
        }
        let previous = parent[cursor];
        if previous == NAV_NO_PARENT {
            return Err(NavError::SearchExhausted);
        }
        cursor = previous as usize;
    }
    reversed.reverse();
    Ok(NavPath {
        cells: reversed,
        cost,
        expanded,
        work_units: work,
        smoothed: false,
        source: grid.source(),
    })
}

/// Octile distance heuristic in Q10 cost units; admissible and consistent.
fn heuristic(from: NavCell, to: NavCell) -> u64 {
    let delta_x = u64::from(from.x.abs_diff(to.x));
    let delta_z = u64::from(from.z.abs_diff(to.z));
    let (low, high) = if delta_x < delta_z {
        (delta_x, delta_z)
    } else {
        (delta_z, delta_x)
    };
    low.saturating_mul(NAV_DIAGONAL_COST)
        .saturating_add(high.saturating_sub(low).saturating_mul(NAV_STRAIGHT_COST))
}

/// Incremental integer line walker.
///
/// One Bresenham implementation shared by [`NavGrid::line_cost`],
/// [`NavGrid::line_cells`], and the smoothing loop, so the line a shortcut is
/// accepted on is bit-for-bit the line an upper layer expands.
#[derive(Clone, Copy, Debug)]
struct LineWalker {
    /// Current cell.
    x: i64,
    /// Current cell.
    z: i64,
    /// Destination cell.
    target_x: i64,
    /// Destination cell.
    target_z: i64,
    /// Absolute run along `x`.
    abs_x: i64,
    /// Absolute run along `z`.
    abs_z: i64,
    /// Signed step along `x`.
    step_x: i64,
    /// Signed step along `z`.
    step_z: i64,
    /// Bresenham error term.
    error: i64,
}

impl LineWalker {
    /// Starts a walk at `from` towards `to`.
    fn new(from: NavCell, to: NavCell) -> Self {
        let delta_x = i64::from(to.x) - i64::from(from.x);
        let delta_z = i64::from(to.z) - i64::from(from.z);
        let abs_x = if delta_x < 0 { -delta_x } else { delta_x };
        let abs_z = if delta_z < 0 { -delta_z } else { delta_z };
        Self {
            x: i64::from(from.x),
            z: i64::from(from.z),
            target_x: i64::from(to.x),
            target_z: i64::from(to.z),
            abs_x,
            abs_z,
            step_x: delta_x.signum(),
            step_z: delta_z.signum(),
            error: abs_x - abs_z,
        }
    }

    /// True when the walk reached `to`.
    fn finished(self) -> bool {
        self.x == self.target_x && self.z == self.target_z
    }

    /// Upper bound on the number of steps, `max(abs_x, abs_z)`.
    fn steps(self) -> usize {
        let longest = if self.abs_x < self.abs_z {
            self.abs_z
        } else {
            self.abs_x
        };
        longest as usize
    }

    /// Advances one cell and returns `(previous, current)`.
    fn advance(&mut self) -> (NavCell, NavCell) {
        let previous = NavCell::new(self.x as u32, self.z as u32);
        let doubled = self.error.saturating_mul(2);
        if doubled > -self.abs_z {
            self.error -= self.abs_z;
            self.x += self.step_x;
        }
        if doubled < self.abs_x {
            self.error += self.abs_x;
            self.z += self.step_z;
        }
        let current = NavCell::new(self.x as u32, self.z as u32);
        (previous, current)
    }
}

impl NavGrid {
    /// Integer line-of-sight test used by [`smooth_path`].
    ///
    /// Steps the Bresenham line from `from` to `to`; every consecutive unit step
    /// must satisfy [`NavGrid::step_traversable`], so a shortcut that clears this
    /// test is legal by the same criteria the search uses, corner-cut rule
    /// included. Returns the Q10 cost of the line when it is clear, `None` when a
    /// step is not, and [`NavError::WorkLimit`] as soon as the walk would spend
    /// more than `limit` work units.
    fn line_cost_clear(
        &self,
        from: NavCell,
        to: NavCell,
        work: &mut usize,
        limit: usize,
    ) -> Result<Option<u64>, NavError> {
        let mut walker = LineWalker::new(from, to);
        let mut cost = 0_u64;
        while !walker.finished() {
            let (previous, next) = walker.advance();
            *work = work.checked_add(1).ok_or(NavError::SizeOverflow)?;
            if *work > limit {
                return Err(NavError::WorkLimit {
                    needed: *work,
                    limit,
                });
            }
            let Some(step_cost) = self.step_cost(previous, next) else {
                return Ok(None);
            };
            cost = cost.saturating_add(step_cost);
        }
        Ok(Some(cost))
    }
}

/// Shortcuts a path with a greedy string pull while keeping every step legal.
///
/// The input may be any legal cell chain or waypoint chain, not only a search
/// result: stitching two queries, re-smoothing an already smoothed path, or an
/// authored waypoint chain are the cases this exists for. The output is
/// a *waypoint* list: consecutive waypoints are joined by the integer line
/// [`NavGrid::line_cost`] prices, which [`NavGrid::line_cells`] expands back into a
/// fully legal step chain. A candidate shortcut is accepted only when every unit
/// step along that line is traversable by the same criteria the search uses *and*
/// its cost does not exceed the cost of the segment it replaces, so smoothing never
/// turns a legal path into an illegal or more expensive one. Determinism comes from
/// the fixed probe order (farthest candidate first) and the integer line test.
///
/// # Errors
///
/// [`NavError::LimitsInvalid`] for a degenerate limit set,
/// [`NavError::SourceMismatch`] when the path belongs to another surface,
/// [`NavError::EmptyPath`] for an empty chain, [`NavError::PathNotLegal`] when the
/// input chain itself has an illegal step, [`NavError::ExpandedLimit`] when the probe
/// budget runs out, [`NavError::WorkLimit`] when the line tests run out of work, and
/// the path budgets when the result would not fit.
pub fn smooth_path(
    grid: &NavGrid,
    path: &NavPath,
    limits: NavQueryLimits,
) -> Result<NavPath, NavError> {
    if !limits.is_valid() {
        return Err(NavError::LimitsInvalid);
    }
    if path.source() != grid.source() {
        return Err(NavError::SourceMismatch {
            installed: grid.source().fingerprint(),
            requested: path.source().fingerprint(),
        });
    }
    let cells = path.cells();
    if cells.is_empty() {
        return Err(NavError::EmptyPath);
    }
    let mut prefix: Vec<u64> = Vec::new();
    prefix
        .try_reserve(cells.len())
        .map_err(|_| NavError::AllocationFailed)?;
    prefix.push(0);
    let mut running = 0_u64;
    let mut work = 0_usize;
    for index in 1..cells.len() {
        // Every segment is priced by the same line test that gates a shortcut, so a
        // step chain and an already-smoothed waypoint chain are both admissible
        // inputs and smoothing is idempotent.
        let segment = grid
            .line_cost_clear(
                cells[index - 1],
                cells[index],
                &mut work,
                limits.max_work_units,
            )?
            .ok_or(NavError::PathNotLegal { index: index - 1 })?;
        running = running.saturating_add(segment);
        prefix.push(running);
    }
    let mut out: Vec<NavCell> = Vec::new();
    out.try_reserve(cells.len())
        .map_err(|_| NavError::AllocationFailed)?;
    let mut out_cost = 0_u64;
    let mut probes = 0_usize;
    out.push(cells[0]);
    let mut anchor = 0_usize;
    while anchor + 1 < cells.len() {
        let mut chosen = anchor + 1;
        let mut chosen_cost = prefix[anchor + 1].saturating_sub(prefix[anchor]);
        let mut candidate = cells.len() - 1;
        while candidate > anchor + 1 {
            probes = probes.checked_add(1).ok_or(NavError::SizeOverflow)?;
            if probes > limits.max_expanded_nodes {
                return Err(NavError::ExpandedLimit {
                    needed: probes,
                    limit: limits.max_expanded_nodes,
                });
            }
            let shortcut = grid.line_cost_clear(
                cells[anchor],
                cells[candidate],
                &mut work,
                limits.max_work_units,
            )?;
            if let Some(shortcut_cost) = shortcut {
                let original = prefix[candidate].saturating_sub(prefix[anchor]);
                if shortcut_cost <= original {
                    chosen = candidate;
                    chosen_cost = shortcut_cost;
                    break;
                }
            }
            candidate -= 1;
        }
        let length = out.len().checked_add(1).ok_or(NavError::SizeOverflow)?;
        if length > limits.max_path_cells {
            return Err(NavError::PathCellLimit {
                needed: length,
                limit: limits.max_path_cells,
            });
        }
        let path_bytes = length
            .checked_mul(NAV_PATH_CELL_BYTES)
            .ok_or(NavError::SizeOverflow)?;
        if path_bytes > limits.max_path_bytes {
            return Err(NavError::PathByteLimit {
                needed: path_bytes,
                limit: limits.max_path_bytes,
            });
        }
        out_cost = out_cost
            .checked_add(chosen_cost)
            .ok_or(NavError::SizeOverflow)?;
        out.try_reserve(1).map_err(|_| NavError::AllocationFailed)?;
        out.push(cells[chosen]);
        anchor = chosen;
    }
    Ok(NavPath {
        cells: out,
        cost: out_cost,
        expanded: probes,
        work_units: work,
        smoothed: true,
        source: grid.source(),
    })
}

/// Receipt for installing a grid into a [`NavRuntime`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavInstallReceipt {
    previous: Option<NavSource>,
    active: NavSource,
    installs: usize,
}

impl NavInstallReceipt {
    /// Source that was installed before this call, if any.
    pub const fn previous(&self) -> Option<NavSource> {
        self.previous
    }

    /// Source that is installed now.
    pub const fn active(&self) -> NavSource {
        self.active
    }

    /// Number of successful installs on this runtime, including this one.
    pub const fn installs(&self) -> usize {
        self.installs
    }
}

/// Owns the walkability grid the world currently trusts.
///
/// The runtime is the fail-closed boundary between the collision system and movement
/// logic: a query only answers when a grid is installed *and* it was built from the
/// source the caller asked for. Everything else is a refusal.
#[derive(Debug, Default)]
pub struct NavRuntime {
    installed: Option<NavGrid>,
    installs: Cell<usize>,
    refusals: Cell<usize>,
}

impl NavRuntime {
    /// Builds a runtime with no grid installed.
    pub const fn empty() -> Self {
        Self {
            installed: None,
            installs: Cell::new(0),
            refusals: Cell::new(0),
        }
    }

    /// Installs a grid in one assignment, returning what replaced what.
    pub fn install(&mut self, grid: NavGrid) -> NavInstallReceipt {
        let previous = self.installed.as_ref().map(NavGrid::source);
        let active = grid.source();
        self.installed = Some(grid);
        let installs = self.installs.get().saturating_add(1);
        self.installs.set(installs);
        NavInstallReceipt {
            previous,
            active,
            installs,
        }
    }

    /// Builds a grid for `source` and installs it only if every budget passes.
    ///
    /// A refused rebuild leaves the previously installed grid untouched, which is the
    /// reason the rebuild path takes the whole lattice instead of mutating in place: a
    /// component label is a global property, so a partial relabel is not a smaller
    /// rebuild, it is a wrong one.
    pub fn rebuild(
        &mut self,
        lattice: &NavLattice<'_>,
        source: NavSource,
        limits: NavBuildLimits,
    ) -> Result<NavInstallReceipt, NavError> {
        let grid = build_nav_grid(lattice, source, limits)?;
        Ok(self.install(grid))
    }

    /// Drops the installed grid.
    ///
    /// Returns true when a grid was dropped. Call this when the collision surface is
    /// about to change representation and the caller would rather have no answer than
    /// an answer from the surface that is being torn down.
    pub fn invalidate(&mut self) -> bool {
        self.installed.take().is_some()
    }

    /// The installed grid, if any.
    pub const fn grid(&self) -> Option<&NavGrid> {
        self.installed.as_ref()
    }

    /// Source of the installed grid, if any.
    pub fn source(&self) -> Option<NavSource> {
        self.installed.as_ref().map(NavGrid::source)
    }

    /// Successful installs so far.
    pub fn installs(&self) -> usize {
        self.installs.get()
    }

    /// Refused queries so far.
    pub fn refusals(&self) -> usize {
        self.refusals.get()
    }

    /// Answers a path request, or refuses it without touching the installed grid.
    pub fn path(&self, request: &NavRequest) -> Result<NavPath, NavError> {
        let answer = match self.installed.as_ref() {
            None => Err(NavError::GridUnavailable),
            Some(grid) => path_on_grid(grid, request),
        };
        if answer.is_err() {
            self.refusals.set(self.refusals.get().saturating_add(1));
        }
        answer
    }

    /// Answers a path request and smooths it with the same budgets.
    pub fn smoothed_path(&self, request: &NavRequest) -> Result<NavPath, NavError> {
        let path = self.path(request)?;
        match self.installed.as_ref() {
            None => Err(NavError::GridUnavailable),
            Some(grid) => smooth_path(grid, &path, request.limits()),
        }
    }
}
