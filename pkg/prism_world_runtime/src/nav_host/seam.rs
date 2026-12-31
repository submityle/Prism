//! Boundary derivation between two resident navigation grids.
//!
//! A seam is the set of *ports* on one tile edge: pairs of cells, one on each side,
//! that a mover may step across. Everything here is measured from the two grids
//! rather than inferred from tile adjacency, because two tiles that touch are not
//! thereby connected: a wall at the edge, a cliff, or a different criterion set all
//! break the crossing.
//!
//! # Why the rise rule instead of [`NavGrid::step_traversable`]
//!
//! `step_traversable` answers for two cells *of the same grid*; it indexes both
//! through that grid's own cell table, so it reports `false` for any pair that does
//! not both live inside it. A crossing straddles two grids, so it is checked as the
//! two things it is made of:
//!
//! * both cells are walkable and carry a component (the grid refused to label a cell
//!   it considered unusable);
//! * the lattice samples either side of the seam pass the *same* rise criteria the
//!   grid used to build its cells — `|Δh| <= max_step_mm` and
//!   `|Δh| * NAV_SLOPE_SCALE <= max_slope_q10 * spacing_mm`.
//!
//! The second rule is exactly the build's criterion applied to a sample pair that
//! happens to sit in two different grids, which is why the two grids must publish
//! identical criteria first. Inside one tile the host still uses
//! `step_traversable`/`path_on_grid` for every step, so the crossing is the only
//! place the rule is applied by hand, and it is applied with the grids' own numbers.
//!
//! # Why the pairing is done per sample
//!
//! Sample `i` on one side of an edge and `side - 1 - i` on the other are the same
//! point when the two tiles meet across a cube face whose transform reverses the edge
//! (`TileKey::neighbor_edge_index` reports that as a mirrored index). Pairing cells by
//! index would silently compare the wrong corners there, so the port is built from the
//! two sample indices the tile geometry returns, and the neighbour cell is the one
//! whose own edge spans them.

use alloc::vec::Vec;

use prism_world_terrain::{
    NavCell, NavGrid, NavRegion, TileEdge, TileKey, NAV_ROUGH_MULTIPLIER, NAV_SLOPE_SCALE,
    NAV_STRAIGHT_COST,
};

use super::{NavHostError, NavSeamField};

/// One traversable port pair on a shared tile boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavSeamPair {
    from_cell: NavCell,
    to_cell: NavCell,
    from_component: u32,
    to_component: u32,
    cost: u64,
}

impl NavSeamPair {
    /// Builds one port pair. Only the host derives ports; callers read them.
    pub(crate) const fn new(
        from_cell: NavCell,
        to_cell: NavCell,
        from_component: u32,
        to_component: u32,
        cost: u64,
    ) -> Self {
        Self {
            from_cell,
            to_cell,
            from_component,
            to_component,
            cost,
        }
    }

    /// Cell on the leaving side.
    #[must_use]
    pub(crate) const fn departure_cell(self) -> NavCell {
        self.from_cell
    }

    /// Cell on the entering side.
    #[must_use]
    pub(crate) const fn to_cell(self) -> NavCell {
        self.to_cell
    }

    /// Component of the leaving cell.
    #[must_use]
    pub(crate) const fn departure_component(self) -> u32 {
        self.from_component
    }

    /// Component of the entering cell.
    #[must_use]
    pub(crate) const fn to_component(self) -> u32 {
        self.to_component
    }

    /// Cost of the boundary step, priced like a straight in-grid step.
    #[must_use]
    pub(crate) const fn cost(self) -> u64 {
        self.cost
    }
}

/// The ports of one traversable tile boundary, in ascending boundary index.
#[derive(Clone, Debug)]
pub struct NavSeam {
    pairs: Vec<NavSeamPair>,
}

impl NavSeam {
    /// Wraps an already ordered port list.
    pub(crate) fn from_pairs(pairs: Vec<NavSeamPair>) -> Self {
        Self { pairs }
    }

    /// The port pairs, ordered by boundary index for deterministic selection.
    #[must_use]
    pub(crate) fn pairs(&self) -> &[NavSeamPair] {
        &self.pairs
    }
}

/// Derives the seam leaving `from` over `edge` into the grid of `from`'s neighbour.
///
/// # Errors
///
/// [`NavHostError::SeamCriteriaMismatch`] when the two grids publish different level,
/// spacing, or criteria — the pair must be rebuilt at a shared level rather than
/// resampled. [`NavHostError::SeamIndexMismatch`] when the tile geometry cannot pair
/// the two edges one-to-one, and [`NavHostError::AllocationFailed`] when the port list
/// cannot be reserved.
pub(crate) fn derive_seam(
    from: &NavGrid,
    to: &NavGrid,
    edge: TileEdge,
) -> Result<NavSeam, NavHostError> {
    let from_tile = from.source().tile();
    let to_tile = to.source().tile();
    check_criteria(from, to, from_tile, to_tile)?;
    let cells = from.cells();
    let side = cells + 1;
    let mut pairs: Vec<NavSeamPair> = Vec::new();
    pairs
        .try_reserve(cells as usize)
        .map_err(|_| NavHostError::AllocationFailed)?;
    for index in 0..cells {
        let from_cell = edge_cell(edge, index, cells);
        let Some(from_component) = from.component_of(from_cell) else {
            continue;
        };
        let Some((neighbour, neighbour_edge, first)) =
            from_tile.neighbor_edge_index(edge, side, index)
        else {
            return Err(NavHostError::SeamIndexMismatch {
                from: from_tile,
                to: to_tile,
            });
        };
        let Some((neighbour_next, neighbour_edge_next, second)) =
            from_tile.neighbor_edge_index(edge, side, index + 1)
        else {
            return Err(NavHostError::SeamIndexMismatch {
                from: from_tile,
                to: to_tile,
            });
        };
        if neighbour != to_tile
            || neighbour_next != to_tile
            || neighbour_edge != neighbour_edge_next
            || first.abs_diff(second) != 1
        {
            return Err(NavHostError::SeamIndexMismatch {
                from: from_tile,
                to: to_tile,
            });
        }
        let to_cell = edge_cell(neighbour_edge, first.min(second), cells);
        let Some(to_component) = to.component_of(to_cell) else {
            continue;
        };
        let (from_x, from_z) = edge_sample(edge, index, cells);
        let (from_x_next, from_z_next) = edge_sample(edge, index + 1, cells);
        let (to_x, to_z) = edge_sample(neighbour_edge, first, cells);
        let (to_x_next, to_z_next) = edge_sample(neighbour_edge, second, cells);
        let heights = (
            from.sample_height_mm(from_x, from_z),
            from.sample_height_mm(from_x_next, from_z_next),
            to.sample_height_mm(to_x, to_z),
            to.sample_height_mm(to_x_next, to_z_next),
        );
        let (Some(from_height), Some(from_height_next), Some(to_height), Some(to_height_next)) =
            heights
        else {
            return Err(NavHostError::SeamIndexMismatch {
                from: from_tile,
                to: to_tile,
            });
        };
        if !rise_ok(from, from_height, to_height)
            || !rise_ok(from, from_height_next, to_height_next)
        {
            continue;
        }
        let cost = crossing_cost(to, to_cell)?;
        pairs.push(NavSeamPair {
            from_cell,
            to_cell,
            from_component,
            to_component,
            cost,
        });
    }
    Ok(NavSeam { pairs })
}

fn check_criteria(
    from: &NavGrid,
    to: &NavGrid,
    from_tile: TileKey,
    to_tile: TileKey,
) -> Result<(), NavHostError> {
    let field = if from.level() != to.level() {
        NavSeamField::Level
    } else if from.spacing_mm() != to.spacing_mm() {
        NavSeamField::Spacing
    } else if from.max_step_mm() != to.max_step_mm() {
        NavSeamField::Step
    } else if from.max_slope_q10() != to.max_slope_q10() {
        NavSeamField::Slope
    } else {
        return Ok(());
    };
    Err(NavHostError::SeamCriteriaMismatch {
        from: from_tile,
        to: to_tile,
        field,
    })
}

/// The first criterion the two grids disagree on, if any.
pub(crate) fn criteria_mismatch(from: &NavGrid, to: &NavGrid) -> Option<NavSeamField> {
    if from.level() != to.level() {
        Some(NavSeamField::Level)
    } else if from.spacing_mm() != to.spacing_mm() {
        Some(NavSeamField::Spacing)
    } else if from.max_step_mm() != to.max_step_mm() {
        Some(NavSeamField::Step)
    } else if from.max_slope_q10() != to.max_slope_q10() {
        Some(NavSeamField::Slope)
    } else {
        None
    }
}

/// True when the plain, unresampled criterion check accepts this pair.
pub(crate) fn criteria_match(from: &NavGrid, to: &NavGrid) -> bool {
    criteria_mismatch(from, to).is_none()
}

/// The refusal a caller sees for a boundary it did not declare a contract for.
pub(crate) fn criteria_mismatch_error(from: &NavGrid, to: &NavGrid) -> NavHostError {
    let field = criteria_mismatch(from, to).unwrap_or(NavSeamField::Level);
    NavHostError::SeamCriteriaMismatch {
        from: from.source().tile(),
        to: to.source().tile(),
        field,
    }
}

/// The grid's own rise criterion, applied to a pair of samples.
pub(crate) fn rise_ok(grid: &NavGrid, first: i32, second: i32) -> bool {
    let difference = i64::from(second) - i64::from(first);
    let rise = if difference < 0 {
        -difference
    } else {
        difference
    };
    if rise > i64::from(grid.max_step_mm()) {
        return false;
    }
    let scaled = rise.saturating_mul(i64::from(NAV_SLOPE_SCALE));
    let allowed = i64::from(grid.max_slope_q10()).saturating_mul(i64::from(grid.spacing_mm()));
    scaled <= allowed
}

/// The cell on `edge` at boundary index `index`.
pub(crate) fn edge_cell(edge: TileEdge, index: u32, cells: u32) -> NavCell {
    match edge {
        TileEdge::West => NavCell::new(0, index),
        TileEdge::East => NavCell::new(cells - 1, index),
        TileEdge::South => NavCell::new(index, 0),
        TileEdge::North => NavCell::new(index, cells - 1),
    }
}

/// The lattice sample on `edge` at boundary index `index` (there are `cells + 1`).
pub(crate) fn edge_sample(edge: TileEdge, index: u32, cells: u32) -> (u32, u32) {
    match edge {
        TileEdge::West => (0, index),
        TileEdge::East => (cells, index),
        TileEdge::South => (index, 0),
        TileEdge::North => (index, cells),
    }
}

/// A crossing is priced like a straight step into the destination cell.
///
/// The entering cell owns the price because the mover pays for standing there: a rough
/// cell on the far side costs its penalty exactly as it would one step further in.
pub(crate) fn crossing_cost(to: &NavGrid, to_cell: NavCell) -> Result<u64, NavHostError> {
    let rough = to.region_of(to_cell).is_some_and(NavRegion::is_rough);
    let penalty = if rough { NAV_ROUGH_MULTIPLIER } else { 1 };
    NAV_STRAIGHT_COST
        .checked_mul(penalty)
        .ok_or(NavHostError::SizeOverflow)
}
