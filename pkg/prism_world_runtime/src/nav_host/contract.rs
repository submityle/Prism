//! Explicit resampling contracts for seams between grids of different levels.
//!
//! A seam between two grids that publish different levels or spacings has no
//! one-to-one sample pairing, so [`super::seam`] refuses it. That refusal is the right
//! default — a lattice built at the wrong resolution has to be rebuilt, not guessed at
//! — but it is not always avoidable: the streaming layer may legitimately keep a coarse
//! tile resident beside a fine one for a frame or two, and a mover standing on that
//! boundary still needs an answer.
//!
//! The host therefore accepts such a seam only when the caller **declares** the
//! relation between the two tiles and the rule that reduces the finer samples onto the
//! coarser lattice. The declaration is data, not a permission: [`NavSeamContract::resolve`]
//! checks it against the two resident grids and refuses a declaration that does not
//! describe them, so a caller cannot widen the host's acceptance by asserting something
//! false.
//!
//! # Why the declaration is per request
//!
//! A contract is not stored on the host. It describes *one pair of surfaces*, and
//! surfaces move; keeping it would create a second, silently stale record of the
//! residency state next to the grids themselves. Passing it with the request keeps the
//! host's state exactly as narrow as before: grids, expectations, demands.
//!
//! # Why the rounding direction is conservative
//!
//! The reduction never invents a crossing. A port on the coarse lattice exists only if
//! *every* fine cell the coarse cell spans is walkable, all of them share one
//! component, and every fine sample the coarse lattice skipped stays inside the rise
//! envelope of the two coarse endpoints. The alternative — comparing only the endpoints,
//! which is what [`NavSampleReduction::BestCase`] names — would read a spike between two
//! coarse samples as flat ground and claim a crossing that the fine grid has already
//! blocked. The asymmetry is deliberate: a missed crossing costs a detour or a
//! `NeedsTiles`, an invented one puts a mover through a wall.

use prism_world_terrain::{NavGrid, TileKey};

use super::{NavHostError, NavSeamField};

/// Which side of a [`NavSeamContract`] samples the surface more finely.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavSeamSide {
    /// The contract's `from` side is the fine lattice.
    From,
    /// The contract's `to` side is the fine lattice.
    To,
}

impl NavSeamSide {}

/// How the host reduces the finer side's samples onto the coarser lattice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavSampleReduction {
    /// Substitute the worst case: every fine cell in the group must be walkable in one
    /// component, and every interior fine sample must stay within the rise envelope of
    /// both coarse endpoints.
    ///
    /// This is the only reduction the host accepts. It can refuse a boundary the
    /// surface would actually let a mover through, and that direction is the point.
    WorstCase,
    /// Compare the two endpoint sample pairs only, treating the skipped samples as if
    /// they repeated the endpoints.
    ///
    /// Kept as a named type so a caller can say what it wants and be told why it cannot
    /// have it ([`NavHostError::SeamContractUnconservative`]) instead of having the
    /// request silently reinterpreted as [`NavSampleReduction::WorstCase`].
    BestCase,
}

/// A caller's declaration that two neighbouring tiles are sampled at different levels,
/// together with the reduction rule the host must use across that boundary.
///
/// The declaration is symmetric in the two tiles: a contract written for `A -> B` also
/// serves a route that crosses the same boundary as `B -> A`, because the relation it
/// describes (which lattice is finer, by how much) does not depend on the walking
/// direction.
///
/// Build one from the grids themselves with [`NavSeamContract::between`] so the declared
/// numbers cannot drift from the installed ones, or spell it out with
/// [`NavSeamContract::new`] when the caller knows the pair before the grids arrive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NavSeamContract {
    from: TileKey,
    from_level: u8,
    from_spacing_mm: u32,
    to: TileKey,
    to_level: u8,
    to_spacing_mm: u32,
    fine: NavSeamSide,
    reduction: NavSampleReduction,
}

impl NavSeamContract {
    /// Declares the relation between two tiles, with the conservative reduction.
    #[must_use]
    pub const fn new(
        from: TileKey,
        from_level: u8,
        from_spacing_mm: u32,
        to: TileKey,
        to_level: u8,
        to_spacing_mm: u32,
        fine: NavSeamSide,
    ) -> Self {
        Self {
            from,
            from_level,
            from_spacing_mm,
            to,
            to_level,
            to_spacing_mm,
            fine,
            reduction: NavSampleReduction::WorstCase,
        }
    }

    /// Declares the relation the two resident grids actually have.
    ///
    /// This is the constructor to prefer: it copies the level and spacing out of each
    /// grid, so a later rebuild that changes either one turns into an explicit
    /// [`NavHostError::SeamContractMismatch`] instead of a stale declaration.
    #[must_use]
    pub fn between(from: &NavGrid, to: &NavGrid, fine: NavSeamSide) -> Self {
        Self {
            from: from.source().tile(),
            from_level: from.level(),
            from_spacing_mm: from.spacing_mm(),
            to: to.source().tile(),
            to_level: to.level(),
            to_spacing_mm: to.spacing_mm(),
            fine,
            reduction: NavSampleReduction::WorstCase,
        }
    }

    /// Replaces the reduction rule.
    #[must_use]
    pub const fn with_reduction(mut self, reduction: NavSampleReduction) -> Self {
        self.reduction = reduction;
        self
    }

    /// The two tiles the declaration covers.
    #[must_use]
    pub const fn tiles(self) -> (TileKey, TileKey) {
        (self.from, self.to)
    }

    /// Declared level of each side, in `(from, to)` order.
    #[must_use]
    pub const fn levels(self) -> (u8, u8) {
        (self.from_level, self.to_level)
    }

    /// Declared lattice spacing of each side, in `(from, to)` order.
    #[must_use]
    pub const fn spacings(self) -> (u32, u32) {
        (self.from_spacing_mm, self.to_spacing_mm)
    }

    /// Which declared side is the fine lattice.
    #[must_use]
    pub const fn fine(self) -> NavSeamSide {
        self.fine
    }

    /// The reduction rule the host must apply.
    #[must_use]
    pub const fn reduction(self) -> NavSampleReduction {
        self.reduction
    }

    /// True when the declaration names this unordered pair of tiles.
    pub(crate) fn covers(self, from: TileKey, to: TileKey) -> bool {
        (self.from == from && self.to == to) || (self.from == to && self.to == from)
    }

    /// Checks the declaration against the two resident grids.
    ///
    /// # Errors
    ///
    /// * [`NavHostError::SeamContractUnconservative`] when the declared reduction is
    ///   [`NavSampleReduction::BestCase`];
    /// * [`NavHostError::SeamContractMismatch`] when a declared level or spacing differs
    ///   from the resident grid, or when the two grids publish different step or slope
    ///   criteria;
    /// * [`NavHostError::SeamContractRatio`] when the declared fine/coarse pair is not a
    ///   whole-number sample-count ratio, or when the spacings do not scale with it.
    pub(crate) fn resolve(
        self,
        from: &NavGrid,
        to: &NavGrid,
    ) -> Result<ResolvedContract, NavHostError> {
        let from_tile = from.source().tile();
        let to_tile = to.source().tile();
        if self.reduction != NavSampleReduction::WorstCase {
            return Err(NavHostError::SeamContractUnconservative {
                from: from_tile,
                to: to_tile,
            });
        }
        // The declaration is symmetric, so read it in the derivation's direction.
        let swapped = self.from == to_tile && self.to == from_tile;
        let declared_from = if swapped {
            (self.to_level, self.to_spacing_mm)
        } else {
            (self.from_level, self.from_spacing_mm)
        };
        let declared_to = if swapped {
            (self.from_level, self.from_spacing_mm)
        } else {
            (self.to_level, self.to_spacing_mm)
        };
        if declared_from.0 != from.level() {
            return Err(NavHostError::SeamContractMismatch {
                from: from_tile,
                to: to_tile,
                field: NavSeamField::Level,
            });
        }
        if declared_from.1 != from.spacing_mm() {
            return Err(NavHostError::SeamContractMismatch {
                from: from_tile,
                to: to_tile,
                field: NavSeamField::Spacing,
            });
        }
        if declared_to.0 != to.level() {
            return Err(NavHostError::SeamContractMismatch {
                from: from_tile,
                to: to_tile,
                field: NavSeamField::Level,
            });
        }
        if declared_to.1 != to.spacing_mm() {
            return Err(NavHostError::SeamContractMismatch {
                from: from_tile,
                to: to_tile,
                field: NavSeamField::Spacing,
            });
        }
        // The rise rule is the build's own criterion, so it must be the same rule on
        // both sides; only the sampling density may differ.
        if from.max_step_mm() != to.max_step_mm() {
            return Err(NavHostError::SeamContractMismatch {
                from: from_tile,
                to: to_tile,
                field: NavSeamField::Step,
            });
        }
        if from.max_slope_q10() != to.max_slope_q10() {
            return Err(NavHostError::SeamContractMismatch {
                from: from_tile,
                to: to_tile,
                field: NavSeamField::Slope,
            });
        }
        let fine_is_from = matches!(
            (self.fine, swapped),
            (NavSeamSide::From, false) | (NavSeamSide::To, true)
        );
        let (coarse, fine) = if fine_is_from { (to, from) } else { (from, to) };
        let coarse_cells = coarse.cells();
        let fine_cells = fine.cells();
        if coarse_cells == 0 || fine_cells % coarse_cells != 0 {
            return Err(NavHostError::SeamContractRatio {
                from: from_tile,
                to: to_tile,
            });
        }
        let ratio = fine_cells / coarse_cells;
        // One coarse cell must span at least two fine cells, otherwise this is not a
        // resample and the plain criterion check was the right answer.
        if ratio < 2 {
            return Err(NavHostError::SeamContractRatio {
                from: from_tile,
                to: to_tile,
            });
        }
        // The same tile extent is sampled `ratio` times more densely, so the coarse
        // spacing must be `ratio` times the fine one. A declaration that says otherwise
        // describes a pair of surfaces that are not the same rectangle, and the price of
        // every fine step would be computed from a length the fine grid does not have.
        let expected = fine.spacing_mm().checked_mul(ratio);
        if expected != Some(coarse.spacing_mm()) {
            return Err(NavHostError::SeamContractRatio {
                from: from_tile,
                to: to_tile,
            });
        }
        Ok(ResolvedContract {
            ratio,
            fine_is_from,
            coarse_cells,
            fine_cells,
        })
    }
}

/// A contract checked against two resident grids.
///
/// Fields are already consistent, so the derivation only has to decide *where* a port
/// may exist, never *whether* the two lattices are comparable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ResolvedContract {
    /// Fine cells spanned by one coarse cell along the shared edge.
    pub(crate) ratio: u32,
    /// True when the fine grid is the `from` side of the derivation.
    pub(crate) fine_is_from: bool,
    /// Cells per axis of the coarse grid.
    pub(crate) coarse_cells: u32,
    /// Cells per axis of the fine grid.
    pub(crate) fine_cells: u32,
}
