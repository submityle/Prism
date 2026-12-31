//! Hierarchical Z buffer over the terrain occluder depth pyramid.
//!
//! # Why one level was not enough
//!
//! `terrain_cull` decides occlusion from a single-level depth grid: for the
//! candidate's screen rectangle it takes the *farthest* per-cell nearest-occluder
//! depth and asks whether even that is nearer than the tile. A one-level grid can
//! only answer that question for rectangles that fit in a handful of cells; every
//! larger rectangle has to fold the whole rectangle at level 0, and a rectangle
//! that spans a tile *boundary* has no cheaper evidence at all. The moment the
//! renderer wants to cull a coarse tile against a fine occluder mesh, the grid
//! cannot express "these 8×8 fine cells are all covered by rock nearer than the
//! coarse tile".
//!
//! A hierarchical Z buffer fixes exactly that: every level stores two extremes
//! over its `2×2` children, so a rectangle can be answered from the coarsest
//! level whose covering cells still fit the fold budget, and a rectangle that
//! grows by `2×` per level costs `O(1)` extra work instead of `4×`.
//!
//! # The chain
//!
//! Level 0 is the caller's depth grid, unchanged: `cells[0] × cells[1]` cells in
//! row-major order, `u32` depths with smaller meaning nearer and
//! [`TERRAIN_HZB_DEPTH_FAR`] meaning "no occluder here". Level `l` holds
//! `ceil(cells[0] / 2^l) × ceil(cells[1] / 2^l)` cells, and the chain stops at
//! the first level that is `1 × 1`, so `levels = max(ceil_log2(w), ceil_log2(h)) + 1`.
//!
//! Every cell is two words, `near` then `far`:
//!
//! ```text
//! near(l, x, y) = min(near(l-1, 2x..2x+1, 2y..2y+1))   // nearest recorded occluder
//! far (l, x, y) = max(far (l-1, 2x..2x+1, 2y..2y+1))   // farthest recorded occluder
//! ```
//!
//! Children that fall outside the parent's clipped extent are skipped, so a
//! `3 × 3` grid reduces `3×3 → 2×2 → 1×1` without reading past the level below.
//! Every parent has at least one in-range child (`ceil(prev / 2) = parent` implies
//! `2·(parent - 1) < prev`), so the fold is never empty.
//!
//! `near` ignores unrecorded children (they hold [`TERRAIN_HZB_DEPTH_FAR`], the
//! largest value, so `min` drops them), while `far` is poisoned by them: one
//! unrecorded child makes every ancestor's `far` equal
//! [`TERRAIN_HZB_DEPTH_FAR`]. That asymmetry is deliberate. `far` is the cull
//! certificate — it may only cull on *complete* coverage — while `near` is the
//! opposite certificate, "everything recorded here is farther than the tile", and
//! incomplete coverage cannot invalidate it.
//!
//! # The query
//!
//! Both extremes are load-bearing, and the rule is one inequality:
//!
//! ```text
//! covered_near = min(near(cover cells))   // nearest recorded occluder under the rect
//! covered_far  = max(far (cover cells))   // farthest recorded occluder under the rect
//!
//! if covered_near >= near_depth  ->  not occluded (proven visible)
//! occluded = covered_far < near_depth
//! ```
//!
//! `covered_near >= near_depth` says every recorded occluder in the rectangle
//! starts at or beyond the tile's own nearest point, so nothing there can hide
//! it; because a parent's `near` is the minimum over *more* samples, that
//! certificate only strengthens downwards, so it prunes the whole subtree and the
//! query returns immediately. The answer is always exactly
//! `covered_far < near_depth` — the `near` test is a shortcut, never a different
//! answer — which is what makes the host twin and the kernel trivially
//! comparable.
//!
//! The level is chosen as the *finest* one whose covering cell count fits
//! [`TERRAIN_HZB_QUERY_CELLS`]: since the count is non-increasing in `l`, the
//! first level that fits is also the tightest one that fits, so the fold is at
//! most four cells and the bound is the tightest the chain can give.
//!
//! # Conservatism
//!
//! Depths are compared as `u32` distances (smaller is nearer), so the geometric
//! rule "the rectangle's nearest point is behind the occluder's farthest point"
//! is `covered_far < near_depth`. Converting the task's nearness form
//! `rect_max_depth <= occluder_min_depth` with `nearness = MAX - depth` gives
//! `near_depth < covered_far` for a cull, i.e. the same inequality with the
//! boundary flipped: when the tile *touches* the occluder (`covered_far ==
//! near_depth`) this module keeps the tile. That is the conservative side, and it
//! is one step stricter than [`crate::TerrainOcclusionPyramid::occludes`], which
//! culls on `blocked <= nearest` (equality culls). A GPU pass built on this
//! module therefore culls a subset of what the host angular pyramid culls.
//!
//! # Determinism and arithmetic
//!
//! Everything is `u32`: no float, no atomic, no reduction order to depend on.
//! `min` and `max` are associative and commutative, so the serial host twin, the
//! GPU reduction that runs one invocation per parent cell, and any future tiled
//! variant all produce the same words.
//!
//! The device side lives in [`stage`] and the kernel in
//! `shaders/terrain_hzb.wgsl`; both mirror [`TerrainHzbChain`] exactly, which is
//! what the byte-parity tests assert.

use core::fmt;

#[cfg(feature = "gpu")]
pub mod depth;
pub mod stage;
#[cfg(feature = "gpu")]
pub use depth::{
    terrain_hzb_depth_sampling_from_target, terrain_hzb_depth_word, GpuTerrainHzbDepthPrepass,
    TerrainHzbDepthAdmission, TerrainHzbDepthBudget, TerrainHzbDepthCounters, TerrainHzbDepthError,
    TerrainHzbDepthGraphTarget, TerrainHzbDepthSampling, TerrainHzbDepthTarget,
    TERRAIN_HZB_DEPTH_ENTRY, TERRAIN_HZB_DEPTH_MAX_SAMPLES, TERRAIN_HZB_DEPTH_MAX_SOURCE,
    TERRAIN_HZB_DEPTH_MSAA_ENTRY, TERRAIN_HZB_DEPTH_MSAA_WGSL, TERRAIN_HZB_DEPTH_UNIFORM_BYTES,
    TERRAIN_HZB_DEPTH_WGSL,
};
#[cfg(feature = "gpu")]
pub use stage::{GpuTerrainHzbChain, TerrainHzbReadback};

/// Version of the chain layout and the query rule this module and the kernel
/// implement.
pub const TERRAIN_HZB_ABI_VERSION: u32 = 1;

/// The depth a cell carries when it holds no occluder.
///
/// Also the reduction's "farther than anything" sentinel, so an unrecorded cell
/// can never be *nearer* than a real one and can never satisfy the cull
/// inequality.
pub const TERRAIN_HZB_DEPTH_FAR: u32 = u32::MAX;

/// Largest accepted level count.
///
/// A chain with `L` levels halves the grid `L - 1` times, so `32768` cells per
/// axis is the widest grid this ABI can reduce to a single cell.
pub const TERRAIN_HZB_MAX_LEVELS: u32 = 16;

/// Widest accepted level-0 axis.
pub const TERRAIN_HZB_MAX_CELLS: u32 = 1 << (TERRAIN_HZB_MAX_LEVELS - 1);

/// Invocations per workgroup of the reduction kernel.
pub const TERRAIN_HZB_WORKGROUP: u32 = 64;

/// Most cells a query may fold out of one level.
///
/// Four is `2 × 2`: the fold stays a straight-line loop over at most two rows and
/// two columns, so the kernel needs no accumulator per cell and the answer is
/// independent of scheduling.
pub const TERRAIN_HZB_QUERY_CELLS: u32 = 4;

/// Words per cell: `near` then `far`.
pub const TERRAIN_HZB_CELL_WORDS: u32 = 2;

/// Bytes per word.
pub const TERRAIN_HZB_WORD_BYTES: u64 = 4;

/// The cull uniform row the chain layout occupies: `(base_x, base_y, levels, 0)`.
pub const TERRAIN_HZB_LAYOUT_ROW: usize = 8;

/// Entry point of the reduction kernel.
pub const TERRAIN_HZB_REDUCE_ENTRY: &str = "terrain_hzb_reduce_main";

/// The reduction kernel source.
pub const TERRAIN_HZB_WGSL: &str = include_str!("shaders/terrain_hzb.wgsl");

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Everything the chain, its budget and its query can refuse.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerrainHzbError {
    /// The chain would have more levels than the budget allows.
    LevelCountExceedsBudget {
        /// The required level count.
        required: u32,
        /// The accepted level count.
        limit: u32,
    },
    /// The batch holds more occlusion queries than the budget allows.
    QueryCountExceedsBudget {
        /// The required query count.
        required: u32,
        /// The accepted query count.
        limit: u32,
    },
    /// The chain and its read-back staging would exceed the byte budget.
    ChainBytesExceedBudget {
        /// The required bytes.
        required: u64,
        /// The accepted bytes.
        limit: u64,
    },
    /// A layout field was rejected.
    InvalidLayout {
        /// The field name.
        field: &'static str,
        /// What was wrong.
        detail: &'static str,
    },
    /// The depth source does not have one entry per level-0 cell.
    DepthSourceMismatch {
        /// The entries the layout needs.
        required: usize,
        /// The entries the caller supplied.
        available: usize,
    },
    /// A word or byte total left its integer type.
    ArithmeticOverflow,
}

impl fmt::Display for TerrainHzbError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LevelCountExceedsBudget { required, limit } => write!(
                formatter,
                "the hierarchy needs {required} levels but the budget allows {limit}"
            ),
            Self::QueryCountExceedsBudget { required, limit } => write!(
                formatter,
                "the batch issues {required} occlusion queries but the budget allows {limit}"
            ),
            Self::ChainBytesExceedBudget { required, limit } => write!(
                formatter,
                "the chain and its staging need {required} bytes but the budget allows {limit}"
            ),
            Self::InvalidLayout { field, detail } => {
                write!(
                    formatter,
                    "the HZB layout field {field} is invalid: {detail}"
                )
            }
            Self::DepthSourceMismatch {
                required,
                available,
            } => write!(
                formatter,
                "the depth source holds {available} entries but the level-0 grid needs {required}"
            ),
            Self::ArithmeticOverflow => {
                formatter.write_str("an HZB word or byte total left its integer type")
            }
        }
    }
}

impl core::error::Error for TerrainHzbError {}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// The cell extents and word offsets of one chain, level by level.
///
/// Built once from the level-0 grid; every other type in this module takes it by
/// reference, so the arithmetic that maps `(level, x, y)` to a word index exists
/// in exactly one place per language (here, and `hzb_level_offset` in the kernel).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainHzbLayout {
    base: [u32; 2],
    levels: u32,
    offsets: Vec<u32>,
    words: u32,
}

impl TerrainHzbLayout {
    /// Builds the layout of a chain over a `base[0] × base[1]` level-0 grid.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainHzbError::InvalidLayout`] when either axis is zero, when
    /// an axis needs more than [`TERRAIN_HZB_MAX_LEVELS`] levels, or when the
    /// chain no longer fits a `u32` word count.
    pub fn new(base: [u32; 2]) -> Result<Self, TerrainHzbError> {
        if base[0] == 0 || base[1] == 0 {
            return Err(TerrainHzbError::InvalidLayout {
                field: "cells",
                detail: "both level-0 axes must be non-zero",
            });
        }
        let widest = base[0].max(base[1]);
        if widest > TERRAIN_HZB_MAX_CELLS {
            return Err(TerrainHzbError::InvalidLayout {
                field: "cells",
                detail: "the grid needs more levels than the ABI allows",
            });
        }
        let levels = ceil_log2(widest).saturating_add(1);
        let mut offsets = Vec::with_capacity(levels as usize);
        let mut words: u32 = 0;
        for level in 0..levels {
            offsets.push(words);
            let entries = u64::from(level_cells(base[0], level))
                .saturating_mul(u64::from(level_cells(base[1], level)));
            let level_words = entries
                .saturating_mul(u64::from(TERRAIN_HZB_CELL_WORDS))
                .min(u64::from(u32::MAX)) as u32;
            words = words
                .checked_add(level_words)
                .ok_or(TerrainHzbError::ArithmeticOverflow)?;
        }
        Ok(Self {
            base,
            levels,
            offsets,
            words,
        })
    }

    /// The level-0 grid extent, in cells.
    #[must_use]
    pub fn base(&self) -> [u32; 2] {
        self.base
    }

    /// How many levels the chain has, including level 0.
    #[must_use]
    pub fn levels(&self) -> u32 {
        self.levels
    }

    /// The cell extent of `level`, or `None` when the level does not exist.
    #[must_use]
    pub fn level_cells(&self, level: u32) -> Option<[u32; 2]> {
        if level >= self.levels {
            return None;
        }
        Some([
            level_cells(self.base[0], level),
            level_cells(self.base[1], level),
        ])
    }

    /// The first word of `level`, or `None` when the level does not exist.
    #[must_use]
    pub fn level_offset(&self, level: u32) -> Option<u32> {
        self.offsets.get(level as usize).copied()
    }

    /// Cells in `level`, or `None` when the level does not exist.
    #[must_use]
    pub fn level_entries(&self, level: u32) -> Option<u32> {
        let cells = self.level_cells(level)?;
        Some(cells[0].saturating_mul(cells[1]))
    }

    /// Cells in level 0: the length a depth source must have.
    #[must_use]
    pub fn entries(&self) -> u32 {
        self.base[0].saturating_mul(self.base[1])
    }

    /// Words in the whole chain.
    #[must_use]
    pub fn words(&self) -> u32 {
        self.words
    }

    /// Bytes of the whole chain.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        u64::from(self.words) * TERRAIN_HZB_WORD_BYTES
    }

    /// The word index of `(level, x, y)`'s `near` word, or `None` when the cell
    /// does not exist.
    #[must_use]
    pub fn cell_word(&self, level: u32, x: u32, y: u32) -> Option<u32> {
        let cells = self.level_cells(level)?;
        if x >= cells[0] || y >= cells[1] {
            return None;
        }
        let offset = self.level_offset(level)?;
        let index = y.checked_mul(cells[0])?.checked_add(x)?;
        offset.checked_add(index.checked_mul(TERRAIN_HZB_CELL_WORDS)?)
    }

    /// The cull uniform row that carries this layout to the kernel.
    ///
    /// `(base_x, base_y, levels, 0)`. Row [`TERRAIN_HZB_LAYOUT_ROW`] is otherwise
    /// unused by the cull ABI, so the chain needs no uniform buffer of its own.
    #[must_use]
    pub fn uniform_row(&self) -> [i32; 4] {
        [
            self.base[0] as i32,
            self.base[1] as i32,
            self.levels as i32,
            0,
        ]
    }

    /// The level-0 words one depth source expands to, ready to upload.
    ///
    /// An unrecorded cell ([`TERRAIN_HZB_DEPTH_FAR`]) is stored as
    /// `(far, far)`, so seeding and reducing agree on what "no occluder" means.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainHzbError::DepthSourceMismatch`] when `depths` does not
    /// hold exactly [`Self::entries`] entries.
    pub fn seed_words(&self, depths: &[u32]) -> Result<Vec<u32>, TerrainHzbError> {
        let required = self.entries() as usize;
        if depths.len() != required {
            return Err(TerrainHzbError::DepthSourceMismatch {
                required,
                available: depths.len(),
            });
        }
        let mut words = Vec::with_capacity(required.saturating_mul(2));
        for depth in depths {
            words.push(*depth);
            words.push(*depth);
        }
        Ok(words)
    }
}

/// `ceil(value / 2^level)` for a non-zero `value` and `level < 32`.
fn level_cells(base: u32, level: u32) -> u32 {
    let divisor = 1_u32 << level;
    (base.saturating_add(divisor - 1)) >> level
}

/// `ceil(log2(value))` for a non-zero `value`.
fn ceil_log2(value: u32) -> u32 {
    u32::BITS - value.saturating_sub(1).leading_zeros()
}

// ---------------------------------------------------------------------------
// The chain
// ---------------------------------------------------------------------------

/// One built chain: the layout plus every level's words.
///
/// The host twin of the reduction kernel and the no-GPU fallback for the query.
/// [`Self::build`] produces exactly the words a device reduction produces, which
/// is what the parity tests compare byte for byte.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainHzbChain {
    layout: TerrainHzbLayout,
    words: Vec<u32>,
}

impl TerrainHzbChain {
    /// Reduces a level-0 depth source into a full chain.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainHzbError::DepthSourceMismatch`] when `depths` does not
    /// hold one entry per level-0 cell.
    pub fn build(layout: TerrainHzbLayout, depths: &[u32]) -> Result<Self, TerrainHzbError> {
        let mut words = layout.seed_words(depths)?;
        words.resize(layout.words() as usize, TERRAIN_HZB_DEPTH_FAR);
        let mut chain = Self { layout, words };
        chain.reduce();
        Ok(chain)
    }

    /// Wraps words read back from a device, so the host twin can query the
    /// device's chain instead of its own.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainHzbError::DepthSourceMismatch`] when `words` does not
    /// hold exactly [`TerrainHzbLayout::words`] words.
    pub fn from_words(layout: TerrainHzbLayout, words: Vec<u32>) -> Result<Self, TerrainHzbError> {
        let required = layout.words() as usize;
        if words.len() != required {
            return Err(TerrainHzbError::DepthSourceMismatch {
                required,
                available: words.len(),
            });
        }
        Ok(Self { layout, words })
    }

    /// The chain's layout.
    #[must_use]
    pub fn layout(&self) -> &TerrainHzbLayout {
        &self.layout
    }

    /// Every word of the chain, level 0 first.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The `(near, far)` pair of `(level, x, y)`, or `None` when the cell does
    /// not exist.
    #[must_use]
    pub fn entry(&self, level: u32, x: u32, y: u32) -> Option<(u32, u32)> {
        let near = self.layout.cell_word(level, x, y)? as usize;
        let far = near.checked_add(1)?;
        Some((*self.words.get(near)?, *self.words.get(far)?))
    }

    /// Whether the rectangle is entirely hidden by nearer recorded geometry.
    ///
    /// `min`/`max` are inclusive level-0 cell coordinates; `near_depth` is the
    /// candidate's nearest point as a `u32` depth (smaller is nearer).
    ///
    /// The returned verdict carries the level it answered at and how many cells
    /// it folded, so a caller can tell a level-0 answer from a coarse one and a
    /// budget can count the work.
    #[must_use]
    pub fn occludes(&self, min: [u32; 2], max: [u32; 2], near_depth: u32) -> TerrainHzbVerdict {
        let base = self.layout.base;
        if min[0] > max[0] || min[1] > max[1] {
            return TerrainHzbVerdict::unanswered();
        }
        if max[0] >= base[0] || max[1] >= base[1] {
            return TerrainHzbVerdict::unanswered();
        }
        for level in 0..self.layout.levels {
            let width = (max[0] >> level) - (min[0] >> level) + 1;
            let height = (max[1] >> level) - (min[1] >> level) + 1;
            let cells = width.saturating_mul(height);
            if cells > TERRAIN_HZB_QUERY_CELLS {
                continue;
            }
            let Some(cells_x) = self.layout.level_cells(level).map(|extent| extent[0]) else {
                break;
            };
            let Some(offset) = self.layout.level_offset(level) else {
                break;
            };
            let (nearest, farthest) = self.fold(offset, cells_x, level, min, max);
            if nearest >= near_depth {
                return TerrainHzbVerdict {
                    occluded: false,
                    proven_visible: true,
                    level: Some(level),
                    cells,
                    nearest,
                    farthest,
                };
            }
            return TerrainHzbVerdict {
                occluded: farthest < near_depth,
                proven_visible: false,
                level: Some(level),
                cells,
                nearest,
                farthest,
            };
        }
        TerrainHzbVerdict::unanswered()
    }

    /// Folds `near`/`far` over the cells of `level` that cover the rectangle.
    fn fold(
        &self,
        offset: u32,
        cells_x: u32,
        level: u32,
        min: [u32; 2],
        max: [u32; 2],
    ) -> (u32, u32) {
        let mut nearest = TERRAIN_HZB_DEPTH_FAR;
        let mut farthest = 0_u32;
        let mut y = min[1] >> level;
        while y <= (max[1] >> level) {
            let mut x = min[0] >> level;
            while x <= (max[0] >> level) {
                let index = y.saturating_mul(cells_x).saturating_add(x);
                let at =
                    offset.saturating_add(index.saturating_mul(TERRAIN_HZB_CELL_WORDS)) as usize;
                if let (Some(cell_near), Some(cell_far)) =
                    (self.words.get(at), self.words.get(at.saturating_add(1)))
                {
                    if *cell_near < nearest {
                        nearest = *cell_near;
                    }
                    if *cell_far > farthest {
                        farthest = *cell_far;
                    }
                }
                x = x.saturating_add(1);
            }
            y = y.saturating_add(1);
        }
        (nearest, farthest)
    }

    /// Reduces every level above level 0, in place.
    ///
    /// The GPU kernel runs one invocation per parent cell with the same fold, so
    /// this loop and `terrain_hzb_reduce_main` must stay word-for-word equivalent.
    fn reduce(&mut self) {
        for level in 1..self.layout.levels {
            let Some(parent) = self.layout.level_cells(level) else {
                break;
            };
            let Some(child) = self.layout.level_cells(level - 1) else {
                break;
            };
            let (Some(parent_offset), Some(child_offset)) = (
                self.layout.level_offset(level),
                self.layout.level_offset(level - 1),
            ) else {
                break;
            };
            for y in 0..parent[1] {
                for x in 0..parent[0] {
                    let mut nearest = TERRAIN_HZB_DEPTH_FAR;
                    let mut farthest = 0_u32;
                    for dy in 0..2_u32 {
                        let child_y = (y * 2).saturating_add(dy);
                        if child_y >= child[1] {
                            continue;
                        }
                        for dx in 0..2_u32 {
                            let child_x = (x * 2).saturating_add(dx);
                            if child_x >= child[0] {
                                continue;
                            }
                            let index = child_y.saturating_mul(child[0]).saturating_add(child_x);
                            let at = child_offset
                                .saturating_add(index.saturating_mul(TERRAIN_HZB_CELL_WORDS))
                                as usize;
                            if let (Some(cell_near), Some(cell_far)) =
                                (self.words.get(at), self.words.get(at.saturating_add(1)))
                            {
                                if *cell_near < nearest {
                                    nearest = *cell_near;
                                }
                                if *cell_far > farthest {
                                    farthest = *cell_far;
                                }
                            }
                        }
                    }
                    let index = y.saturating_mul(parent[0]).saturating_add(x);
                    let at = parent_offset
                        .saturating_add(index.saturating_mul(TERRAIN_HZB_CELL_WORDS))
                        as usize;
                    if let Some(slot) = self.words.get_mut(at) {
                        *slot = nearest;
                    }
                    if let Some(slot) = self.words.get_mut(at.saturating_add(1)) {
                        *slot = farthest;
                    }
                }
            }
        }
    }
}

/// What one query concluded, and what it cost.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainHzbVerdict {
    /// Whether the rectangle is entirely hidden by nearer recorded geometry.
    pub occluded: bool,
    /// Whether the `near` extreme *proved* the rectangle visible, rather than the
    /// answer falling out of the `far` comparison.
    pub proven_visible: bool,
    /// The level the query answered at, or `None` when the rectangle was refused
    /// before any fold.
    pub level: Option<u32>,
    /// Cells the query folded.
    pub cells: u32,
    /// The nearest recorded occluder depth under the rectangle.
    pub nearest: u32,
    /// The farthest recorded occluder depth under the rectangle.
    pub farthest: u32,
}

impl TerrainHzbVerdict {
    /// A refused rectangle: not occluded, nothing folded.
    #[must_use]
    pub fn unanswered() -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

/// The three limits checked before any device resource is created.
///
/// The chain is its own allocation with its own read-back staging, and the legacy
/// [`crate::TerrainCullBudget`] byte model is pinned by existing tests, so the
/// hierarchy carries a separate budget rather than widening that sum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainHzbBudget {
    /// Largest accepted level count.
    pub max_levels: u32,
    /// Largest accepted occlusion query count (one per candidate).
    pub max_queries: u32,
    /// Largest accepted total chain plus staging bytes.
    pub max_chain_bytes: u64,
}

impl Default for TerrainHzbBudget {
    fn default() -> Self {
        Self::for_cells_and_queries([64, 64], 4_096)
    }
}

impl TerrainHzbBudget {
    /// A budget sized for one chain over `cells` and `queries` queries.
    #[must_use]
    pub fn for_cells_and_queries(cells: [u32; 2], queries: u32) -> Self {
        // Reuse the exact byte model rather than re-deriving it, so a budget can
        // never reject the very chain it was built for.
        let admission = Self::bytes_for(cells, queries);
        Self {
            max_levels: admission.map_or(TERRAIN_HZB_MAX_LEVELS, |admitted| admitted.levels),
            max_queries: queries,
            max_chain_bytes: admission.map_or(u64::MAX, |admitted| admitted.total_bytes),
        }
    }

    /// The byte totals of one chain, or `None` when the grid is not a legal
    /// layout or a product leaves its integer type.
    #[must_use]
    pub fn bytes_for(cells: [u32; 2], queries: u32) -> Option<TerrainHzbAdmission> {
        let layout = TerrainHzbLayout::new(cells).ok()?;
        Self::bytes_for_layout(&layout, queries)
    }

    fn bytes_for_layout(layout: &TerrainHzbLayout, queries: u32) -> Option<TerrainHzbAdmission> {
        let chain_bytes = layout.bytes();
        let staging_bytes = chain_bytes;
        let total_bytes = chain_bytes.checked_add(staging_bytes)?;
        let mut reduce_threads: u64 = 0;
        for level in 1..layout.levels() {
            let entries = u64::from(layout.level_entries(level)?);
            let workgroups = entries.div_ceil(u64::from(TERRAIN_HZB_WORKGROUP));
            let threads = workgroups.checked_mul(u64::from(TERRAIN_HZB_WORKGROUP))?;
            reduce_threads = reduce_threads.checked_add(threads)?;
        }
        Some(TerrainHzbAdmission {
            levels: layout.levels(),
            queries,
            entries: layout.entries(),
            chain_words: layout.words(),
            chain_bytes: chain_bytes.max(4),
            staging_bytes: staging_bytes.max(4),
            total_bytes: total_bytes.max(4),
            reduce_dispatches: layout.levels().saturating_sub(1),
            reduce_threads,
        })
    }

    /// Checks all three limits for one chain, in the documented order.
    ///
    /// The order is levels, queries, bytes, so a caller can rely on which limit
    /// reports first. No check touches a device, and a rejection leaves no buffer
    /// behind because the caller has not created one yet.
    ///
    /// # Errors
    ///
    /// Returns the corresponding budget variant, or
    /// [`TerrainHzbError::ArithmeticOverflow`] when a total leaves `u64`.
    pub fn admit(
        &self,
        queries: u32,
        layout: &TerrainHzbLayout,
    ) -> Result<TerrainHzbAdmission, TerrainHzbError> {
        if layout.levels() > self.max_levels {
            return Err(TerrainHzbError::LevelCountExceedsBudget {
                required: layout.levels(),
                limit: self.max_levels,
            });
        }
        if queries > self.max_queries {
            return Err(TerrainHzbError::QueryCountExceedsBudget {
                required: queries,
                limit: self.max_queries,
            });
        }
        let admission =
            Self::bytes_for_layout(layout, queries).ok_or(TerrainHzbError::ArithmeticOverflow)?;
        if admission.total_bytes > self.max_chain_bytes {
            return Err(TerrainHzbError::ChainBytesExceedBudget {
                required: admission.total_bytes,
                limit: self.max_chain_bytes,
            });
        }
        Ok(admission)
    }
}

/// The byte totals one chain was admitted with.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainHzbAdmission {
    /// Levels in the chain, including level 0.
    pub levels: u32,
    /// Occlusion queries the batch issues.
    pub queries: u32,
    /// Level-0 cells.
    pub entries: u32,
    /// Words in the whole chain.
    pub chain_words: u32,
    /// Bytes of the chain buffer.
    pub chain_bytes: u64,
    /// Bytes of the read-back staging buffer.
    pub staging_bytes: u64,
    /// Chain plus staging.
    pub total_bytes: u64,
    /// Reduction dispatches one build issues: `levels - 1`.
    pub reduce_dispatches: u32,
    /// Threads the reduction launches, summed over its dispatches.
    pub reduce_threads: u64,
}

// ---------------------------------------------------------------------------
// Counters
// ---------------------------------------------------------------------------

/// Running counts of chains built and refused.
///
/// A rejected budget is the interesting case: the counters are the observable
/// proof that no device buffer was created, because they are bumped before the
/// first `create_buffer` and only on the admitting path.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainHzbCounters {
    /// Chains admitted and built.
    pub stages_built: u64,
    /// Chains refused by a budget or a layout.
    pub stages_refused: u64,
    /// Reduction dispatches the built chains issued in total.
    pub reduce_dispatches: u64,
}

impl TerrainHzbCounters {
    /// Records one admitted chain.
    pub fn record_build(&mut self, admission: &TerrainHzbAdmission) {
        self.stages_built = self.stages_built.saturating_add(1);
        self.reduce_dispatches = self
            .reduce_dispatches
            .saturating_add(u64::from(admission.reduce_dispatches));
    }

    /// Records one refused chain.
    pub fn record_refusal(&mut self) {
        self.stages_refused = self.stages_refused.saturating_add(1);
    }

    /// Every chain this counter has seen.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.stages_built.saturating_add(self.stages_refused)
    }
}

#[cfg(test)]
#[path = "../text/unit/terrain_hzb.rs"]
mod terrain_hzb_tests;

#[cfg(test)]
#[path = "../text/unit/terrain_hzb_depth.rs"]
mod terrain_hzb_depth_tests;
