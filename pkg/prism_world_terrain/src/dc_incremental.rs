//! Brick-local incremental re-extraction of dual-contoured surfaces.
//!
//! [`DualContouringMesh::build`](crate::DualContouringMesh::build) is a whole-grid
//! kernel: one changed sample re-extracts everything. Terrain streaming changes a
//! handful of bricks per frame, so this module adds the incremental contract on
//! top of the *same* per-cell solver:
//!
//! * the cell domain is partitioned into axis-aligned **bricks** of
//!   [`DcBrickLayout::cells_per_brick`] cells per axis, clamped at the far end;
//! * a dirty report — brick ids ([`DcBrickLayout::plan`]) or the
//!   [`VolumeRegion`] change log a `SdfGrid::resample` already returns
//!   ([`DcBrickLayout::plan_from_samples`]) — is widened to the
//!   **re-extraction closure**: every dirty brick plus its one-layer brick
//!   neighbourhood, clamped to the brick grid and sorted;
//! * [`DcBrickStore::refresh`] re-solves exactly the closure into
//!   [`DcBrickBlock`]s and publishes them together with the retained set, or
//!   publishes nothing at all;
//! * [`DcBrickStore::assemble`] stitches the blocks back into one indexed surface
//!   that is bit-identical to a full `DualContouringMesh::build`.
//!
//! # Dependency reach, and why one brick layer
//!
//! Let `W(B)` be the sample window a brick reads: the samples
//! `[cells(B).min, clamp(cells(B).end + 1, cell_dims)]`, i.e. its own cells plus a
//! one-sample halo. A cell's QEF vertex and normal are a pure function of its
//! eight corner samples ([`solve_cell_vertex`]), so `W(B)` decides `B`'s vertices.
//!
//! Quads are the only long-reach part. The dual-contouring quad of one primal
//! edge spans the four cells incident to that edge, and those four cells are
//! `c`, `c + e_p`, `c + e_q`, `c + e_p + e_q` for the two axes perpendicular to
//! the edge (see [`edge_incident_cells`]). A quad is therefore owned by exactly
//! one brick — the one holding its minimum incident cell `c` — while up to three
//! of its four cells may live in the `+1` neighbour. So
//!
//! ```text
//! block(B) = f( samples in W(B) ∪ W(B + 1 layer) )
//! ```
//!
//! and a changed sample `s` can move `block(B)` only if `s ∈ W(B) ∪ W(B ± 1)`,
//! i.e. only if `B` is a dirty brick or touches one. That is why the closure is a
//! **single** brick dilation, not a transitive fixpoint: no block depends on
//! another block, only on samples. Both directions are included because a brick's
//! halo and its `+1` quad layer face opposite sides, so the closure is the
//! symmetric 26-neighbourhood of the dirty set, clamped at the brick grid edge.
//!
//! # Ownership and stitching
//!
//! A block stores its own cells' vertices in cell scan order (`x` fastest, then
//! `y`, then `z`) plus the quads it owns, each recorded by its primal-edge sample
//! and axis rather than by index. Assembly then rebuilds the full grid's
//! numbering from pure ordering facts:
//!
//! * brick index `x + nx * (y + ny * z)` is monotone in the full cell scan order,
//!   so concatenating blocks in brick-index order reproduces the full build's
//!   vertex order, and a block's base offset is the running sum of the
//!   vertex counts before it;
//! * the full build walks primal edges axis-major, then `z`, `y`, `x`, so sorting
//!   the owned quads by `(axis, z, y, x)` of their edge sample reproduces the
//!   full build's triangle order exactly;
//! * a quad's four cells are resolved to global vertex ids through their owning
//!   blocks, which is exactly the sharing the full build performs, so no vertex is
//!   duplicated at a brick seam.
//!
//! Because both the vertex order and the triangle order are canonical, the
//! assembled surface is bit-identical to `DualContouringMesh::build` — positions,
//! normals and indices — for any dirty set, and every triangle keeps the same
//! owning brick across runs.
//!
//! See `docs/dc_incremental_design_zh.md` for the worked proof and the record.

use alloc::vec::Vec;

use crate::dual_contouring::{
    cell_corner_samples, edge_incident_cells, solve_cell_vertex, validate_cell_samples,
    DualContouringCellRegion, DualContouringError, DualContouringGeometry,
};
use crate::{SdfGrid, VolumeRegion};

/// A brick's coordinates on the brick lattice.
///
/// This is the only identity a caller needs: brick coordinates are stable across
/// rebuilds of the same [`DcBrickLayout`], while a block's vertex base offset is
/// not, because re-extracting one brick can change the active-cell count of every
/// later brick.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DcBrickId {
    coords: [u32; 3],
}

impl DcBrickId {
    /// Lattice coordinates, `[x, y, z]`, in brick units.
    pub const fn new(coords: [u32; 3]) -> Self {
        Self { coords }
    }

    /// Lattice coordinates, `[x, y, z]`, in brick units.
    pub const fn coords(self) -> [u32; 3] {
        self.coords
    }
}

/// A partition of the cell domain into axis-aligned bricks.
///
/// `cell_dims` is the grid's cell domain, i.e. `SdfSpec::dimensions() - 1` on every
/// axis. Brick `[i, j, k]` owns cells `[i * s, min((i + 1) * s, cell_dims))` on
/// each axis, so the far bricks are truncated rather than padded and the bricks
/// partition the cell domain exactly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DcBrickLayout {
    cell_dims: [u32; 3],
    cells_per_brick: u32,
    brick_dims: [u32; 3],
    brick_count: usize,
}

impl DcBrickLayout {
    /// Partitions a non-empty cell domain into bricks of `cells_per_brick` cells.
    ///
    /// # Errors
    ///
    /// Returns [`DcIncrementalError::InvalidBrickSize`] for a zero brick size and
    /// [`DcIncrementalError::EmptyCellDomain`] for a zero-extent axis (a grid axis
    /// with a single sample has no cells and therefore no dual surface).
    pub fn new(cell_dims: [u32; 3], cells_per_brick: u32) -> Result<Self, DcIncrementalError> {
        if cells_per_brick == 0 {
            return Err(DcIncrementalError::InvalidBrickSize);
        }
        if cell_dims.contains(&0) {
            return Err(DcIncrementalError::EmptyCellDomain);
        }
        let brick_dims = cell_dims.map(|dim| dim.div_ceil(cells_per_brick));
        let brick_count = product(brick_dims)?;
        Ok(Self {
            cell_dims,
            cells_per_brick,
            brick_dims,
            brick_count,
        })
    }

    /// Partitions the cell domain of an already baked grid.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], including a grid with a singleton axis.
    pub fn for_grid(grid: &SdfGrid, cells_per_brick: u32) -> Result<Self, DcIncrementalError> {
        let dimensions = grid.spec().dimensions();
        if dimensions.contains(&1) {
            return Err(DcIncrementalError::EmptyCellDomain);
        }
        Self::new(dimensions.map(|dim| dim - 1), cells_per_brick)
    }

    /// Cell extent of the whole domain, `[x, y, z]`.
    pub const fn cell_dims(self) -> [u32; 3] {
        self.cell_dims
    }

    /// Cells per brick along each axis before the far-brick clamp.
    pub const fn cells_per_brick(self) -> u32 {
        self.cells_per_brick
    }

    /// Brick counts along `[x, y, z]`.
    pub const fn brick_dims(self) -> [u32; 3] {
        self.brick_dims
    }

    /// Total bricks in the partition.
    pub const fn brick_count(self) -> usize {
        self.brick_count
    }

    /// Every brick, in canonical `(z, y, x)` brick-index order.
    ///
    /// The order is the full build's cell scan order lifted to bricks, which is
    /// the order assembly concatenates blocks in.
    pub fn all_bricks(self) -> Result<Vec<DcBrickId>, DcIncrementalError> {
        let mut bricks = reserve(self.brick_count)?;
        for index in 0..self.brick_count {
            let Some(brick) = self.from_index(index) else {
                return Err(DcIncrementalError::SizeOverflow);
            };
            bricks.push(brick);
        }
        Ok(bricks)
    }

    /// Canonical linear index of a brick, or `None` when it is off the lattice.
    pub fn brick_index(self, brick: DcBrickId) -> Option<usize> {
        let [x, y, z] = brick.coords;
        if x >= self.brick_dims[0] || y >= self.brick_dims[1] || z >= self.brick_dims[2] {
            return None;
        }
        Some(
            x as usize
                + self.brick_dims[0] as usize
                    * (y as usize + self.brick_dims[1] as usize * z as usize),
        )
    }

    /// Brick at a canonical linear index, or `None` when it is past the end.
    pub fn from_index(self, index: usize) -> Option<DcBrickId> {
        if index >= self.brick_count {
            return None;
        }
        let nx = self.brick_dims[0] as usize;
        let ny = self.brick_dims[1] as usize;
        let x = index % nx;
        let rest = index / nx;
        let y = rest % ny;
        let z = rest / ny;
        Some(DcBrickId::new([
            u32::try_from(x).ok()?,
            u32::try_from(y).ok()?,
            u32::try_from(z).ok()?,
        ]))
    }

    /// The half-open cell region one brick owns.
    ///
    /// The far brick of each axis is truncated at the cell domain edge, so the
    /// regions partition the domain without overlap or padding. `None` means the
    /// brick is off the lattice.
    pub fn cells_of(self, brick: DcBrickId) -> Option<DualContouringCellRegion> {
        let [x, y, z] = brick.coords;
        self.brick_index(brick)?;
        let dims = [x, y, z];
        let size = self.cells_per_brick;
        let min = dims.map(|i| i.saturating_mul(size));
        let end = [0, 1, 2].map(|axis| min[axis].saturating_add(size).min(self.cell_dims[axis]));
        DualContouringCellRegion::new(min, end).ok()
    }

    /// The half-open sample window a brick's cells and their `+1` quad layer read.
    ///
    /// This is `[cells.min, min(cells.end + 1, cell_dims) + 1)` per axis: the
    /// cells' own corner samples plus the one-sample halo at the far end, which is
    /// why two adjacent bricks share their facing sample layer.
    pub fn sample_window(self, brick: DcBrickId) -> Option<VolumeRegion> {
        let cells = self.cells_of(brick)?;
        let min = cells.min();
        let end = cells.end();
        let mut window_end = [0u32; 3];
        for axis in 0..3 {
            let quad_end = end[axis].saturating_add(1).min(self.cell_dims[axis]);
            window_end[axis] = quad_end.saturating_add(1).min(self.cell_dims[axis] + 1);
        }
        VolumeRegion::new(min, window_end).ok()
    }

    /// The brick owning a cell, or `None` when the cell is outside the domain.
    pub fn brick_of_cell(self, cell: [u32; 3]) -> Option<DcBrickId> {
        let mut coords = [0u32; 3];
        for axis in 0..3 {
            if cell[axis] >= self.cell_dims[axis] {
                return None;
            }
            coords[axis] = cell[axis] / self.cells_per_brick;
        }
        let brick = DcBrickId::new(coords);
        self.brick_index(brick)?;
        Some(brick)
    }

    /// Widens a dirty brick set into the re-extraction closure.
    ///
    /// The result is order independent: the dirty set is validated, sorted and
    /// deduplicated, the one-layer neighbourhood is accumulated, and the closure is
    /// sorted again, so any permutation (or repetition) of `dirty` yields the same
    /// plan. `dirty` may be empty, which plans zero work.
    ///
    /// # Errors
    ///
    /// Returns [`DcIncrementalError::BrickOutOfBounds`] for a brick outside the
    /// lattice, and [`DcIncrementalError::AllocationFailed`] when the closure
    /// cannot be reserved.
    pub fn plan(self, dirty: &[DcBrickId]) -> Result<DcReextractPlan, DcIncrementalError> {
        let mut canonical = reserve(dirty.len())?;
        for brick in dirty {
            if self.brick_index(*brick).is_none() {
                return Err(DcIncrementalError::BrickOutOfBounds);
            }
            canonical.push(*brick);
        }
        canonical.sort_unstable();
        canonical.dedup();
        let mut reextract = reserve(canonical.len().saturating_mul(27))?;
        for brick in &canonical {
            let [x, y, z] = brick.coords.map(i64::from);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let neighbour = [x + dx, y + dy, z + dz];
                        if neighbour.iter().any(|value| *value < 0) {
                            continue;
                        }
                        let mut coords = [0u32; 3];
                        let mut ok = true;
                        for axis in 0..3 {
                            match u32::try_from(neighbour[axis]) {
                                Ok(value) => coords[axis] = value,
                                Err(_) => ok = false,
                            }
                        }
                        if !ok {
                            continue;
                        }
                        if self.brick_index(DcBrickId::new(coords)).is_some() {
                            reextract.push(DcBrickId::new(coords));
                        }
                    }
                }
            }
        }
        reextract.sort_unstable();
        reextract.dedup();
        Ok(DcReextractPlan {
            layout: self,
            dirty: canonical,
            reextract,
        })
    }

    /// Derives the closure from the change log of a mutable SDF cache.
    ///
    /// Each [`VolumeRegion`] is a half-open box of changed *samples*, exactly the
    /// shape `SdfGrid::resample` reports. A cell reads the samples `[c, c + 1]`, so
    /// a changed sample `s` reaches cells `s - 1` and `s`; the brick span of that
    /// cell box is marked dirty and then widened by [`Self::plan`]. Overlapping or
    /// repeated regions change nothing, and an empty log plans zero work.
    ///
    /// # Errors
    ///
    /// Returns [`DcIncrementalError::SampleRegionOutOfBounds`] when a region leaves
    /// the sample domain, plus the errors of [`Self::plan`].
    pub fn plan_from_samples(
        self,
        changes: &[VolumeRegion],
    ) -> Result<DcReextractPlan, DcIncrementalError> {
        let sample_dims = self.cell_dims.map(|dim| dim + 1);
        let mut dirty = reserve(changes.len())?;
        for change in changes {
            let min = change.min();
            let end = change.end();
            if end.iter().zip(sample_dims).any(|(end, dim)| *end > dim) {
                return Err(DcIncrementalError::SampleRegionOutOfBounds);
            }
            // Cells whose corner samples intersect the changed box.
            let mut cell_min = [0u32; 3];
            let mut cell_end = [0u32; 3];
            let mut empty = false;
            for axis in 0..3 {
                cell_min[axis] = min[axis].saturating_sub(1);
                cell_end[axis] = end[axis].min(self.cell_dims[axis]);
                if cell_min[axis] >= cell_end[axis] {
                    empty = true;
                }
            }
            if empty {
                continue;
            }
            let mut brick_min = [0u32; 3];
            let mut brick_end = [0u32; 3];
            for axis in 0..3 {
                brick_min[axis] = cell_min[axis] / self.cells_per_brick;
                brick_end[axis] = (cell_end[axis] - 1) / self.cells_per_brick + 1;
            }
            for z in brick_min[2]..brick_end[2] {
                for y in brick_min[1]..brick_end[1] {
                    for x in brick_min[0]..brick_end[0] {
                        dirty.push(DcBrickId::new([x, y, z]));
                    }
                }
            }
        }
        self.plan(&dirty)
    }
}

/// The minimal conservative brick set a dirty report expands to.
///
/// `reextract` is the closure in canonical brick order, `dirty` the sorted input
/// it came from, and every brick outside `reextract` is retained unchanged — so
/// the publication decision is exact: no brick is silently re-sent and no affected
/// brick is missed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DcReextractPlan {
    layout: DcBrickLayout,
    dirty: Vec<DcBrickId>,
    reextract: Vec<DcBrickId>,
}

impl DcReextractPlan {
    /// The layout this plan was computed against.
    pub const fn layout(&self) -> DcBrickLayout {
        self.layout
    }

    /// Sorted, deduplicated dirty bricks as reported.
    pub fn dirty(&self) -> &[DcBrickId] {
        &self.dirty
    }

    /// Sorted re-extraction closure.
    pub fn reextract(&self) -> &[DcBrickId] {
        &self.reextract
    }

    /// Number of bricks to re-extract.
    pub fn reextract_count(&self) -> usize {
        self.reextract.len()
    }

    /// Number of bricks kept from the previous publication.
    pub fn retained_count(&self) -> usize {
        self.layout.brick_count() - self.reextract.len()
    }

    /// Whether a brick is inside the closure.
    pub fn is_reextracted(&self, brick: DcBrickId) -> bool {
        self.reextract.binary_search(&brick).is_ok()
    }

    /// The retained bricks, in canonical brick order.
    ///
    /// Enumerated instead of stored: the retained set is the complement of a sorted
    /// closure, so it needs no buffer on the publication path.
    pub fn retained(&self) -> impl Iterator<Item = DcBrickId> + '_ {
        let layout = self.layout;
        let reextract = &self.reextract;
        (0..layout.brick_count()).filter_map(move |index| {
            let brick = layout.from_index(index)?;
            if reextract.binary_search(&brick).is_ok() {
                None
            } else {
                Some(brick)
            }
        })
    }
}

/// One primal-edge quad owned by a brick, recorded by edge instead of by index.
///
/// The quad's four cells are recovered with [`edge_incident_cells`], so a block
/// stays valid when a neighbouring block's vertex ids move: assembly resolves the
/// cells to global ids at publication time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DcBrickQuad {
    edge: [u32; 3],
    axis: u8,
    flipped: bool,
}

impl DcBrickQuad {
    /// Base sample coordinate of the primal edge (its lower endpoint).
    pub const fn edge(self) -> [u32; 3] {
        self.edge
    }

    /// Edge axis: `0` = X, `1` = Y, `2` = Z.
    pub const fn axis(self) -> u8 {
        self.axis
    }

    /// Whether the negative sample sits at the *upper* endpoint, which reverses
    /// the incident-cell cycle.
    pub const fn flipped(self) -> bool {
        self.flipped
    }
}

/// The geometry one brick owns: its cells' vertices plus its quads.
///
/// Vertices are stored in cell scan order and every position/normal is the exact
/// `f32` bit pattern the full extraction produces for that cell, so a retained
/// block never needs re-solving. `triangle_count` is `2 * quads`, matching the
/// quad split rule of the full extraction.
#[derive(Clone, Debug, PartialEq)]
pub struct DcBrickBlock {
    id: DcBrickId,
    cells: DualContouringCellRegion,
    vertex_cells: Vec<[u32; 3]>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    quads: Vec<DcBrickQuad>,
}

impl DcBrickBlock {
    /// Brick this block belongs to.
    pub const fn id(&self) -> DcBrickId {
        self.id
    }

    /// Half-open cell region the block owns.
    pub const fn cells(&self) -> DualContouringCellRegion {
        self.cells
    }

    /// Local vertex positions in metres, in cell scan order.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Local unit normals, one per position.
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Cell coordinate of each local vertex, ascending in `(z, y, x)` scan order.
    ///
    /// The correspondence is what makes a block self-describing: assembly resolves
    /// a quad cell to a vertex without re-reading the grid.
    pub fn vertex_cells(&self) -> &[[u32; 3]] {
        &self.vertex_cells
    }

    /// The quads this brick owns, in `(axis, z, y, x)` edge order.
    pub fn quads(&self) -> &[DcBrickQuad] {
        &self.quads
    }

    /// Local vertex count.
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Triangle count this block contributes (`2` per owned quad).
    pub fn triangle_count(&self) -> usize {
        self.quads.len().saturating_mul(2)
    }
}

/// A half-open publication of re-extracted blocks plus the retained remainder.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DcIncrementalOutput {
    plan: DcReextractPlan,
    stats: DcIncrementalStats,
    revision: u64,
}

impl DcIncrementalOutput {
    /// The closure this publication applied.
    pub const fn plan(&self) -> &DcReextractPlan {
        &self.plan
    }

    /// The replaced bricks, in canonical order — the exact publication unit.
    pub fn replaced(&self) -> &[DcBrickId] {
        self.plan.reextract()
    }

    /// The bricks kept from the previous publication.
    pub fn retained(&self) -> impl Iterator<Item = DcBrickId> + '_ {
        self.plan.retained()
    }

    /// Work and payload accounting of this publication.
    pub const fn stats(&self) -> DcIncrementalStats {
        self.stats
    }

    /// Grid revision the published blocks were solved against.
    pub const fn revision(&self) -> u64 {
        self.revision
    }
}

/// Admission limits for one incremental publication.
///
/// All four are checked before anything is allocated or published; a rejected
/// publication leaves the store exactly as it was.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DcIncrementalLimits {
    /// Maximum bricks in the re-extraction closure.
    pub max_bricks: usize,
    /// Maximum samples read across the closure (the sum of the bricks' windows).
    pub max_samples: usize,
    /// Maximum deterministic traversal units; charged like
    /// `DualContouringStats::work_units` so both budgets are comparable.
    pub max_work_units: usize,
    /// Maximum logical peak payload of this publication.
    pub max_bytes: usize,
}

/// Work and payload accounting for one incremental publication.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DcIncrementalStats {
    /// Bricks re-extracted (the closure size).
    pub bricks: usize,
    /// Samples read across those bricks' windows.
    pub samples: usize,
    /// Cells examined.
    pub cells: usize,
    /// Deterministic traversal units.
    pub work_units: usize,
    /// Vertices regenerated.
    pub vertices: usize,
    /// Triangles regenerated.
    pub triangles: usize,
    /// Conservative peak payload bytes of this publication.
    pub peak_bytes: usize,
}

/// Contract, admission, allocation, overflow, or surface failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DcIncrementalError {
    /// A brick size of zero cells.
    InvalidBrickSize,
    /// A cell-domain axis with zero extent (a singleton sample axis).
    EmptyCellDomain,
    /// A dirty brick lies outside the brick lattice.
    BrickOutOfBounds,
    /// A changed-sample region lies outside the sample domain.
    SampleRegionOutOfBounds,
    /// A grid does not match the store's cell domain.
    GridMismatch,
    /// A count or byte calculation overflowed.
    SizeOverflow,
    /// A fallible reservation was rejected.
    AllocationFailed,
    /// The closure exceeds `max_bricks`.
    BrickLimit,
    /// The closure's sample window exceeds `max_samples`.
    SampleLimit,
    /// Deterministic traversal work exceeds `max_work_units`.
    WorkLimit,
    /// Logical peak payload exceeds `max_bytes`.
    ByteLimit,
    /// A brick needed for assembly was never extracted.
    MissingBlock(DcBrickId),
    /// A stored quad does not resolve inside the cell domain.
    CorruptQuad,
    /// The underlying cell solver rejected a cell or the output validation did.
    Surface(DualContouringError),
}

impl From<DualContouringError> for DcIncrementalError {
    fn from(error: DualContouringError) -> Self {
        Self::Surface(error)
    }
}

/// A brick-indexed surface store that re-extracts only what a dirty report names.
///
/// The store owns one [`DcBrickBlock`] per brick and freezes the layout and
/// embedding, so a refresh cannot mix geometries. It is *not* a validator of the
/// caller's dirty report: a caller that omits a changed sample region keeps a stale
/// block for a brick the closure should have covered. The closure argument in the
/// module docs is what makes a complete report sufficient.
#[derive(Clone, Debug)]
pub struct DcBrickStore {
    layout: DcBrickLayout,
    geometry: DualContouringGeometry,
    blocks: Vec<Option<DcBrickBlock>>,
    revision: u64,
}

impl DcBrickStore {
    /// Creates a store with no blocks extracted yet.
    ///
    /// # Errors
    ///
    /// Returns [`DcIncrementalError::AllocationFailed`] when the block table
    /// cannot be reserved.
    pub fn new(
        layout: DcBrickLayout,
        geometry: DualContouringGeometry,
    ) -> Result<Self, DcIncrementalError> {
        let mut blocks = reserve(layout.brick_count())?;
        blocks.resize_with(layout.brick_count(), || None);
        Ok(Self {
            layout,
            geometry,
            blocks,
            revision: 0,
        })
    }

    /// Builds every brick of a grid through the incremental path.
    ///
    /// Equivalent to `DualContouringMesh::build` once assembled, and admitted
    /// against the same four limits with the full brick set as the closure.
    ///
    /// # Errors
    ///
    /// Returns [`DcIncrementalError::GridMismatch`] when the grid's cell domain is
    /// not the layout's, and any extraction or admission error.
    pub fn build(
        grid: &SdfGrid,
        layout: DcBrickLayout,
        geometry: DualContouringGeometry,
        limits: DcIncrementalLimits,
    ) -> Result<Self, DcIncrementalError> {
        let mut store = Self::new(layout, geometry)?;
        let all = layout.all_bricks()?;
        let plan = layout.plan(&all)?;
        store.publish(grid, plan, limits)?;
        Ok(store)
    }

    /// The frozen brick partition.
    pub const fn layout(&self) -> DcBrickLayout {
        self.layout
    }

    /// The frozen grid embedding.
    pub const fn geometry(&self) -> DualContouringGeometry {
        self.geometry
    }

    /// Grid revision of the last publication.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether every brick has a block.
    pub fn is_complete(&self) -> bool {
        self.blocks.iter().all(Option::is_some)
    }

    /// One brick's block, or `None` when it is not extracted yet.
    pub fn block(&self, brick: DcBrickId) -> Option<&DcBrickBlock> {
        let index = self.layout.brick_index(brick)?;
        self.blocks.get(index)?.as_ref()
    }

    /// Every extracted block, in canonical brick order.
    pub fn blocks(&self) -> impl Iterator<Item = &DcBrickBlock> {
        self.blocks.iter().filter_map(Option::as_ref)
    }

    /// Re-extracts a dirty brick report's closure and publishes it atomically.
    ///
    /// On success the returned output names the replaced bricks and the retained
    /// remainder. On any error — including every budget rejection — no block and no
    /// revision changes, so a failed refresh never leaves half a publication behind.
    ///
    /// # Errors
    ///
    /// Returns [`DcIncrementalError::GridMismatch`] for a foreign grid, the plan
    /// errors of [`DcBrickLayout::plan`], [`DcIncrementalError::BrickLimit`],
    /// [`DcIncrementalError::SampleLimit`], [`DcIncrementalError::WorkLimit`] or
    /// [`DcIncrementalError::ByteLimit`] for budgets, and
    /// [`DcIncrementalError::Surface`] when the cell solver rejects a cell.
    pub fn refresh(
        &mut self,
        grid: &SdfGrid,
        dirty: &[DcBrickId],
        limits: DcIncrementalLimits,
    ) -> Result<DcIncrementalOutput, DcIncrementalError> {
        let plan = self.layout.plan(dirty)?;
        self.publish(grid, plan, limits)
    }

    /// Re-extracts the closure of an SDF change log.
    ///
    /// `changes` are half-open changed *sample* boxes, exactly what
    /// `SdfGrid::resample` returns, so a streaming loop can forward its change
    /// report without translating coordinates.
    ///
    /// # Errors
    ///
    /// As [`Self::refresh`], plus [`DcIncrementalError::SampleRegionOutOfBounds`].
    pub fn refresh_from_samples(
        &mut self,
        grid: &SdfGrid,
        changes: &[VolumeRegion],
        limits: DcIncrementalLimits,
    ) -> Result<DcIncrementalOutput, DcIncrementalError> {
        let plan = self.layout.plan_from_samples(changes)?;
        self.publish(grid, plan, limits)
    }

    /// Stitches every block into one indexed surface.
    ///
    /// The result is bit-identical to `DualContouringMesh::build` on the same grid,
    /// positions and normals compared as `f32::to_bits`, and it carries the owning
    /// brick of every triangle.
    ///
    /// # Errors
    ///
    /// Returns [`DcIncrementalError::MissingBlock`] when a brick was never
    /// extracted, [`DcIncrementalError::CorruptQuad`] when a quad resolves outside
    /// the cell domain, [`DcIncrementalError::SizeOverflow`] when the vertex ids do
    /// not fit `u32`, and [`DcIncrementalError::Surface`] with
    /// `DualContouringError::PrecisionLoss` for a collapsed or misoriented
    /// triangle, mirroring the full extraction's final validation.
    pub fn assemble(&self) -> Result<DcBrickAssembly, DcIncrementalError> {
        let count = self.layout.brick_count();
        let mut total = 0usize;
        for index in 0..count {
            let Some(brick) = self.layout.from_index(index) else {
                return Err(DcIncrementalError::SizeOverflow);
            };
            let Some(block) = self.blocks.get(index).and_then(Option::as_ref) else {
                return Err(DcIncrementalError::MissingBlock(brick));
            };
            total = total
                .checked_add(block.vertex_count())
                .ok_or(DcIncrementalError::SizeOverflow)?;
        }
        // Vertices are emitted in global `(z, y, x)` cell order, exactly like the
        // full extraction. Concatenating blocks would interleave wrongly: a block
        // covers four cell layers of `z`, so its vertices must be merged with the
        // blocks above and below it instead of appended as one run.
        let mut entries = reserve(total)?;
        for block in self.blocks.iter().flatten() {
            for ((cell, position), normal) in block
                .vertex_cells()
                .iter()
                .zip(block.positions())
                .zip(block.normals())
            {
                entries.push((*cell, *position, *normal));
            }
        }
        entries.sort_unstable_by_key(|(cell, _, _)| (cell[2], cell[1], cell[0]));
        let mut cells = reserve(total)?;
        let mut positions = reserve(total)?;
        let mut normals = reserve(total)?;
        for (cell, position, normal) in entries {
            cells.push(cell);
            positions.push(position);
            normals.push(normal);
        }
        let quads = self.blocks.iter().flatten().map(|b| b.quads().len()).sum();
        let mut ordered = reserve(quads)?;
        for (index, block) in self.blocks.iter().enumerate() {
            let Some(block) = block else {
                continue;
            };
            for quad in block.quads() {
                ordered.push((index, *quad));
            }
        }
        // Canonical triangle order: axis-major, then z, then y, then x, which is the
        // full extraction's primal-edge traversal. Edge keys are unique, and the
        // owning brick index is a deterministic tie-break.
        ordered.sort_unstable_by(|(left_index, left), (right_index, right)| {
            edge_key(*left)
                .cmp(&edge_key(*right))
                .then(left_index.cmp(right_index))
        });
        let mut indices = reserve(quads.saturating_mul(6))?;
        let mut triangle_bricks = reserve(quads.saturating_mul(2))?;
        for (index, quad) in ordered {
            let Some(brick) = self.layout.from_index(index) else {
                return Err(DcIncrementalError::SizeOverflow);
            };
            let mut ids = [0u32; 4];
            for (slot, cell) in ids
                .iter_mut()
                .zip(edge_incident_cells(quad.axis as usize, quad.edge))
            {
                let found = cells
                    .binary_search_by(|probe| {
                        (probe[2], probe[1], probe[0]).cmp(&(cell[2], cell[1], cell[0]))
                    })
                    .map_err(|_| DcIncrementalError::CorruptQuad)?;
                *slot = u32::try_from(found).map_err(|_| DcIncrementalError::SizeOverflow)?;
            }
            let [x, y, z] = quad.edge;
            let parity = (x ^ y ^ z ^ u32::from(quad.axis)) & 1;
            let ordered = if quad.flipped {
                [ids[0], ids[3], ids[2], ids[1]]
            } else {
                ids
            };
            if parity == 0 {
                indices.extend_from_slice(&[
                    ordered[0], ordered[1], ordered[2], ordered[0], ordered[2], ordered[3],
                ]);
            } else {
                indices.extend_from_slice(&[
                    ordered[0], ordered[1], ordered[3], ordered[1], ordered[2], ordered[3],
                ]);
            }
            triangle_bricks.push(brick);
            triangle_bricks.push(brick);
        }
        if triangle_bricks.len() != indices.len() / 3 {
            return Err(DcIncrementalError::CorruptQuad);
        }
        let vertex_count =
            u32::try_from(positions.len()).map_err(|_| DcIncrementalError::SizeOverflow)?;
        if indices.iter().any(|index| *index >= vertex_count) {
            return Err(DcIncrementalError::CorruptQuad);
        }
        validate_triangles(&positions, &normals, &indices)?;
        Ok(DcBrickAssembly {
            positions,
            normals,
            indices,
            triangle_bricks,
            revision: self.revision,
        })
    }

    /// Order-independent digest of the published blocks.
    ///
    /// FNV-1a over every block's coordinates, cells, vertex cells and vertex bit
    /// patterns in canonical order. Two stores with the same fingerprint hold the
    /// same geometry; it is a publication/cache hint, not a content address.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = mix(hash, self.revision.to_le_bytes());
        for (index, block) in self.blocks.iter().enumerate() {
            let Some(block) = block else {
                hash = mix(hash, [0u8]);
                continue;
            };
            hash = mix(hash, [1u8]);
            hash = mix(hash, (index as u64).to_le_bytes());
            for cell in block.vertex_cells() {
                for axis in cell {
                    hash = mix(hash, axis.to_le_bytes());
                }
            }
            for position in block.positions() {
                for axis in position {
                    hash = mix(hash, axis.to_bits().to_le_bytes());
                }
            }
            for normal in block.normals() {
                for axis in normal {
                    hash = mix(hash, axis.to_bits().to_le_bytes());
                }
            }
            for quad in block.quads() {
                for axis in quad.edge() {
                    hash = mix(hash, axis.to_le_bytes());
                }
                hash = mix(hash, [quad.axis(), u8::from(quad.flipped())]);
            }
        }
        hash
    }

    fn publish(
        &mut self,
        grid: &SdfGrid,
        plan: DcReextractPlan,
        limits: DcIncrementalLimits,
    ) -> Result<DcIncrementalOutput, DcIncrementalError> {
        let dimensions = grid.spec().dimensions();
        if dimensions.map(|dim| dim.saturating_sub(1)) != self.layout.cell_dims() {
            return Err(DcIncrementalError::GridMismatch);
        }
        let reextract = plan.reextract();
        if reextract.len() > limits.max_bricks {
            return Err(DcIncrementalError::BrickLimit);
        }
        // Pass one: layout arithmetic, so the sample budget is admitted before any
        // sample is read.
        let mut stats = DcIncrementalStats {
            bricks: reextract.len(),
            ..DcIncrementalStats::default()
        };
        for brick in reextract {
            let Some(cells) = self.layout.cells_of(*brick) else {
                return Err(DcIncrementalError::BrickOutOfBounds);
            };
            let Some(window) = self.layout.sample_window(*brick) else {
                return Err(DcIncrementalError::BrickOutOfBounds);
            };
            stats.cells = stats
                .cells
                .checked_add(extent_cells(cells.min(), cells.end())?)
                .ok_or(DcIncrementalError::SizeOverflow)?;
            stats.samples = stats
                .samples
                .checked_add(extent_cells(window.min(), window.end())?)
                .ok_or(DcIncrementalError::SizeOverflow)?;
        }
        if stats.samples > limits.max_samples {
            return Err(DcIncrementalError::SampleLimit);
        }
        // Pass two: count cells and owned quads without allocating output, so the
        // work and byte budgets are admitted before the solver runs.
        let mut active = 0usize;
        let mut quads = 0usize;
        for brick in reextract {
            let cost = self.count_brick(grid, *brick)?;
            active = active
                .checked_add(cost.vertices)
                .ok_or(DcIncrementalError::SizeOverflow)?;
            quads = quads
                .checked_add(cost.quads)
                .ok_or(DcIncrementalError::SizeOverflow)?;
        }
        stats.vertices = active;
        stats.triangles = quads.saturating_mul(2);
        stats.work_units = stats
            .cells
            .checked_mul(3)
            .and_then(|work| {
                stats
                    .samples
                    .checked_mul(6)
                    .and_then(|s| work.checked_add(s))
            })
            .and_then(|work| work.checked_add(stats.triangles))
            .ok_or(DcIncrementalError::SizeOverflow)?;
        if stats.work_units > limits.max_work_units {
            return Err(DcIncrementalError::WorkLimit);
        }
        stats.peak_bytes = stats
            .cells
            .checked_mul(4)
            .and_then(|bytes| {
                active
                    .checked_mul(12 + 24 + 24)
                    .and_then(|v| bytes.checked_add(v))
            })
            .and_then(|bytes| quads.checked_mul(16).and_then(|q| bytes.checked_add(q)))
            .and_then(|bytes| {
                stats
                    .triangles
                    .checked_mul(12)
                    .and_then(|t| bytes.checked_add(t))
            })
            .and_then(|bytes| {
                reextract
                    .len()
                    .checked_mul(4)
                    .and_then(|r| bytes.checked_add(r))
            })
            .ok_or(DcIncrementalError::SizeOverflow)?;
        if stats.peak_bytes > limits.max_bytes {
            return Err(DcIncrementalError::ByteLimit);
        }
        // Pass three: solve. Nothing here touches the published blocks, so a
        // failure still publishes nothing.
        let mut staged = reserve(reextract.len())?;
        for brick in reextract {
            staged.push(self.build_block(grid, *brick)?);
        }
        for block in staged {
            let Some(index) = self.layout.brick_index(block.id) else {
                return Err(DcIncrementalError::BrickOutOfBounds);
            };
            let Some(slot) = self.blocks.get_mut(index) else {
                return Err(DcIncrementalError::BrickOutOfBounds);
            };
            *slot = Some(block);
        }
        self.revision = grid.revision();
        Ok(DcIncrementalOutput {
            plan,
            stats,
            revision: self.revision,
        })
    }

    fn count_brick(
        &self,
        grid: &SdfGrid,
        brick: DcBrickId,
    ) -> Result<BrickCost, DcIncrementalError> {
        let Some(cells) = self.layout.cells_of(brick) else {
            return Err(DcIncrementalError::BrickOutOfBounds);
        };
        let min = cells.min();
        let end = cells.end();
        let mut cost = BrickCost::default();
        for z in min[2]..end[2] {
            for y in min[1]..end[1] {
                for x in min[0]..end[0] {
                    let cell = [x, y, z];
                    let samples = cell_corner_samples(grid, cell)?;
                    validate_cell_samples(&samples)?;
                    if is_active(&samples) {
                        cost.vertices += 1;
                    }
                    for axis in 0..3 {
                        if self.quad_at(grid, axis, cell)?.is_some() {
                            cost.quads += 1;
                        }
                    }
                }
            }
        }
        Ok(cost)
    }

    fn build_block(
        &self,
        grid: &SdfGrid,
        brick: DcBrickId,
    ) -> Result<DcBrickBlock, DcIncrementalError> {
        let Some(cells) = self.layout.cells_of(brick) else {
            return Err(DcIncrementalError::BrickOutOfBounds);
        };
        let min = cells.min();
        let end = cells.end();
        let mut vertex_cells = Vec::new();
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        for z in min[2]..end[2] {
            for y in min[1]..end[1] {
                for x in min[0]..end[0] {
                    let cell = [x, y, z];
                    let samples = cell_corner_samples(grid, cell)?;
                    validate_cell_samples(&samples)?;
                    if !is_active(&samples) {
                        continue;
                    }
                    let (position, normal) = solve_cell_vertex(cell, samples, self.geometry)?;
                    vertex_cells
                        .try_reserve(1)
                        .map_err(|_| DcIncrementalError::AllocationFailed)?;
                    vertex_cells.push(cell);
                    positions.push(position);
                    normals.push(normal);
                }
            }
        }
        let mut quads = Vec::new();
        for axis in 0..3 {
            for z in min[2]..end[2] {
                for y in min[1]..end[1] {
                    for x in min[0]..end[0] {
                        if let Some(quad) = self.quad_at(grid, axis, [x, y, z])? {
                            quads
                                .try_reserve(1)
                                .map_err(|_| DcIncrementalError::AllocationFailed)?;
                            quads.push(quad);
                        }
                    }
                }
            }
        }
        Ok(DcBrickBlock {
            id: brick,
            cells,
            vertex_cells,
            positions,
            normals,
            quads,
        })
    }

    /// The quad owned by `cell` along `axis`, if its primal edge crosses.
    ///
    /// Ownership is the *minimum* incident cell of the quad, which is why this
    /// walks cells rather than edges: `cell` maps to the edge sample
    /// `cell + (1, 1, 1) - e_axis`, and the four incident cells then span
    /// `[cell, cell + 1]` on the two perpendicular axes. Edges whose quad would
    /// leave the cell domain own no quad, matching the full extraction's
    /// `incident_cells_in_region` filter.
    fn quad_at(
        &self,
        grid: &SdfGrid,
        axis: usize,
        cell: [u32; 3],
    ) -> Result<Option<DcBrickQuad>, DcIncrementalError> {
        let mut edge = cell;
        for perpendicular in 0..3 {
            if perpendicular == axis {
                continue;
            }
            edge[perpendicular] = cell[perpendicular].saturating_add(1);
            if edge[perpendicular] >= self.layout.cell_dims[perpendicular] {
                return Ok(None);
            }
        }
        let mut next = edge;
        next[axis] = edge[axis].saturating_add(1);
        if next[axis] >= self.layout.cell_dims[axis] {
            return Ok(None);
        }
        let lower = grid
            .sample_q16(edge)
            .map_err(|_| DcIncrementalError::Surface(DualContouringError::RegionOutOfBounds))?;
        let upper = grid
            .sample_q16(next)
            .map_err(|_| DcIncrementalError::Surface(DualContouringError::RegionOutOfBounds))?;
        if (lower < 0) == (upper < 0) {
            return Ok(None);
        }
        Ok(Some(DcBrickQuad {
            edge,
            axis: axis as u8,
            flipped: lower >= 0,
        }))
    }
}

/// The published surface assembled from a complete [`DcBrickStore`].
///
/// Vertex order, triangle order and the triangle-to-brick attribution all match the
/// full extraction, so this is a drop-in replacement for
/// `DualContouringMesh::positions`/`normals`/`indices` that also tells a publisher
/// which brick each triangle came from.
#[derive(Clone, Debug, PartialEq)]
pub struct DcBrickAssembly {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    triangle_bricks: Vec<DcBrickId>,
    revision: u64,
}

impl DcBrickAssembly {
    /// Origin-relative positions in metres, bit-identical to a full extraction.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Unit normals, one per position.
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Triangle indices, bit-identical to a full extraction.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Owning brick of each triangle, two entries per quad in triangle order.
    pub fn triangle_bricks(&self) -> &[DcBrickId] {
        &self.triangle_bricks
    }

    /// Vertex count.
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Triangle count.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Grid revision the blocks were solved against.
    pub const fn revision(&self) -> u64 {
        self.revision
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BrickCost {
    vertices: usize,
    quads: usize,
}

fn reserve<T>(n: usize) -> Result<Vec<T>, DcIncrementalError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| DcIncrementalError::AllocationFailed)?;
    Ok(values)
}

fn product(dims: [u32; 3]) -> Result<usize, DcIncrementalError> {
    (dims[0] as usize)
        .checked_mul(dims[1] as usize)
        .and_then(|n| n.checked_mul(dims[2] as usize))
        .ok_or(DcIncrementalError::SizeOverflow)
}

fn extent_cells(min: [u32; 3], end: [u32; 3]) -> Result<usize, DcIncrementalError> {
    product([end[0] - min[0], end[1] - min[1], end[2] - min[2]])
}

fn is_active(samples: &[i32; 8]) -> bool {
    !samples.iter().all(|sample| *sample < 0) && !samples.iter().all(|sample| *sample >= 0)
}

fn edge_key(quad: DcBrickQuad) -> (u8, u32, u32, u32) {
    let [x, y, z] = quad.edge();
    (quad.axis(), z, y, x)
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn mix(mut hash: u64, bytes: impl AsRef<[u8]>) -> u64 {
    for byte in bytes.as_ref() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Mirrors the full extraction's final validation so a published assembly rejects
/// the same collapsed or misoriented triangles it would.
fn validate_triangles(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> Result<(), DcIncrementalError> {
    for triangle in indices.chunks_exact(3) {
        let mut points = [[0f64; 3]; 3];
        let mut average = [0f64; 3];
        for (corner, index) in triangle.iter().enumerate() {
            let Some(position) = positions.get(*index as usize) else {
                return Err(DcIncrementalError::CorruptQuad);
            };
            let Some(normal) = normals.get(*index as usize) else {
                return Err(DcIncrementalError::CorruptQuad);
            };
            points[corner] = position.map(f64::from);
            for axis in 0..3 {
                average[axis] += f64::from(normal[axis]) / 3.0;
            }
        }
        let normal = cross(sub(points[1], points[0]), sub(points[2], points[0]));
        if dot(normal, normal) <= 1.0e-24 || dot(normal, average) <= 0.0 {
            return Err(DcIncrementalError::Surface(
                DualContouringError::PrecisionLoss,
            ));
        }
    }
    Ok(())
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    core::array::from_fn(|axis| a[axis] - b[axis])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
