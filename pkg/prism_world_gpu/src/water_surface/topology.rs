//! Lattice topology of the water surface: corner welding, strips and the plan.
//!
//! ## The rule that removes cracks
//!
//! The surface is a height field over the wet cells of the lattice. Each wet
//! cell emits one quad, and a quad's corners are **lattice corners**, not cell
//! centres. The height of a lattice corner is
//!
//! ```text
//! corner_level(X, Z) = max over the four cells touching (X, Z) of
//!                      (wet ? level_mm(cell) : -infinity)
//! ```
//!
//! which depends on the corner's coordinates alone. Two cells that share an edge
//! name that edge's two corners with the same lattice pair, so both compute the
//! same two heights from the same neighbourhood and the mesh welds them into one
//! vertex: the shared edge is traversed once, by one index pair. There is no
//! tolerance, no epsilon and no snapping pass, so the seam error is exactly zero
//! by construction rather than bounded.
//!
//! Taking the maximum is what keeps the surface continuous when a deep channel
//! meets a shallow pond: the shallow side's corner is lifted to the deep level,
//! which is the only choice that does not tear the sheet. The cost is a visible
//! step inside a cell whose neighbours differ; `docs/water_surface_geometry_zh.md`
//! records that as the known limitation of a lattice height field.
//!
//! ## Why the plan allocates nothing
//!
//! [`plan`] walks the input and counts with checked integer arithmetic only; it
//! never builds a set, a map or a vector. The budget is therefore enforced before
//! the first allocation of [`build`], and the counts it uses are upper bounds
//! (a repeated cell is counted once per occurrence), so a plan that fits cannot
//! grow into a build that does not.

use std::collections::{BTreeMap, BTreeSet};

use crate::water_surface::math::{
    cell_surface, corner_lattice, corner_mm, WaterCellCoord, WaterCellSurface, WaterSurfaceProfile,
    WATER_SURFACE_CORNER_COUNT, WATER_SURFACE_INDICES_PER_CELL, WATER_SURFACE_QUAD_INDICES,
    WATER_SURFACE_VERTEX_FLAGS, WATER_SURFACE_VERTICES_PER_CELL, WATER_SURFACE_WORK_PER_CELL,
    WATER_SURFACE_WORK_PER_SAMPLE, WATER_SURFACE_WORK_PER_TRIANGLE,
};
use crate::water_surface::record::{
    WaterSurfaceCellRecord, WaterSurfaceStrip, WaterSurfaceVertex, WATER_SURFACE_CELL_FLAG_CHANNEL,
    WATER_SURFACE_CELL_FLAG_POND, WATER_SURFACE_CELL_RECORD_BYTES, WATER_SURFACE_STRIP_KIND_POND,
    WATER_SURFACE_STRIP_KIND_REACH, WATER_SURFACE_STRIP_NO_REACH, WATER_SURFACE_VERTEX_BYTES,
};
use crate::water_surface::{WaterSurfaceBudget, WaterSurfaceError, WaterSurfaceInput};

/// One lattice corner, as the pair of lattice indices that meet there.
pub type WaterCornerKey = [i32; 2];

/// The work and storage a build would consume, counted without allocating.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WaterSurfacePlan {
    /// Reaches the input declares.
    pub reaches: u64,
    /// Covered cells: reach cells plus pond cells, counted per occurrence.
    pub cells: u64,
    /// Vertices, as the conservative upper bound `4 * cells`.
    pub vertices: u64,
    /// Indices, `6 * cells`.
    pub indices: u64,
    /// Hydrology samples the build reads.
    pub samples: u64,
    /// Device bytes: cell records, vertices and indices.
    pub bytes: u64,
    /// Integer work units.
    pub work: u64,
}

/// Counts the work and storage a build of `input` would consume.
///
/// The walk touches no allocator, so a caller can reject an oversized input
/// before anything is reserved.
///
/// # Errors
///
/// [`WaterSurfaceError::ArithmeticOverflow`] when a count leaves `u64`;
/// unreachable for an input small enough to be indexed.
pub fn plan(input: &dyn WaterSurfaceInput) -> Result<WaterSurfacePlan, WaterSurfaceError> {
    let mut cells = 0_u64;
    for reach in input.reaches() {
        let count = u64::try_from(reach.cells.len()).map_err(|_| overflow("plan.cells"))?;
        cells = cells
            .checked_add(count)
            .ok_or_else(|| overflow("plan.cells"))?;
    }
    let ponds = u64::try_from(input.ponds().len()).map_err(|_| overflow("plan.ponds"))?;
    cells = cells
        .checked_add(ponds)
        .ok_or_else(|| overflow("plan.cells"))?;
    let reaches = u64::try_from(input.reaches().len()).map_err(|_| overflow("plan.reaches"))?;
    let vertices = cells
        .checked_mul(u64::from(WATER_SURFACE_VERTICES_PER_CELL))
        .ok_or_else(|| overflow("plan.vertices"))?;
    let indices = cells
        .checked_mul(u64::from(WATER_SURFACE_INDICES_PER_CELL))
        .ok_or_else(|| overflow("plan.indices"))?;
    let record_bytes = cells
        .checked_mul(WATER_SURFACE_CELL_RECORD_BYTES as u64)
        .ok_or_else(|| overflow("plan.bytes"))?;
    let vertex_bytes = vertices
        .checked_mul(WATER_SURFACE_VERTEX_BYTES as u64)
        .ok_or_else(|| overflow("plan.bytes"))?;
    let index_bytes = indices
        .checked_mul(4)
        .ok_or_else(|| overflow("plan.bytes"))?;
    let bytes = record_bytes
        .checked_add(vertex_bytes)
        .and_then(|total| total.checked_add(index_bytes))
        .ok_or_else(|| overflow("plan.bytes"))?;
    let sample_work = cells
        .checked_mul(WATER_SURFACE_WORK_PER_SAMPLE)
        .ok_or_else(|| overflow("plan.work"))?;
    let cell_work = cells
        .checked_mul(WATER_SURFACE_WORK_PER_CELL)
        .ok_or_else(|| overflow("plan.work"))?;
    let triangles = cells.checked_mul(2).ok_or_else(|| overflow("plan.work"))?;
    let triangle_work = triangles
        .checked_mul(WATER_SURFACE_WORK_PER_TRIANGLE)
        .ok_or_else(|| overflow("plan.work"))?;
    let work = sample_work
        .checked_add(cell_work)
        .and_then(|total| total.checked_add(triangle_work))
        .ok_or_else(|| overflow("plan.work"))?;
    Ok(WaterSurfacePlan {
        reaches,
        cells,
        vertices,
        indices,
        samples: cells,
        bytes,
        work,
    })
}

/// Counts the plan and admits it against the budget, in that order.
///
/// This is the gate a caller runs before it allocates anything of its own.
///
/// # Errors
///
/// Any [`WaterSurfaceError`] the plan or the budget reports comes back before the
/// first allocation, so a refused build leaves the caller's mesh untouched.
pub fn plan_and_admit(
    input: &dyn WaterSurfaceInput,
    budget: &WaterSurfaceBudget,
) -> Result<WaterSurfacePlan, WaterSurfaceError> {
    let plan = plan(input)?;
    budget.admit(&plan)?;
    Ok(plan)
}

/// The wet-cell surface of one cell, computed once per cell.
#[derive(Clone, Copy, Debug)]
struct CellWork {
    coord: WaterCellCoord,
    surface: WaterCellSurface,
    corners: [i32; 4],
    flags: u32,
    sample_water: u32,
    sample_capacity: u32,
    sample_elevation: i32,
    accumulation: u32,
}

/// Returns the surface level of one lattice cell, in millimetres.
///
/// # Errors
///
/// [`WaterSurfaceError::MissingSample`] when the cell has no hydrology state and
/// any [`WaterSurfaceError`] of [`cell_surface`].
pub fn cell_level_mm(
    input: &dyn WaterSurfaceInput,
    profile: &WaterSurfaceProfile,
    coord: WaterCellCoord,
) -> Result<i32, WaterSurfaceError> {
    let sample = input
        .sample(coord)
        .ok_or(WaterSurfaceError::MissingSample { coord })?;
    Ok(cell_surface(profile, sample)?.level_mm)
}

/// Returns the welded level of one lattice corner, in millimetres.
///
/// The value is the maximum level over the four cells that touch the corner and
/// hold water, and the cell's own level when none of them is wet. It depends on
/// the corner's lattice pair and the hydrology state alone, which is what makes
/// two cells sharing the corner agree bit for bit.
///
/// # Errors
///
/// [`WaterSurfaceError::CornerOutOfRange`] for `corner >= 4`,
/// [`WaterSurfaceError::MissingSample`] when the owning cell has no state, and any
/// [`WaterSurfaceError`] of [`cell_surface`] for a neighbour outside the domain.
pub fn corner_level_mm(
    input: &dyn WaterSurfaceInput,
    profile: &WaterSurfaceProfile,
    coord: WaterCellCoord,
    corner: u8,
) -> Result<i32, WaterSurfaceError> {
    let key = corner_lattice(coord, corner)?;
    let own = cell_level_mm(input, profile, coord)?;
    let mut level = i32::MIN;
    for (dx, dz) in [(-1, -1), (0, -1), (-1, 0), (0, 0)] {
        let neighbour = WaterCellCoord::new(key[0].wrapping_add(dx), key[1].wrapping_add(dz));
        // Only wet cells raise the corner; a dry neighbour keeps its own sample.
        let wet = input.sample(neighbour).filter(|sample| sample.is_wet());
        if let Some(sample) = wet {
            let candidate = cell_surface(profile, sample)?.level_mm;
            if candidate > level {
                level = candidate;
            }
        }
    }
    Ok(if level == i32::MIN { own } else { level })
}

/// Returns the welded level of all four corners of one cell, in corner order.
///
/// # Errors
///
/// Any error [`corner_level_mm`] reports.
pub fn corner_levels_mm(
    input: &dyn WaterSurfaceInput,
    profile: &WaterSurfaceProfile,
    coord: WaterCellCoord,
) -> Result<[i32; 4], WaterSurfaceError> {
    let mut corners = [0_i32; WATER_SURFACE_CORNER_COUNT as usize];
    for (corner, slot) in corners.iter_mut().enumerate() {
        *slot = corner_level_mm(input, profile, coord, corner as u8)?;
    }
    Ok(corners)
}

/// A welded, drawable surface: shared vertices, indices and the device records.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WaterSurfaceMesh {
    vertices: Vec<WaterSurfaceVertex>,
    indices: Vec<u32>,
    strips: Vec<WaterSurfaceStrip>,
    records: Vec<WaterSurfaceCellRecord>,
    corner_index: BTreeMap<WaterCornerKey, u32>,
    plan: WaterSurfacePlan,
}

impl WaterSurfaceMesh {
    /// Builds the surface of `input`, refusing before the first allocation when
    /// the budget does not admit it.
    ///
    /// # Errors
    ///
    /// [`WaterSurfaceError`] for an empty, non-contiguous or duplicated reach, a
    /// pond cell that is also a reach cell, a cell without hydrology state, a
    /// sample outside the conversion domain, an overflow, or a budget the plan
    /// exceeds. Every one of those is reported before `self` is written.
    pub fn build(
        input: &dyn WaterSurfaceInput,
        profile: &WaterSurfaceProfile,
        budget: &WaterSurfaceBudget,
    ) -> Result<Self, WaterSurfaceError> {
        profile.validate()?;
        let plan = plan_and_admit(input, budget)?;
        let mut covered = BTreeSet::new();
        let mut work = Vec::new();
        for (index, reach) in input.reaches().iter().enumerate() {
            if reach.cells.is_empty() {
                return Err(WaterSurfaceError::ReachEmpty {
                    reach: index as u32,
                });
            }
            for (position, window) in reach.cells.windows(2).enumerate() {
                if !window[0].is_axis_neighbour(window[1]) {
                    return Err(WaterSurfaceError::ReachNotContiguous {
                        reach: index as u32,
                        position: position as u32,
                        from: window[0],
                        to: window[1],
                    });
                }
            }
            for cell in &reach.cells {
                if !covered.insert(*cell) {
                    return Err(WaterSurfaceError::DuplicateCell { coord: *cell });
                }
                work.push((*cell, WATER_SURFACE_CELL_FLAG_CHANNEL));
            }
        }
        for cell in input.ponds() {
            if !covered.insert(*cell) {
                return Err(WaterSurfaceError::DuplicateCell { coord: *cell });
            }
            work.push((*cell, WATER_SURFACE_CELL_FLAG_POND));
        }
        let mut cells = Vec::with_capacity(work.len());
        for (coord, flags) in work {
            let sample = input
                .sample(coord)
                .ok_or(WaterSurfaceError::MissingSample { coord })?;
            let surface = cell_surface(profile, sample)?;
            let corners = corner_levels_mm(input, profile, coord)?;
            let accumulation = u32::try_from(sample.accumulation.min(u64::from(u32::MAX)))
                .map_err(|_| overflow("accumulation"))?;
            cells.push(CellWork {
                coord,
                surface,
                corners,
                flags,
                sample_water: sample.total_water(),
                sample_capacity: sample.capacity,
                sample_elevation: sample.elevation,
                accumulation,
            });
        }

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut strips = Vec::new();
        let mut corner_index: BTreeMap<WaterCornerKey, u32> = BTreeMap::new();
        let mut cursor = 0_usize;
        for (reach, source) in input.reaches().iter().enumerate() {
            let first_index = u32::try_from(indices.len()).map_err(|_| overflow("indices"))?;
            for _ in &source.cells {
                emit_cell(
                    profile,
                    cells.get(cursor).ok_or(WaterSurfaceError::PlanMismatch)?,
                    &mut vertices,
                    &mut indices,
                    &mut corner_index,
                )?;
                cursor += 1;
            }
            let count = u32::try_from(indices.len()).map_err(|_| overflow("indices"))?;
            strips.push(WaterSurfaceStrip::new(
                first_index,
                count.saturating_sub(first_index),
                u32::try_from(reach).map_err(|_| overflow("strips"))?,
                WATER_SURFACE_STRIP_KIND_REACH,
            ));
        }
        if !input.ponds().is_empty() {
            let first_index = u32::try_from(indices.len()).map_err(|_| overflow("indices"))?;
            for _ in input.ponds() {
                let cell = cells.get(cursor).ok_or(WaterSurfaceError::PlanMismatch)?;
                emit_cell(
                    profile,
                    cell,
                    &mut vertices,
                    &mut indices,
                    &mut corner_index,
                )?;
                cursor += 1;
            }
            let count = u32::try_from(indices.len()).map_err(|_| overflow("indices"))?;
            strips.push(WaterSurfaceStrip::new(
                first_index,
                count.saturating_sub(first_index),
                WATER_SURFACE_STRIP_NO_REACH,
                WATER_SURFACE_STRIP_KIND_POND,
            ));
        }
        if cursor != cells.len() {
            return Err(WaterSurfaceError::PlanMismatch);
        }
        if vertices.len() as u64 > plan.vertices || indices.len() as u64 > plan.indices {
            return Err(WaterSurfaceError::PlanMismatch);
        }
        let records = cells
            .iter()
            .map(|cell| WaterSurfaceCellRecord {
                x: cell.coord.x,
                z: cell.coord.z,
                level_mm: cell.surface.level_mm,
                depth_mm: cell.surface.depth_mm,
                corner_0_mm: cell.corners[0],
                corner_1_mm: cell.corners[1],
                corner_2_mm: cell.corners[2],
                corner_3_mm: cell.corners[3],
                flags: cell.flags,
                accumulation: cell.accumulation,
                water: cell.sample_water,
                capacity: cell.sample_capacity,
                elevation: cell.sample_elevation,
                half_width_mm: cell.surface.half_width_mm,
                reserved_1: 0,
            })
            .collect();
        Ok(Self {
            vertices,
            indices,
            strips,
            records,
            corner_index,
            plan,
        })
    }

    /// The welded vertex buffer, one vertex per wet lattice corner.
    #[must_use]
    pub fn vertices(&self) -> &[WaterSurfaceVertex] {
        &self.vertices
    }

    /// The index buffer, `6` per cell, counter-clockwise seen from above.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// One strip per reach plus at most one pond strip.
    #[must_use]
    pub fn strips(&self) -> &[WaterSurfaceStrip] {
        &self.strips
    }

    /// The device records, one per covered cell.
    #[must_use]
    pub fn records(&self) -> &[WaterSurfaceCellRecord] {
        &self.records
    }

    /// The plan this mesh was admitted against.
    #[must_use]
    pub const fn plan(&self) -> WaterSurfacePlan {
        self.plan
    }

    /// Triangles in the mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// The vertex a lattice corner welded to, if the corner is on the surface.
    ///
    /// This is the query a crack test uses: two cells that share an edge must
    /// resolve both of the edge's corners to the same index and the same bytes.
    #[must_use]
    pub fn vertex_at(&self, key: WaterCornerKey) -> Option<&WaterSurfaceVertex> {
        self.corner_index
            .get(&key)
            .and_then(|index| self.vertices.get(*index as usize))
    }

    /// The welded vertex index of a lattice corner.
    #[must_use]
    pub fn vertex_index_at(&self, key: WaterCornerKey) -> Option<u32> {
        self.corner_index.get(&key).copied()
    }

    /// Encodes every record as the 64-byte device form.
    #[must_use]
    pub fn records_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.records.len() * WATER_SURFACE_CELL_RECORD_BYTES);
        for record in &self.records {
            out.extend_from_slice(&record.to_bytes());
        }
        out
    }

    /// Encodes every vertex as the 16-byte device form.
    #[must_use]
    pub fn vertices_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.vertices.len() * WATER_SURFACE_VERTEX_BYTES);
        for vertex in &self.vertices {
            out.extend_from_slice(&vertex.to_bytes());
        }
        out
    }

    /// Encodes every index as four little-endian bytes.
    #[must_use]
    pub fn indices_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.indices.len() * 4);
        for index in &self.indices {
            out.extend_from_slice(&index.to_le_bytes());
        }
        out
    }
}

/// Appends one cell's quad, welding its corners into the shared vertex buffer.
fn emit_cell(
    profile: &WaterSurfaceProfile,
    cell: &CellWork,
    vertices: &mut Vec<WaterSurfaceVertex>,
    indices: &mut Vec<u32>,
    corner_index: &mut BTreeMap<WaterCornerKey, u32>,
) -> Result<(), WaterSurfaceError> {
    let mut local = [0_u32; WATER_SURFACE_CORNER_COUNT as usize];
    for corner in 0..WATER_SURFACE_CORNER_COUNT {
        let key = corner_lattice(cell.coord, corner)?;
        if let Some(existing) = corner_index.get(&key) {
            local[corner as usize] = *existing;
            continue;
        }
        let position = corner_mm(profile, cell.coord, corner)?;
        let index = u32::try_from(vertices.len()).map_err(|_| overflow("vertices"))?;
        vertices.push(WaterSurfaceVertex::new(
            position[0],
            cell.corners[corner as usize],
            position[1],
            WATER_SURFACE_VERTEX_FLAGS,
        ));
        corner_index.insert(key, index);
        local[corner as usize] = index;
    }
    for local_corner in WATER_SURFACE_QUAD_INDICES {
        indices.push(local[local_corner as usize]);
    }
    Ok(())
}

/// A `u64` overflow inside one of the plan's accumulators.
const fn overflow(operation: &'static str) -> WaterSurfaceError {
    WaterSurfaceError::ArithmeticOverflow { operation }
}
