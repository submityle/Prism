//! Deterministic 2:1 mixed-LOD seam stitching for dual-contoured blocks.
//!
//! [`DualContouringMesh`](crate::DualContouringMesh) extracts one block at one
//! resolution and deliberately leaves its region boundary open. When a block
//! face borders a neighbor whose cells are twice as large (or half as large),
//! the two extractions end on two *different* boundary loops and the shared
//! face carries an open crack. This module closes that crack on the CPU: it
//! consumes both boundary loops and emits the indexed triangle sheet that joins
//! them, using the same `[f32; 3]` position/normal and `u32` index ABI as
//! dual contouring, so the result can be appended to the same index stream.
//!
//! # Contract
//!
//! 1. The two sides differ by exactly one LOD level, so the refinement ratio is
//!    fixed at [`DC_TRANSITION_LOD_RATIO`] (2). Anything else is rejected by
//!    [`DcTransitionSeam::new`]; there is no 3:1 or 4:1 mode.
//! 2. Each side supplies its own boundary loop as a [`DcTransitionRail`]. The
//!    coarser rail has `s` segments; the finer rail must have exactly `2 * s`
//!    segments, and the finer rail carries exactly one vertex per coarse
//!    segment at the *exact integer midpoint* of that segment's face parameter.
//!    That is the "coarse edge is subdivided once" rule, expressed in integer
//!    lattice coordinates instead of floats, so it can be validated exactly.
//! 3. The sheet is a strip with one cross-section per coarse segment. Each
//!    cross-section is triangulated by a *fixed* fan (never by a float
//!    comparison or a sort), so equal inputs give byte-identical outputs.
//! 4. Winding and outward orientation are derived from the vertex normals, not
//!    from the order in which the caller lists its vertices: reversing a loop's
//!    traversal does not flip the emitted triangles.
//! 5. Every rejection happens before publication. Over-budget, misaligned,
//!    degenerate, or crack-inducing inputs return a [`DcTransitionError`] and
//!    publish no partial topology.
//!
//! # Scope
//!
//! Both rails are *inputs*. This module does not extract contour loops itself:
//! a dual-contoured boundary vertex is a function of the whole incident cell
//! (its QEF solution), which only the extracting block can produce. The
//! contract here is the stitching step, i.e. what a block emits once it knows
//! its own boundary loop and its finer neighbor's boundary loop.
//!
//! # Determinism and allocation
//!
//! There is no `HashMap` anywhere: validation uses two sorted `u64` key
//! vectors that live in a caller-owned [`DcTransitionScratch`]. The scratch is
//! reused across calls, so a steady-state rebuild allocates only the output
//! buffers. [`DcLodTransition::build`] is the convenience form that owns a
//! scratch internally.

use alloc::vec::Vec;

/// Fixed refinement ratio between the two sides of a stitched seam.
///
/// Only adjacent LOD levels are stitchable: [`DcTransitionSeam::new`] accepts
/// an LOD delta of exactly one, which makes the ratio 2 by construction.
pub const DC_TRANSITION_LOD_RATIO: u32 = 2;

/// Face-lattice parameter of a seam vertex, in fine-cell units.
///
/// The shared face is indexed by two integer axes; one fine cell is one unit.
/// Coarse cells are two units wide, so a coarse boundary vertex sits on an even
/// lattice step and the finer side's intermediate vertex sits on the exact
/// integer midpoint between two such steps. Because the correspondence is
/// integer, it is validated with `==` rather than with a float tolerance.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DcFaceParam {
    u: u32,
    v: u32,
}

impl DcFaceParam {
    /// Creates a face parameter from fine-cell lattice indices.
    pub const fn new(u: u32, v: u32) -> Self {
        Self { u, v }
    }

    /// First in-plane lattice axis, in fine cells.
    pub const fn u(self) -> u32 {
        self.u
    }

    /// Second in-plane lattice axis, in fine cells.
    pub const fn v(self) -> u32 {
        self.v
    }

    /// Exact integer midpoint, or `None` when a coordinate sum is odd.
    ///
    /// A coarse segment moves by two units on exactly one axis, so its sums are
    /// always even and the midpoint always exists. `None` therefore means the
    /// caller's coarse segment is not a 2:1 lattice step.
    pub const fn midpoint(self, other: Self) -> Option<Self> {
        let u = self.u as u64 + other.u as u64;
        let v = self.v as u64 + other.v as u64;
        if u & 1 != 0 || v & 1 != 0 {
            return None;
        }
        Some(Self {
            u: (u / 2) as u32,
            v: (v / 2) as u32,
        })
    }

    /// Axis-aligned step magnitude in fine-cell units, or `None` when the two
    /// parameters differ on both axes or not at all.
    pub const fn lattice_step(self, other: Self) -> Option<u32> {
        let du = self.u.abs_diff(other.u);
        let dv = self.v.abs_diff(other.v);
        if du == 0 && dv == 0 {
            None
        } else if du == 0 {
            Some(dv)
        } else if dv == 0 {
            Some(du)
        } else {
            None
        }
    }
}

/// One endpoint of a seam boundary loop.
///
/// The encodings match [`DualContouringMesh::positions`] and
/// [`DualContouringMesh::normals`]: local-origin-relative metres in `f32`, and a
/// unit normal that points toward increasing signed distance (out of the solid).
/// Normals are only required to be finite and non-zero; they need not be
/// pre-normalised, because the sheet's winding is decided by their *direction*.
///
/// [`DualContouringMesh::positions`]: crate::DualContouringMesh::positions
/// [`DualContouringMesh::normals`]: crate::DualContouringMesh::normals
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcTransitionRailVertex {
    /// Local-origin-relative position in metres.
    pub position: [f32; 3],
    /// Outward surface normal, pointing toward increasing signed distance.
    pub normal: [f32; 3],
    /// Face-lattice parameter in fine-cell units.
    pub face_uv: DcFaceParam,
}

/// One side's boundary loop on the shared face.
///
/// A rail is the ordered polyline where one block's extracted surface ends. It
/// is `closed` when the loop is a ring (the surface crosses the whole face) and
/// open when the contour enters and leaves through the patch border.
#[derive(Clone, Debug, PartialEq)]
pub struct DcTransitionRail {
    vertices: Vec<DcTransitionRailVertex>,
    closed: bool,
}

impl DcTransitionRail {
    /// Creates a rail from its ordered vertices.
    ///
    /// # Errors
    ///
    /// Returns [`DcTransitionError::InvalidRail`] when an open rail has fewer
    /// than two vertices or a closed rail has fewer than three. Geometry and
    /// budgets are validated by [`DcLodTransition::build`], which has the
    /// limits needed to judge them.
    pub fn new(
        vertices: Vec<DcTransitionRailVertex>,
        closed: bool,
    ) -> Result<Self, DcTransitionError> {
        let minimum = if closed { 3 } else { 2 };
        if vertices.len() < minimum {
            return Err(DcTransitionError::InvalidRail);
        }
        Ok(Self { vertices, closed })
    }

    /// Creates an open rail; see [`DcTransitionRail::new`].
    ///
    /// # Errors
    ///
    /// Same as [`DcTransitionRail::new`].
    pub fn open(vertices: Vec<DcTransitionRailVertex>) -> Result<Self, DcTransitionError> {
        Self::new(vertices, false)
    }

    /// Creates a closed rail; see [`DcTransitionRail::new`].
    ///
    /// # Errors
    ///
    /// Same as [`DcTransitionRail::new`].
    pub fn closed(vertices: Vec<DcTransitionRailVertex>) -> Result<Self, DcTransitionError> {
        Self::new(vertices, true)
    }

    /// Ordered rail vertices.
    pub fn vertices(&self) -> &[DcTransitionRailVertex] {
        &self.vertices
    }

    /// Number of rail vertices.
    pub fn len(&self) -> usize {
        self.vertices.len()
    }

    /// Always `false`; a rail is non-empty by construction.
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// Number of rail segments, i.e. one per pair of consecutive vertices with
    /// the closing pair counted for a closed rail.
    pub fn segments(&self) -> usize {
        self.vertices.len() - usize::from(!self.closed)
    }

    /// Whether the closing segment exists.
    pub const fn is_closed(&self) -> bool {
        self.closed
    }
}

/// The LOD pair a seam bridges.
///
/// Constructing a seam is the only place where the LOD delta is admitted, so a
/// build can never run at a ratio other than
/// [`DC_TRANSITION_LOD_RATIO`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DcTransitionSeam {
    owner_lod: u32,
    neighbor_lod: u32,
}

impl DcTransitionSeam {
    /// Creates a seam for two LOD levels that differ by exactly one.
    ///
    /// # Errors
    ///
    /// Returns [`DcTransitionError::LodDeltaNotAdjacent`] when the levels are
    /// equal (no transition is needed) or differ by more than one (a ratio
    /// above 2 is not representable by this seam).
    pub fn new(owner_lod: u32, neighbor_lod: u32) -> Result<Self, DcTransitionError> {
        let delta = owner_lod.abs_diff(neighbor_lod);
        if delta != 1 {
            return Err(DcTransitionError::LodDeltaNotAdjacent);
        }
        Ok(Self {
            owner_lod,
            neighbor_lod,
        })
    }

    /// LOD level of the block that owns this seam.
    pub const fn owner_lod(self) -> u32 {
        self.owner_lod
    }

    /// LOD level of the neighboring block.
    pub const fn neighbor_lod(self) -> u32 {
        self.neighbor_lod
    }

    /// Coarser of the two levels, i.e. the side that supplies the coarse rail.
    pub const fn coarse_lod(self) -> u32 {
        if self.owner_lod < self.neighbor_lod {
            self.owner_lod
        } else {
            self.neighbor_lod
        }
    }

    /// Finer of the two levels, i.e. the side that supplies the fine rail.
    pub const fn fine_lod(self) -> u32 {
        if self.owner_lod < self.neighbor_lod {
            self.neighbor_lod
        } else {
            self.owner_lod
        }
    }

    /// Cell-size ratio between the two sides; always
    /// [`DC_TRANSITION_LOD_RATIO`].
    pub const fn ratio(self) -> u32 {
        DC_TRANSITION_LOD_RATIO
    }

    /// Whether the owning block is the finer side.
    pub const fn owner_is_finer(self) -> bool {
        self.owner_lod > self.neighbor_lod
    }
}

/// Hard admission limits for one seam sheet. Every count is checked before a
/// buffer is allocated, so a rejected build publishes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcTransitionLimits {
    /// Maximum output vertices, counting both rails.
    pub max_vertices: usize,
    /// Maximum output triangles, three per coarse segment.
    pub max_triangles: usize,
    /// Maximum deterministic traversal units; see [`DcTransitionStats::work_units`].
    pub max_work_units: usize,
    /// Maximum conservative peak payload bytes, excluding allocator overhead.
    pub max_bytes: usize,
    /// Largest accepted `|coordinate|` in metres for any rail position. Positions
    /// beyond it would leave the exact `f32` range this ABI is defined for.
    pub max_abs_coordinate: f32,
}

/// Successful sheet counts and deterministic work accounting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DcTransitionStats {
    /// Coarse rail vertices copied into the output.
    pub coarse_vertices: usize,
    /// Fine rail vertices copied into the output.
    pub fine_vertices: usize,
    /// Total output vertices, i.e. `coarse_vertices + fine_vertices`.
    pub vertices: usize,
    /// Cross-sections, i.e. coarse rail segments.
    pub segments: usize,
    /// Output triangles, i.e. three per cross-section.
    pub triangles: usize,
    /// Edges shared by exactly two triangles.
    pub interior_edges: usize,
    /// Edges used by exactly one triangle: both rails plus, for an open seam,
    /// the two end cross-sections.
    pub boundary_edges: usize,
    /// Deterministic traversal units: `8 * segments + 2 * vertices
    /// + 3 * triangles + 8 * edge_slots`. The edge term is a linearised charge
    /// for inserting, sorting, and pairing `3 * triangles` edge keys.
    pub work_units: usize,
    /// Conservative peak bytes admitted for the output buffers plus the two
    /// scratch key vectors.
    pub peak_bytes: usize,
}

/// Rejected, misaligned, over-budget, or degenerate seam stitching.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DcTransitionError {
    /// The two LOD levels are equal or differ by more than one.
    LodDeltaNotAdjacent,
    /// The fine rail does not carry exactly one midpoint vertex per coarse
    /// segment at the exact integer midpoint of that segment.
    NotTwoToOne,
    /// A rail has too few vertices for its closure.
    InvalidRail,
    /// The two rails disagree on closure.
    RailMismatch,
    /// A rail position or normal is not finite.
    NonFiniteVertex,
    /// A rail normal has zero length, so the sheet's winding is undefined.
    DegenerateNormal,
    /// A rail position exceeds [`DcTransitionLimits::max_abs_coordinate`], or
    /// [`DcTransitionLimits::max_abs_coordinate`] itself is not finite/positive.
    CoordinateRange,
    /// A count calculation overflowed `usize`.
    SizeOverflow,
    /// Vertex budget, or `u32` index capacity, exceeded.
    VertexLimit,
    /// Triangle budget exceeded.
    TriangleLimit,
    /// Deterministic work budget exceeded.
    WorkLimit,
    /// Conservative peak payload exceeds `max_bytes`.
    ByteLimit,
    /// A fallible allocation was rejected.
    AllocationFailed,
    /// A triangle collapsed to zero area.
    DegenerateTriangle,
    /// A triangle could not be oriented toward its vertex normals, or two
    /// triangles traverse a shared edge in the same direction.
    InconsistentOrientation,
    /// The emitted sheet is not a manifold strip whose boundary is exactly the
    /// two rails, so a crack would be visible.
    CrackDetected,
    /// Appending would push a vertex index past `u32::MAX`.
    IndexOverflow,
    /// Append targets already disagree (positions and normals differ in length).
    TargetMismatch,
}

/// Caller-owned reusable validation storage.
///
/// Two sorted `u64` key vectors replace a hash map, which makes the pairing
/// check deterministic and lets a steady-state rebuild reuse capacity instead of
/// allocating a temporary buffer per seam. Capacity is retained across builds.
#[derive(Clone, Debug, Default)]
pub struct DcTransitionScratch {
    directed: Vec<u64>,
    undirected: Vec<u64>,
}

impl DcTransitionScratch {
    /// Creates an empty scratch with no reserved capacity.
    pub const fn new() -> Self {
        Self {
            directed: Vec::new(),
            undirected: Vec::new(),
        }
    }

    /// Number of edge keys the two vectors can hold without reallocating.
    pub fn edge_capacity(&self) -> usize {
        self.directed.capacity().min(self.undirected.capacity())
    }
}

/// Indexed, deterministic transition sheet for one 2:1 block face.
#[derive(Clone, Debug, PartialEq)]
pub struct DcLodTransition {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    stats: DcTransitionStats,
    seam: DcTransitionSeam,
}

impl DcLodTransition {
    /// Stitches the two rails, allocating one internal scratch.
    ///
    /// # Errors
    ///
    /// Same as [`DcLodTransition::build_with_scratch`].
    pub fn build(
        seam: DcTransitionSeam,
        coarse: &DcTransitionRail,
        fine: &DcTransitionRail,
        limits: DcTransitionLimits,
    ) -> Result<Self, DcTransitionError> {
        let mut scratch = DcTransitionScratch::new();
        Self::build_with_scratch(seam, coarse, fine, limits, &mut scratch)
    }

    /// Stitches the two rails using caller-provided validation storage.
    ///
    /// The coarse rail is the coarser block's boundary loop and the fine rail is
    /// the finer neighbor's. Output vertices are ordered coarse-first, so coarse
    /// vertex `k` is output vertex `k` and fine vertex `j` is output vertex
    /// `coarse.len() + j`. Triangles are emitted three per coarse segment `k`:
    ///
    /// ```text
    /// T1 = (C_k,     C_k+1,  F_2k+2)
    /// T2 = (C_k,     F_2k+2, F_2k+1)
    /// T3 = (C_k,     F_2k+1, F_2k  )
    /// ```
    ///
    /// `F_2k` and `F_2k+2` are the fine rail's own vertices at the shared
    /// parameters, `F_2k+1` is the midpoint vertex, and `C_k+1`/`F_2k+2` wrap
    /// for a closed seam. The fan's diagonals are fixed by that index rule, so
    /// the sheet is byte-stable and never depends on a float sort.
    ///
    /// # Errors
    ///
    /// Returns [`DcTransitionError`] for a non-adjacent LOD pair, mismatched
    /// closure, a rail that is not a 2:1 subdivision of the other, non-finite or
    /// out-of-range coordinates, a zero-length normal, an exceeded vertex,
    /// triangle, work, or byte budget, an allocation failure, a degenerate
    /// triangle, an orientation conflict, or an internal edge-pairing failure
    /// ([`DcTransitionError::CrackDetected`]). Nothing is published on error.
    pub fn build_with_scratch(
        seam: DcTransitionSeam,
        coarse: &DcTransitionRail,
        fine: &DcTransitionRail,
        limits: DcTransitionLimits,
        scratch: &mut DcTransitionScratch,
    ) -> Result<Self, DcTransitionError> {
        if !limits.max_abs_coordinate.is_finite() || limits.max_abs_coordinate <= 0.0 {
            return Err(DcTransitionError::CoordinateRange);
        }
        if coarse.is_closed() != fine.is_closed() {
            return Err(DcTransitionError::RailMismatch);
        }
        let closed = coarse.is_closed();
        let coarse_segments = coarse.segments();
        let fine_segments = fine.segments();
        let ratio = seam.ratio() as usize;
        if coarse_segments
            .checked_mul(ratio)
            .ok_or(DcTransitionError::SizeOverflow)?
            != fine_segments
        {
            return Err(DcTransitionError::NotTwoToOne);
        }

        // Admission before allocation: every count is derived from rail lengths
        // and checked against the budget, so a rejected seam allocates nothing.
        let vertices = coarse
            .len()
            .checked_add(fine.len())
            .ok_or(DcTransitionError::SizeOverflow)?;
        let triangles = coarse_segments
            .checked_mul(3)
            .ok_or(DcTransitionError::SizeOverflow)?;
        let edge_slots = triangles
            .checked_mul(3)
            .ok_or(DcTransitionError::SizeOverflow)?;
        if vertices > limits.max_vertices || vertices as u64 > u32::MAX as u64 + 1 {
            return Err(DcTransitionError::VertexLimit);
        }
        if triangles > limits.max_triangles {
            return Err(DcTransitionError::TriangleLimit);
        }
        if edge_slots as u64 > u32::MAX as u64 + 1 {
            return Err(DcTransitionError::SizeOverflow);
        }
        let work_units = coarse_segments
            .checked_mul(8)
            .and_then(|n| vertices.checked_mul(2).and_then(|v| n.checked_add(v)))
            .and_then(|n| triangles.checked_mul(3).and_then(|t| n.checked_add(t)))
            .and_then(|n| edge_slots.checked_mul(8).and_then(|e| n.checked_add(e)))
            .ok_or(DcTransitionError::SizeOverflow)?;
        if work_units > limits.max_work_units {
            return Err(DcTransitionError::WorkLimit);
        }
        let vertex_bytes = vertices
            .checked_mul(24)
            .ok_or(DcTransitionError::SizeOverflow)?;
        let index_bytes = edge_slots
            .checked_mul(4)
            .ok_or(DcTransitionError::SizeOverflow)?;
        let scratch_bytes = edge_slots
            .checked_mul(16)
            .ok_or(DcTransitionError::SizeOverflow)?;
        let peak_bytes = vertex_bytes
            .checked_add(index_bytes)
            .and_then(|n| n.checked_add(scratch_bytes))
            .ok_or(DcTransitionError::SizeOverflow)?;
        if peak_bytes > limits.max_bytes {
            return Err(DcTransitionError::ByteLimit);
        }

        for vertex in coarse.vertices().iter().chain(fine.vertices()) {
            for coordinate in vertex.position {
                if !coordinate.is_finite() {
                    return Err(DcTransitionError::NonFiniteVertex);
                }
                if coordinate.abs() > limits.max_abs_coordinate {
                    return Err(DcTransitionError::CoordinateRange);
                }
            }
            let mut normal_sq = 0.0f32;
            for component in vertex.normal {
                if !component.is_finite() {
                    return Err(DcTransitionError::NonFiniteVertex);
                }
                normal_sq += component * component;
            }
            if normal_sq <= 0.0 || !normal_sq.is_finite() {
                return Err(DcTransitionError::DegenerateNormal);
            }
        }

        // 2:1 alignment, expressed entirely in integers: the coarse rail steps
        // by two fine units on one axis, and the finer rail contributes the two
        // unit steps of that same coarse segment with the exact midpoint
        // parameter in between.
        for k in 0..coarse_segments {
            let next = if k + 1 < coarse.len() { k + 1 } else { 0 };
            let start = coarse.vertices()[k].face_uv;
            let end = coarse.vertices()[next].face_uv;
            if start.lattice_step(end) != Some(seam.ratio()) {
                return Err(DcTransitionError::NotTwoToOne);
            }
            let Some(midpoint) = start.midpoint(end) else {
                return Err(DcTransitionError::NotTwoToOne);
            };
            if fine.vertices()[2 * k].face_uv != start {
                return Err(DcTransitionError::NotTwoToOne);
            }
            if fine.vertices()[2 * k + 1].face_uv != midpoint {
                return Err(DcTransitionError::NotTwoToOne);
            }
            let fine_next = if 2 * k + 2 < fine.len() { 2 * k + 2 } else { 0 };
            if fine.vertices()[fine_next].face_uv != end {
                return Err(DcTransitionError::NotTwoToOne);
            }
        }

        let mut positions = reserve::<[f32; 3]>(vertices)?;
        let mut normals = reserve::<[f32; 3]>(vertices)?;
        for vertex in coarse.vertices().iter().chain(fine.vertices()) {
            positions.push(vertex.position);
            normals.push(vertex.normal);
        }

        let fine_base = coarse.len();
        let mut indices = reserve::<u32>(edge_slots)?;
        for k in 0..coarse_segments {
            let next = if k + 1 < coarse.len() { k + 1 } else { 0 };
            let fine_mid = 2 * k + 1;
            let fine_next = if fine_mid + 1 < fine.len() {
                fine_mid + 1
            } else {
                0
            };
            let corner = k as u32;
            let corner_next = next as u32;
            let mid = (fine_base + fine_mid) as u32;
            let far = (fine_base + fine_next) as u32;
            let near = (fine_base + 2 * k) as u32;
            indices.extend_from_slice(&[corner, corner_next, far]);
            indices.extend_from_slice(&[corner, far, mid]);
            indices.extend_from_slice(&[corner, mid, near]);
        }

        orient_triangles(&mut indices, &positions, &normals)?;
        let (interior_edges, boundary_edges) = validate_seam(
            &indices,
            coarse.len(),
            fine.len(),
            coarse_segments,
            fine_segments,
            closed,
            scratch,
        )?;
        if indices.len() != edge_slots || positions.len() != vertices {
            return Err(DcTransitionError::CrackDetected);
        }
        Ok(Self {
            positions,
            normals,
            indices,
            stats: DcTransitionStats {
                coarse_vertices: coarse.len(),
                fine_vertices: fine.len(),
                vertices,
                segments: coarse_segments,
                triangles,
                interior_edges,
                boundary_edges,
                work_units,
                peak_bytes,
            },
            seam,
        })
    }

    /// Local-origin-relative positions in metres.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Outlook normals in the dual-contouring encoding.
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Deterministically ordered triangle indices.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Work and topology accounting.
    pub const fn stats(&self) -> DcTransitionStats {
        self.stats
    }

    /// The LOD pair this sheet bridges.
    pub const fn seam(&self) -> DcTransitionSeam {
        self.seam
    }

    /// Appends the sheet to an existing vertex/index stream and returns the base
    /// vertex index the appended triangles refer to.
    ///
    /// The stream layout matches [`DualContouringMesh`]: positions and normals
    /// are parallel arrays of `[f32; 3]`, and indices address both. Use this to
    /// concatenate a block's extracted surface with its seam sheets into one
    /// draw stream. Capacity is reserved before anything is pushed, so a failed
    /// append leaves the targets untouched.
    ///
    /// [`DualContouringMesh`]: crate::DualContouringMesh
    ///
    /// # Errors
    ///
    /// Returns [`DcTransitionError::TargetMismatch`] when `positions` and
    /// `normals` are not the same length, [`DcTransitionError::IndexOverflow`]
    /// when the existing vertices plus this sheet would need an index above
    /// `u32::MAX`, and [`DcTransitionError::AllocationFailed`] when a reservation
    /// is rejected.
    pub fn append_to(
        &self,
        positions: &mut Vec<[f32; 3]>,
        normals: &mut Vec<[f32; 3]>,
        indices: &mut Vec<u32>,
    ) -> Result<u32, DcTransitionError> {
        if positions.len() != normals.len() {
            return Err(DcTransitionError::TargetMismatch);
        }
        let base = positions.len() as u64;
        if base + self.positions.len() as u64 > u32::MAX as u64 + 1 {
            return Err(DcTransitionError::IndexOverflow);
        }
        let base_index = base as u32;
        positions
            .try_reserve(self.positions.len())
            .map_err(|_| DcTransitionError::AllocationFailed)?;
        normals
            .try_reserve(self.normals.len())
            .map_err(|_| DcTransitionError::AllocationFailed)?;
        indices
            .try_reserve(self.indices.len())
            .map_err(|_| DcTransitionError::AllocationFailed)?;
        for &index in &self.indices {
            if base_index.checked_add(index).is_none() {
                return Err(DcTransitionError::IndexOverflow);
            }
        }
        positions.extend_from_slice(&self.positions);
        normals.extend_from_slice(&self.normals);
        for &index in &self.indices {
            indices.push(base_index + index);
        }
        Ok(base_index)
    }

    /// Appends only the index stream, rebased onto `base_vertex`.
    ///
    /// Use this when the sheet's vertices are already present in the target
    /// stream at `base_vertex..base_vertex + stats().vertices`. The highest
    /// rebased index is verified before a single index is pushed.
    ///
    /// # Errors
    ///
    /// Returns [`DcTransitionError::IndexOverflow`] when `base_vertex` plus any
    /// local index exceeds `u32::MAX`, and
    /// [`DcTransitionError::AllocationFailed`] when a reservation is rejected.
    pub fn append_into(
        &self,
        indices: &mut Vec<u32>,
        base_vertex: u32,
    ) -> Result<(), DcTransitionError> {
        let Some(highest) = self.indices.iter().copied().max() else {
            return Ok(());
        };
        if base_vertex.checked_add(highest).is_none() {
            return Err(DcTransitionError::IndexOverflow);
        }
        indices
            .try_reserve(self.indices.len())
            .map_err(|_| DcTransitionError::AllocationFailed)?;
        for &index in &self.indices {
            indices.push(base_vertex + index);
        }
        Ok(())
    }
}

fn reserve<T>(count: usize) -> Result<Vec<T>, DcTransitionError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| DcTransitionError::AllocationFailed)?;
    Ok(buffer)
}

/// Orients every triangle toward the average of its vertex normals.
///
/// The winding is a function of the geometry and the normals only, so a caller
/// that lists its rail backwards still gets the same outward facing. A triangle
/// whose normal is orthogonal to the vertex normals has no defined facing and is
/// rejected rather than guessed at.
fn orient_triangles(
    indices: &mut [u32],
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
) -> Result<(), DcTransitionError> {
    for triangle in indices.chunks_exact_mut(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
        let pa = positions[a as usize].map(f64::from);
        let pb = positions[b as usize].map(f64::from);
        let pc = positions[c as usize].map(f64::from);
        let mut face = cross(sub(pb, pa), sub(pc, pa));
        let mut squared = dot(face, face);
        if !squared.is_finite() || squared <= 1.0e-24 {
            return Err(DcTransitionError::DegenerateTriangle);
        }
        let average = [0, 1, 2].map(|axis| {
            (f64::from(normals[a as usize][axis])
                + f64::from(normals[b as usize][axis])
                + f64::from(normals[c as usize][axis]))
                / 3.0
        });
        if dot(face, average) < 0.0 {
            triangle.swap(1, 2);
            face = cross(sub(pc, pa), sub(pb, pa));
            squared = dot(face, face);
        }
        let facing = dot(face, average);
        if !squared.is_finite() || squared <= 1.0e-24 || !facing.is_finite() || facing <= 0.0 {
            return Err(DcTransitionError::InconsistentOrientation);
        }
    }
    Ok(())
}

/// Verifies the sheet is a manifold strip bounded by exactly the two rails.
///
/// Since the strip is a fan per coarse segment, the expected topology is known
/// in advance: every coarse segment and every fine segment is a boundary edge,
/// every other edge belongs to exactly two triangles traversed in opposite
/// directions, and an open seam additionally has one end cross-section per end.
/// Any deviation means a visible crack, so it is reported instead of published.
fn validate_seam(
    indices: &[u32],
    coarse_len: usize,
    fine_len: usize,
    coarse_segments: usize,
    fine_segments: usize,
    closed: bool,
    scratch: &mut DcTransitionScratch,
) -> Result<(usize, usize), DcTransitionError> {
    scratch.directed.clear();
    scratch.undirected.clear();
    scratch
        .directed
        .try_reserve(indices.len())
        .map_err(|_| DcTransitionError::AllocationFailed)?;
    scratch
        .undirected
        .try_reserve(indices.len())
        .map_err(|_| DcTransitionError::AllocationFailed)?;
    for triangle in indices.chunks_exact(3) {
        for (a, b) in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ] {
            scratch.directed.push(edge_key(a, b));
            scratch.undirected.push(edge_key(a.min(b), a.max(b)));
        }
    }
    scratch.directed.sort_unstable();
    scratch.undirected.sort_unstable();

    let mut interior = 0usize;
    let mut boundary = 0usize;
    let mut start = 0usize;
    while start < scratch.undirected.len() {
        let key = scratch.undirected[start];
        let end = scratch
            .undirected
            .partition_point(|candidate| *candidate <= key);
        match end - start {
            1 => boundary += 1,
            2 => {
                let a = (key >> 32) as u32;
                let b = key as u32;
                if count_key(&scratch.directed, edge_key(a, b)) != 1
                    || count_key(&scratch.directed, edge_key(b, a)) != 1
                {
                    return Err(DcTransitionError::InconsistentOrientation);
                }
                interior += 1;
            }
            _ => return Err(DcTransitionError::CrackDetected),
        }
        start = end;
    }

    let mut expected_boundary = coarse_segments
        .checked_add(fine_segments)
        .ok_or(DcTransitionError::SizeOverflow)?;
    if !closed {
        expected_boundary = expected_boundary
            .checked_add(2)
            .ok_or(DcTransitionError::SizeOverflow)?;
    }
    if boundary != expected_boundary {
        return Err(DcTransitionError::CrackDetected);
    }
    for k in 0..coarse_segments {
        let next = if k + 1 < coarse_len { k + 1 } else { 0 };
        require_rail_edge(scratch, k, next)?;
    }
    let fine_base = coarse_len;
    for j in 0..fine_segments {
        let next = if j + 1 < fine_len { j + 1 } else { 0 };
        require_rail_edge(scratch, fine_base + j, fine_base + next)?;
    }
    if !closed {
        require_rail_edge(scratch, 0, fine_base)?;
        require_rail_edge(scratch, coarse_len - 1, fine_base + fine_len - 1)?;
    }
    Ok((interior, boundary))
}

fn require_rail_edge(
    scratch: &DcTransitionScratch,
    a: usize,
    b: usize,
) -> Result<(), DcTransitionError> {
    let high = u32::try_from(a.max(b)).map_err(|_| DcTransitionError::SizeOverflow)?;
    let low = u32::try_from(a.min(b)).map_err(|_| DcTransitionError::SizeOverflow)?;
    if count_key(&scratch.undirected, edge_key(low, high)) != 1 {
        return Err(DcTransitionError::CrackDetected);
    }
    Ok(())
}

fn count_key(sorted: &[u64], key: u64) -> usize {
    let lower = sorted.partition_point(|candidate| *candidate < key);
    let upper = sorted.partition_point(|candidate| *candidate <= key);
    upper - lower
}

const fn edge_key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    core::array::from_fn(|i| a[i] - b[i])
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
