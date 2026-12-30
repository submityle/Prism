//! Multi-level mixed-LOD seam stitching for dual-contoured block faces.
//!
//! [`DcLodTransition`](crate::DcLodTransition) stitches one face whose two sides
//! differ by exactly one LOD level. Terrain blocks, however, are routinely more
//! than one level apart: the neighbour of an LOD 0 block can be LOD 2, 3, or 4.
//! Chaining `d` independent 2:1 sheets would insert `d - 1` intermediate rails,
//! each contributing its own double boundary, so the composed surface would not
//! be watertight unless the intermediate rails were stitched to each other again.
//!
//! This module emits **one** sheet instead: `d` nested 2:1 bands that share
//! `d - 1` synthetic rings. Level `0` is the coarse rail, level `d` is the fine
//! rail, and level `i` lies at the parameter scale `2^i` of the coarse lattice.
//!
//! ```text
//! level 0 (coarse rail, S segments)
//!   └─ band 0 ─ 3 triangles per coarse segment
//! level 1 (synthetic, 2S + e vertices)
//!   └─ band 1 ─ 3 triangles per level-1 segment
//! ...
//! level d (fine rail, 2^d S segments)
//! ```
//!
//! Each band is exactly the verified 2:1 fan of the shipped module, applied to
//! (`level i`, `level i + 1`), so the sheet is a single manifold strip: every
//! level-`i` ring edge for `0 < i < d` is used once from below and once from
//! above, and only the two real rails plus the `d` ladder cross-sections at each
//! open end are boundary edges.
//!
//! Counts, with `S` coarse segments and `e = 0` for a closed seam or `e = 1` for
//! an open one:
//!
//! ```text
//! levels     = d
//! vertices   = S * (2^(d+1) - 1) + (d + 1) * e
//! triangles  = 3 * S * (2^d - 1)
//! boundary   = S * (1 + 2^d) + 2 * d * e
//! interior   = S * (4 * 2^d - 5) - d * e
//! work_units = sum_i (8 S_i + 2 (L_i + L_i+1) + 27 * 3 S_i)   with S_i = 2^i S
//! peak_bytes = 24 * vertices + 60 * triangles
//! ```
//!
//! At `d = 1` these reduce exactly to the shipped counts (`3S` triangles,
//! `95 S + 4 e` work units, `24 V + 60 T` bytes), and `d = 1` is in fact
//! delegated to [`DcLodTransition::build_with_scratch`], so the single-level
//! path is bit-identical to the shipped one rather than a reimplementation of it.
//!
//! A synthetic ring is generated, not stored by the caller: vertex `j` of level
//! `i` sits at
//!
//! ```text
//! chord = coarse[j >> i]                       when j is a coarse anchor, else
//!         lerp(coarse[k], coarse[k + 1], r / 2^i)  for j = k 2^i + r
//! P(i, j) = lerp(chord, fine[j << (d - i)], i / d)
//! ```
//!
//! so level `0` reproduces the coarse rail, level `d` reproduces the fine rail,
//! and intermediate rings are monotone blends of the two. Synthetic normals are
//! their coarse ancestor's, which makes every band's winding decision the same
//! one the shipped 2:1 sheet makes for that band's rails.
//!
//! The seam is fail-closed. The lattice relations are checked in integer
//! parameter space before anything is allocated: every coarse segment must step
//! the parameter grid by exactly `2^d` on one axis, the fine rail must carry
//! `2^d` unit steps with matching anchors and endpoints, and a closed seam must
//! have an even coarse segment count for the 2:1 subdivision to close.
//!
//! See `docs/dc_lod_multilevel_design_zh.md` for the topology proof and the
//! evaluation record.

use alloc::vec::Vec;

use crate::dc_lod_transition::{
    DcLodTransition, DcTransitionError, DcTransitionLimits, DcTransitionRail, DcTransitionScratch,
    DcTransitionSeam,
};

/// Largest admitted `|ΔLOD|` for one multi-level seam.
///
/// The limit keeps every level count and every subdivision factor an exact
/// `usize` shift (`2^8 = 256`), and keeps a coarse vertex index a `u32` after the
/// `2^d` scaling that the fine rail must carry.
pub const DC_MULTILEVEL_MAX_DELTA: u32 = 8;

/// An admitted `|ΔLOD| = d` block-face pair.
///
/// Construction is the only admission point: a seam either names two distinct
/// levels whose distance is at most [`DC_MULTILEVEL_MAX_DELTA`], or it does not
/// exist. `owner_lod` is the LOD of the block that owns the face, `neighbor_lod`
/// the LOD of the block across it; neither ordering is required.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DcMultiLevelSeam {
    owner_lod: u32,
    neighbor_lod: u32,
}

impl DcMultiLevelSeam {
    /// Admits a face between two blocks that are `1..=8` LOD levels apart.
    ///
    /// # Errors
    ///
    /// Returns [`DcMultiLevelError::LodDeltaZero`] when both sides are the same
    /// level (there is no seam to stitch), and
    /// [`DcMultiLevelError::LodDeltaTooLarge`] when the distance exceeds
    /// [`DC_MULTILEVEL_MAX_DELTA`].
    pub fn new(owner_lod: u32, neighbor_lod: u32) -> Result<Self, DcMultiLevelError> {
        let delta = owner_lod.abs_diff(neighbor_lod);
        if delta == 0 {
            return Err(DcMultiLevelError::LodDeltaZero);
        }
        if delta > DC_MULTILEVEL_MAX_DELTA {
            return Err(DcMultiLevelError::LodDeltaTooLarge);
        }
        Ok(Self {
            owner_lod,
            neighbor_lod,
        })
    }

    /// LOD level of the block that owns the face.
    pub const fn owner_lod(self) -> u32 {
        self.owner_lod
    }

    /// LOD level of the block across the face.
    pub const fn neighbor_lod(self) -> u32 {
        self.neighbor_lod
    }

    /// `|owner_lod - neighbor_lod|`, always in `1..=8`.
    pub const fn delta(self) -> u32 {
        self.owner_lod.abs_diff(self.neighbor_lod)
    }

    /// Coarser of the two levels.
    pub const fn coarse_lod(self) -> u32 {
        if self.owner_lod < self.neighbor_lod {
            self.owner_lod
        } else {
            self.neighbor_lod
        }
    }

    /// Finer of the two levels.
    pub const fn fine_lod(self) -> u32 {
        if self.owner_lod > self.neighbor_lod {
            self.owner_lod
        } else {
            self.neighbor_lod
        }
    }

    /// `2^delta`, the fine-to-coarse segment ratio across the whole seam.
    pub const fn ratio(self) -> u32 {
        1u32 << self.delta()
    }

    /// Whether the owning block is the finer side.
    pub const fn owner_is_finer(self) -> bool {
        self.owner_lod > self.neighbor_lod
    }

    /// The shipped adjacent-pair seam, for `delta == 1` only.
    ///
    /// Returns `None` for a multi-level seam, which the shipped 2:1 entry point
    /// cannot express.
    pub fn single_level(self) -> Option<DcTransitionSeam> {
        DcTransitionSeam::new(self.owner_lod, self.neighbor_lod).ok()
    }
}

/// Hard admission limits for one multi-level seam sheet.
///
/// Every count is derived from the rail lengths and the LOD distance and checked
/// before a buffer is allocated, so a rejected seam publishes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcMultiLevelLimits {
    /// Maximum accepted `|ΔLOD|`; a seam beyond it is refused even though the
    /// type itself would admit the pair.
    pub max_delta: u32,
    /// Maximum output vertices, counting both rails and every synthetic ring.
    pub max_vertices: usize,
    /// Maximum output triangles, three per segment of every band.
    pub max_triangles: usize,
    /// Maximum deterministic traversal units; see [`DcMultiLevelStats::work_units`].
    pub max_work_units: usize,
    /// Maximum conservative peak payload bytes, excluding allocator overhead.
    pub max_bytes: usize,
    /// Largest accepted `|coordinate|` in metres for any rail or synthetic
    /// position.
    pub max_abs_coordinate: f32,
}

impl DcMultiLevelLimits {
    /// The 2:1 limits implied by these limits, dropping the LOD distance cap.
    const fn adjacent(self) -> DcTransitionLimits {
        DcTransitionLimits {
            max_vertices: self.max_vertices,
            max_triangles: self.max_triangles,
            max_work_units: self.max_work_units,
            max_bytes: self.max_bytes,
            max_abs_coordinate: self.max_abs_coordinate,
        }
    }
}

/// Successful multi-level sheet counts and deterministic work accounting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DcMultiLevelStats {
    /// Number of bands, i.e. `|ΔLOD|`.
    pub levels: u32,
    /// Coarse rail vertices copied into the output.
    pub coarse_vertices: usize,
    /// Fine rail vertices copied into the output.
    pub fine_vertices: usize,
    /// Generated intermediate ring vertices, i.e. every level except the two
    /// real rails.
    pub synthetic_vertices: usize,
    /// Total output vertices.
    pub vertices: usize,
    /// Coarse rail segments, i.e. the cross-sections the sheet spans.
    pub segments: usize,
    /// Output triangles, three per segment of every band.
    pub triangles: usize,
    /// Edges shared by exactly two triangles.
    pub interior_edges: usize,
    /// Edges used by exactly one triangle: both rails plus, for an open seam,
    /// `levels` ladder cross-sections per end.
    pub boundary_edges: usize,
    /// Deterministic traversal units. Band `i` is charged
    /// `8 * S_i + 2 * (L_i + L_i+1) + 27 * 3 S_i`, the shipped 2:1 charge with
    /// the edge-key term linearised; at `levels == 1` this equals the shipped
    /// `8 S + 2 V + 27 T`.
    pub work_units: usize,
    /// Conservative peak bytes admitted for the output buffers plus the edge-key
    /// scratch vectors, i.e. `24 * vertices + 60 * triangles`.
    pub peak_bytes: usize,
}

/// Rejected, misaligned, over-budget, or degenerate multi-level stitching.
///
/// The first eighteen variants mirror [`DcTransitionError`] one to one, so a
/// caller that already handles the shipped 2:1 errors does not need a second
/// match arm for them; [`From<DcTransitionError>`] performs that mapping.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DcMultiLevelError {
    /// The two LOD levels are equal, so there is no seam.
    LodDeltaZero,
    /// The two LOD levels differ by more than [`DC_MULTILEVEL_MAX_DELTA`].
    LodDeltaTooLarge,
    /// The LOD distance exceeds [`DcMultiLevelLimits::max_delta`].
    LodDeltaExceedsLimit,
    /// The fine rail is not the `2^d` subdivision of the coarse rail: wrong
    /// segment count, missing anchor, non-unit step, or an axis step that is not
    /// `2^d`.
    NotPowerOfTwoSubdivision,
    /// A coarse segment does not step the parameter grid on exactly one axis, so
    /// no integer subdivision level can be placed on it.
    CoarseSegmentNotAxisAligned,
    /// A closed seam has an odd number of coarse segments, so the 2:1 ladder
    /// cannot close without a half-segment.
    ClosedRailOddSegments,
    // ---- shipped 2:1 variants, same meaning -------------------------------
    /// The two LOD levels are equal or differ by more than one (shipped path).
    LodDeltaNotAdjacent,
    /// The fine rail does not carry exactly one midpoint vertex per coarse
    /// segment at the exact integer midpoint of that segment (shipped path).
    NotTwoToOne,
    /// A rail has too few vertices for its closure.
    InvalidRail,
    /// The two rails disagree on closure.
    RailMismatch,
    /// A rail position or normal is not finite.
    NonFiniteVertex,
    /// A rail normal has zero length, so the sheet's winding is undefined.
    DegenerateNormal,
    /// A position exceeds [`DcMultiLevelLimits::max_abs_coordinate`], or that
    /// limit itself is not finite/positive.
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
    /// The emitted sheet is not a manifold strip bounded by exactly the two rails
    /// and the end ladders, so a crack would be visible.
    CrackDetected,
    /// Appending would push a vertex index past `u32::MAX`.
    IndexOverflow,
    /// Append targets already disagree (positions and normals differ in length).
    TargetMismatch,
}

impl From<DcTransitionError> for DcMultiLevelError {
    fn from(error: DcTransitionError) -> Self {
        match error {
            DcTransitionError::LodDeltaNotAdjacent => Self::LodDeltaNotAdjacent,
            DcTransitionError::NotTwoToOne => Self::NotTwoToOne,
            DcTransitionError::InvalidRail => Self::InvalidRail,
            DcTransitionError::RailMismatch => Self::RailMismatch,
            DcTransitionError::NonFiniteVertex => Self::NonFiniteVertex,
            DcTransitionError::DegenerateNormal => Self::DegenerateNormal,
            DcTransitionError::CoordinateRange => Self::CoordinateRange,
            DcTransitionError::SizeOverflow => Self::SizeOverflow,
            DcTransitionError::VertexLimit => Self::VertexLimit,
            DcTransitionError::TriangleLimit => Self::TriangleLimit,
            DcTransitionError::WorkLimit => Self::WorkLimit,
            DcTransitionError::ByteLimit => Self::ByteLimit,
            DcTransitionError::AllocationFailed => Self::AllocationFailed,
            DcTransitionError::DegenerateTriangle => Self::DegenerateTriangle,
            DcTransitionError::InconsistentOrientation => Self::InconsistentOrientation,
            DcTransitionError::CrackDetected => Self::CrackDetected,
            DcTransitionError::IndexOverflow => Self::IndexOverflow,
            DcTransitionError::TargetMismatch => Self::TargetMismatch,
        }
    }
}

/// Caller-owned reusable validation storage for multi-level builds.
///
/// Two sorted `u64` key vectors hold the layered edge-pairing check, and an
/// embedded [`DcTransitionScratch`] holds the same storage for the delegated
/// `|ΔLOD| == 1` path. Both are reused across builds, so a steady-state rebuild
/// allocates no validation storage at any LOD distance. Capacity is retained.
#[derive(Clone, Debug, Default)]
pub struct DcMultiLevelScratch {
    adjacent: DcTransitionScratch,
    directed: Vec<u64>,
    undirected: Vec<u64>,
}

impl DcMultiLevelScratch {
    /// Creates an empty scratch with no reserved capacity.
    pub const fn new() -> Self {
        Self {
            adjacent: DcTransitionScratch::new(),
            directed: Vec::new(),
            undirected: Vec::new(),
        }
    }

    /// Number of edge keys the layered (`d >= 2`) check can hold without
    /// reallocating. Zero until a multi-level build has run.
    pub fn edge_capacity(&self) -> usize {
        self.directed.capacity().min(self.undirected.capacity())
    }

    /// Number of edge keys the delegated `|ΔLOD| == 1` check can hold without
    /// reallocating. Zero until an adjacent build has run.
    pub fn adjacent_edge_capacity(&self) -> usize {
        self.adjacent.edge_capacity()
    }
}

/// Vertex-count geometry of a `d`-band ladder.
///
/// All accessors are unchecked shifts and products: they are only called after
/// [`derive_counts`] has proved that the whole ladder fits in `usize`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Ladder {
    segments: usize,
    extra: usize,
}

impl Ladder {
    /// Builds the ladder geometry; `extra` is `1` for an open seam, `0` closed.
    const fn new(segments: usize, closed: bool) -> Self {
        Self {
            segments,
            extra: if closed { 0 } else { 1 },
        }
    }

    /// Vertices on level `level`, i.e. `2^level * segments + extra`.
    const fn level_len(self, level: u32) -> usize {
        (self.segments << level) + self.extra
    }

    /// Segments on level `level`, i.e. `2^level * segments`.
    const fn level_segments(self, level: u32) -> usize {
        self.segments << level
    }

    /// Output index of the first vertex of level `level`.
    const fn level_offset(self, level: u32) -> usize {
        self.segments * ((1usize << level) - 1) + (level as usize) * self.extra
    }
}

/// Counts proved to fit before any buffer is allocated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MultiLevelCounts {
    vertices: usize,
    triangles: usize,
    edge_slots: usize,
    synthetic: usize,
    work_units: usize,
    peak_bytes: usize,
}

/// Sheet payload: either the shipped 2:1 sheet or the layered emission.
#[derive(Clone, Debug, PartialEq)]
enum Sheet {
    /// `|ΔLOD| == 1`, produced by [`DcLodTransition`] itself.
    Adjacent(DcLodTransition),
    /// `|ΔLOD| >= 2`, produced by the layered ladder.
    Layered {
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<u32>,
    },
}

/// Indexed, deterministic multi-level seam sheet for one block face.
#[derive(Clone, Debug, PartialEq)]
pub struct DcMultiLevelTransition {
    sheet: Sheet,
    stats: DcMultiLevelStats,
    seam: DcMultiLevelSeam,
    ladder: Ladder,
}

impl DcMultiLevelTransition {
    /// Stitches the two rails, allocating one internal scratch.
    ///
    /// # Errors
    ///
    /// Same as [`DcMultiLevelTransition::build_with_scratch`].
    pub fn build(
        seam: DcMultiLevelSeam,
        coarse: &DcTransitionRail,
        fine: &DcTransitionRail,
        limits: DcMultiLevelLimits,
    ) -> Result<Self, DcMultiLevelError> {
        let mut scratch = DcMultiLevelScratch::new();
        Self::build_with_scratch(seam, coarse, fine, limits, &mut scratch)
    }

    /// Stitches the two rails using caller-provided validation storage.
    ///
    /// The coarse rail is the coarser block's boundary loop and the fine rail is
    /// the finer neighbour's. Output vertices are ordered coarse rail first, then
    /// level `1..levels`, then the fine rail, so level `i` starts at
    /// [`level_vertex_offset`](Self::level_vertex_offset) and spans
    /// [`level_vertices`](Self::level_vertices) vertices. Each band emits the
    /// shipped 2:1 fan, three triangles per segment `k`:
    ///
    /// ```text
    /// T1 = (C_k,     C_k+1,  F_2k+2)
    /// T2 = (C_k,     F_2k+2, F_2k+1)
    /// T3 = (C_k,     F_2k+1, F_2k  )
    /// ```
    ///
    /// where `C` is the lower level, `F` the next one, and the last index wraps
    /// for a closed seam. A `|ΔLOD| == 1` seam is delegated to
    /// [`DcLodTransition::build_with_scratch`], so that path is byte-identical to
    /// the shipped single-level sheet; `|ΔLOD| >= 2` is emitted here and then
    /// validated as one strip.
    ///
    /// # Errors
    ///
    /// Returns [`DcMultiLevelError`] for an LOD distance outside the admitted
    /// range or above [`DcMultiLevelLimits::max_delta`], mismatched closure, a
    /// closed rail with an odd segment count, a coarse segment that is not
    /// axis-aligned or not exactly `2^d` fine units long, a fine rail that is not
    /// the `2^d` subdivision of the coarse rail, non-finite or out-of-range
    /// coordinates, a zero-length normal, an exceeded vertex, triangle, work, or
    /// byte budget, an allocation failure, a degenerate triangle, an orientation
    /// conflict, or an internal edge-pairing failure
    /// ([`DcMultiLevelError::CrackDetected`]). Nothing is published on error.
    pub fn build_with_scratch(
        seam: DcMultiLevelSeam,
        coarse: &DcTransitionRail,
        fine: &DcTransitionRail,
        limits: DcMultiLevelLimits,
        scratch: &mut DcMultiLevelScratch,
    ) -> Result<Self, DcMultiLevelError> {
        if !limits.max_abs_coordinate.is_finite() || limits.max_abs_coordinate <= 0.0 {
            return Err(DcMultiLevelError::CoordinateRange);
        }
        let delta = seam.delta();
        if delta > limits.max_delta {
            return Err(DcMultiLevelError::LodDeltaExceedsLimit);
        }
        if delta == 1 {
            return Self::build_adjacent(seam, coarse, fine, limits, scratch);
        }

        // Admission: closure, subdivision factor, then every count against the
        // budget. Nothing is allocated before this block returns Ok.
        if coarse.is_closed() != fine.is_closed() {
            return Err(DcMultiLevelError::RailMismatch);
        }
        let closed = coarse.is_closed();
        let segments = coarse.segments();
        if closed && !segments.is_multiple_of(2) {
            return Err(DcMultiLevelError::ClosedRailOddSegments);
        }
        let ratio = 1usize << delta;
        let fine_segments = segments
            .checked_mul(ratio)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        if fine.segments() != fine_segments {
            return Err(DcMultiLevelError::NotPowerOfTwoSubdivision);
        }
        let ladder = Ladder::new(segments, closed);
        let counts = derive_counts(segments, delta, ladder.extra)?;
        if counts.vertices > limits.max_vertices || counts.vertices as u64 > u32::MAX as u64 + 1 {
            return Err(DcMultiLevelError::VertexLimit);
        }
        if counts.triangles > limits.max_triangles {
            return Err(DcMultiLevelError::TriangleLimit);
        }
        if counts.edge_slots as u64 > u32::MAX as u64 + 1 {
            return Err(DcMultiLevelError::SizeOverflow);
        }
        if counts.work_units > limits.max_work_units {
            return Err(DcMultiLevelError::WorkLimit);
        }
        if counts.peak_bytes > limits.max_bytes {
            return Err(DcMultiLevelError::ByteLimit);
        }

        for vertex in coarse.vertices().iter().chain(fine.vertices()) {
            check_vertex(&vertex.position, &vertex.normal, limits.max_abs_coordinate)?;
        }

        // Lattice alignment, entirely in integers: every coarse segment steps one
        // parameter axis by exactly 2^d, and the fine rail contributes the 2^d
        // unit steps of that same segment between matching anchors. Anchors plus
        // unit steps force each synthetic level's parameters to be a true 2^i
        // subdivision, so no level can land off the coarse lattice.
        for k in 0..segments {
            let next = if k + 1 < coarse.len() { k + 1 } else { 0 };
            let start = coarse.vertices()[k].face_uv;
            let end = coarse.vertices()[next].face_uv;
            let Some(step) = start.lattice_step(end) else {
                return Err(DcMultiLevelError::CoarseSegmentNotAxisAligned);
            };
            if step != seam.ratio() {
                return Err(DcMultiLevelError::NotPowerOfTwoSubdivision);
            }
            let base = k << delta;
            if fine.vertices()[base].face_uv != start {
                return Err(DcMultiLevelError::NotPowerOfTwoSubdivision);
            }
            for unit in 0..ratio {
                let index = base + unit;
                let following = if index + 1 < fine.len() { index + 1 } else { 0 };
                let step = fine.vertices()[index]
                    .face_uv
                    .lattice_step(fine.vertices()[following].face_uv);
                if step != Some(1) {
                    return Err(DcMultiLevelError::NotPowerOfTwoSubdivision);
                }
            }
            let terminal = if base + ratio < fine.len() {
                base + ratio
            } else {
                0
            };
            if fine.vertices()[terminal].face_uv != end {
                return Err(DcMultiLevelError::NotPowerOfTwoSubdivision);
            }
        }

        let mut positions = reserve::<[f32; 3]>(counts.vertices)?;
        let mut normals = reserve::<[f32; 3]>(counts.vertices)?;
        for vertex in coarse.vertices() {
            positions.push(vertex.position);
            normals.push(vertex.normal);
        }
        for level in 1..delta {
            let span = 1usize << level;
            let stride = 1usize << (delta - level);
            let weight = level as f32 / delta as f32;
            for vertex in 0..ladder.level_len(level) {
                let anchor = vertex / span;
                let rest = vertex % span;
                let base = coarse.vertices()[anchor];
                let chord = if rest == 0 {
                    base.position
                } else {
                    let next = if anchor + 1 < coarse.len() {
                        anchor + 1
                    } else {
                        0
                    };
                    lerp3(
                        base.position,
                        coarse.vertices()[next].position,
                        rest as f32 / span as f32,
                    )
                };
                let target = fine.vertices()[vertex * stride].position;
                positions.push(lerp3(chord, target, weight));
                normals.push(base.normal);
            }
        }
        for vertex in fine.vertices() {
            positions.push(vertex.position);
            normals.push(vertex.normal);
        }
        if positions.len() != counts.vertices || normals.len() != counts.vertices {
            return Err(DcMultiLevelError::CrackDetected);
        }
        // A blended position could have overflowed `f32` even though both inputs
        // are in range, so the generated vertices are re-checked like the rails.
        for (position, normal) in positions.iter().zip(&normals) {
            check_vertex(position, normal, limits.max_abs_coordinate)?;
        }

        let mut indices = reserve::<u32>(counts.edge_slots)?;
        for level in 0..delta {
            let lower_len = ladder.level_len(level);
            let upper_len = ladder.level_len(level + 1);
            let lower_base = ladder.level_offset(level);
            let upper_base = ladder.level_offset(level + 1);
            for k in 0..ladder.level_segments(level) {
                let lower_next = if k + 1 < lower_len { k + 1 } else { 0 };
                let near = 2 * k;
                let mid = 2 * k + 1;
                let far = if mid + 1 < upper_len { mid + 1 } else { 0 };
                let corner = to_index(lower_base + k)?;
                let corner_next = to_index(lower_base + lower_next)?;
                let top = to_index(upper_base + far)?;
                let middle = to_index(upper_base + mid)?;
                let bottom = to_index(upper_base + near)?;
                indices.extend_from_slice(&[corner, corner_next, top]);
                indices.extend_from_slice(&[corner, top, middle]);
                indices.extend_from_slice(&[corner, middle, bottom]);
            }
        }

        orient_triangles(&mut indices, &positions, &normals)?;
        let (interior_edges, boundary_edges) =
            validate_layered(&indices, ladder, delta, counts.vertices, scratch)?;
        if indices.len() != counts.edge_slots {
            return Err(DcMultiLevelError::CrackDetected);
        }
        Ok(Self {
            sheet: Sheet::Layered {
                positions,
                normals,
                indices,
            },
            stats: DcMultiLevelStats {
                levels: delta,
                coarse_vertices: coarse.len(),
                fine_vertices: fine.len(),
                synthetic_vertices: counts.synthetic,
                vertices: counts.vertices,
                segments,
                triangles: counts.triangles,
                interior_edges,
                boundary_edges,
                work_units: counts.work_units,
                peak_bytes: counts.peak_bytes,
            },
            seam,
            ladder,
        })
    }

    /// Delegates a `|ΔLOD| == 1` seam to the shipped 2:1 implementation.
    fn build_adjacent(
        seam: DcMultiLevelSeam,
        coarse: &DcTransitionRail,
        fine: &DcTransitionRail,
        limits: DcMultiLevelLimits,
        scratch: &mut DcMultiLevelScratch,
    ) -> Result<Self, DcMultiLevelError> {
        let adjacent = seam
            .single_level()
            .ok_or(DcMultiLevelError::LodDeltaNotAdjacent)?;
        let inner = DcLodTransition::build_with_scratch(
            adjacent,
            coarse,
            fine,
            limits.adjacent(),
            &mut scratch.adjacent,
        )
        .map_err(DcMultiLevelError::from)?;
        let stats = inner.stats();
        Ok(Self {
            stats: DcMultiLevelStats {
                levels: 1,
                coarse_vertices: stats.coarse_vertices,
                fine_vertices: stats.fine_vertices,
                synthetic_vertices: 0,
                vertices: stats.vertices,
                segments: stats.segments,
                triangles: stats.triangles,
                interior_edges: stats.interior_edges,
                boundary_edges: stats.boundary_edges,
                work_units: stats.work_units,
                peak_bytes: stats.peak_bytes,
            },
            ladder: Ladder::new(stats.segments, coarse.is_closed()),
            sheet: Sheet::Adjacent(inner),
            seam,
        })
    }

    /// Output positions, parallel to [`normals`](Self::normals).
    pub fn positions(&self) -> &[[f32; 3]] {
        match &self.sheet {
            Sheet::Adjacent(inner) => inner.positions(),
            Sheet::Layered { positions, .. } => positions,
        }
    }

    /// Output normals, parallel to [`positions`](Self::positions).
    pub fn normals(&self) -> &[[f32; 3]] {
        match &self.sheet {
            Sheet::Adjacent(inner) => inner.normals(),
            Sheet::Layered { normals, .. } => normals,
        }
    }

    /// Triangle indices into [`positions`](Self::positions) and
    /// [`normals`](Self::normals), three per triangle.
    pub fn indices(&self) -> &[u32] {
        match &self.sheet {
            Sheet::Adjacent(inner) => inner.indices(),
            Sheet::Layered { indices, .. } => indices,
        }
    }

    /// Counts and deterministic work accounting for this sheet.
    pub const fn stats(&self) -> DcMultiLevelStats {
        self.stats
    }

    /// The seam this sheet was built for.
    pub const fn seam(&self) -> DcMultiLevelSeam {
        self.seam
    }

    /// Number of bands, i.e. `seam.delta()`.
    pub const fn levels(&self) -> u32 {
        self.stats.levels
    }

    /// First output vertex of `level`, or `None` for `level > levels()`.
    ///
    /// Level `0` is the coarse rail, level `levels()` the fine rail, and every
    /// level in between is a generated ring owned by this sheet.
    pub fn level_vertex_offset(&self, level: u32) -> Option<usize> {
        if level > self.stats.levels {
            return None;
        }
        Some(self.ladder.level_offset(level))
    }

    /// Number of vertices on `level`, or `None` for `level > levels()`.
    pub fn level_vertices(&self, level: u32) -> Option<usize> {
        if level > self.stats.levels {
            return None;
        }
        Some(self.ladder.level_len(level))
    }

    /// Number of segments on `level`, or `None` for `level > levels()`.
    ///
    /// Level `i` spans `2^i * segments` bands segments, and level `levels()` is
    /// the fine rail's own segment count.
    pub fn level_segments(&self, level: u32) -> Option<usize> {
        if level > self.stats.levels {
            return None;
        }
        Some(self.ladder.level_segments(level))
    }

    /// Appends the sheet to an existing vertex/index stream and returns the base
    /// vertex index the appended triangles refer to.
    ///
    /// The stream layout matches [`DualContouringMesh`]: positions and normals
    /// are parallel arrays of `[f32; 3]`, and indices address both. Capacity is
    /// reserved before anything is pushed, so a failed append leaves the targets
    /// untouched.
    ///
    /// [`DualContouringMesh`]: crate::DualContouringMesh
    ///
    /// # Errors
    ///
    /// Returns [`DcMultiLevelError::TargetMismatch`] when `positions` and
    /// `normals` are not the same length, [`DcMultiLevelError::IndexOverflow`]
    /// when the existing vertices plus this sheet would need an index above
    /// `u32::MAX`, and [`DcMultiLevelError::AllocationFailed`] when a reservation
    /// is rejected.
    pub fn append_to(
        &self,
        positions: &mut Vec<[f32; 3]>,
        normals: &mut Vec<[f32; 3]>,
        indices: &mut Vec<u32>,
    ) -> Result<u32, DcMultiLevelError> {
        match &self.sheet {
            Sheet::Adjacent(inner) => inner
                .append_to(positions, normals, indices)
                .map_err(DcMultiLevelError::from),
            Sheet::Layered {
                positions: local_positions,
                normals: local_normals,
                indices: local_indices,
            } => append_sheet(
                local_positions,
                local_normals,
                local_indices,
                positions,
                normals,
                indices,
            ),
        }
    }

    /// Appends only the index stream, rebased onto `base_vertex`.
    ///
    /// Use this when the sheet's vertices are already present in the target
    /// stream at `base_vertex..base_vertex + stats().vertices`. The highest
    /// rebased index is verified before a single index is pushed.
    ///
    /// # Errors
    ///
    /// Returns [`DcMultiLevelError::IndexOverflow`] when `base_vertex` plus any
    /// local index exceeds `u32::MAX`, and
    /// [`DcMultiLevelError::AllocationFailed`] when a reservation is rejected.
    pub fn append_into(
        &self,
        indices: &mut Vec<u32>,
        base_vertex: u32,
    ) -> Result<(), DcMultiLevelError> {
        match &self.sheet {
            Sheet::Adjacent(inner) => inner
                .append_into(indices, base_vertex)
                .map_err(DcMultiLevelError::from),
            Sheet::Layered { indices: local, .. } => append_indices(local, indices, base_vertex),
        }
    }
}

/// Derives every count of a `d`-band ladder with checked arithmetic.
fn derive_counts(
    segments: usize,
    delta: u32,
    extra: usize,
) -> Result<MultiLevelCounts, DcMultiLevelError> {
    let mut vertices = 0usize;
    let mut triangles = 0usize;
    let mut synthetic = 0usize;
    let mut work_units = 0usize;
    for level in 0..=delta {
        let scale = 1usize
            .checked_shl(level)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        let level_segments = segments
            .checked_mul(scale)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        let level_vertices = level_segments
            .checked_add(extra)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        vertices = vertices
            .checked_add(level_vertices)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        if level > 0 && level < delta {
            synthetic = synthetic
                .checked_add(level_vertices)
                .ok_or(DcMultiLevelError::SizeOverflow)?;
        }
        if level == delta {
            break;
        }
        let next_scale = 1usize
            .checked_shl(level + 1)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        let next_vertices = segments
            .checked_mul(next_scale)
            .and_then(|count| count.checked_add(extra))
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        let band_triangles = level_segments
            .checked_mul(3)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        triangles = triangles
            .checked_add(band_triangles)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        let pair_vertices = level_vertices
            .checked_add(next_vertices)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        let mut band_work = level_segments
            .checked_mul(8)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
        band_work = add_mul(band_work, pair_vertices, 2)?;
        band_work = add_mul(band_work, band_triangles, 27)?;
        work_units = work_units
            .checked_add(band_work)
            .ok_or(DcMultiLevelError::SizeOverflow)?;
    }
    let edge_slots = triangles
        .checked_mul(3)
        .ok_or(DcMultiLevelError::SizeOverflow)?;
    let mut peak_bytes = vertices
        .checked_mul(24)
        .ok_or(DcMultiLevelError::SizeOverflow)?;
    peak_bytes = add_mul(peak_bytes, edge_slots, 4)?;
    peak_bytes = add_mul(peak_bytes, edge_slots, 16)?;
    Ok(MultiLevelCounts {
        vertices,
        triangles,
        edge_slots,
        synthetic,
        work_units,
        peak_bytes,
    })
}

/// `total + factor * multiplier`, checked.
fn add_mul(total: usize, factor: usize, multiplier: usize) -> Result<usize, DcMultiLevelError> {
    match factor.checked_mul(multiplier) {
        Some(product) => total
            .checked_add(product)
            .ok_or(DcMultiLevelError::SizeOverflow),
        None => Err(DcMultiLevelError::SizeOverflow),
    }
}

fn reserve<T>(count: usize) -> Result<Vec<T>, DcMultiLevelError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| DcMultiLevelError::AllocationFailed)?;
    Ok(buffer)
}

fn to_index(index: usize) -> Result<u32, DcMultiLevelError> {
    u32::try_from(index).map_err(|_| DcMultiLevelError::SizeOverflow)
}

/// Rejects a non-finite, out-of-range, or zero-normal vertex.
fn check_vertex(
    position: &[f32; 3],
    normal: &[f32; 3],
    max_abs_coordinate: f32,
) -> Result<(), DcMultiLevelError> {
    for coordinate in position {
        if !coordinate.is_finite() {
            return Err(DcMultiLevelError::NonFiniteVertex);
        }
        if coordinate.abs() > max_abs_coordinate {
            return Err(DcMultiLevelError::CoordinateRange);
        }
    }
    let mut normal_sq = 0.0f32;
    for component in normal {
        if !component.is_finite() {
            return Err(DcMultiLevelError::NonFiniteVertex);
        }
        normal_sq += component * component;
    }
    if normal_sq <= 0.0 || !normal_sq.is_finite() {
        return Err(DcMultiLevelError::DegenerateNormal);
    }
    Ok(())
}

/// Component-wise linear blend, evaluated identically on every rebuild.
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|axis| a[axis] + (b[axis] - a[axis]) * t)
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
) -> Result<(), DcMultiLevelError> {
    for triangle in indices.chunks_exact_mut(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
        let pa = positions[a as usize].map(f64::from);
        let pb = positions[b as usize].map(f64::from);
        let pc = positions[c as usize].map(f64::from);
        let mut face = cross(sub(pb, pa), sub(pc, pa));
        let mut squared = dot(face, face);
        if !squared.is_finite() || squared <= 1.0e-24 {
            return Err(DcMultiLevelError::DegenerateTriangle);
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
            return Err(DcMultiLevelError::InconsistentOrientation);
        }
    }
    Ok(())
}

/// Verifies the sheet is one manifold strip bounded by the two rails and the end
/// ladders.
///
/// Since each band is a fan over its lower level, the expected topology is known
/// in advance: the coarse rail, the fine rail, and `levels` ladder
/// cross-sections per open end are the only boundary edges, and every other edge
/// belongs to exactly two triangles traversed in opposite directions. Any
/// deviation means a visible crack, so it is reported instead of published.
fn validate_layered(
    indices: &[u32],
    ladder: Ladder,
    delta: u32,
    vertices: usize,
    scratch: &mut DcMultiLevelScratch,
) -> Result<(usize, usize), DcMultiLevelError> {
    for &index in indices {
        if index as usize >= vertices {
            return Err(DcMultiLevelError::CrackDetected);
        }
    }
    scratch.directed.clear();
    scratch.undirected.clear();
    scratch
        .directed
        .try_reserve(indices.len())
        .map_err(|_| DcMultiLevelError::AllocationFailed)?;
    scratch
        .undirected
        .try_reserve(indices.len())
        .map_err(|_| DcMultiLevelError::AllocationFailed)?;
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
                    return Err(DcMultiLevelError::InconsistentOrientation);
                }
                interior += 1;
            }
            _ => return Err(DcMultiLevelError::CrackDetected),
        }
        start = end;
    }

    let fine_segments = ladder.level_segments(delta);
    let mut expected = ladder
        .segments
        .checked_add(fine_segments)
        .ok_or(DcMultiLevelError::SizeOverflow)?;
    if ladder.extra != 0 {
        expected = add_mul(expected, delta as usize, 2)?;
    }
    if boundary != expected {
        return Err(DcMultiLevelError::CrackDetected);
    }

    let coarse_len = ladder.level_len(0);
    for k in 0..ladder.segments {
        let next = if k + 1 < coarse_len { k + 1 } else { 0 };
        require_boundary_edge(scratch, k, next)?;
    }
    let fine_base = ladder.level_offset(delta);
    let fine_len = ladder.level_len(delta);
    for j in 0..fine_segments {
        let next = if j + 1 < fine_len { j + 1 } else { 0 };
        require_boundary_edge(scratch, fine_base + j, fine_base + next)?;
    }
    if ladder.extra != 0 {
        for level in 0..delta {
            let lower = ladder.level_offset(level);
            let upper = ladder.level_offset(level + 1);
            require_boundary_edge(scratch, lower, upper)?;
            let lower_last = lower + ladder.level_len(level) - 1;
            let upper_last = upper + ladder.level_len(level + 1) - 1;
            require_boundary_edge(scratch, lower_last, upper_last)?;
        }
    }
    Ok((interior, boundary))
}

fn require_boundary_edge(
    scratch: &DcMultiLevelScratch,
    a: usize,
    b: usize,
) -> Result<(), DcMultiLevelError> {
    let high = u32::try_from(a.max(b)).map_err(|_| DcMultiLevelError::SizeOverflow)?;
    let low = u32::try_from(a.min(b)).map_err(|_| DcMultiLevelError::SizeOverflow)?;
    if count_key(&scratch.undirected, edge_key(low, high)) != 1 {
        return Err(DcMultiLevelError::CrackDetected);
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

/// Appends a layered sheet, mirroring the shipped 2:1 append semantics.
fn append_sheet(
    local_positions: &[[f32; 3]],
    local_normals: &[[f32; 3]],
    local_indices: &[u32],
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    indices: &mut Vec<u32>,
) -> Result<u32, DcMultiLevelError> {
    if positions.len() != normals.len() {
        return Err(DcMultiLevelError::TargetMismatch);
    }
    let base = positions.len() as u64;
    if base + local_positions.len() as u64 > u32::MAX as u64 + 1 {
        return Err(DcMultiLevelError::IndexOverflow);
    }
    let base_index = base as u32;
    positions
        .try_reserve(local_positions.len())
        .map_err(|_| DcMultiLevelError::AllocationFailed)?;
    normals
        .try_reserve(local_normals.len())
        .map_err(|_| DcMultiLevelError::AllocationFailed)?;
    indices
        .try_reserve(local_indices.len())
        .map_err(|_| DcMultiLevelError::AllocationFailed)?;
    for &index in local_indices {
        if base_index.checked_add(index).is_none() {
            return Err(DcMultiLevelError::IndexOverflow);
        }
    }
    positions.extend_from_slice(local_positions);
    normals.extend_from_slice(local_normals);
    for &index in local_indices {
        indices.push(base_index + index);
    }
    Ok(base_index)
}

/// Appends only a layered sheet's indices, rebased onto `base_vertex`.
fn append_indices(
    local_indices: &[u32],
    indices: &mut Vec<u32>,
    base_vertex: u32,
) -> Result<(), DcMultiLevelError> {
    let Some(highest) = local_indices.iter().copied().max() else {
        return Ok(());
    };
    if base_vertex.checked_add(highest).is_none() {
        return Err(DcMultiLevelError::IndexOverflow);
    }
    indices
        .try_reserve(local_indices.len())
        .map_err(|_| DcMultiLevelError::AllocationFailed)?;
    for &index in local_indices {
        indices.push(base_vertex + index);
    }
    Ok(())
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
