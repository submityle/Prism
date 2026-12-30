//! Cross-face (cube-sphere) seam welding.
//!
//! [`crate::dc_lod_multilevel`] and [`crate::dc_lod_transition`] close the seam
//! *inside* one cube-sphere face: one parameter domain, one sampling convention,
//! one lattice. The six faces are independent parameter domains, so the same
//! spherical point on a shared cube edge carries two different
//! [`DcFaceParam`]s, and the two faces walk that edge in possibly opposite
//! directions. Welding the two meshes there needs three things this module
//! supplies:
//!
//! 1. a total edge-pairing function `(face, edge) -> (face, edge, orientation)`
//!    ([`face_seam_neighbor`]), including the 90° `u`/`v` transpose and the
//!    mirror flip along the edge;
//! 2. an exact, epsilon-free parameter transform between the two edges
//!    ([`SeamParam`], [`FaceSeamNeighbor::map_param`],
//!    [`FaceSeamNeighbor::map_lattice`]);
//! 3. a [`weld_face_seam`] that emits *one* vertex per shared spherical point
//!    and hands each face the index of that vertex, so a crack across the seam
//!    is structurally impossible rather than merely unlikely.
//!
//! # Why integers
//!
//! Everything along the edge is an exact integer lattice: a row at LOD `L` has
//! `2^L + 1` samples, sample `i` sits at face parameter `2i / 2^L - 1`, and
//! [`SeamParam`] stores that as a `u32` fraction with [`FACE_SEAM_PARAM_BITS`]
//! fractional bits. Reversal is `ONE - t`, which is a bitwise involution for
//! *every* representable value, so `A -> B -> A` is checked by bit equality, not
//! by a tolerance. The pairing itself is re-derived from the cube geometry (see
//! `docs/face_seam_design_zh.md` §4) and agrees with the shipped
//! `src/tile.rs` cross-face table on all 24 directed edges.
//!
//! # Two topologies, chosen by the caller
//!
//! * [`weld_face_seam`] pools the *finer* of the two rows and identifies the
//!   coarse row's samples with the fine row's samples. Both faces then index the
//!   same vertices: the equal-LOD case is fully 1:1 shared, and a mixed-LOD seam
//!   conforms the coarse boundary onto the fine lattice. No triangle is emitted,
//!   because none is needed.
//! * [`bridge_face_seam`] keeps both rows and fills the band between them with
//!   the shipped multi-level ladder. This is the shipped rule for two *distinct*
//!   polylines (the dual-contouring case, where the two blocks' boundary
//!   vertices are different optimised points near the same seam).
//!
//! The shipped stitchers reject zero-area triangles by contract, so a bridge over
//! two exactly coincident rows is refused with
//! [`FaceSeamError::DegenerateTriangle`]; that is the case the weld exists for.
//! The module never guesses which one the caller wants.
//!
//! # Budgets
//!
//! Every allocation is preceded by a closed-form count checked against
//! [`FaceSeamLimits`], and every fallible step returns a [`FaceSeamError`].
//! [`DcMultiLevelError`] is mapped one-to-one through [`From`] so the existing
//! enums are not widened.

use alloc::vec::Vec;

use crate::cube_sphere::CubeFace;
use crate::dc_lod_multilevel::{
    DcMultiLevelError, DcMultiLevelLimits, DcMultiLevelSeam, DcMultiLevelTransition,
    DC_MULTILEVEL_MAX_DELTA,
};
use crate::dc_lod_transition::{DcFaceParam, DcTransitionRail, DcTransitionRailVertex};
use crate::tile::TileEdge;

/// Number of fractional bits in a [`SeamParam`].
pub const FACE_SEAM_PARAM_BITS: u32 = 30;

/// The [`SeamParam`] raw value that denotes the far end of an edge (`1.0`).
pub const FACE_SEAM_PARAM_ONE: u32 = 1 << FACE_SEAM_PARAM_BITS;

/// Highest LOD a [`FaceSeamRow`] may declare.
///
/// Equal to the crate's [`MAX_TILE_LEVEL`](crate::tile::MAX_TILE_LEVEL) so that
/// every representable tile row is also a representable seam row.
pub const FACE_SEAM_MAX_LOD: u32 = 30;

/// Largest LOD distance [`weld_face_seam`] and [`bridge_face_seam`] accept.
pub const FACE_SEAM_MAX_DELTA: u32 = DC_MULTILEVEL_MAX_DELTA;

/// An exact fixed-point parameter along one cube-sphere face edge.
///
/// The value is `raw / 2^30` in `[0, 1]`. Both ends are exact, and every LOD
/// lattice up to [`FACE_SEAM_MAX_LOD`] is representable without rounding, so a
/// lattice point of either side of a seam maps to the other side's lattice point
/// exactly ([`SeamParam::from_lattice`], [`SeamParam::to_lattice`]).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SeamParam(u32);

impl SeamParam {
    /// The start of the edge (`0.0`).
    pub const ZERO: Self = Self(0);

    /// The end of the edge (`1.0`).
    pub const ONE: Self = Self(FACE_SEAM_PARAM_ONE);

    /// Wraps a raw fixed-point value, or `None` when it exceeds `1.0`.
    pub const fn new(raw: u32) -> Option<Self> {
        if raw <= FACE_SEAM_PARAM_ONE {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Returns the raw fixed-point value.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Reads the parameter at lattice index `index` of a `segments`-cell edge.
    ///
    /// # Errors
    ///
    /// [`FaceSeamError::ParamNotRepresentable`] when `segments` is zero, is not a
    /// power of two, exceeds `2^FACE_SEAM_PARAM_BITS`, or when `index` is past the
    /// far end of the edge.
    pub fn from_lattice(index: u32, segments: u32) -> Result<Self, FaceSeamError> {
        let step = lattice_step(segments)?;
        if index > segments {
            return Err(FaceSeamError::ParamNotRepresentable);
        }
        let raw = index
            .checked_mul(step)
            .ok_or(FaceSeamError::ParamNotRepresentable)?;
        Self::new(raw).ok_or(FaceSeamError::ParamNotRepresentable)
    }

    /// Converts back to a lattice index of a `segments`-cell edge.
    ///
    /// The conversion is only defined when the value really is a lattice point,
    /// so it never rounds.
    ///
    /// # Errors
    ///
    /// [`FaceSeamError::ParamNotRepresentable`] when `segments` is not a power of
    /// two within range, or when the parameter falls between two lattice points.
    pub fn to_lattice(self, segments: u32) -> Result<u32, FaceSeamError> {
        let step = lattice_step(segments)?;
        if !self.0.is_multiple_of(step) {
            return Err(FaceSeamError::ParamNotRepresentable);
        }
        Ok(self.0 / step)
    }

    /// Mirrors the parameter to the opposite end of the same edge.
    ///
    /// `t.reversed().reversed() == t` holds bitwise for every representable
    /// value, because `2^30 - (2^30 - t) == t` in `u32`.
    pub const fn reversed(self) -> Self {
        Self(FACE_SEAM_PARAM_ONE - self.0)
    }

    /// Reports whether the parameter is one of the two edge corners.
    pub const fn is_corner(self) -> bool {
        self.0 == 0 || self.0 == FACE_SEAM_PARAM_ONE
    }
}

/// The face-UV axis a cube edge runs along.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FaceAxis {
    /// The `u` axis: [`TileEdge::South`] and [`TileEdge::North`] vary `u`.
    U,
    /// The `v` axis: [`TileEdge::West`] and [`TileEdge::East`] vary `v`.
    V,
}

/// One oriented edge of one cube-sphere face.
///
/// A seam row's samples run corner to corner in the order the shipped
/// `planet_mesh` sampler emits them: `+v` for a `West`/`East` edge and `+u` for a
/// `South`/`North` edge, so sample `i` of an `L`-LOD row is exactly
/// [`FaceEdge::param`]`(i, 2^L)`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FaceEdge {
    face: CubeFace,
    edge: TileEdge,
}

impl FaceEdge {
    /// Pairs one face with one of its four edges.
    pub const fn new(face: CubeFace, edge: TileEdge) -> Self {
        Self { face, edge }
    }

    /// The face this edge belongs to.
    pub const fn face(self) -> CubeFace {
        self.face
    }

    /// The edge of that face.
    pub const fn edge(self) -> TileEdge {
        self.edge
    }

    /// Reports whether this is the face's positive edge (`East` or `North`).
    pub const fn is_positive(self) -> bool {
        matches!(self.edge, TileEdge::East | TileEdge::North)
    }

    /// The axis the samples run along.
    pub const fn axis(self) -> FaceAxis {
        edge_axis(self.edge)
    }

    /// The lattice index of the axis this edge holds constant.
    pub const fn constant_index(self, segments: u32) -> u32 {
        if self.is_positive() {
            segments
        } else {
            0
        }
    }

    /// The face parameter of sample `index` on a `segments`-cell edge.
    ///
    /// # Errors
    ///
    /// [`FaceSeamError::ParamNotRepresentable`] when `index` is past the far end.
    pub fn param(self, index: u32, segments: u32) -> Result<DcFaceParam, FaceSeamError> {
        if index > segments {
            return Err(FaceSeamError::ParamNotRepresentable);
        }
        let constant = self.constant_index(segments);
        Ok(match self.axis() {
            FaceAxis::U => DcFaceParam::new(index, constant),
            FaceAxis::V => DcFaceParam::new(constant, index),
        })
    }
}

/// How a neighbor face's edge parameter is derived from this face's.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SeamOrientation {
    transposed: bool,
    reversed: bool,
}

impl SeamOrientation {
    /// Records a transpose and a mirror choice.
    pub const fn new(transposed: bool, reversed: bool) -> Self {
        Self {
            transposed,
            reversed,
        }
    }

    /// Whether the two edges run along different face axes, so the seam
    /// parameter changes axis and the two rows are 90° transposed.
    pub const fn transposed(self) -> bool {
        self.transposed
    }

    /// Whether the neighbor walks the shared edge in the opposite direction.
    pub const fn reversed(self) -> bool {
        self.reversed
    }

    /// Whether the shared samples line up index for index on the same axis.
    pub const fn is_identity(self) -> bool {
        !self.transposed && !self.reversed
    }
}

/// The face edge paired with a given face edge, plus its orientation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FaceSeamNeighbor {
    face: CubeFace,
    edge: TileEdge,
    orientation: SeamOrientation,
}

impl FaceSeamNeighbor {
    /// The neighboring face.
    pub const fn face(self) -> CubeFace {
        self.face
    }

    /// The edge of the neighboring face that coincides with the source edge.
    pub const fn edge(self) -> TileEdge {
        self.edge
    }

    /// The neighbor edge as a [`FaceEdge`].
    pub const fn face_edge(self) -> FaceEdge {
        FaceEdge::new(self.face, self.edge)
    }

    /// How the neighbor's parameters relate to the source's.
    pub const fn orientation(self) -> SeamOrientation {
        self.orientation
    }

    /// Maps a source-edge parameter onto the neighbor edge.
    ///
    /// The map is an exact involution: reversing twice is the identity on the
    /// raw `u32`, and the axis change is carried by [`FaceSeamNeighbor::edge`],
    /// so `map_param` composed with the inverse pairing returns the input bits.
    pub const fn map_param(self, param: SeamParam) -> SeamParam {
        if self.orientation.reversed {
            param.reversed()
        } else {
            param
        }
    }

    /// Maps a source lattice index onto a neighbor lattice index.
    ///
    /// With `ratio = neighbor_segments / source_segments` the neighbor index is
    /// `index * ratio`, mirrored to `neighbor_segments - index * ratio` when the
    /// pairing is reversed.
    ///
    /// # Errors
    ///
    /// [`FaceSeamError::ParamNotRepresentable`] when either lattice is not a
    /// power of two within range, when `index` is past the end of the source
    /// edge, or when the mirrored index is not a neighbor lattice point (the
    /// neighbor lattice must contain the source lattice).
    pub fn map_lattice(
        self,
        index: u32,
        source_segments: u32,
        neighbor_segments: u32,
    ) -> Result<u32, FaceSeamError> {
        let param = SeamParam::from_lattice(index, source_segments)?;
        self.map_param(param).to_lattice(neighbor_segments)
    }
}

/// Returns the face edge paired with `source`, and how the two line up.
///
/// The function is total over all 24 directed face edges and involutive: the
/// pairing of the pairing is the original edge. `reversed` is derived from the
/// cube geometry because the `+u`/`+v` sampling order of the two faces is fixed
/// by the shipped `cube_sphere` mapping; `transposed` follows from the two edge
/// labels alone, so it cannot drift from the table.
pub fn face_seam_neighbor(source: FaceEdge) -> FaceSeamNeighbor {
    use CubeFace::{NegativeX, NegativeY, NegativeZ, PositiveX, PositiveY, PositiveZ};
    use TileEdge::{East, North, South, West};
    let (face, edge, reversed) = match (source.face(), source.edge()) {
        (PositiveX, West) => (PositiveZ, East, false),
        (PositiveX, East) => (NegativeZ, West, false),
        (PositiveX, South) => (NegativeY, East, true),
        (PositiveX, North) => (PositiveY, East, false),
        (NegativeX, West) => (NegativeZ, East, false),
        (NegativeX, East) => (PositiveZ, West, false),
        (NegativeX, South) => (NegativeY, West, false),
        (NegativeX, North) => (PositiveY, West, true),
        (PositiveY, West) => (NegativeX, North, true),
        (PositiveY, East) => (PositiveX, North, false),
        (PositiveY, South) => (PositiveZ, North, false),
        (PositiveY, North) => (NegativeZ, North, true),
        (NegativeY, West) => (NegativeX, South, false),
        (NegativeY, East) => (PositiveX, South, true),
        (NegativeY, South) => (NegativeZ, South, true),
        (NegativeY, North) => (PositiveZ, South, false),
        (PositiveZ, West) => (NegativeX, East, false),
        (PositiveZ, East) => (PositiveX, West, false),
        (PositiveZ, South) => (NegativeY, North, false),
        (PositiveZ, North) => (PositiveY, South, false),
        (NegativeZ, West) => (PositiveX, East, false),
        (NegativeZ, East) => (NegativeX, West, false),
        (NegativeZ, South) => (NegativeY, South, true),
        (NegativeZ, North) => (PositiveY, North, true),
    };
    FaceSeamNeighbor {
        face,
        edge,
        orientation: SeamOrientation::new(edge_axis(source.edge()) != edge_axis(edge), reversed),
    }
}

/// One seam sample: a spherical position and its outlook normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSeamVertex {
    /// Position in the mesh's local frame, in metres.
    pub position: [f32; 3],
    /// Outlook normal in the dual-contouring encoding; normalised by the weld.
    pub normal: [f32; 3],
}

/// One face edge sampled at a single LOD, corner to corner.
///
/// A row covers the whole cube edge, so it has exactly `2^lod + 1` samples and
/// sample `i` is the spherical point at [`FaceEdge::param`]`(i, 2^lod)`. Partial
/// (tile-sized) sub-rows are deliberately out of scope: the transform is a pure
/// integer map, so a caller that splits a face into several tiles per edge can
/// apply it per sub-row without a second implementation.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceSeamRow {
    edge: FaceEdge,
    lod: u32,
    vertices: Vec<FaceSeamVertex>,
}

impl FaceSeamRow {
    /// Builds a validated row.
    ///
    /// # Errors
    ///
    /// [`FaceSeamError::LodOutOfRange`] when `lod` exceeds
    /// [`FACE_SEAM_MAX_LOD`], [`FaceSeamError::RowDoesNotCoverEdge`] when the
    /// vertex count is not `2^lod + 1`, [`FaceSeamError::NonFiniteVertex`] when a
    /// position or normal is not finite, and
    /// [`FaceSeamError::DegenerateNormal`] when a normal has zero length.
    pub fn new(
        edge: FaceEdge,
        lod: u32,
        vertices: Vec<FaceSeamVertex>,
    ) -> Result<Self, FaceSeamError> {
        if lod > FACE_SEAM_MAX_LOD {
            return Err(FaceSeamError::LodOutOfRange);
        }
        let expected = (1usize << lod) + 1;
        if vertices.len() != expected {
            return Err(FaceSeamError::RowDoesNotCoverEdge);
        }
        for vertex in &vertices {
            if !vertex.position.iter().all(|value| value.is_finite())
                || !vertex.normal.iter().all(|value| value.is_finite())
            {
                return Err(FaceSeamError::NonFiniteVertex);
            }
            let length = length3(vertex.normal);
            if !length.is_finite() || length <= 0.0 {
                return Err(FaceSeamError::DegenerateNormal);
            }
        }
        Ok(Self {
            edge,
            lod,
            vertices,
        })
    }

    /// The edge this row samples.
    pub const fn edge(&self) -> FaceEdge {
        self.edge
    }

    /// The LOD of the row.
    pub const fn lod(&self) -> u32 {
        self.lod
    }

    /// The number of cells along the edge, `2^lod`.
    pub fn segments(&self) -> u32 {
        1u32 << self.lod
    }

    /// The samples, corner to corner.
    pub fn vertices(&self) -> &[FaceSeamVertex] {
        &self.vertices
    }
}

/// Admission budgets for one weld or bridge.
///
/// Every field is checked before any allocation. `max_triangles` and
/// `max_delta` are only exercised by [`bridge_face_seam`]; the weld emits no
/// triangle. `max_seam_gap` and `min_normal_cos` are only exercised by the weld;
/// a bridge requires two distinct polylines, so a gap there is expected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSeamLimits {
    /// Largest accepted output vertex count.
    pub max_vertices: usize,
    /// Largest accepted bridge triangle count.
    pub max_triangles: usize,
    /// Largest accepted work-unit budget.
    pub max_work_units: usize,
    /// Largest accepted peak byte budget.
    pub max_bytes: usize,
    /// Largest accepted absolute position component, and it must be finite and
    /// positive.
    pub max_abs_coordinate: f32,
    /// Largest accepted distance between the two sides of one shared spherical
    /// point, in metres.
    pub max_seam_gap: f32,
    /// Smallest accepted cosine between the two sides' normals at one shared
    /// point; `1.0` demands bitwise agreement after normalisation.
    pub min_normal_cos: f32,
}

/// Work and topology accounting for one weld or bridge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceSeamStats {
    /// LOD distance between the two rows.
    pub lod_delta: u32,
    /// Samples in the source row.
    pub source_vertices: usize,
    /// Samples in the neighbor row.
    pub neighbor_vertices: usize,
    /// Vertices in the pooled output.
    pub welded_vertices: usize,
    /// Vertices identified across the two faces (the coarse lattice's samples).
    pub shared_vertices: usize,
    /// Bridge triangles; zero for a weld.
    pub triangles: usize,
    /// Synthetic rings the ladder inserted; zero for a weld.
    pub synthetic_vertices: usize,
    /// Work units spent.
    pub work_units: usize,
    /// Peak bytes held while building.
    pub peak_bytes: usize,
    /// Largest distance measured between the two sides of a shared point.
    pub max_seam_gap: f32,
}

/// Failure of a seam weld, a seam bridge, or one of their admission checks.
///
/// The first group is specific to cross-face seams. The second group mirrors
/// [`DcMultiLevelError`] one-to-one through [`From`] so that a bridge can report
/// the shipped ladder's verdicts without widening that enum; the variants the
/// weld cannot reach are still present so the mapping stays total.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FaceSeamError {
    /// The row's LOD exceeds [`FACE_SEAM_MAX_LOD`].
    LodOutOfRange,
    /// The row's vertex count is not `2^lod + 1`.
    RowDoesNotCoverEdge,
    /// The second row is not on the edge paired with the first.
    FaceEdgeMismatch,
    /// A parameter has no exact representation on the requested lattice.
    ParamNotRepresentable,
    /// The two sides' positions at one shared point are farther apart than
    /// [`FaceSeamLimits::max_seam_gap`].
    SeamGapExceedsLimit,
    /// The two sides' normals at one shared point disagree by more than
    /// [`FaceSeamLimits::min_normal_cos`].
    NormalMismatch,
    /// A [`FaceSeamLimits`] field is non-finite or outside its domain.
    LimitsInvalid,
    /// The two rows share a LOD, so there is no band to bridge; use
    /// [`weld_face_seam`].
    LodDeltaZero,
    /// The LOD distance exceeds [`FACE_SEAM_MAX_DELTA`].
    LodDeltaTooLarge,
    /// The ladder's `max_delta` limit is below the requested distance.
    LodDeltaExceedsLimit,
    /// A coarse segment does not step exactly `2^delta` fine lattice units.
    NotPowerOfTwoSubdivision,
    /// A coarse segment does not step a single parameter axis.
    CoarseSegmentNotAxisAligned,
    /// A closed rail has an odd segment count.
    ClosedRailOddSegments,
    /// The two-to-one entry point needs a LOD distance of exactly one.
    LodDeltaNotAdjacent,
    /// The two-to-one stitcher rejected the rail subdivision.
    NotTwoToOne,
    /// A rail has too few vertices.
    InvalidRail,
    /// The two rails disagree on closure.
    RailMismatch,
    /// A position or normal is not finite.
    NonFiniteVertex,
    /// A normal has zero length.
    DegenerateNormal,
    /// A position exceeds the coordinate limit, or that limit is unusable.
    CoordinateRange,
    /// A count or index does not fit the target integer width.
    SizeOverflow,
    /// The vertex budget is exceeded.
    VertexLimit,
    /// The triangle budget is exceeded.
    TriangleLimit,
    /// The work budget is exceeded.
    WorkLimit,
    /// The byte budget is exceeded.
    ByteLimit,
    /// The allocator rejected a reservation.
    AllocationFailed,
    /// The bridge would emit a zero-area triangle, which happens when the two
    /// rows are the same polyline; that case is a weld.
    DegenerateTriangle,
    /// A bridge triangle disagrees with its vertex normals.
    InconsistentOrientation,
    /// The bridge topology is not a manifold strip.
    CrackDetected,
    /// Appending would need an index above `u32::MAX`.
    IndexOverflow,
    /// The append targets are not parallel.
    TargetMismatch,
}

impl From<DcMultiLevelError> for FaceSeamError {
    fn from(error: DcMultiLevelError) -> Self {
        match error {
            DcMultiLevelError::LodDeltaZero => Self::LodDeltaZero,
            DcMultiLevelError::LodDeltaTooLarge => Self::LodDeltaTooLarge,
            DcMultiLevelError::LodDeltaExceedsLimit => Self::LodDeltaExceedsLimit,
            DcMultiLevelError::NotPowerOfTwoSubdivision => Self::NotPowerOfTwoSubdivision,
            DcMultiLevelError::CoarseSegmentNotAxisAligned => Self::CoarseSegmentNotAxisAligned,
            DcMultiLevelError::ClosedRailOddSegments => Self::ClosedRailOddSegments,
            DcMultiLevelError::LodDeltaNotAdjacent => Self::LodDeltaNotAdjacent,
            DcMultiLevelError::NotTwoToOne => Self::NotTwoToOne,
            DcMultiLevelError::InvalidRail => Self::InvalidRail,
            DcMultiLevelError::RailMismatch => Self::RailMismatch,
            DcMultiLevelError::NonFiniteVertex => Self::NonFiniteVertex,
            DcMultiLevelError::DegenerateNormal => Self::DegenerateNormal,
            DcMultiLevelError::CoordinateRange => Self::CoordinateRange,
            DcMultiLevelError::SizeOverflow => Self::SizeOverflow,
            DcMultiLevelError::VertexLimit => Self::VertexLimit,
            DcMultiLevelError::TriangleLimit => Self::TriangleLimit,
            DcMultiLevelError::WorkLimit => Self::WorkLimit,
            DcMultiLevelError::ByteLimit => Self::ByteLimit,
            DcMultiLevelError::AllocationFailed => Self::AllocationFailed,
            DcMultiLevelError::DegenerateTriangle => Self::DegenerateTriangle,
            DcMultiLevelError::InconsistentOrientation => Self::InconsistentOrientation,
            DcMultiLevelError::CrackDetected => Self::CrackDetected,
            DcMultiLevelError::IndexOverflow => Self::IndexOverflow,
            DcMultiLevelError::TargetMismatch => Self::TargetMismatch,
        }
    }
}

/// One welded cross-face seam: a shared vertex pool plus each side's map into it.
///
/// The pool is the single authority for the seam vertices: whatever vertex
/// `source_to_welded[k]` names is the same vertex `neighbor_to_welded[m]` names
/// for the paired sample, so the two faces cannot drift apart there. Hand the
/// pool to both meshes (or [`FaceSeamWeld::append_to`] a copy of it) and replace
/// each side's seam-row indices with the mapped ones.
#[derive(Clone, Debug)]
pub struct FaceSeamWeld {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    source_to_welded: Vec<u32>,
    neighbor_to_welded: Vec<u32>,
    stats: FaceSeamStats,
}

impl FaceSeamWeld {
    /// Assembles a weld from finished parts.
    ///
    /// Every caller in this module builds the pool, the two index maps and the
    /// stats itself, so this constructor exists to let a sibling stitcher that
    /// speaks the same wiring contract ([`crate::stitch_face_seam`] and
    /// [`crate::stitch_face_corner`]) reuse the type and its accessors instead of
    /// publishing a second pool type.
    ///
    /// The caller owns the invariants: `normals.len() == positions.len()`, both
    /// maps index into `positions`, and `indices` index into the same pool.
    pub(crate) fn assemble(
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<u32>,
        source_to_welded: Vec<u32>,
        neighbor_to_welded: Vec<u32>,
        stats: FaceSeamStats,
    ) -> Self {
        Self {
            positions,
            normals,
            indices,
            source_to_welded,
            neighbor_to_welded,
            stats,
        }
    }

    /// Pooled positions, in metres.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Pooled normals, parallel to [`FaceSeamWeld::positions`].
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Bridge triangles; empty for a weld.
    pub fn patch_indices(&self) -> &[u32] {
        &self.indices
    }

    /// For each source-row sample, the pooled vertex index to use instead.
    pub fn source_to_welded(&self) -> &[u32] {
        &self.source_to_welded
    }

    /// For each neighbor-row sample, the pooled vertex index to use instead.
    pub fn neighbor_to_welded(&self) -> &[u32] {
        &self.neighbor_to_welded
    }

    /// Work and topology accounting.
    pub const fn stats(&self) -> FaceSeamStats {
        self.stats
    }

    /// LOD distance between the two rows.
    pub const fn lod_delta(&self) -> u32 {
        self.stats.lod_delta
    }

    /// Appends the pool and the bridge triangles to an existing stream, and
    /// returns the base index the appended triangles refer to.
    ///
    /// The stream layout matches [`DualContouringMesh`], so a block's extracted
    /// surface and a seam can share one draw stream. Capacity is reserved before
    /// anything is pushed, so a failed append leaves the targets untouched.
    ///
    /// [`DualContouringMesh`]: crate::DualContouringMesh
    ///
    /// # Errors
    ///
    /// [`FaceSeamError::TargetMismatch`] when `positions` and `normals` are not
    /// parallel, [`FaceSeamError::IndexOverflow`] when the result would need an
    /// index above `u32::MAX`, and [`FaceSeamError::AllocationFailed`] when a
    /// reservation is rejected.
    pub fn append_to(
        &self,
        positions: &mut Vec<[f32; 3]>,
        normals: &mut Vec<[f32; 3]>,
        indices: &mut Vec<u32>,
    ) -> Result<u32, FaceSeamError> {
        if positions.len() != normals.len() {
            return Err(FaceSeamError::TargetMismatch);
        }
        let base = positions.len() as u64;
        if base + self.positions.len() as u64 > u32::MAX as u64 + 1 {
            return Err(FaceSeamError::IndexOverflow);
        }
        let base_index = base as u32;
        positions
            .try_reserve(self.positions.len())
            .map_err(|_| FaceSeamError::AllocationFailed)?;
        normals
            .try_reserve(self.normals.len())
            .map_err(|_| FaceSeamError::AllocationFailed)?;
        indices
            .try_reserve(self.indices.len())
            .map_err(|_| FaceSeamError::AllocationFailed)?;
        for &index in &self.indices {
            if base_index.checked_add(index).is_none() {
                return Err(FaceSeamError::IndexOverflow);
            }
        }
        positions.extend_from_slice(&self.positions);
        normals.extend_from_slice(&self.normals);
        for &index in &self.indices {
            let rebased = base_index
                .checked_add(index)
                .ok_or(FaceSeamError::IndexOverflow)?;
            indices.push(rebased);
        }
        Ok(base_index)
    }
}

/// Welds two face rows into one shared vertex pool.
///
/// The pool is the *finer* of the two rows, so with equal LODs every sample is
/// identified 1:1 and with a LOD distance of `d` the coarse row's samples
/// conform onto the fine lattice through the pairing. Both sides then index the
/// same vertex for every shared spherical point, which is what makes a crack
/// across the seam structurally impossible: there is no second position to
/// disagree with. No triangle is emitted.
///
/// The pooled normal of a shared point is the unit bisector of the two sides'
/// normals, so both faces shade the seam identically; a fine-lattice sample that
/// only one face carries keeps that face's own normal.
///
/// # Errors
///
/// [`FaceSeamError::LimitsInvalid`] for an unusable budget,
/// [`FaceSeamError::FaceEdgeMismatch`] when `neighbor` is not on the paired edge,
/// [`FaceSeamError::CoordinateRange`] for a position past the coordinate limit,
/// [`FaceSeamError::LodDeltaTooLarge`] past [`FACE_SEAM_MAX_DELTA`],
/// [`FaceSeamError::SeamGapExceedsLimit`] /
/// [`FaceSeamError::NormalMismatch`] when the two sides disagree at a shared
/// point, and the vertex/work/byte limits when the pool does not fit.
pub fn weld_face_seam(
    source: &FaceSeamRow,
    neighbor: &FaceSeamRow,
    limits: FaceSeamLimits,
) -> Result<FaceSeamWeld, FaceSeamError> {
    check_limits(&limits)?;
    admit_pairing(source, neighbor)?;
    check_coordinates(source, &limits)?;
    check_coordinates(neighbor, &limits)?;
    let delta = source.lod().abs_diff(neighbor.lod());
    if delta > FACE_SEAM_MAX_DELTA {
        return Err(FaceSeamError::LodDeltaTooLarge);
    }

    // The finer row is the pool. On a tie the source wins, so a same-LOD weld
    // keeps the source's sample order.
    let coarse_is_source = source.lod() < neighbor.lod();
    let (coarse, fine) = if coarse_is_source {
        (source, neighbor)
    } else {
        (neighbor, source)
    };
    let coarse_pairs = face_seam_neighbor(coarse.edge());
    if coarse_pairs.face_edge() != fine.edge() {
        return Err(FaceSeamError::FaceEdgeMismatch);
    }
    let coarse_segments = coarse.segments();
    let fine_segments = fine.segments();
    let pool_len = fine.vertices().len();
    let shared = coarse_segments as usize + 1;

    // Admission, before anything is allocated.
    let work_units = pool_len
        .checked_mul(8)
        .and_then(|count| {
            shared
                .checked_mul(8)
                .and_then(|share| count.checked_add(share))
        })
        .ok_or(FaceSeamError::SizeOverflow)?;
    let peak_bytes = pool_len
        .checked_mul(48)
        .and_then(|bytes| {
            source
                .vertices()
                .len()
                .checked_add(neighbor.vertices().len())
                .and_then(|samples| samples.checked_mul(4))
                .and_then(|maps| bytes.checked_add(maps))
        })
        .ok_or(FaceSeamError::SizeOverflow)?;
    if pool_len > limits.max_vertices || pool_len as u64 > u32::MAX as u64 + 1 {
        return Err(FaceSeamError::VertexLimit);
    }
    if work_units > limits.max_work_units {
        return Err(FaceSeamError::WorkLimit);
    }
    if peak_bytes > limits.max_bytes {
        return Err(FaceSeamError::ByteLimit);
    }

    let mut positions: Vec<[f32; 3]> = Vec::new();
    positions
        .try_reserve(pool_len)
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    let mut normals: Vec<[f32; 3]> = Vec::new();
    normals
        .try_reserve(pool_len)
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    let mut source_to_welded: Vec<u32> = Vec::new();
    source_to_welded
        .try_reserve(source.vertices().len())
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    let mut neighbor_to_welded: Vec<u32> = Vec::new();
    neighbor_to_welded
        .try_reserve(neighbor.vertices().len())
        .map_err(|_| FaceSeamError::AllocationFailed)?;

    // The pool starts as the fine row, which is the source row on a tie.
    for vertex in fine.vertices() {
        positions.push(vertex.position);
        normals.push(normalized(vertex.normal)?);
    }

    let mut max_seam_gap = 0.0f32;
    let mut coarse_map = Vec::<u32>::new();
    coarse_map
        .try_reserve(shared)
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    for (index, vertex) in coarse.vertices().iter().enumerate() {
        let target =
            coarse_pairs.map_lattice(index as u32, coarse_segments, fine_segments)? as usize;
        let pooled = fine
            .vertices()
            .get(target)
            .ok_or(FaceSeamError::ParamNotRepresentable)?;
        let gap = distance3(vertex.position, pooled.position);
        if !gap.is_finite() || gap > limits.max_seam_gap {
            return Err(FaceSeamError::SeamGapExceedsLimit);
        }
        max_seam_gap = max_seam_gap.max(gap);
        let near = normalized(vertex.normal)?;
        let far = normals[target];
        let cosine = dot3(near, far).clamp(-1.0, 1.0);
        if cosine < limits.min_normal_cos {
            return Err(FaceSeamError::NormalMismatch);
        }
        // One vertex, one normal: the unit bisector that both faces agree on.
        normals[target] = bisector(near, far)?;
        let pooled_index = u32::try_from(target).map_err(|_| FaceSeamError::SizeOverflow)?;
        coarse_map.push(pooled_index);
    }

    // Publish each side's map. Exactly one of the two rows is the coarse one;
    // the other one is the pool itself and maps by the identity.
    let mut coarse_iter = coarse_map.iter().copied();
    for index in 0..source.vertices().len() {
        let mapped = if coarse_is_source {
            coarse_iter
                .next()
                .ok_or(FaceSeamError::ParamNotRepresentable)?
        } else {
            u32::try_from(index).map_err(|_| FaceSeamError::SizeOverflow)?
        };
        source_to_welded.push(mapped);
    }
    let mut coarse_iter = coarse_map.iter().copied();
    for index in 0..neighbor.vertices().len() {
        let mapped = if coarse_is_source {
            u32::try_from(index).map_err(|_| FaceSeamError::SizeOverflow)?
        } else {
            coarse_iter
                .next()
                .ok_or(FaceSeamError::ParamNotRepresentable)?
        };
        neighbor_to_welded.push(mapped);
    }

    if source_to_welded.len() != source.vertices().len()
        || neighbor_to_welded.len() != neighbor.vertices().len()
    {
        return Err(FaceSeamError::CrackDetected);
    }

    Ok(FaceSeamWeld {
        positions,
        normals,
        indices: Vec::new(),
        source_to_welded,
        neighbor_to_welded,
        stats: FaceSeamStats {
            lod_delta: delta,
            source_vertices: source.vertices().len(),
            neighbor_vertices: neighbor.vertices().len(),
            welded_vertices: pool_len,
            shared_vertices: shared,
            triangles: 0,
            synthetic_vertices: 0,
            work_units,
            peak_bytes,
            max_seam_gap,
        },
    })
}

/// Bridges a LOD-mismatched seam with the shipped multi-level ladder.
///
/// This is the seam counterpart of [`weld_face_seam`] for two *distinct*
/// polylines: the coarse row and the fine row are kept as they are, and
/// [`DcMultiLevelTransition`] fills the band between them. The rails are built in
/// the fine face's lattice through the pairing, so the ladder's lattice
/// preconditions (every coarse segment steps `2^d` fine units, anchor parameters
/// equal on both sides) hold by construction and the ladder's own nesting rule is
/// reused rather than reimplemented.
///
/// The pooled level `0` vertices are the coarse row verbatim and the level `d`
/// vertices are the fine row verbatim, both in ascending fine-lattice order; the
/// maps translate between row order and pool order, including the mirror flip.
///
/// # Errors
///
/// All of [`weld_face_seam`]'s admission errors, plus
/// [`FaceSeamError::LodDeltaZero`] when the rows share a LOD (there is no band to
/// build; weld them instead), and the ladder's own verdicts mapped through
/// [`From`] - in particular [`FaceSeamError::DegenerateTriangle`] when the two
/// rows are the same polyline, which the shipped stitcher refuses by contract.
pub fn bridge_face_seam(
    source: &FaceSeamRow,
    neighbor: &FaceSeamRow,
    limits: FaceSeamLimits,
) -> Result<FaceSeamWeld, FaceSeamError> {
    check_limits(&limits)?;
    admit_pairing(source, neighbor)?;
    check_coordinates(source, &limits)?;
    check_coordinates(neighbor, &limits)?;
    let delta = source.lod().abs_diff(neighbor.lod());
    if delta == 0 {
        return Err(FaceSeamError::LodDeltaZero);
    }
    if delta > FACE_SEAM_MAX_DELTA {
        return Err(FaceSeamError::LodDeltaTooLarge);
    }

    let coarse_is_source = source.lod() < neighbor.lod();
    let (coarse, fine) = if coarse_is_source {
        (source, neighbor)
    } else {
        (neighbor, source)
    };
    let pairs = face_seam_neighbor(coarse.edge());
    if pairs.face_edge() != fine.edge() {
        return Err(FaceSeamError::FaceEdgeMismatch);
    }
    let reversed = pairs.orientation().reversed();
    let coarse_segments = coarse.segments();
    let fine_segments = fine.segments();

    // Both rails carry the fine face's parameters, so the ladder sees one
    // lattice: the coarse sample `i` sits on fine lattice point `i * ratio` and
    // the fine sample `j` on `j`.
    let stride = fine_segments / coarse_segments;
    let coarse_rail = build_rail(
        coarse,
        fine.edge(),
        coarse_segments,
        fine_segments,
        stride,
        reversed,
    )?;
    let fine_rail = build_rail(fine, fine.edge(), fine_segments, fine_segments, 1, reversed)?;
    let seam = DcMultiLevelSeam::new(coarse.lod(), fine.lod())?;
    let ladder_limits = DcMultiLevelLimits {
        max_delta: FACE_SEAM_MAX_DELTA,
        max_vertices: limits.max_vertices,
        max_triangles: limits.max_triangles,
        max_work_units: limits.max_work_units,
        max_bytes: limits.max_bytes,
        max_abs_coordinate: limits.max_abs_coordinate,
    };
    let ladder = DcMultiLevelTransition::build(seam, &coarse_rail, &fine_rail, ladder_limits)?;
    let ladder_stats = ladder.stats();
    let fine_base = ladder
        .level_vertex_offset(delta)
        .ok_or(FaceSeamError::SizeOverflow)?;

    // Copy out of the ladder so the seam owns one pool of record.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    positions
        .try_reserve(ladder.positions().len())
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    positions.extend_from_slice(ladder.positions());
    let mut normals: Vec<[f32; 3]> = Vec::new();
    normals
        .try_reserve(ladder.normals().len())
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    normals.extend_from_slice(ladder.normals());
    let mut indices: Vec<u32> = Vec::new();
    indices
        .try_reserve(ladder.indices().len())
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    indices.extend_from_slice(ladder.indices());

    // Level 0 index `i` is coarse row index `mirror(i)`; level d index `j` is fine
    // row index `mirror(j)`. `mirror` is its own inverse, so it maps both ways.
    let mut coarse_map = Vec::<u32>::new();
    coarse_map
        .try_reserve(coarse_segments as usize + 1)
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    for row_index in 0..=coarse_segments {
        let pooled = mirror(row_index, coarse_segments, reversed);
        coarse_map.push(pooled);
    }
    let mut fine_map = Vec::<u32>::new();
    fine_map
        .try_reserve(fine_segments as usize + 1)
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    for row_index in 0..=fine_segments {
        let pooled = mirror(row_index, fine_segments, reversed);
        let index = fine_base
            .checked_add(pooled as usize)
            .ok_or(FaceSeamError::SizeOverflow)?;
        fine_map.push(u32::try_from(index).map_err(|_| FaceSeamError::SizeOverflow)?);
    }

    let (source_map, neighbor_map) = if coarse_is_source {
        (coarse_map, fine_map)
    } else {
        (fine_map, coarse_map)
    };

    Ok(FaceSeamWeld {
        positions,
        normals,
        indices,
        source_to_welded: source_map,
        neighbor_to_welded: neighbor_map,
        stats: FaceSeamStats {
            lod_delta: delta,
            source_vertices: source.vertices().len(),
            neighbor_vertices: neighbor.vertices().len(),
            welded_vertices: ladder_stats.vertices,
            shared_vertices: 0,
            triangles: ladder_stats.triangles,
            synthetic_vertices: ladder_stats.synthetic_vertices,
            work_units: ladder_stats.work_units,
            peak_bytes: ladder_stats.peak_bytes,
            max_seam_gap: 0.0,
        },
    })
}

/// The lattice point that is `size - index` under a mirror, or `index`.
const fn mirror(index: u32, size: u32, reversed: bool) -> u32 {
    if reversed {
        size - index
    } else {
        index
    }
}

/// Builds one ladder rail from a row, in ascending fine-lattice order.
///
/// `stride` is how many fine lattice cells one row cell spans, so the coarse row
/// contributes its anchors at `position * stride` and the fine row at `position`.
fn build_rail(
    row: &FaceSeamRow,
    edge: FaceEdge,
    row_segments: u32,
    fine_segments: u32,
    stride: u32,
    reversed: bool,
) -> Result<DcTransitionRail, FaceSeamError> {
    let mut vertices: Vec<DcTransitionRailVertex> = Vec::new();
    vertices
        .try_reserve(row_segments as usize + 1)
        .map_err(|_| FaceSeamError::AllocationFailed)?;
    for position in 0..=row_segments {
        let row_index = mirror(position, row_segments, reversed);
        let sample = row
            .vertices()
            .get(row_index as usize)
            .ok_or(FaceSeamError::RowDoesNotCoverEdge)?;
        let anchor = position
            .checked_mul(stride)
            .ok_or(FaceSeamError::SizeOverflow)?;
        let face_uv = edge.param(anchor, fine_segments)?;
        vertices.push(DcTransitionRailVertex {
            position: sample.position,
            normal: normalized(sample.normal)?,
            face_uv,
        });
    }
    DcTransitionRail::open(vertices)
        .map_err(|error| FaceSeamError::from(DcMultiLevelError::from(error)))
}

/// Shared admission: budgets, then the pairing between the two rows.
fn admit_pairing(
    source: &FaceSeamRow,
    neighbor: &FaceSeamRow,
) -> Result<FaceSeamNeighbor, FaceSeamError> {
    let pairing = face_seam_neighbor(source.edge());
    if pairing.face_edge() != neighbor.edge() {
        return Err(FaceSeamError::FaceEdgeMismatch);
    }
    Ok(pairing)
}

/// Rejects an unusable budget.
fn check_limits(limits: &FaceSeamLimits) -> Result<(), FaceSeamError> {
    if !limits.max_abs_coordinate.is_finite() || limits.max_abs_coordinate <= 0.0 {
        return Err(FaceSeamError::LimitsInvalid);
    }
    if !limits.max_seam_gap.is_finite() || limits.max_seam_gap < 0.0 {
        return Err(FaceSeamError::LimitsInvalid);
    }
    if !limits.min_normal_cos.is_finite()
        || limits.min_normal_cos < 0.0
        || limits.min_normal_cos > 1.0
    {
        return Err(FaceSeamError::LimitsInvalid);
    }
    Ok(())
}

/// Checks every position of a row against the coordinate limit.
fn check_coordinates(row: &FaceSeamRow, limits: &FaceSeamLimits) -> Result<(), FaceSeamError> {
    for vertex in row.vertices() {
        for coordinate in vertex.position {
            if !coordinate.is_finite() {
                return Err(FaceSeamError::NonFiniteVertex);
            }
            if coordinate.abs() > limits.max_abs_coordinate {
                return Err(FaceSeamError::CoordinateRange);
            }
        }
    }
    Ok(())
}

/// The lattice step of a `segments`-cell edge in [`SeamParam`] units.
fn lattice_step(segments: u32) -> Result<u32, FaceSeamError> {
    if segments == 0 || !segments.is_power_of_two() {
        return Err(FaceSeamError::ParamNotRepresentable);
    }
    let shift = segments.trailing_zeros();
    if shift > FACE_SEAM_PARAM_BITS {
        return Err(FaceSeamError::ParamNotRepresentable);
    }
    Ok(FACE_SEAM_PARAM_ONE >> shift)
}

/// The axis a tile edge runs along.
const fn edge_axis(edge: TileEdge) -> FaceAxis {
    match edge {
        TileEdge::West | TileEdge::East => FaceAxis::V,
        TileEdge::South | TileEdge::North => FaceAxis::U,
    }
}

/// The Euclidean length of a vector.
fn length3(vector: [f32; 3]) -> f32 {
    libm::sqrtf(dot3(vector, vector))
}

/// The dot product of two vectors.
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The distance between two points.
fn distance3(a: [f32; 3], b: [f32; 3]) -> f32 {
    length3([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

/// The unit vector along `vector`.
fn normalized(vector: [f32; 3]) -> Result<[f32; 3], FaceSeamError> {
    let length = length3(vector);
    if !length.is_finite() || length <= 0.0 {
        return Err(FaceSeamError::DegenerateNormal);
    }
    Ok([vector[0] / length, vector[1] / length, vector[2] / length])
}

/// The unit vector that bisects two unit normals.
fn bisector(a: [f32; 3], b: [f32; 3]) -> Result<[f32; 3], FaceSeamError> {
    normalized([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
}
