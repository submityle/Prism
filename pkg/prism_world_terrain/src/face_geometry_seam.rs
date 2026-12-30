//! Cross-face (cube-sphere) seam **geometry**: exact resampling and the triangle
//! band that closes a non-coincident seam.
//!
//! [`crate::face_seam`] owns the combinatorial half of a cross-face seam: the
//! 24-edge pairing, the exact fixed-point parameter transform, and the vertex
//! weld for two rows that sample *the same* spherical points. Its two entries
//! cover "the two sides coincide" ([`crate::weld_face_seam`]) and "the two sides
//! are distinct polylines, so fill the band with the shipped ladder"
//! ([`crate::bridge_face_seam`]). Three things are still missing for real
//! tessellated seams, and this module supplies them:
//!
//! 1. **Exact cross-face resampling.** [`SeamAlignment`] turns the edge pairing
//!    into a lattice map between two faces *including the inward direction*, so a
//!    sample of one side is identified with the sample of the other side that
//!    denotes the same spherical point. Both the along-edge coordinate and the
//!    across-edge ring are carried, and the along map goes through
//!    [`SeamParam`]'s 30-bit fixed point, so it is exact and involutive: a paired
//!    sample maps back bit for bit, and a sample that does not land on the
//!    neighbor lattice is an explicit [`FaceGeometrySeamError::ParamNotRepresentable`]
//!    rather than a silently rounded vertex.
//! 2. **A direct band** ([`stitch_face_seam`]) between two rows that are *not*
//!    coincident: two triangles per shared lattice cell at equal LOD, three per
//!    coarse cell when the LODs differ by one. It emits the same wiring contract
//!    as the shipped stitchers, reusing [`FaceSeamWeld`], [`FaceSeamStats`] and
//!    [`FaceSeamLimits`] so a caller can swap it for
//!    [`crate::bridge_face_seam`] without touching the draw stream.
//! 3. **One vertex at a three-face corner** ([`stitch_face_corner`]): the corner
//!    is derived from the geometry by matching the three rows' end samples, not
//!    declared by the caller, and it is pooled exactly once.
//!
//! # Attribute continuity
//!
//! * Normals: every *paired* lattice point carries the unit bisector of the two
//!   sides' normals on **both** of its pool vertices, which is the shipped
//!   [`crate::face_seam`] rule. The two sides therefore shade the seam
//!   identically even though their positions differ.
//! * UV: [`SeamAlignment::atlas_uv`] derives the texture coordinate from the
//!   *canonical* fixed-point parameter, never from a per-face `f32` fraction, so
//!   both sides produce the identical `u32` and the seam has no bilinear error.
//!   The across-edge coordinate is the signed ring distance in the shared fine
//!   lattice, so a LOD-mismatched seam is continuous too.
//!
//! # Why the band is not the ladder
//!
//! [`crate::bridge_face_seam`] inserts *synthetic* rings and interpolates the
//! positions, which is right when a coarse cell must be conformed onto a much
//! finer lattice. This module instead treats the two rows as the two boundaries
//! of the band and connects them directly: no synthetic vertex, a closed-form
//! triangle count, and a per-cell count that the caller can budget for. The two
//! are alternatives, not layers, and a coincident pair of rows is refused here
//! with [`FaceGeometrySeamError::DegenerateTriangle`] because that seam is a
//! weld.
//!
//! # Budgets
//!
//! The four budgets of [`FaceSeamLimits`] (`max_vertices`, `max_triangles`,
//! `max_work_units`, `max_bytes`) are checked against closed-form counts before
//! the first allocation, so a rejected call leaves no buffer behind. The
//! remaining three fields are admission rules: `max_abs_coordinate` bounds every
//! input position, `min_normal_cos` bounds the two sides' disagreement at a
//! paired point, and `max_seam_gap` bounds how far apart a paired point may be.
//! The gap bound is what separates a stitch from a mis-paired row: an admitted
//! stitch exists because the two faces disagree by a crack, not by a seam width.

use alloc::vec::Vec;

use crate::cube_sphere::{face_uv_to_direction, CubeFace, FaceUv};
use crate::dc_lod_transition::DcFaceParam;
use crate::face_seam::{
    face_seam_neighbor, FaceEdge, FaceSeamLimits, FaceSeamNeighbor, FaceSeamRow, FaceSeamStats,
    FaceSeamWeld, SeamParam, FACE_SEAM_MAX_LOD, FACE_SEAM_PARAM_ONE,
};
use crate::tile::TileEdge;

/// How closely a row sample must sit on its own seam direction.
///
/// The rows are the edge under the tile's radius and height, so a sample's
/// direction is the edge's direction; only rounding separates them. A row that
/// was walked backwards or reordered misses by a whole cell, which is far above
/// this bound at every LOD the seam supports.
const SEAM_DIRECTION_MIN_COS: f32 = 0.999_999;

/// One of the two sides of a seam.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SeamSide {
    /// The side the caller declared as the source row.
    Source,
    /// The side the caller declared as the neighbor row.
    Neighbor,
}

impl SeamSide {
    /// The opposite side.
    pub const fn opposite(self) -> Self {
        match self {
            Self::Source => Self::Neighbor,
            Self::Neighbor => Self::Source,
        }
    }
}

/// Which two face rows a seam link joins.
///
/// The distinction is topological, not geometric: a cube edge is walked by two
/// *different* parameter domains (so the pairing may transpose and mirror),
/// while an intra-face tile seam is walked by two tiles of the *same* domain (so
/// the along indices agree one for one and no mirroring is possible).
///
/// [`SeamLink::FaceInterior`] deliberately requires both rows to be described by
/// the *same* [`FaceEdge`]: the two tiles of one face see their shared line from
/// opposite sides, and this crate carries positions, not per-tile offsets, so a
/// per-tile frame would make [`SeamAlignment::direction`] mean two different
/// things on the two sides. The caller expresses the shared line once and hands
/// over both rows' samples, which is exactly what an intra-face seam needs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SeamLink {
    /// The two rows sit on the cube faces that share the source edge.
    CubeEdge,
    /// The two rows are two tiles of one face, sharing one line described by one
    /// [`FaceEdge`] frame on both sides.
    FaceInterior,
}

/// A texture coordinate in the seam atlas, as exact fixed point.
///
/// `u` is the canonical along-edge parameter: `raw / 2^30` in `[0, 1]`, and it is
/// the *same* `u32` on both sides for every paired sample. `v` is the signed
/// across-edge ring distance in the shared fine lattice: negative on the source
/// side, positive on the neighbor side, and exactly zero on the seam itself.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SeamAtlasUv {
    u: u32,
    v: i32,
}

impl SeamAtlasUv {
    /// The raw fixed-point along-edge coordinate.
    pub const fn u_raw(self) -> u32 {
        self.u
    }

    /// The raw signed fixed-point across-edge coordinate.
    pub const fn v_raw(self) -> i32 {
        self.v
    }

    /// The along-edge coordinate in `[0, 1]`.
    pub fn u(self) -> f32 {
        self.u as f32 / FACE_SEAM_PARAM_ONE as f32
    }

    /// The signed across-edge coordinate in `[-1, 1]`.
    pub fn v(self) -> f32 {
        self.v as f32 / FACE_SEAM_PARAM_ONE as f32
    }
}

/// Failure of one cross-face seam resampling, stitch, or corner merge.
///
/// The variants are disjoint from [`crate::FaceSeamError`] on purpose: a caller
/// that stitches a band also welds seams, and the two entry points must stay
/// distinguishable without widening the shipped enum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FaceGeometrySeamError {
    /// A [`FaceSeamLimits`] field is non-finite or outside its domain.
    LimitsInvalid,
    /// The two rows are not the two sides of the declared link.
    FaceEdgeMismatch,
    /// The LOD distance is not `0` or `1`; a wider gap needs the shipped ladder.
    LodDeltaNotAdjacent,
    /// A lattice size is zero or not a power of two.
    LatticeNotPowerOfTwo,
    /// A lattice size exceeds `2^`[`FACE_SEAM_MAX_LOD`], or an index is past its
    /// edge.
    LatticeOutOfRange,
    /// A parameter has no exact representation on the requested lattice.
    ParamNotRepresentable,
    /// A position or normal is not finite.
    NonFiniteVertex,
    /// A normal has zero length.
    DegenerateNormal,
    /// A position exceeds the coordinate limit.
    CoordinateRange,
    /// A seam sample sits exactly on the `±Y` pole axis, where the seam atlas has
    /// no direction.
    PoleOnSeam,
    /// The two sides' normals at a paired point disagree by more than
    /// [`FaceSeamLimits::min_normal_cos`].
    NormalMismatch,
    /// Paired samples are further apart than [`FaceSeamLimits::max_seam_gap`], so
    /// the rows do not describe the same seam line. A row that walks its edge
    /// backwards lands here: its samples are still on the seam, but paired with
    /// the far end of the opposite row.
    SeamGapExceedsLimit,
    /// A band triangle has zero area, which happens when the two rows are the
    /// same polyline; that seam is a weld.
    DegenerateTriangle,
    /// The band triangles do not wind the same way, so the two sides' winding
    /// disagrees and no consistent orientation exists.
    WindingMismatch,
    /// The three rows do not share exactly one corner sample.
    CornerNotShared,
    /// A count does not fit the target integer width, or overflows.
    SizeOverflow,
    /// A pool index does not fit `u32`.
    IndexOverflow,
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
}

/// The closed-form triangle count of a stitched band.
///
/// `2 * 2^min(lod)` when the two rows share a LOD (one quad per shared lattice
/// cell) and `3 * 2^min(lod)` when they differ by one (one five-sided cell per
/// coarse cell, fanned from the fine cell's midpoint).
///
/// # Errors
///
/// [`FaceGeometrySeamError::LodDeltaNotAdjacent`] when the distance is above one,
/// and [`FaceGeometrySeamError::LatticeOutOfRange`] when the coarser LOD is above
/// [`FACE_SEAM_MAX_LOD`].
pub fn seam_band_triangles(
    source_lod: u32,
    neighbor_lod: u32,
) -> Result<usize, FaceGeometrySeamError> {
    let delta = source_lod.abs_diff(neighbor_lod);
    if delta > 1 {
        return Err(FaceGeometrySeamError::LodDeltaNotAdjacent);
    }
    let coarse_lod = source_lod.min(neighbor_lod);
    if coarse_lod > FACE_SEAM_MAX_LOD {
        return Err(FaceGeometrySeamError::LatticeOutOfRange);
    }
    let coarse_cells = 1usize << coarse_lod;
    let per_cell = if delta == 0 { 2usize } else { 3usize };
    coarse_cells
        .checked_mul(per_cell)
        .ok_or(FaceGeometrySeamError::SizeOverflow)
}

/// The closed-form triangle count of one shared lattice cell.
///
/// # Errors
///
/// [`FaceGeometrySeamError::LodDeltaNotAdjacent`] when the distance is above one.
pub fn seam_band_triangles_per_cell(
    source_lod: u32,
    neighbor_lod: u32,
) -> Result<usize, FaceGeometrySeamError> {
    if source_lod.abs_diff(neighbor_lod) > 1 {
        return Err(FaceGeometrySeamError::LodDeltaNotAdjacent);
    }
    Ok(if source_lod == neighbor_lod { 2 } else { 3 })
}

/// The closed-form vertex pool size of a stitched band.
///
/// The pool holds the source row and the neighbor row verbatim, so it is
/// `2^lod_source + 2^lod_neighbor + 2`; nothing is merged, because the two sides
/// are different polylines by contract.
///
/// # Errors
///
/// [`FaceGeometrySeamError::LodDeltaNotAdjacent`] when the distance is above one,
/// [`FaceGeometrySeamError::LatticeOutOfRange`] when a LOD is above
/// [`FACE_SEAM_MAX_LOD`], and [`FaceGeometrySeamError::SizeOverflow`] on an
/// overflowing count.
pub fn seam_band_vertices(
    source_lod: u32,
    neighbor_lod: u32,
) -> Result<usize, FaceGeometrySeamError> {
    if source_lod.abs_diff(neighbor_lod) > 1 {
        return Err(FaceGeometrySeamError::LodDeltaNotAdjacent);
    }
    if source_lod > FACE_SEAM_MAX_LOD || neighbor_lod > FACE_SEAM_MAX_LOD {
        return Err(FaceGeometrySeamError::LatticeOutOfRange);
    }
    let source = 1usize << source_lod;
    let neighbor = 1usize << neighbor_lod;
    source
        .checked_add(neighbor)
        .and_then(|count| count.checked_add(2))
        .ok_or(FaceGeometrySeamError::SizeOverflow)
}

/// The closed-form number of lattice points the two sides share.
///
/// A paired lattice point is one the coarser side has and the finer side also
/// has, i.e. the coarser lattice: `2^min(lod) + 1`. The vertices stay distinct
/// (the two rows are apart), but they are *identified*: the same spherical point,
/// the same atlas UV, and one bisector normal.
///
/// # Errors
///
/// [`FaceGeometrySeamError::LodDeltaNotAdjacent`] when the distance is above one,
/// and [`FaceGeometrySeamError::SizeOverflow`] on an overflowing count.
pub fn seam_band_shared_vertices(
    source_lod: u32,
    neighbor_lod: u32,
) -> Result<usize, FaceGeometrySeamError> {
    if source_lod.abs_diff(neighbor_lod) > 1 {
        return Err(FaceGeometrySeamError::LodDeltaNotAdjacent);
    }
    let coarse_lod = source_lod.min(neighbor_lod);
    if coarse_lod > FACE_SEAM_MAX_LOD {
        return Err(FaceGeometrySeamError::LatticeOutOfRange);
    }
    (1usize << coarse_lod)
        .checked_add(1)
        .ok_or(FaceGeometrySeamError::SizeOverflow)
}

/// Exact lattice correspondence between the two sides of one seam.
///
/// The alignment answers one question with no epsilon anywhere: *which sample of
/// the other face denotes the same spherical point as this sample of mine?* It
/// answers it from the shipped edge pairing alone, so the two faces cannot drift:
/// the along coordinate goes through [`SeamParam`]'s fixed point (exact and
/// involutive) and the across-edge coordinate is the ring, counted inward from
/// each side's own edge.
///
/// A sample is addressed by `(along, ring)`: `along` is the lattice index on the
/// edge, corner to corner in that face's sampling order, and `ring` is how many
/// lattice cells inward from the edge it sits. `ring == 0` is the edge itself, so
/// the whole seam is the `ring == 0` row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeamAlignment {
    source: FaceEdge,
    neighbor: FaceEdge,
    pairing: Option<FaceSeamNeighbor>,
    source_segments: u32,
    neighbor_segments: u32,
    reversed: bool,
}

impl SeamAlignment {
    /// Pairs two raw lattice frames, without building rows.
    ///
    /// # Errors
    ///
    /// [`FaceGeometrySeamError::LatticeNotPowerOfTwo`] /
    /// [`FaceGeometrySeamError::LatticeOutOfRange`] for an unusable lattice size,
    /// and [`FaceGeometrySeamError::FaceEdgeMismatch`] when the two edges are not
    /// the two sides of `link`.
    pub fn from_edges(
        link: SeamLink,
        source: FaceEdge,
        source_segments: u32,
        neighbor_segments: u32,
    ) -> Result<Self, FaceGeometrySeamError> {
        check_lattice(source_segments)?;
        check_lattice(neighbor_segments)?;
        if source_segments > neighbor_segments * 2 || neighbor_segments > source_segments * 2 {
            return Err(FaceGeometrySeamError::LodDeltaNotAdjacent);
        }
        // The neighbor edge is *derived*, never taken on trust: a cube edge is
        // joined to the one edge the shipped table names, and an intra-face seam
        // is framed by the source edge itself.
        let (pairing, reversed, neighbor) = match link {
            SeamLink::CubeEdge => {
                let pairing = face_seam_neighbor(source);
                (
                    Some(pairing),
                    pairing.orientation().reversed(),
                    pairing.face_edge(),
                )
            }
            SeamLink::FaceInterior => (None, false, source),
        };
        Ok(Self {
            source,
            neighbor,
            pairing,
            source_segments,
            neighbor_segments,
            reversed,
        })
    }

    /// Pairs two seam rows across `link`.
    ///
    /// # Errors
    ///
    /// Every [`SeamAlignment::from_edges`] error.
    pub fn new(
        source: &FaceSeamRow,
        neighbor: &FaceSeamRow,
        link: SeamLink,
    ) -> Result<Self, FaceGeometrySeamError> {
        let alignment =
            Self::from_edges(link, source.edge(), source.segments(), neighbor.segments())?;
        if neighbor.edge() != alignment.neighbor {
            return Err(FaceGeometrySeamError::FaceEdgeMismatch);
        }
        Ok(alignment)
    }

    /// The source face edge.
    pub const fn source(self) -> FaceEdge {
        self.source
    }

    /// The neighbor face edge.
    pub const fn neighbor(self) -> FaceEdge {
        self.neighbor
    }

    /// The cube-edge pairing, or `None` for an interior seam.
    pub const fn pairing(self) -> Option<FaceSeamNeighbor> {
        self.pairing
    }

    /// Whether the neighbor walks the shared edge in the opposite direction.
    pub const fn reversed(self) -> bool {
        self.reversed
    }

    /// The source lattice's cells along the edge.
    pub const fn source_segments(self) -> u32 {
        self.source_segments
    }

    /// The neighbor lattice's cells along the edge.
    pub const fn neighbor_segments(self) -> u32 {
        self.neighbor_segments
    }

    /// The finer of the two lattices, which is the atlas' lattice.
    pub fn fine_segments(self) -> u32 {
        self.source_segments.max(self.neighbor_segments)
    }

    /// The coarser of the two lattices, which is the shared lattice.
    pub fn coarse_segments(self) -> u32 {
        self.source_segments.min(self.neighbor_segments)
    }

    /// The lattice frame of one side.
    pub const fn frame(self, side: SeamSide) -> (FaceEdge, u32) {
        match side {
            SeamSide::Source => (self.source, self.source_segments),
            SeamSide::Neighbor => (self.neighbor, self.neighbor_segments),
        }
    }

    /// Maps a source along index onto the neighbor edge.
    ///
    /// # Errors
    ///
    /// [`FaceGeometrySeamError::LatticeOutOfRange`] when `along` is past the
    /// source edge, and [`FaceGeometrySeamError::ParamNotRepresentable`] when the
    /// mirrored parameter is not a neighbor lattice point (the neighbor lattice
    /// must contain the source lattice).
    pub fn map_along(self, along: u32) -> Result<u32, FaceGeometrySeamError> {
        let param = self.param(SeamSide::Source, along)?;
        self.map_param(param)
            .to_lattice(self.neighbor_segments)
            .map_err(Into::into)
    }

    /// Maps a neighbor along index back onto the source edge.
    ///
    /// The map is its own inverse, so this is [`SeamAlignment::map_along`] with
    /// the two frames swapped.
    ///
    /// # Errors
    ///
    /// The same as [`SeamAlignment::map_along`], with the roles swapped.
    pub fn map_along_back(self, along: u32) -> Result<u32, FaceGeometrySeamError> {
        let param = self.param(SeamSide::Neighbor, along)?;
        self.map_param(param)
            .to_lattice(self.source_segments)
            .map_err(Into::into)
    }

    /// The fixed-point parameter of one side's along index.
    ///
    /// # Errors
    ///
    /// [`FaceGeometrySeamError::LatticeOutOfRange`] when `along` is past the edge,
    /// and [`FaceGeometrySeamError::ParamNotRepresentable`] for an unusable
    /// lattice.
    pub fn param(self, side: SeamSide, along: u32) -> Result<SeamParam, FaceGeometrySeamError> {
        let (_, segments) = self.frame(side);
        if along > segments {
            return Err(FaceGeometrySeamError::LatticeOutOfRange);
        }
        SeamParam::from_lattice(along, segments).map_err(Into::into)
    }

    /// The face-local lattice point of `(along, ring)` on one side.
    ///
    /// # Errors
    ///
    /// [`FaceGeometrySeamError::LatticeOutOfRange`] when either coordinate is past
    /// the side's edge.
    pub fn lattice(
        self,
        side: SeamSide,
        along: u32,
        ring: u32,
    ) -> Result<DcFaceParam, FaceGeometrySeamError> {
        let (edge, segments) = self.frame(side);
        seam_lattice(edge, along, ring, segments)
    }

    /// The unit-sphere point of `(along, ring)` on one side.
    ///
    /// Both sides reach a paired sample through their own face mapping, so
    /// comparing two of these with `f32`'s `==` checks the resampling exactly.
    ///
    /// # Errors
    ///
    /// [`FaceGeometrySeamError::LatticeOutOfRange`] when a coordinate is past the
    /// side's edge.
    pub fn direction(
        self,
        side: SeamSide,
        along: u32,
        ring: u32,
    ) -> Result<[f32; 3], FaceGeometrySeamError> {
        let lattice = self.lattice(side, along, ring)?;
        let (edge, segments) = self.frame(side);
        direction_of(edge.face(), lattice, segments)
    }

    /// The exact seam-atlas texture coordinate of `(along, ring)` on one side.
    ///
    /// The along coordinate is the *canonical* parameter - the neighbor's own
    /// parameter composed with the pairing, which is an involution and therefore
    /// returns the source's bits - so two paired samples produce the identical
    /// `u32`. The across coordinate is `∓ ring / segments` in fixed point, which
    /// is why a LOD-mismatched seam stays continuous: equal physical distances
    /// give equal raw values on both sides.
    ///
    /// # Errors
    ///
    /// [`FaceGeometrySeamError::LatticeOutOfRange`] when a coordinate is past the
    /// side's edge, [`FaceGeometrySeamError::ParamNotRepresentable`] for an
    /// unusable lattice, and [`FaceGeometrySeamError::SizeOverflow`] when the ring
    /// distance does not fit the signed fixed point.
    pub fn atlas_uv(
        self,
        side: SeamSide,
        along: u32,
        ring: u32,
    ) -> Result<SeamAtlasUv, FaceGeometrySeamError> {
        let param = self.param(side, along)?;
        let canonical = match side {
            SeamSide::Source => param,
            SeamSide::Neighbor => self.map_param(param),
        };
        let (_, segments) = self.frame(side);
        if ring > segments {
            return Err(FaceGeometrySeamError::LatticeOutOfRange);
        }
        let step = FACE_SEAM_PARAM_ONE / segments;
        let magnitude = ring
            .checked_mul(step)
            .ok_or(FaceGeometrySeamError::SizeOverflow)?;
        let magnitude =
            i32::try_from(magnitude).map_err(|_| FaceGeometrySeamError::SizeOverflow)?;
        let v = match side {
            SeamSide::Source => -magnitude,
            SeamSide::Neighbor => magnitude,
        };
        Ok(SeamAtlasUv {
            u: canonical.get(),
            v,
        })
    }

    /// The row index of a side's sample at atlas position `atlas`.
    ///
    /// `atlas` runs on the fine lattice (the finer of the two rows) in the source
    /// row's direction, which makes it the same coordinate for both sides: the
    /// source reads it directly, and a neighbor whose pairing reverses the edge
    /// reads it from the far end.
    ///
    /// # Errors
    ///
    /// [`FaceGeometrySeamError::LatticeOutOfRange`] when `atlas` is past the fine
    /// edge, and [`FaceGeometrySeamError::ParamNotRepresentable`] when the side has
    /// no sample there (a coarse side has none at an odd fine index).
    fn row_index(self, side: SeamSide, atlas: u32) -> Result<u32, FaceGeometrySeamError> {
        let fine = self.fine_segments();
        if atlas > fine {
            return Err(FaceGeometrySeamError::LatticeOutOfRange);
        }
        let (_, segments) = self.frame(side);
        let ratio = fine / segments;
        if !atlas.is_multiple_of(ratio) {
            return Err(FaceGeometrySeamError::ParamNotRepresentable);
        }
        let along = atlas / ratio;
        // The atlas counts along the source's own edge direction, so the source
        // never flips; only the neighbor may walk the shared line the other way.
        Ok(match side {
            SeamSide::Source => along,
            SeamSide::Neighbor if self.reversed => segments - along,
            SeamSide::Neighbor => along,
        })
    }

    /// The pool index of a side's sample at atlas position `atlas`.
    ///
    /// The pool is the source row followed by the neighbor row, so the neighbor's
    /// indices are offset by the source row's length.
    ///
    /// # Errors
    ///
    /// Every [`SeamAlignment::row_index`] error, plus
    /// [`FaceGeometrySeamError::IndexOverflow`] when the index does not fit `u32`.
    fn pool_index(
        self,
        side: SeamSide,
        atlas: u32,
        source_samples: u32,
    ) -> Result<u32, FaceGeometrySeamError> {
        let row = self.row_index(side, atlas)?;
        let base = match side {
            SeamSide::Source => 0,
            SeamSide::Neighbor => source_samples,
        };
        base.checked_add(row)
            .ok_or(FaceGeometrySeamError::IndexOverflow)
    }

    /// The pairing's along map, or the identity for an interior seam.
    fn map_param(self, param: SeamParam) -> SeamParam {
        match self.pairing {
            Some(pairing) => pairing.map_param(param),
            None => param,
        }
    }
}

/// The face-local lattice point of a seam sample.
///
/// `ring` counts inward from the edge: `0` is the edge itself and the positive
/// direction is into the face, which is what makes the two sides' rings point at
/// each other across the seam.
///
/// # Errors
///
/// [`FaceGeometrySeamError::LatticeOutOfRange`] when either coordinate is past the
/// edge.
pub fn seam_lattice(
    edge: FaceEdge,
    along: u32,
    ring: u32,
    segments: u32,
) -> Result<DcFaceParam, FaceGeometrySeamError> {
    if along > segments || ring > segments {
        return Err(FaceGeometrySeamError::LatticeOutOfRange);
    }
    Ok(match edge.edge() {
        TileEdge::West => DcFaceParam::new(ring, along),
        TileEdge::East => DcFaceParam::new(segments - ring, along),
        TileEdge::South => DcFaceParam::new(along, ring),
        TileEdge::North => DcFaceParam::new(along, segments - ring),
    })
}

/// Stitches the band between two rows that are not the same polyline.
///
/// The two rows are the band's two boundaries: their lattice points are
/// identified by [`SeamAlignment`], their positions stay distinct (that is what a
/// band is for), and the paired points carry one bisector normal each. The output
/// uses the shipped [`FaceSeamWeld`] wiring contract - a vertex pool plus one
/// index map per side plus the band triangles - so it can replace
/// [`crate::bridge_face_seam`] in a draw stream without a second adapter.
///
/// | case | cells | triangles |
/// |---|---|---|
/// | equal LOD | `2^lod` shared cells | `2` per cell (`2 * 2^lod`) |
/// | LOD distance 1 | `2^min(lod)` coarse cells | `3` per coarse cell (`3 * 2^min(lod)`) |
///
/// Both counts are the closed forms of [`seam_band_triangles`], which the stats
/// report verbatim.
///
/// # Errors
///
/// [`FaceGeometrySeamError::LimitsInvalid`] for an unusable budget,
/// [`FaceGeometrySeamError::FaceEdgeMismatch`] when the rows are not the two
/// sides of `link`, [`FaceGeometrySeamError::LodDeltaNotAdjacent`] when the LOD
/// distance is above one, [`FaceGeometrySeamError::CoordinateRange`] /
/// [`FaceGeometrySeamError::NonFiniteVertex`] for an out-of-range position,
/// [`FaceGeometrySeamError::PoleOnSeam`] when a sample sits on the `±Y` pole
/// axis, [`FaceGeometrySeamError::NormalMismatch`] when the two sides' normals at
/// a paired point disagree, [`FaceGeometrySeamError::DegenerateTriangle`] when the
/// two rows are the same polyline (that seam is a weld), and
/// [`FaceGeometrySeamError::WindingMismatch`] when no consistent orientation
/// exists (a reversed neighbor row, or inverted normals).
pub fn stitch_face_seam(
    source: &FaceSeamRow,
    neighbor: &FaceSeamRow,
    link: SeamLink,
    limits: FaceSeamLimits,
) -> Result<FaceSeamWeld, FaceGeometrySeamError> {
    check_limits(&limits)?;
    let alignment = SeamAlignment::new(source, neighbor, link)?;
    check_coordinates(source, &limits)?;
    check_coordinates(neighbor, &limits)?;
    check_poles(source)?;
    check_poles(neighbor)?;
    check_row_order(source, SeamSide::Source, alignment)?;
    check_row_order(neighbor, SeamSide::Neighbor, alignment)?;

    let delta = source.lod().abs_diff(neighbor.lod());
    if delta > 1 {
        return Err(FaceGeometrySeamError::LodDeltaNotAdjacent);
    }
    let coarse_segments = alignment.coarse_segments();
    let fine_segments = alignment.fine_segments();
    let source_samples =
        u32::try_from(source.vertices().len()).map_err(|_| FaceGeometrySeamError::IndexOverflow)?;
    let neighbor_samples = u32::try_from(neighbor.vertices().len())
        .map_err(|_| FaceGeometrySeamError::IndexOverflow)?;

    // Admission, before anything is allocated.
    let pool_len = seam_band_vertices(source.lod(), neighbor.lod())?;
    let triangles = seam_band_triangles(source.lod(), neighbor.lod())?;
    let shared = seam_band_shared_vertices(source.lod(), neighbor.lod())?;
    let index_count = triangles
        .checked_mul(3)
        .ok_or(FaceGeometrySeamError::SizeOverflow)?;
    let work_units = pool_len
        .checked_mul(8)
        .and_then(|count| {
            shared
                .checked_mul(8)
                .and_then(|step| count.checked_add(step))
        })
        .and_then(|count| {
            triangles
                .checked_mul(4)
                .and_then(|step| count.checked_add(step))
        })
        .ok_or(FaceGeometrySeamError::SizeOverflow)?;
    let peak_bytes = pool_len
        .checked_mul(24)
        .and_then(|bytes| {
            pool_len
                .checked_mul(8)
                .and_then(|maps| bytes.checked_add(maps))
        })
        .and_then(|bytes| {
            index_count
                .checked_mul(4)
                .and_then(|band| bytes.checked_add(band))
        })
        .ok_or(FaceGeometrySeamError::SizeOverflow)?;
    if pool_len > limits.max_vertices || pool_len as u64 > u32::MAX as u64 + 1 {
        return Err(FaceGeometrySeamError::VertexLimit);
    }
    if triangles > limits.max_triangles {
        return Err(FaceGeometrySeamError::TriangleLimit);
    }
    if work_units > limits.max_work_units {
        return Err(FaceGeometrySeamError::WorkLimit);
    }
    if peak_bytes > limits.max_bytes {
        return Err(FaceGeometrySeamError::ByteLimit);
    }

    let mut positions: Vec<[f32; 3]> = Vec::new();
    positions
        .try_reserve(pool_len)
        .map_err(|_| FaceGeometrySeamError::AllocationFailed)?;
    let mut normals: Vec<[f32; 3]> = Vec::new();
    normals
        .try_reserve(pool_len)
        .map_err(|_| FaceGeometrySeamError::AllocationFailed)?;
    for vertex in source.vertices() {
        positions.push(vertex.position);
        normals.push(unit(vertex.normal)?);
    }
    for vertex in neighbor.vertices() {
        positions.push(vertex.position);
        normals.push(unit(vertex.normal)?);
    }

    // One bisector per shared point, written to both pool vertices, so the two
    // sides shade the seam identically even though their positions differ.
    let mut max_seam_gap = 0.0f32;
    let stride = fine_segments / coarse_segments;
    for cell in 0..=coarse_segments {
        let atlas = cell
            .checked_mul(stride)
            .ok_or(FaceGeometrySeamError::SizeOverflow)?;
        let near = alignment.pool_index(SeamSide::Source, atlas, source_samples)? as usize;
        let far = alignment.pool_index(SeamSide::Neighbor, atlas, source_samples)? as usize;
        let gap = distance3(positions[near], positions[far]);
        if !gap.is_finite() {
            return Err(FaceGeometrySeamError::NonFiniteVertex);
        }
        max_seam_gap = max_seam_gap.max(gap);
        let cosine = dot3(normals[near], normals[far]).clamp(-1.0, 1.0);
        if cosine < limits.min_normal_cos {
            return Err(FaceGeometrySeamError::NormalMismatch);
        }
        let shared_normal = bisector(normals[near], normals[far])?;
        normals[near] = shared_normal;
        normals[far] = shared_normal;
    }
    if max_seam_gap > limits.max_seam_gap {
        return Err(FaceGeometrySeamError::SeamGapExceedsLimit);
    }

    let mut indices: Vec<u32> = Vec::new();
    indices
        .try_reserve(index_count)
        .map_err(|_| FaceGeometrySeamError::AllocationFailed)?;
    if delta == 0 {
        for atlas in 0..fine_segments {
            let a = alignment.pool_index(SeamSide::Source, atlas, source_samples)?;
            let b = alignment.pool_index(SeamSide::Source, atlas + 1, source_samples)?;
            let c = alignment.pool_index(SeamSide::Neighbor, atlas, source_samples)?;
            let d = alignment.pool_index(SeamSide::Neighbor, atlas + 1, source_samples)?;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    } else {
        // The coarse side's cell spans two fine cells, so the cell is a pentagon
        // fanned from the fine midpoint: three triangles per coarse cell. The
        // fan is walked counter-clockwise in the band's own frame — along the
        // source row, then across to the neighbor — so the cell's winding depends
        // on which end of the band the coarse samples sit.
        let (coarse_side, fine_side) = if source.lod() < neighbor.lod() {
            (SeamSide::Source, SeamSide::Neighbor)
        } else {
            (SeamSide::Neighbor, SeamSide::Source)
        };
        for cell in 0..coarse_segments {
            let atlas = cell
                .checked_mul(2)
                .ok_or(FaceGeometrySeamError::SizeOverflow)?;
            let g0 = alignment.pool_index(coarse_side, atlas, source_samples)?;
            let g1 = alignment.pool_index(coarse_side, atlas + 2, source_samples)?;
            let f0 = alignment.pool_index(fine_side, atlas, source_samples)?;
            let f1 = alignment.pool_index(fine_side, atlas + 1, source_samples)?;
            let f2 = alignment.pool_index(fine_side, atlas + 2, source_samples)?;
            if coarse_side == SeamSide::Source {
                indices.extend_from_slice(&[f1, f0, g0, f1, g0, g1, f1, g1, f2]);
            } else {
                indices.extend_from_slice(&[f1, f2, g1, f1, g1, g0, f1, g0, f0]);
            }
        }
    }
    let reference = band_reference(&positions, alignment, source_samples)?;
    orient_band(&positions, &mut indices, reference)?;

    let source_to_welded = identity_map(0, source_samples)?;
    let neighbor_to_welded = identity_map(source_samples, neighbor_samples)?;
    Ok(FaceSeamWeld::assemble(
        positions,
        normals,
        indices,
        source_to_welded,
        neighbor_to_welded,
        FaceSeamStats {
            lod_delta: delta,
            source_vertices: source.vertices().len(),
            neighbor_vertices: neighbor.vertices().len(),
            welded_vertices: pool_len,
            shared_vertices: shared,
            triangles,
            synthetic_vertices: 0,
            work_units,
            peak_bytes,
            max_seam_gap,
        },
    ))
}

/// One three-face corner merged into a single vertex pool.
///
/// A cube corner is where three faces meet, so three seam rows end there. The
/// corner sample must be the *same* vertex in all three, otherwise the corner
/// carries three coincident vertices and the seam has a hole exactly at the point
/// where three bands meet. This weld guarantees the opposite by construction:
/// [`FaceSeamCornerWeld::corner_index`] is the only pool vertex at the corner and
/// all three maps name it.
#[derive(Clone, Debug)]
pub struct FaceSeamCornerWeld {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    side_maps: [Vec<u32>; 3],
    corner_index: u32,
    stats: FaceSeamStats,
}

impl FaceSeamCornerWeld {
    /// Pooled positions, in metres.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Pooled normals, parallel to [`FaceSeamCornerWeld::positions`].
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// For each of the three rows, the pooled vertex index to use instead.
    pub fn side_maps(&self) -> &[Vec<u32>; 3] {
        &self.side_maps
    }

    /// The single pooled vertex that the corner collapsed to.
    pub const fn corner_index(&self) -> u32 {
        self.corner_index
    }

    /// Work and topology accounting.
    pub const fn stats(&self) -> FaceSeamStats {
        self.stats
    }
}

/// Merges the three rows that end at one cube corner into one vertex pool.
///
/// The corner is *derived*, not declared: each row contributes two candidate end
/// samples, and the unique triple that denotes the same spherical point with
/// `f32` equality is the corner. A caller therefore cannot mislabel a corner, and
/// an input that is not three faces meeting at a point is refused with
/// [`FaceGeometrySeamError::CornerNotShared`].
///
/// No triangle is emitted: a corner is a weld, and the three bands that approach
/// it are stitched pairwise by [`stitch_face_seam`].
///
/// # Errors
///
/// [`FaceGeometrySeamError::LimitsInvalid`] for an unusable budget,
/// [`FaceGeometrySeamError::FaceEdgeMismatch`] when two rows are on the same face,
/// [`FaceGeometrySeamError::CoordinateRange`] /
/// [`FaceGeometrySeamError::NonFiniteVertex`] for an out-of-range position,
/// [`FaceGeometrySeamError::PoleOnSeam`] for a sample on the `±Y` pole axis,
/// [`FaceGeometrySeamError::CornerNotShared`] when no unique corner exists, and
/// the vertex/work/byte limits when the pool does not fit.
pub fn stitch_face_corner(
    sides: [&FaceSeamRow; 3],
    limits: FaceSeamLimits,
) -> Result<FaceSeamCornerWeld, FaceGeometrySeamError> {
    check_limits(&limits)?;
    for row in sides {
        check_coordinates(row, &limits)?;
        check_poles(row)?;
    }
    let faces = [
        sides[0].edge().face(),
        sides[1].edge().face(),
        sides[2].edge().face(),
    ];
    if faces[0] == faces[1] || faces[1] == faces[2] || faces[0] == faces[2] {
        return Err(FaceGeometrySeamError::FaceEdgeMismatch);
    }

    // Derive the corner: exactly one (near_end, far_end) triple may agree.
    let mut found: Option<[usize; 3]> = None;
    let mut matches = 0usize;
    for first in [0usize, 1] {
        for second in [0usize, 1] {
            for third in [0usize, 1] {
                let ends = [first, second, third];
                let [a, b, c] = ends;
                let near = corner_position(sides[0], a);
                if near == corner_position(sides[1], b) && near == corner_position(sides[2], c) {
                    matches += 1;
                    found = Some(ends);
                }
            }
        }
    }
    if matches != 1 {
        return Err(FaceGeometrySeamError::CornerNotShared);
    }
    let ends = found.ok_or(FaceGeometrySeamError::CornerNotShared)?;
    let corner_rows = [
        corner_row_index(sides[0], ends[0]),
        corner_row_index(sides[1], ends[1]),
        corner_row_index(sides[2], ends[2]),
    ];

    let lengths = [
        sides[0].vertices().len(),
        sides[1].vertices().len(),
        sides[2].vertices().len(),
    ];
    let pool_len = lengths
        .iter()
        .try_fold(0usize, |total, length| total.checked_add(*length))
        .and_then(|total| total.checked_sub(2))
        .ok_or(FaceGeometrySeamError::SizeOverflow)?;
    let work_units = pool_len
        .checked_mul(8)
        .and_then(|count| {
            3usize
                .checked_mul(8)
                .and_then(|step| count.checked_add(step))
        })
        .ok_or(FaceGeometrySeamError::SizeOverflow)?;
    let peak_bytes = pool_len
        .checked_mul(24)
        .and_then(|bytes| {
            lengths
                .iter()
                .try_fold(0usize, |total, length| total.checked_add(*length))
                .and_then(|samples| samples.checked_mul(4))
                .and_then(|maps| bytes.checked_add(maps))
        })
        .ok_or(FaceGeometrySeamError::SizeOverflow)?;
    if pool_len > limits.max_vertices || pool_len as u64 > u32::MAX as u64 + 1 {
        return Err(FaceGeometrySeamError::VertexLimit);
    }
    if work_units > limits.max_work_units {
        return Err(FaceGeometrySeamError::WorkLimit);
    }
    if peak_bytes > limits.max_bytes {
        return Err(FaceGeometrySeamError::ByteLimit);
    }

    let corner_index =
        u32::try_from(corner_rows[0]).map_err(|_| FaceGeometrySeamError::IndexOverflow)?;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    positions
        .try_reserve(pool_len)
        .map_err(|_| FaceGeometrySeamError::AllocationFailed)?;
    let mut normals: Vec<[f32; 3]> = Vec::new();
    normals
        .try_reserve(pool_len)
        .map_err(|_| FaceGeometrySeamError::AllocationFailed)?;

    // Side 0 contributes its whole row; sides 1 and 2 drop their corner sample.
    let mut offsets = [0usize; 3];
    for (index, row) in sides.iter().enumerate() {
        let corner = corner_rows[index];
        offsets[index] = positions.len();
        for (sample, vertex) in row.vertices().iter().enumerate() {
            if sample == corner && index > 0 {
                continue;
            }
            positions.push(vertex.position);
            normals.push(unit(vertex.normal)?);
        }
    }

    // The corner normal is the sequential bisector of all three sides, so the
    // merged vertex is symmetric in the three inputs.
    let mut corner_normal = normals[corner_index as usize];
    for (index, row) in sides.iter().enumerate().skip(1) {
        let sample = row
            .vertices()
            .get(corner_rows[index])
            .ok_or(FaceGeometrySeamError::CornerNotShared)?;
        corner_normal = bisector(corner_normal, unit(sample.normal)?)?;
    }
    normals[corner_index as usize] = corner_normal;

    let mut side_maps: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (index, row) in sides.iter().enumerate() {
        let map = &mut side_maps[index];
        map.try_reserve(row.vertices().len())
            .map_err(|_| FaceGeometrySeamError::AllocationFailed)?;
        for sample in 0..row.vertices().len() {
            let pooled = if sample == corner_rows[index] {
                corner_index
            } else if sample < corner_rows[index] {
                u32::try_from(offsets[index] + sample)
                    .map_err(|_| FaceGeometrySeamError::IndexOverflow)?
            } else {
                u32::try_from(offsets[index] + sample - 1)
                    .map_err(|_| FaceGeometrySeamError::IndexOverflow)?
            };
            map.push(pooled);
        }
    }

    let lod_delta = sides[0]
        .lod()
        .abs_diff(sides[1].lod())
        .max(sides[1].lod().abs_diff(sides[2].lod()))
        .max(sides[0].lod().abs_diff(sides[2].lod()));
    Ok(FaceSeamCornerWeld {
        positions,
        normals,
        side_maps,
        corner_index,
        stats: FaceSeamStats {
            lod_delta,
            source_vertices: lengths[0],
            neighbor_vertices: lengths[1],
            welded_vertices: pool_len,
            shared_vertices: 3,
            triangles: 0,
            synthetic_vertices: 0,
            work_units,
            peak_bytes,
            max_seam_gap: 0.0,
        },
    })
}

impl From<crate::face_seam::FaceSeamError> for FaceGeometrySeamError {
    fn from(error: crate::face_seam::FaceSeamError) -> Self {
        match error {
            crate::face_seam::FaceSeamError::NonFiniteVertex => Self::NonFiniteVertex,
            crate::face_seam::FaceSeamError::SeamGapExceedsLimit => Self::SeamGapExceedsLimit,
            crate::face_seam::FaceSeamError::DegenerateNormal => Self::DegenerateNormal,
            crate::face_seam::FaceSeamError::SizeOverflow => Self::SizeOverflow,
            crate::face_seam::FaceSeamError::IndexOverflow => Self::IndexOverflow,
            _ => Self::ParamNotRepresentable,
        }
    }
}

/// The end sample of a row, `0` for the near end and `1` for the far end.
fn corner_position(row: &FaceSeamRow, end: usize) -> [f32; 3] {
    let index = corner_row_index(row, end);
    row.vertices()
        .get(index)
        .map_or([f32::NAN; 3], |vertex| vertex.position)
}

/// The row index of one end sample.
fn corner_row_index(row: &FaceSeamRow, end: usize) -> usize {
    if end == 0 {
        0
    } else {
        row.vertices().len().saturating_sub(1)
    }
}

/// The unit-sphere direction of a face lattice point.
fn direction_of(
    face: CubeFace,
    lattice: DcFaceParam,
    segments: u32,
) -> Result<[f32; 3], FaceGeometrySeamError> {
    let scale = 2.0 / segments as f32;
    let u = lattice.u() as f32 * scale - 1.0;
    let v = lattice.v() as f32 * scale - 1.0;
    let face_uv = FaceUv::new(face, u, v).map_err(|_| FaceGeometrySeamError::LatticeOutOfRange)?;
    Ok(face_uv_to_direction(face_uv).components())
}

/// The identity index map `[first, first + count)`.
fn identity_map(first: u32, count: u32) -> Result<Vec<u32>, FaceGeometrySeamError> {
    let mut map: Vec<u32> = Vec::new();
    map.try_reserve(count as usize)
        .map_err(|_| FaceGeometrySeamError::AllocationFailed)?;
    for offset in 0..count {
        map.push(
            first
                .checked_add(offset)
                .ok_or(FaceGeometrySeamError::IndexOverflow)?,
        );
    }
    Ok(map)
}

/// Validates a lattice size against the seam parameter's precision.
fn check_lattice(segments: u32) -> Result<(), FaceGeometrySeamError> {
    if segments == 0 || !segments.is_power_of_two() {
        return Err(FaceGeometrySeamError::LatticeNotPowerOfTwo);
    }
    if segments.trailing_zeros() > FACE_SEAM_MAX_LOD {
        return Err(FaceGeometrySeamError::LatticeOutOfRange);
    }
    Ok(())
}

/// Rejects an unusable budget.
fn check_limits(limits: &FaceSeamLimits) -> Result<(), FaceGeometrySeamError> {
    if !limits.max_abs_coordinate.is_finite() || limits.max_abs_coordinate <= 0.0 {
        return Err(FaceGeometrySeamError::LimitsInvalid);
    }
    if !limits.max_seam_gap.is_finite() || limits.max_seam_gap < 0.0 {
        return Err(FaceGeometrySeamError::LimitsInvalid);
    }
    if !limits.min_normal_cos.is_finite()
        || limits.min_normal_cos < 0.0
        || limits.min_normal_cos > 1.0
    {
        return Err(FaceGeometrySeamError::LimitsInvalid);
    }
    Ok(())
}

/// Checks every position of a row against the coordinate limit.
fn check_coordinates(
    row: &FaceSeamRow,
    limits: &FaceSeamLimits,
) -> Result<(), FaceGeometrySeamError> {
    for vertex in row.vertices() {
        for coordinate in vertex.position {
            if !coordinate.is_finite() {
                return Err(FaceGeometrySeamError::NonFiniteVertex);
            }
            if coordinate.abs() > limits.max_abs_coordinate {
                return Err(FaceGeometrySeamError::CoordinateRange);
            }
        }
    }
    Ok(())
}

/// Rejects a row that contains the `±Y` pole axis.
///
/// The two poles of a cube-sphere are the centres of the `+Y` and `-Y` faces, not
/// points of any cube edge, so a *seam* sample can never be one. If a caller hands
/// over a row that does, the seam atlas has no along direction there and the band
/// would be built on a singular cell, so the call fails closed instead.
fn check_poles(row: &FaceSeamRow) -> Result<(), FaceGeometrySeamError> {
    for vertex in row.vertices() {
        if vertex.position[0] == 0.0 && vertex.position[2] == 0.0 {
            return Err(FaceGeometrySeamError::PoleOnSeam);
        }
    }
    Ok(())
}

/// Turns the band's triangle windings to face the same way as the band frame.
///
/// The first triangle's facing decides the global sign and the whole band is
/// flipped when it points away, because which side of the seam the frame points
/// at is a property of the face rather than of the caller.
///
/// Triangles are *not* required to agree with each other. On a real LOD step the
/// finer row holds a midpoint the coarse row has no sample for, and that midpoint
/// sits outside the coarse chord by the sagitta of the sphere: the fan's middle
/// triangle then legitimately faces the other way, because the pentagon it
/// stitches is not planar. Demanding agreement would refuse every honest stitch.
/// A zero-area triangle is still refused outright, since it means the two rows
/// are the same polyline and the seam is a weld.
fn orient_band(
    positions: &[[f32; 3]],
    indices: &mut [u32],
    reference: [f32; 3],
) -> Result<(), FaceGeometrySeamError> {
    let mut facing = 0.0f32;
    for triangle in indices.chunks_exact(3) {
        let first = triangle[0] as usize;
        let second = triangle[1] as usize;
        let third = triangle[2] as usize;
        let geometric = cross3(
            difference3(positions[second], positions[first]),
            difference3(positions[third], positions[first]),
        );
        if dot3(geometric, geometric) == 0.0 {
            return Err(FaceGeometrySeamError::DegenerateTriangle);
        }
        if facing == 0.0 {
            facing = dot3(geometric, reference);
            if facing == 0.0 {
                return Err(FaceGeometrySeamError::DegenerateTriangle);
            }
        }
    }
    if facing < 0.0 {
        for triangle in indices.chunks_exact_mut(3) {
            triangle.swap(1, 2);
        }
    }
    Ok(())
}

/// Refuses a row whose samples do not advance along its edge in lattice order.
///
/// A row is the edge's samples taken in order, so sample `k` must sit on the seam
/// direction of lattice point `k`, whatever radius the tile uses. A row walked
/// backwards, or one whose samples were reordered, breaks that: it would pair the
/// seam's near end with the far end and shade the band inside out, so no winding
/// of the band could repair it.
fn check_row_order(
    row: &FaceSeamRow,
    side: SeamSide,
    alignment: SeamAlignment,
) -> Result<(), FaceGeometrySeamError> {
    let (edge, segments) = alignment.frame(side);
    for (sample, vertex) in row.vertices().iter().enumerate() {
        let index = u32::try_from(sample).map_err(|_| FaceGeometrySeamError::IndexOverflow)?;
        let lattice = seam_lattice(edge, index, 0, segments)?;
        let expected = direction_of(edge.face(), lattice, segments)?;
        let actual = unit(vertex.position)?;
        if dot3(expected, actual) < SEAM_DIRECTION_MIN_COS {
            return Err(FaceGeometrySeamError::WindingMismatch);
        }
    }
    Ok(())
}

/// The band's own normal, used to police the winding.
///
/// Both rows lie on the same spherical seam, so the band has area only because the
/// two faces disagree in radius — it bridges a crack. Its triangles are therefore
/// almost tangential, and the vertex normals, which are radial, cannot orient it:
/// their dot product with a triangle's geometric normal is proportional to the
/// crack width. The band's own frame is used instead, along the seam crossed with
/// across the gap, which stays well conditioned however thin the crack is.
fn band_reference(
    positions: &[[f32; 3]],
    alignment: SeamAlignment,
    source_samples: u32,
) -> Result<[f32; 3], FaceGeometrySeamError> {
    let stride = alignment.fine_segments() / alignment.source_segments();
    let start = alignment.pool_index(SeamSide::Source, 0, source_samples)? as usize;
    let along = alignment.pool_index(SeamSide::Source, stride, source_samples)? as usize;
    let gap = alignment.pool_index(SeamSide::Neighbor, 0, source_samples)? as usize;
    let reference = cross3(
        difference3(positions[along], positions[start]),
        difference3(positions[gap], positions[start]),
    );
    if dot3(reference, reference) == 0.0 {
        return Err(FaceGeometrySeamError::DegenerateTriangle);
    }
    Ok(reference)
}

/// The difference of two vectors.
fn difference3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The cross product of two vectors.
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The dot product of two vectors.
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The distance between two points.
fn distance3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let difference = difference3(a, b);
    libm::sqrtf(dot3(difference, difference))
}

/// The unit vector along `vector`.
fn unit(vector: [f32; 3]) -> Result<[f32; 3], FaceGeometrySeamError> {
    let length = libm::sqrtf(dot3(vector, vector));
    if !length.is_finite() || length <= 0.0 {
        return Err(FaceGeometrySeamError::DegenerateNormal);
    }
    Ok([vector[0] / length, vector[1] / length, vector[2] / length])
}

/// The unit vector that bisects two unit normals.
fn bisector(a: [f32; 3], b: [f32; 3]) -> Result<[f32; 3], FaceGeometrySeamError> {
    unit([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
}
