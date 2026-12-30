//! Collision export: stitched render surfaces as physics-consumable geometry.
//!
//! [`RegionSurface`] is what the renderer draws: a heightfield lattice or a
//! dual-contoured sheet, optionally carrying the boundary row its neighbours were
//! stitched against. Physics cannot consume that directly. A contact solver needs
//! one closed triangle mesh (or one heightfield patch) in which a seam is a single
//! polyline, not two coincident copies of the same samples, and in which no vertex
//! sits in the middle of someone else's edge.
//!
//! [`export_collision`] is that conversion. It is deliberately *not* a second
//! stitcher:
//!
//! * a seam is never re-generated. The caller passes the shipped stitch result -
//!   a [`FaceSeamWeld`] for equal or refined LODs across a face boundary, or a
//!   [`DcMultiLevelTransition`] for a band - and the export copies that result's
//!   own pool vertices and triangles into the mesh, verbatim.
//! * every pool vertex is checked, bit for bit, against the boundary row of the
//!   surface it belongs to, and against the other side of the same seam. A stitch
//!   whose samples are not exactly the surfaces' samples is refused
//!   ([`TerrainCollisionError::SeamMismatch`]) instead of being repaired.
//! * each side's seam-row vertices are then *re-pointed* at the stitch's pool
//!   vertices, and the vertices that no longer have a reference are dropped. The
//!   result has exactly one vertex per seam point, so the render mesh and the
//!   collision mesh differ only in that shared seam point, never in geometry.
//!
//! # Quantization
//!
//! Positions are copied bit for bit from the render surface. One unit is one
//! metre and nothing is rounded, so `exported.to_bits() == render.to_bits()` holds
//! for every coordinate and the executable form of the claim is a `to_bits`
//! comparison, not a tolerance. The representable resolution is therefore `f32`'s
//! own: about `6.0e-8 * |coordinate|`, i.e. roughly 6 micrometres at 100 m. The
//! export never invents a coordinate: a seam vertex comes from the pool the
//! stitcher published, and every other vertex comes from a render surface.
//!
//! # Formats
//!
//! [`CollisionFormat::TriangleSoup`] exports any batch as indexed triangles.
//! [`CollisionFormat::HeightfieldPatch`] exports exactly one heightfield surface
//! as `origin` + `spacing` + `segments` + heights; a dual-contoured surface has no
//! lattice to describe, so it must be exported as a soup
//! ([`TerrainCollisionError::RepresentationMix`]).
//!
//! # What a batch is
//!
//! A batch is a set of render surfaces plus the stitches between them. A surface
//! publishes at most one boundary row, so it takes part in at most one stitch;
//! seams therefore pair surfaces, and a batch with more than one surface must pair
//! all of them. An unstitched multi-surface batch is refused
//! ([`TerrainCollisionError::UnstitchedBatch`]): a collision mesh with a hole in
//! it is worse than no collision mesh.
//!
//! # Budgets and determinism
//!
//! Every budget in [`CollisionExportLimits`] is checked against the *peak*
//! reservation, before anything is appended, and the whole export is one
//! all-or-nothing call: on any failure the caller gets an error and no mesh, so
//! there is no partial result to leak. The output order is fixed by the input
//! order (surfaces in slot order, then seams in list order, then an ascending
//! vertex compaction), so exporting the same inputs twice produces bit-identical
//! positions, normals and indices.

use alloc::vec::Vec;
use core::ops::Range;

use crate::dc_lod_multilevel::DcMultiLevelTransition;
use crate::face_seam::{FaceSeamRow, FaceSeamWeld};
use crate::surface_query::{
    SurfaceRay, LATTICE_UNIFORMITY_RELATIVE, RAY_EDGE_SLACK_ULPS, RAY_T_BUCKET_RELATIVE,
};
use crate::terrain_representation_transition::{RegionRepresentation, RegionSurface};
use crate::tile::TileKey;

/// Version of the exported collision layout.
pub const TERRAIN_COLLISION_VERSION: u32 = 1;

/// Bytes one exported vertex occupies: a position and a normal.
const VERTEX_BYTES: usize = 24;

/// Bytes one exported triangle occupies: three `u32` indices.
const TRIANGLE_BYTES: usize = 12;

/// Bytes one heightfield-patch sample adds: its height.
const HEIGHT_BYTES: usize = 4;

/// The shape an export produces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollisionFormat {
    /// Indexed triangles: the format every batch can be exported to.
    TriangleSoup,
    /// One uniform lattice plus its heights: only a single heightfield surface
    /// can be described this way.
    HeightfieldPatch,
}

/// One stitch the export must reuse, named by the slots it joins.
///
/// The slots are indices into the batch's surface slice. `source` is the slot the
/// stitch was built with as its owner (the surface whose row the caller passed as
/// `source`), `neighbor` the other one.
#[derive(Debug)]
pub enum CollisionSeam<'a> {
    /// A shared-pool weld from [`crate::weld_face_seam`]: both sides are re-pointed
    /// at the weld's pool, and the pool's patch triangles (if any) are appended.
    Shared {
        /// Slot of the surface the weld was built with as its source.
        source: usize,
        /// Slot of the surface the weld was built with as its neighbour.
        neighbor: usize,
        /// The shipped weld whose pool is reused.
        weld: &'a FaceSeamWeld,
    },
    /// A multi-level band from [`crate::DcMultiLevelTransition::build`]: the band's
    /// pool and triangles are appended, and each side is re-pointed at its rail.
    Band {
        /// Slot of the surface the band was built with as its owner.
        source: usize,
        /// Slot of the surface the band was built with as its neighbour.
        neighbor: usize,
        /// The shipped band whose geometry is reused.
        transition: &'a DcMultiLevelTransition,
    },
}

impl CollisionSeam<'_> {
    /// Slot of the surface this seam was built with as its source (or owner).
    pub fn source(&self) -> usize {
        match self {
            Self::Shared { source, .. } | Self::Band { source, .. } => *source,
        }
    }

    /// Slot of the surface this seam was built with as its neighbour.
    pub fn neighbor(&self) -> usize {
        match self {
            Self::Shared { neighbor, .. } | Self::Band { neighbor, .. } => *neighbor,
        }
    }
}

/// Which shipped stitcher a seam receipt came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollisionSeamKind {
    /// A shared-pool weld: no triangles, one pool of unified samples.
    SharedPool,
    /// A multi-level band: a pool plus the ladder that fills the gap.
    MultiLevelBand,
}

/// Budgets of one export.
///
/// The first four are checked against the peak reservation, i.e. what the export
/// actually allocates before it drops the vertices its re-pointing made
/// unreferenced; `max_bytes` counts positions, normals, indices and (for a patch)
/// heights, not the receipt metadata.
#[derive(Clone, Copy, Debug)]
pub struct CollisionExportLimits {
    /// Largest number of vertices the export may reserve.
    pub max_vertices: usize,
    /// Largest number of triangles the export may reserve.
    pub max_triangles: usize,
    /// Largest number of bytes the export may reserve.
    pub max_bytes: usize,
    /// Largest number of work units the export may spend.
    pub max_work_units: usize,
    /// Largest absolute coordinate any exported position may have, in metres.
    pub max_abs_coordinate: f32,
}

impl CollisionExportLimits {
    /// Builds limits from their plain values.
    pub const fn new(
        max_vertices: usize,
        max_triangles: usize,
        max_bytes: usize,
        max_work_units: usize,
        max_abs_coordinate: f32,
    ) -> Self {
        Self {
            max_vertices,
            max_triangles,
            max_bytes,
            max_work_units,
            max_abs_coordinate,
        }
    }
}

/// What one export did, in the units the budgets are expressed in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionExportStats {
    /// Number of render surfaces in the batch.
    pub surfaces: usize,
    /// Number of stitches reused.
    pub seams: usize,
    /// Vertices in the finished mesh.
    pub vertices: usize,
    /// Triangles in the finished mesh.
    pub triangles: usize,
    /// Peak vertices reserved, before compaction.
    pub peak_vertices: usize,
    /// Peak triangles reserved, before compaction.
    pub peak_triangles: usize,
    /// Vertices the stitches contributed.
    pub stitch_vertices: usize,
    /// Triangles the stitches contributed.
    pub stitch_triangles: usize,
    /// Pool vertices both sides of a shared seam were re-pointed at.
    pub welded_vertices: usize,
    /// Vertices compaction dropped because nothing referenced them any more.
    pub compacted_vertices: usize,
    /// Work units spent.
    pub work_units: usize,
    /// Peak bytes reserved.
    pub peak_bytes: usize,
    /// Largest distance the export measured between a stitch vertex and the
    /// surface sample it replaces. The export refuses anything but exactly zero.
    pub max_seam_gap: f32,
}

/// Where a surface's triangles live in the exported mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionRange {
    tile: TileKey,
    representation: RegionRepresentation,
    start: u32,
    count: u32,
}

impl CollisionRange {
    /// The region the triangles came from.
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The representation the triangles came from.
    pub const fn representation(&self) -> RegionRepresentation {
        self.representation
    }

    /// The exported triangle indices of this surface, half-open.
    pub const fn triangles(&self) -> Range<u32> {
        self.start..self.start.saturating_add(self.count)
    }

    /// Number of triangles this surface contributed.
    pub const fn count(&self) -> u32 {
        self.count
    }
}

/// One reused stitch, with the index mapping physics needs to unify contacts.
///
/// `source_to_collision[k]` is the exported vertex that replaces the source row's
/// `k`-th sample, and `neighbor_to_collision[k]` does the same for the neighbour.
/// For a shared weld the two sides map onto the same pool vertex; for a band they
/// map onto the band's coarse and fine rails.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionSeamReceipt {
    source: usize,
    neighbor: usize,
    kind: CollisionSeamKind,
    lod_delta: u32,
    vertices: usize,
    triangles: usize,
    source_to_collision: Vec<u32>,
    neighbor_to_collision: Vec<u32>,
    max_seam_gap: f32,
}

impl CollisionSeamReceipt {
    /// Slot of the surface this seam was built with as its source (or owner).
    pub const fn source(&self) -> usize {
        self.source
    }

    /// Slot of the surface this seam was built with as its neighbour.
    pub const fn neighbor(&self) -> usize {
        self.neighbor
    }

    /// Which shipped stitcher produced the reused geometry.
    pub const fn kind(&self) -> CollisionSeamKind {
        self.kind
    }

    /// Absolute LOD difference the stitch bridged.
    pub const fn lod_delta(&self) -> u32 {
        self.lod_delta
    }

    /// Vertices the stitch contributed.
    pub const fn vertices(&self) -> usize {
        self.vertices
    }

    /// Triangles the stitch contributed.
    pub const fn triangles(&self) -> usize {
        self.triangles
    }

    /// Exported vertices replacing the source row's samples, in row order.
    pub fn source_to_collision(&self) -> &[u32] {
        &self.source_to_collision
    }

    /// Exported vertices replacing the neighbour row's samples, in row order.
    pub fn neighbor_to_collision(&self) -> &[u32] {
        &self.neighbor_to_collision
    }

    /// The measured seam gap; always exactly zero for an accepted export.
    pub const fn max_seam_gap(&self) -> f32 {
        self.max_seam_gap
    }
}

/// A heightfield patch: a uniform lattice plus one height per sample.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionHeightfieldPatch {
    origin: [f64; 2],
    spacing: [f64; 2],
    segments: u32,
    heights: Vec<f32>,
}

impl CollisionHeightfieldPatch {
    /// Local XZ position of sample `[0, 0]`.
    pub const fn origin(&self) -> [f64; 2] {
        self.origin
    }

    /// Positive local XZ spacing between adjacent samples.
    pub const fn spacing(&self) -> [f64; 2] {
        self.spacing
    }

    /// Cells along one edge.
    pub const fn segments(&self) -> u32 {
        self.segments
    }

    /// Samples along one edge, i.e. [`CollisionHeightfieldPatch::segments`] + 1.
    pub const fn side(&self) -> u32 {
        self.segments.saturating_add(1)
    }

    /// One height per sample, in the lattice's `z * side + x` order.
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }
}

/// A ray hit on the collision geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionRayHit {
    triangle: u32,
    t: f64,
    barycentric: [f64; 3],
    position: [f64; 3],
    normal: [f64; 3],
    geometric_normal: [f64; 3],
}

impl CollisionRayHit {
    /// Index of the hit triangle in the exported mesh.
    pub const fn triangle(&self) -> u32 {
        self.triangle
    }

    /// Ray parameter of the hit.
    pub const fn t(&self) -> f64 {
        self.t
    }

    /// Barycentric weights of the hit, ordered as the triangle's vertices.
    pub const fn barycentric(&self) -> [f64; 3] {
        self.barycentric
    }

    /// Hit position in metres.
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// Interpolated, normalised vertex normal at the hit.
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// Normal of the hit triangle itself.
    pub const fn geometric_normal(&self) -> [f64; 3] {
        self.geometric_normal
    }
}

/// How a height query found its sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollisionHeightSource {
    /// The O(1) patch path: the lattice cell and which half of it was used.
    Patch {
        /// Cell the query fell in, as `[x, z]`.
        cell: [u32; 2],
        /// Whether the cell's second triangle (`b, c, d`) was used.
        upper: bool,
    },
    /// The triangle path: the hit triangle.
    Triangle {
        /// Index of the hit triangle.
        triangle: u32,
    },
}

/// A height sample of the collision geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionHeightSample {
    height: f64,
    normal: [f64; 3],
    geometric_normal: [f64; 3],
    position: [f64; 3],
    source: CollisionHeightSource,
}

impl CollisionHeightSample {
    /// Height above the local origin, in metres.
    pub const fn height(&self) -> f64 {
        self.height
    }

    /// Interpolated, normalised vertex normal.
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// Normal of the triangle the height was read from.
    pub const fn geometric_normal(&self) -> [f64; 3] {
        self.geometric_normal
    }

    /// The sampled point: the query position with `height` as its `y`.
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// How the sample was found.
    pub const fn source(&self) -> CollisionHeightSource {
        self.source
    }
}

/// Why an export, or a collision query, was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainCollisionError {
    /// The batch holds no surface.
    EmptyBatch,
    /// A limit is zero, negative or not finite.
    LimitsInvalid,
    /// A coordinate is outside [`CollisionExportLimits::max_abs_coordinate`].
    CoordinateRange,
    /// A coordinate is not finite.
    NonFiniteCoordinate,
    /// Positions and normals have different lengths.
    AttributeMismatch,
    /// The index stream is not a multiple of three.
    TriangleStreamMismatch,
    /// A triangle names a vertex that does not exist.
    IndexOutOfRange,
    /// A triangle has zero area.
    DegenerateTriangle,
    /// The exported mesh has no triangle to query.
    EmptyGeometry,
    /// A surface takes part in a seam but publishes no boundary row.
    MissingBoundaryRow,
    /// A seam names a slot that does not exist.
    SeamIndexOutOfRange,
    /// A surface takes part in two seams, or a seam joins a slot to itself.
    SeamOverlap,
    /// A seam's LODs are not the LODs its stitch was built for.
    SeamLodMismatch,
    /// A stitch's samples are not bit for bit the surfaces' samples.
    SeamMismatch,
    /// A boundary sample has no vertex in its surface (dual contouring only).
    SeamVertexMissing,
    /// A boundary sample matches more than one vertex (dual contouring only).
    SeamVertexAmbiguous,
    /// A batch with more than one surface leaves a surface unstitched.
    UnstitchedBatch,
    /// A patch format was asked for a representation that has no lattice, or a
    /// mixed-representation batch cannot be stitched.
    RepresentationMix,
    /// A patch format was asked for a batch of more than one surface.
    FormatRequiresSingleSurface,
    /// A heightfield surface is not a uniform lattice.
    NotAUniformLattice,
    /// A query direction is zero.
    ZeroDirection,
    /// A triangle range or a parameter range is invalid.
    InvalidRange,
    /// The query position is outside the exported geometry.
    OutsideSurface,
    /// The query position is outside the exported patch.
    OutsideLattice,
    /// A count or byte total overflowed `usize`.
    SizeOverflow,
    /// [`CollisionExportLimits::max_vertices`] was exceeded.
    VertexLimit,
    /// [`CollisionExportLimits::max_triangles`] was exceeded.
    TriangleLimit,
    /// [`CollisionExportLimits::max_bytes`] was exceeded.
    ByteLimit,
    /// [`CollisionExportLimits::max_work_units`] was exceeded.
    WorkLimit,
    /// A buffer could not be reserved.
    AllocationFailed,
}

impl core::fmt::Display for TerrainCollisionError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let message = match self {
            Self::EmptyBatch => "the batch holds no surface",
            Self::LimitsInvalid => "a collision export limit is invalid",
            Self::CoordinateRange => "a coordinate is outside the allowed range",
            Self::NonFiniteCoordinate => "a coordinate is not finite",
            Self::AttributeMismatch => "positions and normals have different lengths",
            Self::TriangleStreamMismatch => "the index stream is not a multiple of three",
            Self::IndexOutOfRange => "a triangle names a vertex that does not exist",
            Self::DegenerateTriangle => "a triangle has zero area",
            Self::EmptyGeometry => "the exported mesh has no triangle",
            Self::MissingBoundaryRow => "a stitched surface publishes no boundary row",
            Self::SeamIndexOutOfRange => "a seam names a slot that does not exist",
            Self::SeamOverlap => "a surface takes part in two seams",
            Self::SeamLodMismatch => "a seam's LODs are not the ones it was built for",
            Self::SeamMismatch => "a stitch sample is not bitwise the surface's sample",
            Self::SeamVertexMissing => "a boundary sample has no vertex in its surface",
            Self::SeamVertexAmbiguous => "a boundary sample matches several vertices",
            Self::UnstitchedBatch => "a multi-surface batch leaves a surface unstitched",
            Self::RepresentationMix => "the batch mixes representations it cannot stitch",
            Self::FormatRequiresSingleSurface => "a patch describes exactly one surface",
            Self::NotAUniformLattice => "the heightfield is not a uniform lattice",
            Self::ZeroDirection => "the query direction is zero",
            Self::InvalidRange => "the requested range is invalid",
            Self::OutsideSurface => "the query position is outside the surface",
            Self::OutsideLattice => "the query position is outside the lattice",
            Self::SizeOverflow => "a count or byte total overflowed",
            Self::VertexLimit => "the vertex budget is too small",
            Self::TriangleLimit => "the triangle budget is too small",
            Self::ByteLimit => "the byte budget is too small",
            Self::WorkLimit => "the work budget is too small",
            Self::AllocationFailed => "a buffer could not be reserved",
        };
        formatter.write_str(message)
    }
}

impl core::error::Error for TerrainCollisionError {}

/// The collision geometry of one exported batch.
///
/// The mesh is indexed triangles in metres, plus - for
/// [`CollisionFormat::HeightfieldPatch`] - the patch view of the same lattice. The
/// patch and the triangles are two readings of one geometry: the patch's heights
/// are the lattice vertices' `y` values, and the triangles are the lattice's own
/// split, so a query through either path sees the same surface.
#[derive(Clone, Debug)]
pub struct TerrainCollision {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    bounds: ([f64; 3], [f64; 3]),
    t_bucket: f64,
    format: CollisionFormat,
    patch: Option<CollisionHeightfieldPatch>,
    ranges: Vec<CollisionRange>,
    seams: Vec<CollisionSeamReceipt>,
    stats: CollisionExportStats,
}

impl TerrainCollision {
    /// Exported positions, in metres.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Exported vertex normals.
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Exported triangles, each as three vertex indices.
    pub fn indices(&self) -> &[[u32; 3]] {
        &self.indices
    }

    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }

    /// Inclusive local-frame bounds of the whole mesh.
    pub const fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        self.bounds
    }

    /// The format this batch was exported to.
    pub const fn format(&self) -> CollisionFormat {
        self.format
    }

    /// The patch view, when the batch was exported as a patch.
    pub const fn patch(&self) -> Option<&CollisionHeightfieldPatch> {
        self.patch.as_ref()
    }

    /// The triangle range each surface contributed, in slot order.
    pub fn ranges(&self) -> &[CollisionRange] {
        &self.ranges
    }

    /// The range owning one exported triangle.
    pub fn range_of_triangle(&self, triangle: u32) -> Option<CollisionRange> {
        let range = self
            .ranges
            .iter()
            .find(|range| range.triangles().contains(&triangle))?;
        Some(*range)
    }

    /// The stitches this export reused, in list order.
    pub fn seams(&self) -> &[CollisionSeamReceipt] {
        &self.seams
    }

    /// What the export did, in budget units.
    pub const fn stats(&self) -> CollisionExportStats {
        self.stats
    }

    /// Bytes the finished mesh occupies: positions, normals, indices, heights.
    pub fn bytes(&self) -> usize {
        bytes_for(
            self.positions.len(),
            self.indices.len(),
            self.patch.is_some(),
        )
        .unwrap_or(usize::MAX)
    }

    /// The triangles of `range`, half-open and in export order.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionError::InvalidRange`] when the range is not inside the
    /// mesh.
    pub fn collision_triangles(
        &self,
        range: Range<u32>,
    ) -> Result<&[[u32; 3]], TerrainCollisionError> {
        let start =
            usize::try_from(range.start).map_err(|_| TerrainCollisionError::InvalidRange)?;
        let end = usize::try_from(range.end).map_err(|_| TerrainCollisionError::InvalidRange)?;
        if start > end {
            return Err(TerrainCollisionError::InvalidRange);
        }
        self.indices
            .get(start..end)
            .ok_or(TerrainCollisionError::InvalidRange)
    }

    /// The three positions of one exported triangle.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionError::IndexOutOfRange`] when the triangle does not exist.
    pub fn collision_triangle(
        &self,
        triangle: u32,
    ) -> Result<[[f32; 3]; 3], TerrainCollisionError> {
        let corners = self
            .indices
            .get(triangle as usize)
            .ok_or(TerrainCollisionError::IndexOutOfRange)?;
        let mut positions = [[0.0_f32; 3]; 3];
        for (slot, corner) in corners.iter().enumerate() {
            positions[slot] = *self
                .positions
                .get(*corner as usize)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?;
        }
        Ok(positions)
    }

    /// Casts a ray at the collision geometry.
    ///
    /// The semantics are the shipped ones: the nearest hit wins, ordered by
    /// `(t bucket, triangle index)`, so two hits within one bucket of
    /// `RAY_T_BUCKET_RELATIVE * diagonal` resolve to the lower triangle index, and
    /// a ray that hits an edge or a vertex is accepted by both triangles that own
    /// it.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionError::NonFiniteCoordinate`], [`TerrainCollisionError::ZeroDirection`],
    /// [`TerrainCollisionError::InvalidRange`] for a negative or `NaN` `t_max`, and
    /// [`TerrainCollisionError::EmptyGeometry`] when there is nothing to hit.
    pub fn collision_raycast(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<Option<CollisionRayHit>, TerrainCollisionError> {
        let origin = ray.origin();
        let direction = ray.direction();
        if !origin.iter().all(|value| value.is_finite())
            || !direction.iter().all(|value| value.is_finite())
        {
            return Err(TerrainCollisionError::NonFiniteCoordinate);
        }
        if direction == [0.0; 3] {
            return Err(TerrainCollisionError::ZeroDirection);
        }
        if t_max.is_nan() || t_max < 0.0 {
            return Err(TerrainCollisionError::InvalidRange);
        }
        if self.indices.is_empty() {
            return Err(TerrainCollisionError::EmptyGeometry);
        }
        let mut best: Option<(i64, u32, f64, [f64; 3])> = None;
        for (triangle, corners) in self.indices.iter().enumerate() {
            let [a, b, c] = self.corners(corners)?;
            let Some((t, barycentric)) = intersect_triangle(ray, a, b, c, t_max) else {
                continue;
            };
            let key = bucket_key(t, self.t_bucket);
            let better = match best {
                None => true,
                Some((current, index, _, _)) => (key, triangle as u32) < (current, index),
            };
            if better {
                best = Some((key, triangle as u32, t, barycentric));
            }
        }
        match best {
            Some((_, triangle, t, barycentric)) => {
                Ok(Some(self.hit(triangle, t, barycentric, ray)?))
            }
            None => Ok(None),
        }
    }

    /// Samples the collision geometry's height at a local XZ position.
    ///
    /// A patch answers in O(1) from its lattice, using the shipped interpolation
    /// rule (`a, c, b` for a lower cell half, `b, c, d` above the diagonal). A soup
    /// answers with a downward ray from above its bounds, which is the rule the
    /// shipped query uses for a non-heightfield representation.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionError::NonFiniteCoordinate`], [`TerrainCollisionError::OutsideLattice`]
    /// for a patch query outside the lattice, [`TerrainCollisionError::OutsideSurface`]
    /// for a soup query that hits nothing, and [`TerrainCollisionError::EmptyGeometry`].
    pub fn collision_height_at(
        &self,
        xz: [f64; 2],
    ) -> Result<CollisionHeightSample, TerrainCollisionError> {
        if !xz.iter().all(|value| value.is_finite()) {
            return Err(TerrainCollisionError::NonFiniteCoordinate);
        }
        match &self.patch {
            Some(patch) => self.height_from_patch(patch, xz),
            None => self.height_from_ray(xz),
        }
    }

    /// Reads the three positions of one triangle, as `f64`.
    fn corners(&self, corners: &[u32; 3]) -> Result<[[f64; 3]; 3], TerrainCollisionError> {
        let mut positions = [[0.0_f64; 3]; 3];
        for (slot, corner) in corners.iter().enumerate() {
            positions[slot] = vector(self.positions(), *corner)?;
        }
        Ok(positions)
    }

    /// Turns a ray candidate into a public hit.
    fn hit(
        &self,
        triangle: u32,
        t: f64,
        barycentric: [f64; 3],
        ray: &SurfaceRay,
    ) -> Result<CollisionRayHit, TerrainCollisionError> {
        let corners = self
            .indices
            .get(triangle as usize)
            .ok_or(TerrainCollisionError::IndexOutOfRange)?;
        let [a, b, c] = self.corners(corners)?;
        let geometric_normal = normalize(cross(sub(b, a), sub(c, a)))
            .ok_or(TerrainCollisionError::DegenerateTriangle)?;
        let mut blended = [[0.0_f64; 3]; 3];
        for (slot, corner) in corners.iter().enumerate() {
            let normal = self
                .normals
                .get(*corner as usize)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?;
            blended[slot] = normal.map(f64::from);
        }
        let normal = weighted_normal(blended, barycentric)
            .ok_or(TerrainCollisionError::DegenerateTriangle)?;
        Ok(CollisionRayHit {
            triangle,
            t,
            barycentric,
            position: ray.at(t),
            normal,
            geometric_normal,
        })
    }

    /// The O(1) patch path: locate the cell, pick the triangle, interpolate.
    fn height_from_patch(
        &self,
        patch: &CollisionHeightfieldPatch,
        xz: [f64; 2],
    ) -> Result<CollisionHeightSample, TerrainCollisionError> {
        let segments = patch.segments;
        let u = (xz[0] - patch.origin[0]) / patch.spacing[0];
        let v = (xz[1] - patch.origin[1]) / patch.spacing[1];
        let span = f64::from(segments);
        if !(u >= 0.0 && u <= span && v >= 0.0 && v <= span) {
            return Err(TerrainCollisionError::OutsideLattice);
        }
        let last = segments.saturating_sub(1);
        let i = clamp_cell(u, last);
        let j = clamp_cell(v, last);
        let fx = u - f64::from(i);
        let fz = v - f64::from(j);
        let side = patch.side() as usize;
        let corner = |x: u32, z: u32| -> Result<([f64; 3], [f64; 3]), TerrainCollisionError> {
            let offset = (z as usize)
                .checked_mul(side)
                .and_then(|offset| offset.checked_add(x as usize))
                .ok_or(TerrainCollisionError::SizeOverflow)?;
            let position = self
                .positions
                .get(offset)
                .ok_or(TerrainCollisionError::NotAUniformLattice)?
                .map(f64::from);
            let normal = self
                .normals
                .get(offset)
                .ok_or(TerrainCollisionError::NotAUniformLattice)?
                .map(f64::from);
            Ok((position, normal))
        };
        let a = corner(i, j)?;
        let b = corner(i.saturating_add(1), j)?;
        let c = corner(i, j.saturating_add(1))?;
        let (height, weights, triangle, upper) = if fx + fz <= 1.0 {
            let wa = 1.0 - fx - fz;
            (
                a.0[1] * wa + b.0[1] * fx + c.0[1] * fz,
                [wa, fx, fz],
                [a, b, c],
                false,
            )
        } else {
            let d = corner(i.saturating_add(1), j.saturating_add(1))?;
            let wb = 1.0 - fz;
            let wc = 1.0 - fx;
            let wd = fx + fz - 1.0;
            (
                b.0[1] * wb + c.0[1] * wc + d.0[1] * wd,
                [wb, wc, wd],
                [b, c, d],
                true,
            )
        };
        let geometric_normal = normalize(cross(
            sub(triangle[1].0, triangle[0].0),
            sub(triangle[2].0, triangle[0].0),
        ))
        .ok_or(TerrainCollisionError::DegenerateTriangle)?;
        let normal = weighted_normal([triangle[0].1, triangle[1].1, triangle[2].1], weights)
            .ok_or(TerrainCollisionError::DegenerateTriangle)?;
        Ok(CollisionHeightSample {
            height,
            normal,
            geometric_normal,
            position: [xz[0], height, xz[1]],
            source: CollisionHeightSource::Patch {
                cell: [i, j],
                upper,
            },
        })
    }

    /// The soup path: cast down from above the mesh's bounds.
    fn height_from_ray(
        &self,
        xz: [f64; 2],
    ) -> Result<CollisionHeightSample, TerrainCollisionError> {
        if self.indices.is_empty() {
            return Err(TerrainCollisionError::EmptyGeometry);
        }
        let extent = [
            self.bounds.1[0] - self.bounds.0[0],
            self.bounds.1[1] - self.bounds.0[1],
            self.bounds.1[2] - self.bounds.0[2],
        ];
        let scale = 1.0_f64.max(extent[0]).max(extent[1]).max(extent[2]);
        let origin = [xz[0], self.bounds.1[1] + scale, xz[1]];
        let ray = SurfaceRay::from_f64(origin, [0.0, -1.0, 0.0])
            .map_err(|_| TerrainCollisionError::NonFiniteCoordinate)?;
        let t_max = extent[1] + 2.0 * scale;
        let hit = self
            .collision_raycast(&ray, t_max)?
            .ok_or(TerrainCollisionError::OutsideSurface)?;
        Ok(CollisionHeightSample {
            height: hit.position[1],
            normal: hit.normal,
            geometric_normal: hit.geometric_normal,
            position: [xz[0], hit.position[1], xz[1]],
            source: CollisionHeightSource::Triangle {
                triangle: hit.triangle,
            },
        })
    }
}

/// Exports a stitched batch of render surfaces as collision geometry.
///
/// The batch's `surfaces` are copied in slot order, each surface's seam row is
/// re-pointed at the pool of the stitch named in `seams`, the stitches' own
/// vertices and triangles are appended, and the vertices nothing references any
/// more are dropped. Every seam sample is verified bit for bit against both sides
/// *and* against the stitch, so the result cannot drift from the render
/// representation; the shipped stitcher is the only thing that decides where a
/// seam vertex goes.
///
/// # Errors
///
/// Any of [`TerrainCollisionError`]. The export is all or nothing: on failure the
/// caller gets the error and no mesh, so no partial result can escape, and the
/// input surfaces are never modified.
pub fn export_collision(
    surfaces: &[RegionSurface],
    seams: &[CollisionSeam<'_>],
    format: CollisionFormat,
    limits: CollisionExportLimits,
) -> Result<TerrainCollision, TerrainCollisionError> {
    if surfaces.is_empty() {
        return Err(TerrainCollisionError::EmptyBatch);
    }
    if !limits.max_abs_coordinate.is_finite() || limits.max_abs_coordinate <= 0.0 {
        return Err(TerrainCollisionError::LimitsInvalid);
    }
    validate_batch(surfaces, seams, format)?;

    let mut budget = Budget::new(limits, format);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut ranges: Vec<CollisionRange> = Vec::new();
    let mut bases: Vec<u32> = Vec::new();

    for surface in surfaces {
        let base = positions.len() as u32;
        bases.push(base);
        let vertices = surface.positions().len();
        if vertices != surface.normals().len() {
            return Err(TerrainCollisionError::AttributeMismatch);
        }
        let flat = surface.indices();
        if !flat.len().is_multiple_of(3) {
            return Err(TerrainCollisionError::TriangleStreamMismatch);
        }
        let triangles = flat.len() / 3;
        budget.reserve(vertices, triangles, vertices + 4 * triangles)?;
        let start = indices.len() as u32;
        positions
            .try_reserve(vertices)
            .map_err(|_| TerrainCollisionError::AllocationFailed)?;
        normals
            .try_reserve(vertices)
            .map_err(|_| TerrainCollisionError::AllocationFailed)?;
        indices
            .try_reserve(triangles)
            .map_err(|_| TerrainCollisionError::AllocationFailed)?;
        for position in surface.positions() {
            check_coordinate(*position, limits.max_abs_coordinate)?;
            positions.push(*position);
        }
        for normal in surface.normals() {
            check_coordinate(*normal, limits.max_abs_coordinate)?;
            normals.push(*normal);
        }
        for triangle in flat.chunks_exact(3) {
            if triangle.iter().any(|index| *index as usize >= vertices) {
                return Err(TerrainCollisionError::IndexOutOfRange);
            }
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
            let corners = [a, b, c].map(|index| {
                positions
                    .get((base + index) as usize)
                    .copied()
                    .ok_or(TerrainCollisionError::IndexOutOfRange)
                    .map(|position| position.map(f64::from))
            });
            let corners = [corners[0]?, corners[1]?, corners[2]?];
            if length(cross(
                sub(corners[1], corners[0]),
                sub(corners[2], corners[0]),
            )) == 0.0
            {
                return Err(TerrainCollisionError::DegenerateTriangle);
            }
            indices.push([base + a, base + b, base + c]);
        }
        ranges.push(CollisionRange {
            tile: surface.tile(),
            representation: surface.representation(),
            start,
            count: triangles as u32,
        });
    }

    let mut receipts: Vec<CollisionSeamReceipt> = Vec::new();
    receipts
        .try_reserve(seams.len())
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    let mut max_seam_gap = 0.0_f32;
    for seam in seams {
        let source = seam.source();
        let neighbor = seam.neighbor();
        let source_row = surfaces[source]
            .boundary_row()
            .ok_or(TerrainCollisionError::MissingBoundaryRow)?;
        let neighbor_row = surfaces[neighbor]
            .boundary_row()
            .ok_or(TerrainCollisionError::MissingBoundaryRow)?;
        let source_rail = surface_rail(&surfaces[source], source_row, bases[source])?;
        let neighbor_rail = surface_rail(&surfaces[neighbor], neighbor_row, bases[neighbor])?;
        let mut seam_gap = 0.0_f32;
        let (kind, lod_delta, stitched_vertices, stitched_triangles, source_map, neighbor_map) =
            match seam {
                CollisionSeam::Shared { weld, .. } => {
                    if source_row.lod().abs_diff(neighbor_row.lod()) != weld.lod_delta() {
                        return Err(TerrainCollisionError::SeamLodMismatch);
                    }
                    if weld.source_to_welded().len() != source_row.vertices().len()
                        || weld.neighbor_to_welded().len() != neighbor_row.vertices().len()
                    {
                        return Err(TerrainCollisionError::SeamMismatch);
                    }
                    let pool = weld.positions();
                    let pool_normals = weld.normals();
                    if pool.len() != pool_normals.len() {
                        return Err(TerrainCollisionError::AttributeMismatch);
                    }
                    if !weld.patch_indices().len().is_multiple_of(3) {
                        return Err(TerrainCollisionError::TriangleStreamMismatch);
                    }
                    let stitched = weld.patch_indices().len() / 3;
                    budget.reserve(
                        pool.len(),
                        stitched,
                        source_rail.len() + neighbor_rail.len() + pool.len() + 3 * stitched,
                    )?;
                    let base = positions.len() as u32;
                    for position in pool {
                        check_coordinate(*position, limits.max_abs_coordinate)?;
                        positions.push(*position);
                    }
                    for normal in pool_normals {
                        check_coordinate(*normal, limits.max_abs_coordinate)?;
                        normals.push(*normal);
                    }
                    for triangle in weld.patch_indices().chunks_exact(3) {
                        if triangle.iter().any(|index| (*index as usize) >= pool.len()) {
                            return Err(TerrainCollisionError::IndexOutOfRange);
                        }
                        indices.push([base + triangle[0], base + triangle[1], base + triangle[2]]);
                    }
                    let mut pairs: Vec<(u32, u32)> = Vec::new();
                    pairs
                        .try_reserve(source_rail.len())
                        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
                    for (sample, welded) in weld.source_to_welded().iter().enumerate() {
                        let (old, new) = pooled_pair(
                            &source_rail,
                            source_row,
                            sample,
                            *welded,
                            pool,
                            base,
                            &mut seam_gap,
                        )?;
                        pairs.push((old, new));
                    }
                    remap_surface(&mut indices, &ranges[source], &pairs)?;
                    let mut neighbor_pairs: Vec<(u32, u32)> = Vec::new();
                    neighbor_pairs
                        .try_reserve(neighbor_rail.len())
                        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
                    for (sample, welded) in weld.neighbor_to_welded().iter().enumerate() {
                        let (old, new) = pooled_pair(
                            &neighbor_rail,
                            neighbor_row,
                            sample,
                            *welded,
                            pool,
                            base,
                            &mut seam_gap,
                        )?;
                        neighbor_pairs.push((old, new));
                    }
                    remap_surface(&mut indices, &ranges[neighbor], &neighbor_pairs)?;
                    let mut source_map: Vec<u32> = Vec::new();
                    source_map
                        .try_reserve(pairs.len())
                        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
                    for (_, new) in &pairs {
                        source_map.push(*new);
                    }
                    let mut neighbor_map: Vec<u32> = Vec::new();
                    neighbor_map
                        .try_reserve(neighbor_pairs.len())
                        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
                    for (_, new) in &neighbor_pairs {
                        neighbor_map.push(*new);
                    }
                    (
                        CollisionSeamKind::SharedPool,
                        weld.lod_delta(),
                        pool.len(),
                        stitched,
                        source_map,
                        neighbor_map,
                    )
                }
                CollisionSeam::Band { transition, .. } => {
                    let band = transition.seam();
                    if surfaces[source].lod() != band.owner_lod()
                        || surfaces[neighbor].lod() != band.neighbor_lod()
                    {
                        return Err(TerrainCollisionError::SeamLodMismatch);
                    }
                    let levels = transition.levels();
                    let coarse_offset = transition
                        .level_vertex_offset(0)
                        .ok_or(TerrainCollisionError::SeamMismatch)?;
                    let fine_offset = transition
                        .level_vertex_offset(levels)
                        .ok_or(TerrainCollisionError::SeamMismatch)?;
                    let coarse_is_source = !band.owner_is_finer();
                    let (coarse_row, fine_row, coarse_rail, fine_rail) = if coarse_is_source {
                        (source_row, neighbor_row, &source_rail, &neighbor_rail)
                    } else {
                        (neighbor_row, source_row, &neighbor_rail, &source_rail)
                    };
                    if transition.level_vertices(0) != Some(coarse_row.vertices().len())
                        || transition.level_vertices(levels) != Some(fine_row.vertices().len())
                    {
                        return Err(TerrainCollisionError::SeamMismatch);
                    }
                    let pool = transition.positions();
                    let pool_normals = transition.normals();
                    if pool.len() != pool_normals.len() {
                        return Err(TerrainCollisionError::AttributeMismatch);
                    }
                    if !transition.indices().len().is_multiple_of(3) {
                        return Err(TerrainCollisionError::TriangleStreamMismatch);
                    }
                    let stitched = transition.indices().len() / 3;
                    budget.reserve(
                        pool.len(),
                        stitched,
                        source_rail.len() + neighbor_rail.len() + pool.len() + 3 * stitched,
                    )?;
                    let base = positions.len() as u32;
                    for position in pool {
                        check_coordinate(*position, limits.max_abs_coordinate)?;
                        positions.push(*position);
                    }
                    for normal in pool_normals {
                        check_coordinate(*normal, limits.max_abs_coordinate)?;
                        normals.push(*normal);
                    }
                    for triangle in transition.indices().chunks_exact(3) {
                        if triangle.iter().any(|index| (*index as usize) >= pool.len()) {
                            return Err(TerrainCollisionError::IndexOutOfRange);
                        }
                        indices.push([base + triangle[0], base + triangle[1], base + triangle[2]]);
                    }
                    let mut coarse_map: Vec<u32> = Vec::new();
                    coarse_map
                        .try_reserve(coarse_rail.len())
                        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
                    for (sample, _) in coarse_rail.iter().enumerate() {
                        let offset = coarse_offset
                            .checked_add(sample)
                            .ok_or(TerrainCollisionError::SizeOverflow)?;
                        let pooled = *pool
                            .get(offset)
                            .ok_or(TerrainCollisionError::SeamMismatch)?;
                        measure_gap(pooled, coarse_row, sample, &mut seam_gap)?;
                        let new = base
                            .checked_add(offset as u32)
                            .ok_or(TerrainCollisionError::SizeOverflow)?;
                        coarse_map.push(new);
                    }
                    let mut fine_map: Vec<u32> = Vec::new();
                    fine_map
                        .try_reserve(fine_rail.len())
                        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
                    for (sample, _) in fine_rail.iter().enumerate() {
                        let offset = fine_offset
                            .checked_add(sample)
                            .ok_or(TerrainCollisionError::SizeOverflow)?;
                        let pooled = *pool
                            .get(offset)
                            .ok_or(TerrainCollisionError::SeamMismatch)?;
                        measure_gap(pooled, fine_row, sample, &mut seam_gap)?;
                        let new = base
                            .checked_add(offset as u32)
                            .ok_or(TerrainCollisionError::SizeOverflow)?;
                        fine_map.push(new);
                    }
                    let coarse_slot = if coarse_is_source { source } else { neighbor };
                    let fine_slot = if coarse_is_source { neighbor } else { source };
                    remap_slot(&mut indices, &ranges[coarse_slot], coarse_rail, &coarse_map)?;
                    remap_slot(&mut indices, &ranges[fine_slot], fine_rail, &fine_map)?;
                    let (source_map, neighbor_map) = if coarse_is_source {
                        (coarse_map, fine_map)
                    } else {
                        (fine_map, coarse_map)
                    };
                    (
                        CollisionSeamKind::MultiLevelBand,
                        band.delta(),
                        pool.len(),
                        stitched,
                        source_map,
                        neighbor_map,
                    )
                }
            };
        if seam_gap != 0.0 {
            return Err(TerrainCollisionError::SeamMismatch);
        }
        if seam_gap > max_seam_gap {
            max_seam_gap = seam_gap;
        }
        receipts.push(CollisionSeamReceipt {
            source,
            neighbor,
            kind,
            lod_delta,
            vertices: stitched_vertices,
            triangles: stitched_triangles,
            source_to_collision: source_map,
            neighbor_to_collision: neighbor_map,
            max_seam_gap: seam_gap,
        });
    }
    let pinned: Vec<u32> = receipts
        .iter()
        .flat_map(|receipt| {
            receipt
                .source_to_collision
                .iter()
                .chain(receipt.neighbor_to_collision.iter())
                .copied()
        })
        .collect();
    let (compacted, map) = compact_vertices(&mut positions, &mut normals, &mut indices, &pinned)?;
    for receipt in &mut receipts {
        for target in receipt
            .source_to_collision
            .iter_mut()
            .chain(receipt.neighbor_to_collision.iter_mut())
        {
            *target = *map
                .get(*target as usize)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?;
        }
    }

    let patch = match format {
        CollisionFormat::HeightfieldPatch => Some(derive_patch(&surfaces[0], &positions)?),
        CollisionFormat::TriangleSoup => None,
    };
    let bounds = mesh_bounds(&positions)?;
    let extent = sub(bounds.1, bounds.0);
    let diagonal = length(extent);
    let t_bucket = if diagonal > 0.0 {
        diagonal * RAY_T_BUCKET_RELATIVE
    } else {
        RAY_T_BUCKET_RELATIVE
    };
    let stats = CollisionExportStats {
        surfaces: surfaces.len(),
        seams: seams.len(),
        vertices: positions.len(),
        triangles: indices.len(),
        peak_vertices: budget.vertices,
        peak_triangles: budget.triangles,
        stitch_vertices: receipts.iter().map(CollisionSeamReceipt::vertices).sum(),
        stitch_triangles: receipts.iter().map(CollisionSeamReceipt::triangles).sum(),
        welded_vertices: receipts
            .iter()
            .filter(|receipt| receipt.kind == CollisionSeamKind::SharedPool)
            .map(CollisionSeamReceipt::vertices)
            .sum(),
        compacted_vertices: compacted,
        work_units: budget.work,
        peak_bytes: budget.bytes,
        max_seam_gap,
    };
    Ok(TerrainCollision {
        positions,
        normals,
        indices,
        bounds,
        t_bucket,
        format,
        patch,
        ranges,
        seams: receipts,
        stats,
    })
}

/// The bytes a mesh of `vertices` vertices and `triangles` triangles occupies.
fn bytes_for(vertices: usize, triangles: usize, patch: bool) -> Option<usize> {
    let mut bytes = vertices
        .checked_mul(VERTEX_BYTES)?
        .checked_add(triangles.checked_mul(TRIANGLE_BYTES)?)?;
    if patch {
        bytes = bytes.checked_add(vertices.checked_mul(HEIGHT_BYTES)?)?;
    }
    Some(bytes)
}

/// The running budget of one export.
struct Budget {
    limits: CollisionExportLimits,
    patch: bool,
    vertices: usize,
    triangles: usize,
    bytes: usize,
    work: usize,
}

impl Budget {
    /// Starts an accounting for `limits`.
    fn new(limits: CollisionExportLimits, format: CollisionFormat) -> Self {
        Self {
            limits,
            patch: matches!(format, CollisionFormat::HeightfieldPatch),
            vertices: 0,
            triangles: 0,
            bytes: 0,
            work: 0,
        }
    }

    /// Reserves `vertices` vertices, `triangles` triangles and `work` work units.
    fn reserve(
        &mut self,
        vertices: usize,
        triangles: usize,
        work: usize,
    ) -> Result<(), TerrainCollisionError> {
        let total_vertices = self
            .vertices
            .checked_add(vertices)
            .ok_or(TerrainCollisionError::SizeOverflow)?;
        let total_triangles = self
            .triangles
            .checked_add(triangles)
            .ok_or(TerrainCollisionError::SizeOverflow)?;
        let total_work = self
            .work
            .checked_add(work)
            .ok_or(TerrainCollisionError::SizeOverflow)?;
        let total_bytes = bytes_for(total_vertices, total_triangles, self.patch)
            .ok_or(TerrainCollisionError::SizeOverflow)?;
        if total_work > self.limits.max_work_units {
            return Err(TerrainCollisionError::WorkLimit);
        }
        if total_vertices > self.limits.max_vertices {
            return Err(TerrainCollisionError::VertexLimit);
        }
        if total_triangles > self.limits.max_triangles {
            return Err(TerrainCollisionError::TriangleLimit);
        }
        if total_bytes > self.limits.max_bytes {
            return Err(TerrainCollisionError::ByteLimit);
        }
        self.vertices = total_vertices;
        self.triangles = total_triangles;
        self.work = total_work;
        self.bytes = total_bytes;
        Ok(())
    }
}

/// Checks the batch against itself and the requested format.
fn validate_batch(
    surfaces: &[RegionSurface],
    seams: &[CollisionSeam<'_>],
    format: CollisionFormat,
) -> Result<(), TerrainCollisionError> {
    if matches!(format, CollisionFormat::HeightfieldPatch) {
        if surfaces.len() != 1 {
            return Err(TerrainCollisionError::FormatRequiresSingleSurface);
        }
        if !surfaces[0].representation().is_heightfield() {
            return Err(TerrainCollisionError::RepresentationMix);
        }
    }
    let mut used: Vec<u8> = Vec::new();
    used.try_reserve(surfaces.len())
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    used.resize(surfaces.len(), 0);
    for seam in seams {
        let source = seam.source();
        let neighbor = seam.neighbor();
        if source >= surfaces.len() || neighbor >= surfaces.len() {
            return Err(TerrainCollisionError::SeamIndexOutOfRange);
        }
        if source == neighbor {
            return Err(TerrainCollisionError::SeamOverlap);
        }
        for slot in [source, neighbor] {
            let count = used
                .get_mut(slot)
                .ok_or(TerrainCollisionError::SeamIndexOutOfRange)?;
            if *count != 0 {
                return Err(TerrainCollisionError::SeamOverlap);
            }
            *count = 1;
        }
    }
    let heightfields = surfaces
        .iter()
        .filter(|surface| surface.representation().is_heightfield())
        .count();
    let mixed = heightfields != 0 && heightfields != surfaces.len();
    let unstitched = used.contains(&0);
    if mixed && unstitched {
        return Err(TerrainCollisionError::RepresentationMix);
    }
    if surfaces.len() > 1 && unstitched {
        return Err(TerrainCollisionError::UnstitchedBatch);
    }
    Ok(())
}

/// The lattice offsets of one edge's samples, in [`FaceSeamRow`] order.
fn edge_offsets(
    edge: crate::tile::TileEdge,
    side: usize,
) -> Result<Vec<usize>, TerrainCollisionError> {
    let last = side.saturating_sub(1);
    let mut offsets: Vec<usize> = Vec::new();
    offsets
        .try_reserve(side)
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    for index in 0..side {
        let offset = match edge {
            crate::tile::TileEdge::West => index.checked_mul(side),
            crate::tile::TileEdge::East => index
                .checked_mul(side)
                .and_then(|offset| offset.checked_add(last)),
            crate::tile::TileEdge::South => Some(index),
            crate::tile::TileEdge::North => last
                .checked_mul(side)
                .and_then(|row| row.checked_add(index)),
        }
        .ok_or(TerrainCollisionError::SizeOverflow)?;
        offsets.push(offset);
    }
    Ok(offsets)
}

/// The exported vertices replacing one row's samples.
///
/// A heightfield derives its row from its own lattice, so the mapping is
/// structural: the edge's lattice offsets, checked bit for bit against the row. A
/// dual-contoured surface has no lattice, so the row must be the extractor's own
/// boundary vertices; the mapping is a bit-exact position lookup, and both a miss
/// and a collision are refused rather than guessed.
fn surface_rail(
    surface: &RegionSurface,
    row: &FaceSeamRow,
    base: u32,
) -> Result<Vec<u32>, TerrainCollisionError> {
    if row.lod() != surface.lod() {
        return Err(TerrainCollisionError::SeamLodMismatch);
    }
    let side = 1_u32
        .checked_shl(surface.lod())
        .and_then(|segments| segments.checked_add(1))
        .ok_or(TerrainCollisionError::SizeOverflow)?;
    let mut rail: Vec<u32> = Vec::new();
    rail.try_reserve(row.vertices().len())
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    if surface.representation().is_heightfield() {
        let offsets = edge_offsets(row.edge().edge(), side as usize)?;
        for (sample, vertex) in row.vertices().iter().enumerate() {
            let offset = *offsets
                .get(sample)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?;
            let position = *surface
                .positions()
                .get(offset)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?;
            if bits(position) != bits(vertex.position) {
                return Err(TerrainCollisionError::SeamMismatch);
            }
            let index = base
                .checked_add(offset as u32)
                .ok_or(TerrainCollisionError::SizeOverflow)?;
            rail.push(index);
        }
        return Ok(rail);
    }
    for vertex in row.vertices() {
        let mut found: Option<u32> = None;
        for (index, position) in surface.positions().iter().enumerate() {
            if bits(*position) == bits(vertex.position) {
                if found.is_some() {
                    return Err(TerrainCollisionError::SeamVertexAmbiguous);
                }
                found = Some(index as u32);
            }
        }
        let index = found.ok_or(TerrainCollisionError::SeamVertexMissing)?;
        rail.push(
            base.checked_add(index)
                .ok_or(TerrainCollisionError::SizeOverflow)?,
        );
    }
    Ok(rail)
}

/// The source-side pair for one pooled sample, with its gap measured.
fn pooled_pair(
    rail: &[u32],
    row: &FaceSeamRow,
    sample: usize,
    welded: u32,
    pool: &[[f32; 3]],
    base: u32,
    max_seam_gap: &mut f32,
) -> Result<(u32, u32), TerrainCollisionError> {
    let old = *rail
        .get(sample)
        .ok_or(TerrainCollisionError::SeamMismatch)?;
    let pooled = pool
        .get(welded as usize)
        .ok_or(TerrainCollisionError::SeamMismatch)?;
    measure_gap(*pooled, row, sample, max_seam_gap)?;
    let new = base
        .checked_add(welded)
        .ok_or(TerrainCollisionError::SizeOverflow)?;
    Ok((old, new))
}

/// Records the distance between a stitch vertex and the sample it replaces.
fn measure_gap(
    pooled: [f32; 3],
    row: &FaceSeamRow,
    sample: usize,
    max_seam_gap: &mut f32,
) -> Result<(), TerrainCollisionError> {
    let vertex = row
        .vertices()
        .get(sample)
        .ok_or(TerrainCollisionError::SeamMismatch)?;
    let delta = [
        pooled[0] - vertex.position[0],
        pooled[1] - vertex.position[1],
        pooled[2] - vertex.position[2],
    ];
    let gap = length(delta.map(f64::from)) as f32;
    if gap > *max_seam_gap {
        *max_seam_gap = gap;
    }
    if bits(pooled) != bits(vertex.position) {
        return Err(TerrainCollisionError::SeamMismatch);
    }
    Ok(())
}

/// Re-points one surface's seam-row vertices at its stitch's vertices.
fn remap_slot(
    indices: &mut [[u32; 3]],
    range: &CollisionRange,
    rail: &[u32],
    targets: &[u32],
) -> Result<(), TerrainCollisionError> {
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    pairs
        .try_reserve(rail.len())
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    for (old, new) in rail.iter().zip(targets.iter()) {
        pairs.push((*old, *new));
    }
    remap_surface(indices, range, &pairs)
}

/// Re-points the vertices named in `pairs` inside one surface's triangle range.
fn remap_surface(
    indices: &mut [[u32; 3]],
    range: &CollisionRange,
    pairs: &[(u32, u32)],
) -> Result<(), TerrainCollisionError> {
    if pairs.is_empty() {
        return Ok(());
    }
    let mut sorted: Vec<(u32, u32)> = Vec::new();
    sorted
        .try_reserve(pairs.len())
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    sorted.extend_from_slice(pairs);
    sorted.sort_unstable_by_key(|pair| pair.0);
    let triangles = range.triangles();
    let start =
        usize::try_from(triangles.start).map_err(|_| TerrainCollisionError::InvalidRange)?;
    let end = usize::try_from(triangles.end).map_err(|_| TerrainCollisionError::InvalidRange)?;
    for triangle in indices
        .get_mut(start..end)
        .ok_or(TerrainCollisionError::InvalidRange)?
    {
        for corner in triangle.iter_mut() {
            if let Ok(found) = sorted.binary_search_by_key(&*corner, |pair| pair.0) {
                *corner = sorted[found].1;
            }
        }
    }
    Ok(())
}

/// Drops every vertex nothing references, squeezing the rest into ascending order.
fn compact_vertices(
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    indices: &mut [[u32; 3]],
    pinned: &[u32],
) -> Result<(usize, Vec<u32>), TerrainCollisionError> {
    let count = positions.len();
    if normals.len() != count {
        return Err(TerrainCollisionError::AttributeMismatch);
    }
    let mut referenced: Vec<bool> = Vec::new();
    referenced
        .try_reserve(count)
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    referenced.resize(count, false);
    for triangle in indices.iter() {
        for corner in triangle {
            let slot = referenced
                .get_mut(*corner as usize)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?;
            *slot = true;
        }
    }
    for index in pinned {
        let slot = referenced
            .get_mut(*index as usize)
            .ok_or(TerrainCollisionError::IndexOutOfRange)?;
        *slot = true;
    }
    let mut map: Vec<u32> = Vec::new();
    map.try_reserve(count)
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    map.resize(count, u32::MAX);
    let mut kept_positions: Vec<[f32; 3]> = Vec::new();
    let mut kept_normals: Vec<[f32; 3]> = Vec::new();
    kept_positions
        .try_reserve(count)
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    kept_normals
        .try_reserve(count)
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    for index in 0..count {
        if !*referenced
            .get(index)
            .ok_or(TerrainCollisionError::IndexOutOfRange)?
        {
            continue;
        }
        let slot = map
            .get_mut(index)
            .ok_or(TerrainCollisionError::IndexOutOfRange)?;
        *slot = kept_positions.len() as u32;
        kept_positions.push(
            *positions
                .get(index)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?,
        );
        kept_normals.push(
            *normals
                .get(index)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?,
        );
    }
    let dropped = count - kept_positions.len();
    for triangle in indices.iter_mut() {
        for corner in triangle.iter_mut() {
            *corner = *map
                .get(*corner as usize)
                .ok_or(TerrainCollisionError::IndexOutOfRange)?;
        }
    }
    *positions = kept_positions;
    *normals = kept_normals;
    Ok((dropped, map))
}

/// Describes the exported lattice of a heightfield surface as a patch.
fn derive_patch(
    surface: &RegionSurface,
    positions: &[[f32; 3]],
) -> Result<CollisionHeightfieldPatch, TerrainCollisionError> {
    let lod = surface.lod();
    let segments = 1_u32
        .checked_shl(lod)
        .ok_or(TerrainCollisionError::SizeOverflow)?;
    let side = segments
        .checked_add(1)
        .ok_or(TerrainCollisionError::SizeOverflow)?;
    let samples = u64::from(side) * u64::from(side);
    if samples != positions.len() as u64 {
        return Err(TerrainCollisionError::NotAUniformLattice);
    }
    let first = positions
        .first()
        .ok_or(TerrainCollisionError::EmptyGeometry)?
        .map(f64::from);
    let next_x = positions
        .get(1)
        .ok_or(TerrainCollisionError::NotAUniformLattice)?
        .map(f64::from);
    let next_z = positions
        .get(side as usize)
        .ok_or(TerrainCollisionError::NotAUniformLattice)?
        .map(f64::from);
    let origin = [first[0], first[2]];
    let spacing = [next_x[0] - origin[0], next_z[2] - origin[1]];
    if !(spacing[0] > 0.0 && spacing[1] > 0.0) {
        return Err(TerrainCollisionError::NotAUniformLattice);
    }
    for z in 0..side {
        for x in 0..side {
            let offset = (z as usize) * (side as usize) + (x as usize);
            let position = positions
                .get(offset)
                .ok_or(TerrainCollisionError::NotAUniformLattice)?
                .map(f64::from);
            let expected_x = origin[0] + f64::from(x) * spacing[0];
            let expected_z = origin[1] + f64::from(z) * spacing[1];
            if !agrees(position[0], expected_x) || !agrees(position[2], expected_z) {
                return Err(TerrainCollisionError::NotAUniformLattice);
            }
        }
    }
    let mut heights: Vec<f32> = Vec::new();
    heights
        .try_reserve(positions.len())
        .map_err(|_| TerrainCollisionError::AllocationFailed)?;
    for position in positions {
        heights.push(position[1]);
    }
    Ok(CollisionHeightfieldPatch {
        origin,
        spacing,
        segments,
        heights,
    })
}

/// Inclusive bounds of a vertex stream.
fn mesh_bounds(positions: &[[f32; 3]]) -> Result<([f64; 3], [f64; 3]), TerrainCollisionError> {
    let first = positions
        .first()
        .ok_or(TerrainCollisionError::EmptyGeometry)?
        .map(f64::from);
    let mut minimum = first;
    let mut maximum = first;
    for position in positions {
        let position = position.map(f64::from);
        for axis in 0..3 {
            if position[axis] < minimum[axis] {
                minimum[axis] = position[axis];
            }
            if position[axis] > maximum[axis] {
                maximum[axis] = position[axis];
            }
        }
    }
    if !minimum.iter().all(|value| value.is_finite())
        || !maximum.iter().all(|value| value.is_finite())
    {
        return Err(TerrainCollisionError::SizeOverflow);
    }
    Ok((minimum, maximum))
}

/// Rejects a coordinate that is not finite or outside the allowed range.
fn check_coordinate(
    coordinate: [f32; 3],
    max_abs_coordinate: f32,
) -> Result<(), TerrainCollisionError> {
    for value in coordinate {
        if !value.is_finite() {
            return Err(TerrainCollisionError::NonFiniteCoordinate);
        }
        if value.abs() > max_abs_coordinate {
            return Err(TerrainCollisionError::CoordinateRange);
        }
    }
    Ok(())
}

/// The bit pattern of a position, for exact seam comparisons.
fn bits(position: [f32; 3]) -> [u32; 3] {
    position.map(f32::to_bits)
}

/// Reads one position as `f64`.
fn vector(positions: &[[f32; 3]], index: u32) -> Result<[f64; 3], TerrainCollisionError> {
    positions
        .get(index as usize)
        .map(|position| position.map(f64::from))
        .ok_or(TerrainCollisionError::IndexOutOfRange)
}

/// `true` when an `f32`-encoded coordinate agrees with its lattice prediction.
fn agrees(value: f64, expected: f64) -> bool {
    let tolerance = LATTICE_UNIFORMITY_RELATIVE * 1.0_f64.max(value.abs()).max(expected.abs());
    (value - expected).abs() <= tolerance
}

/// Clamped cell coordinate of a lattice span.
fn clamp_cell(value: f64, last: u32) -> u32 {
    let last_float = f64::from(last);
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    if value >= last_float {
        return last;
    }
    libm::floor(value) as u32
}

/// The ordering bucket of one `t`.
fn bucket_key(t: f64, bucket: f64) -> i64 {
    if t.is_nan() || t <= 0.0 {
        return 0;
    }
    let scaled = t / bucket;
    if scaled >= 9.0e15 {
        return i64::MAX;
    }
    scaled as i64
}

/// Rounding allowance of `left - right`, from the two rounded products.
fn slack(left: f64, right: f64) -> f64 {
    f64::from(RAY_EDGE_SLACK_ULPS) * f64::EPSILON * (left.abs() + right.abs())
}

/// Watertight ray/triangle intersection, in the same arithmetic as the shipped
/// query so that both report the same `t` for the same triangle.
fn intersect_triangle(
    ray: &SurfaceRay,
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    t_max: f64,
) -> Option<(f64, [f64; 3])> {
    let origin = ray.origin();
    let direction = ray.direction();
    let absolute = [direction[0].abs(), direction[1].abs(), direction[2].abs()];
    let (kz, kx, ky) = if absolute[0] > absolute[1] {
        if absolute[0] > absolute[2] {
            (0, 1, 2)
        } else {
            (2, 0, 1)
        }
    } else if absolute[1] > absolute[2] {
        (1, 2, 0)
    } else {
        (2, 0, 1)
    };
    let (kx, ky) = if direction[kz] < 0.0 {
        (ky, kx)
    } else {
        (kx, ky)
    };
    let depth = direction[kz];
    if depth == 0.0 {
        return None;
    }
    let shear_x = direction[kx] / depth;
    let shear_y = direction[ky] / depth;
    let scale_z = 1.0 / depth;
    let project = |point: [f64; 3]| -> [f64; 3] {
        let relative = sub(point, origin);
        [
            relative[kx] - shear_x * relative[kz],
            relative[ky] - shear_y * relative[kz],
            relative[kz] * scale_z,
        ]
    };
    let a = project(a);
    let b = project(b);
    let c = project(c);
    let e0 = a[0] * b[1] - a[1] * b[0];
    let e1 = b[0] * c[1] - b[1] * c[0];
    let e2 = c[0] * a[1] - c[1] * a[0];
    let s0 = slack(a[0] * b[1], a[1] * b[0]);
    let s1 = slack(b[0] * c[1], b[1] * c[0]);
    let s2 = slack(c[0] * a[1], c[1] * a[0]);
    let negative = e0 < -s0 || e1 < -s1 || e2 < -s2;
    let positive = e0 > s0 || e1 > s1 || e2 > s2;
    if negative && positive {
        return None;
    }
    let det = e0 + e1 + e2;
    if det == 0.0 {
        return None;
    }
    let inv = 1.0 / det;
    let weights = [e1 * inv, e2 * inv, e0 * inv];
    let tolerance = [s1 * inv.abs(), s2 * inv.abs(), s0 * inv.abs()];
    if weights[0] < -tolerance[0]
        || weights[1] < -tolerance[1]
        || weights[0] + weights[1] > 1.0 + tolerance[2]
    {
        return None;
    }
    let t = weights[0] * a[2] + weights[1] * b[2] + weights[2] * c[2];
    if t.is_nan() || t < 0.0 || t > t_max {
        return None;
    }
    Some((t, weights))
}

/// Interpolates three vertex normals and normalises the result.
fn weighted_normal(normals: [[f64; 3]; 3], weights: [f64; 3]) -> Option<[f64; 3]> {
    let blended = add(
        add(mul(normals[0], weights[0]), mul(normals[1], weights[1])),
        mul(normals[2], weights[2]),
    );
    normalize(blended)
}

/// Vector difference.
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Vector sum.
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Scalar multiple.
fn mul(vector: [f64; 3], scalar: f64) -> [f64; 3] {
    [vector[0] * scalar, vector[1] * scalar, vector[2] * scalar]
}

/// Dot product.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean length.
fn length(vector: [f64; 3]) -> f64 {
    libm::sqrt(dot(vector, vector))
}

/// Unit vector, or `None` when the input has zero length.
fn normalize(vector: [f64; 3]) -> Option<[f64; 3]> {
    let magnitude = length(vector);
    if magnitude > 0.0 && magnitude.is_finite() {
        Some(mul(vector, 1.0 / magnitude))
    } else {
        None
    }
}
