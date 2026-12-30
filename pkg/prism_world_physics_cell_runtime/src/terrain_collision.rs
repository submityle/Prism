//! Atomic world-cell lifecycle for terrain-derived collision meshes.
//!
//! [`TerrainCollisionCellHost`] decorates a [`SceneHost`] exactly like
//! [`SdfPhysicsCellHost`](crate::SdfPhysicsCellHost) does for sparse SDF cells:
//! the payload is decoded and completely staged before the downstream host is
//! touched, one commit publishes the new collision mesh, and a downstream
//! failure leaves the previous snapshot bit for bit unchanged. A resident mesh is
//! disposable derived state: [`TerrainCollisionCellHost::evict_derived_cell`]
//! drops it without disturbing the authoritative cell or any other physics
//! representation of the same sector.
//!
//! The query surface hands physics a borrowed view
//! ([`TerrainCollisionCellView`]) over the decoded storage, so a contact batch is
//! adapted with a struct literal and never with a copy. Every borrow is charged
//! against the host's query budget.
//!
//! # Coexistence with SDF cells
//!
//! Both hosts keep their own residency. One cell may carry only a collision
//! mesh, only an SDF, or both, because the two are separate decorators over the
//! same scene host rather than two payloads of one frame. Evicting the derived
//! state of one representation never touches the other; only
//! [`SceneHost::evict_cell`] retires both, and it does so through the
//! authoritative cell.

use alloc::vec::Vec;
use core::fmt;

use prism_world_physics_bridge::{SdfTerrainContactError, SdfTerrainTriangles};
use prism_world_runtime::SceneHost;
use prism_world_stream::{CellManifest, SectorId};
use prism_world_terrain::CollisionFormat;

use crate::checksum::Fnv1a64;

/// Bytes one position or normal occupies on the wire and in memory.
const VERTEX_BYTES: usize = 12;
/// Bytes one triangle's three indices occupy.
const TRIANGLE_BYTES: usize = 12;
/// Bytes one patch height occupies.
const HEIGHT_BYTES: usize = 4;

/// One which stream a non-finite coordinate was rejected in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainCollisionStream {
    /// Vertex positions.
    Positions,
    /// Vertex normals.
    Normals,
    /// Patch lattice origin.
    PatchOrigin,
    /// Patch lattice spacing.
    PatchSpacing,
    /// Patch lattice heights.
    PatchHeights,
}

impl fmt::Display for TerrainCollisionStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Positions => "positions",
            Self::Normals => "normals",
            Self::PatchOrigin => "patch origin",
            Self::PatchSpacing => "patch spacing",
            Self::PatchHeights => "patch heights",
        };
        f.write_str(name)
    }
}

/// Structural failure while assembling a collision mesh from its parts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainCollisionMeshError {
    /// The normal stream is not one entry per position.
    AttributeMismatch {
        /// Positions supplied.
        positions: usize,
        /// Normals supplied.
        normals: usize,
    },
    /// The mesh has nothing to query; a cell must carry at least one triangle.
    EmptyGeometry {
        /// Vertices supplied.
        vertices: usize,
        /// Triangles supplied.
        triangles: usize,
    },
    /// A triangle names a vertex outside the position stream.
    IndexOutOfRange {
        /// Offending triangle.
        triangle: u32,
        /// Offending vertex index.
        index: u32,
        /// Vertices available.
        vertices: u32,
    },
    /// A coordinate in one stream is not finite.
    NonFiniteCoordinate {
        /// Rejected stream.
        stream: TerrainCollisionStream,
        /// Element index inside that stream.
        element: u32,
    },
    /// A patch was attached to a soup, or a patch format carried none.
    FormatPatchMismatch {
        /// Declared format.
        format: CollisionFormat,
        /// Whether a patch was supplied.
        patch: bool,
    },
    /// A patch declared zero segments.
    PatchSegmentsZero,
    /// A patch's side is not exactly its segment count plus one.
    PatchSideMismatch {
        /// Declared segments.
        segments: u32,
        /// Declared side.
        side: u32,
    },
    /// A patch's height count is not `side * side`.
    PatchHeightCountMismatch {
        /// Declared side.
        side: u32,
        /// Heights supplied.
        heights: usize,
    },
    /// A patch lattice side overflows the addressable height count.
    PatchLatticeOverflow {
        /// Declared side.
        side: u32,
    },
    /// A patch spacing is zero, negative or not finite.
    PatchSpacingInvalid {
        /// Offending axis: zero is X, one is Z.
        axis: usize,
    },
}

impl fmt::Display for TerrainCollisionMeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AttributeMismatch { positions, normals } => write!(
                f,
                "collision mesh attribute mismatch: {positions} positions, {normals} normals"
            ),
            Self::EmptyGeometry {
                vertices,
                triangles,
            } => write!(
                f,
                "collision mesh has no geometry: {vertices} vertices, {triangles} triangles"
            ),
            Self::IndexOutOfRange {
                triangle,
                index,
                vertices,
            } => write!(
                f,
                "collision triangle {triangle} names vertex {index} of {vertices}"
            ),
            Self::NonFiniteCoordinate { stream, element } => {
                write!(f, "collision {stream} element {element} is not finite")
            }
            Self::FormatPatchMismatch { format, patch } => write!(
                f,
                "collision format {format:?} does not match patch presence {patch}"
            ),
            Self::PatchSegmentsZero => f.write_str("collision patch has no segment"),
            Self::PatchSideMismatch { segments, side } => {
                write!(f, "collision patch side {side} is not {segments} + 1")
            }
            Self::PatchHeightCountMismatch { side, heights } => write!(
                f,
                "collision patch side {side} needs {} heights, got {heights}",
                side.saturating_mul(*side)
            ),
            Self::PatchLatticeOverflow { side } => {
                write!(f, "collision patch side {side} overflows the lattice")
            }
            Self::PatchSpacingInvalid { axis } => {
                write!(f, "collision patch spacing on axis {axis} is not positive")
            }
        }
    }
}

impl std::error::Error for TerrainCollisionMeshError {}

/// One decoded uniform lattice patch: `origin`, `spacing`, `segments` and heights.
///
/// This is the persistence form of [`CollisionFormat::HeightfieldPatch`]. The
/// heights are the lattice vertices' own `y` values, so a decoded patch and a
/// decoded soup of the same surface describe one geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainCollisionPatch {
    origin: [f64; 2],
    spacing: [f64; 2],
    segments: u32,
    side: u32,
    heights: Vec<f32>,
}

impl TerrainCollisionPatch {
    /// Builds a validated patch lattice.
    ///
    /// # Errors
    ///
    /// Any [`TerrainCollisionMeshError`] describing a malformed lattice: zero
    /// segments, a side that is not `segments + 1`, a height count that is not
    /// `side * side`, a non-positive or non-finite spacing, or a non-finite
    /// origin.
    pub fn new(
        origin: [f64; 2],
        spacing: [f64; 2],
        segments: u32,
        side: u32,
        heights: Vec<f32>,
    ) -> Result<Self, TerrainCollisionMeshError> {
        if segments == 0 {
            return Err(TerrainCollisionMeshError::PatchSegmentsZero);
        }
        let expected_side = segments.saturating_add(1);
        if side != expected_side {
            return Err(TerrainCollisionMeshError::PatchSideMismatch { segments, side });
        }
        let expected_heights = u64::from(side)
            .checked_mul(u64::from(side))
            .ok_or(TerrainCollisionMeshError::PatchLatticeOverflow { side })?;
        if u64::try_from(heights.len()) != Ok(expected_heights) {
            return Err(TerrainCollisionMeshError::PatchHeightCountMismatch {
                side,
                heights: heights.len(),
            });
        }
        for (axis, value) in spacing.iter().enumerate() {
            if !value.is_finite() || *value <= 0.0 {
                return Err(TerrainCollisionMeshError::PatchSpacingInvalid { axis });
            }
        }
        for (axis, value) in origin.iter().enumerate() {
            if !value.is_finite() {
                return Err(TerrainCollisionMeshError::NonFiniteCoordinate {
                    stream: TerrainCollisionStream::PatchOrigin,
                    element: axis as u32,
                });
            }
        }
        for (index, height) in heights.iter().enumerate() {
            if !height.is_finite() {
                return Err(TerrainCollisionMeshError::NonFiniteCoordinate {
                    stream: TerrainCollisionStream::PatchHeights,
                    element: index as u32,
                });
            }
        }
        Ok(Self {
            origin,
            spacing,
            segments,
            side,
            heights,
        })
    }

    /// Returns the lattice origin in the collision frame, as `[x, z]`.
    #[must_use]
    pub const fn origin(&self) -> [f64; 2] {
        self.origin
    }

    /// Returns the lattice spacing, as `[x, z]`.
    #[must_use]
    pub const fn spacing(&self) -> [f64; 2] {
        self.spacing
    }

    /// Returns the lattice segment count per axis.
    #[must_use]
    pub const fn segments(&self) -> u32 {
        self.segments
    }

    /// Returns the lattice sample count per axis (`segments + 1`).
    #[must_use]
    pub const fn side(&self) -> u32 {
        self.side
    }

    /// Returns the heights in `z * side + x` order.
    #[must_use]
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// Returns the borrowed patch view.
    #[must_use]
    pub fn view(&self) -> TerrainCollisionPatchView<'_> {
        TerrainCollisionPatchView {
            origin: self.origin,
            spacing: self.spacing,
            segments: self.segments,
            side: self.side,
            heights: &self.heights,
        }
    }
}

/// Borrowed view of one decoded patch lattice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainCollisionPatchView<'a> {
    origin: [f64; 2],
    spacing: [f64; 2],
    segments: u32,
    side: u32,
    heights: &'a [f32],
}

impl<'a> TerrainCollisionPatchView<'a> {
    /// Returns the lattice origin in the collision frame, as `[x, z]`.
    #[must_use]
    pub const fn origin(&self) -> [f64; 2] {
        self.origin
    }

    /// Returns the lattice spacing, as `[x, z]`.
    #[must_use]
    pub const fn spacing(&self) -> [f64; 2] {
        self.spacing
    }

    /// Returns the lattice segment count per axis.
    #[must_use]
    pub const fn segments(&self) -> u32 {
        self.segments
    }

    /// Returns the lattice sample count per axis.
    #[must_use]
    pub const fn side(&self) -> u32 {
        self.side
    }

    /// Returns the borrowed heights in `z * side + x` order.
    #[must_use]
    pub const fn heights(&self) -> &'a [f32] {
        self.heights
    }
}

/// One decoded collision mesh with its content identity and bounds.
///
/// Positions, normals and indices are stored as separate contiguous streams
/// precisely so a borrow of them is the layout
/// [`SdfTerrainTriangles`](prism_world_physics_bridge::SdfTerrainTriangles)
/// already consumes.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainCollisionMesh {
    format: CollisionFormat,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    patch: Option<TerrainCollisionPatch>,
    bounds: ([f64; 3], [f64; 3]),
    content_hash: u64,
}

impl TerrainCollisionMesh {
    /// Builds a mesh from owned streams, deriving bounds and the content hash.
    ///
    /// # Errors
    ///
    /// Any [`TerrainCollisionMeshError`]: a stream length mismatch, empty
    /// geometry, an index outside the position stream, a non-finite coordinate,
    /// or an inconsistent patch lattice.
    pub fn new(
        format: CollisionFormat,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
        patch: Option<TerrainCollisionPatch>,
    ) -> Result<Self, TerrainCollisionMeshError> {
        if positions.len() != normals.len() {
            return Err(TerrainCollisionMeshError::AttributeMismatch {
                positions: positions.len(),
                normals: normals.len(),
            });
        }
        if positions.len() < 3 || indices.is_empty() {
            return Err(TerrainCollisionMeshError::EmptyGeometry {
                vertices: positions.len(),
                triangles: indices.len(),
            });
        }
        if matches!(format, CollisionFormat::HeightfieldPatch) != patch.is_some() {
            return Err(TerrainCollisionMeshError::FormatPatchMismatch {
                format,
                patch: patch.is_some(),
            });
        }
        let vertices = u32::try_from(positions.len()).map_err(|_| {
            TerrainCollisionMeshError::IndexOutOfRange {
                triangle: 0,
                index: u32::MAX,
                vertices: u32::MAX,
            }
        })?;
        for (index, position) in positions.iter().enumerate() {
            for value in position {
                if !value.is_finite() {
                    return Err(TerrainCollisionMeshError::NonFiniteCoordinate {
                        stream: TerrainCollisionStream::Positions,
                        element: index as u32,
                    });
                }
            }
        }
        for (index, normal) in normals.iter().enumerate() {
            for value in normal {
                if !value.is_finite() {
                    return Err(TerrainCollisionMeshError::NonFiniteCoordinate {
                        stream: TerrainCollisionStream::Normals,
                        element: index as u32,
                    });
                }
            }
        }
        for (triangle, corners) in indices.iter().enumerate() {
            for corner in corners {
                if *corner >= vertices {
                    return Err(TerrainCollisionMeshError::IndexOutOfRange {
                        triangle: triangle as u32,
                        index: *corner,
                        vertices,
                    });
                }
            }
        }
        let bounds = bounds_of(&positions);
        let content_hash = content_hash(
            &positions,
            &normals,
            &indices,
            patch.as_ref().map(TerrainCollisionPatch::heights),
        );
        Ok(Self {
            format,
            positions,
            normals,
            indices,
            patch,
            bounds,
            content_hash,
        })
    }

    /// Adapts a shipped terrain collision export without re-deriving anything.
    ///
    /// The streams are copied once, at decode time; queries afterwards borrow
    /// them. Bounds are recomputed from the copied positions so a mesh can never
    /// claim bounds its geometry does not have.
    ///
    /// # Errors
    ///
    /// Any [`TerrainCollisionMeshError`] the exported streams would violate.
    pub fn from_export(
        collision: &prism_world_terrain::TerrainCollision,
    ) -> Result<Self, TerrainCollisionMeshError> {
        let patch = collision.patch().map(|patch| {
            TerrainCollisionPatch::new(
                patch.origin(),
                patch.spacing(),
                patch.segments(),
                patch.side(),
                patch.heights().to_vec(),
            )
        });
        let patch = patch.transpose()?;
        Self::new(
            collision.format(),
            collision.positions().to_vec(),
            collision.normals().to_vec(),
            collision.indices().to_vec(),
            patch,
        )
    }

    /// Returns the geometry format.
    #[must_use]
    pub const fn format(&self) -> CollisionFormat {
        self.format
    }

    /// Returns the position stream in metres.
    #[must_use]
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Returns the normal stream.
    #[must_use]
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Returns the triangle stream.
    #[must_use]
    pub fn indices(&self) -> &[[u32; 3]] {
        &self.indices
    }

    /// Returns the patch lattice, when the mesh carries one.
    #[must_use]
    pub const fn patch(&self) -> Option<&TerrainCollisionPatch> {
        self.patch.as_ref()
    }

    /// Returns inclusive bounds of the mesh, as `(min, max)` in metres.
    #[must_use]
    pub const fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        self.bounds
    }

    /// Returns the canonical content hash of the geometry streams.
    #[must_use]
    pub const fn content_hash(&self) -> u64 {
        self.content_hash
    }

    /// Returns the vertex count.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Returns the triangle count.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }

    /// Returns the retained logical bytes: positions, normals, indices, heights.
    #[must_use]
    pub fn logical_bytes(&self) -> usize {
        mesh_bytes(
            self.positions.len(),
            self.indices.len(),
            self.patch.as_ref().map_or(0, |patch| patch.heights.len()),
        )
    }

    /// Returns a borrowed view over the stored streams.
    #[must_use]
    pub fn view(&self) -> TerrainCollisionCellView<'_> {
        TerrainCollisionCellView {
            sector: SectorId::new(0, 0, 0, 0),
            revision: 0,
            positions: &self.positions,
            normals: &self.normals,
            indices: &self.indices,
            patch: self.patch.as_ref().map(TerrainCollisionPatch::view),
        }
    }
}

/// Returns the logical bytes of a mesh's streams.
pub(crate) fn mesh_bytes(vertices: usize, triangles: usize, heights: usize) -> usize {
    vertices
        .saturating_mul(VERTEX_BYTES)
        .saturating_mul(2)
        .saturating_add(triangles.saturating_mul(TRIANGLE_BYTES))
        .saturating_add(heights.saturating_mul(HEIGHT_BYTES))
}

/// Returns the canonical content hash of the geometry streams.
///
/// The encoder hashes the bytes it wrote and this function hashes the same bytes
/// field by field in wire order, so a decoded mesh and an encoded frame always
/// agree on the digest.
pub(crate) fn content_hash(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[[u32; 3]],
    heights: Option<&[f32]>,
) -> u64 {
    let mut hash = Fnv1a64::new();
    for position in positions {
        for value in position {
            hash.write(&value.to_le_bytes());
        }
    }
    for normal in normals {
        for value in normal {
            hash.write(&value.to_le_bytes());
        }
    }
    for corners in indices {
        for corner in corners {
            hash.write(&corner.to_le_bytes());
        }
    }
    if let Some(heights) = heights {
        for height in heights {
            hash.write(&height.to_le_bytes());
        }
    }
    hash.finish()
}

/// Returns inclusive bounds of a position stream.
pub(crate) fn bounds_of(positions: &[[f32; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for position in positions {
        for axis in 0..3 {
            let value = f64::from(position[axis]);
            if value < min[axis] {
                min[axis] = value;
            }
            if value > max[axis] {
                max[axis] = value;
            }
        }
    }
    (min, max)
}

/// One decoded collision cell: its identity, revision and mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainCollisionCellSnapshot {
    sector: SectorId,
    revision: u64,
    mesh: TerrainCollisionMesh,
}

impl TerrainCollisionCellSnapshot {
    /// Associates a decoded mesh with its cell identity and revision.
    #[must_use]
    pub const fn new(sector: SectorId, revision: u64, mesh: TerrainCollisionMesh) -> Self {
        Self {
            sector,
            revision,
            mesh,
        }
    }

    /// Returns the owning cell identity.
    #[must_use]
    pub const fn sector(&self) -> SectorId {
        self.sector
    }

    /// Returns the source revision.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns the decoded mesh.
    #[must_use]
    pub const fn mesh(&self) -> &TerrainCollisionMesh {
        &self.mesh
    }

    /// Returns the same mesh under another revision.
    #[must_use]
    pub fn with_revision(self, revision: u64) -> Self {
        Self { revision, ..self }
    }

    /// Returns the geometry format.
    #[must_use]
    pub const fn format(&self) -> CollisionFormat {
        self.mesh.format()
    }

    /// Returns the vertex count.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.mesh.vertex_count()
    }

    /// Returns the triangle count.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.mesh.triangle_count()
    }

    /// Returns inclusive bounds, as `(min, max)` in metres.
    #[must_use]
    pub const fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        self.mesh.bounds()
    }

    /// Returns the canonical content hash.
    #[must_use]
    pub const fn content_hash(&self) -> u64 {
        self.mesh.content_hash()
    }

    /// Returns the retained logical bytes.
    #[must_use]
    pub fn logical_bytes(&self) -> usize {
        self.mesh.logical_bytes()
    }

    /// Returns the cell statistics without borrowing the geometry.
    #[must_use]
    pub fn stats(&self) -> TerrainCollisionCellStats {
        TerrainCollisionCellStats {
            sector: self.sector,
            revision: self.revision,
            format: self.mesh.format(),
            vertices: self.mesh.vertex_count(),
            triangles: self.mesh.triangle_count(),
            bounds_min: self.mesh.bounds().0,
            bounds_max: self.mesh.bounds().1,
            bytes: self.mesh.logical_bytes(),
            content_hash: self.mesh.content_hash(),
        }
    }

    /// Returns a borrowed view over the decoded storage.
    #[must_use]
    pub fn view(&self) -> TerrainCollisionCellView<'_> {
        TerrainCollisionCellView {
            sector: self.sector,
            revision: self.revision,
            positions: self.mesh.positions(),
            normals: self.mesh.normals(),
            indices: self.mesh.indices(),
            patch: self.mesh.patch().map(TerrainCollisionPatch::view),
        }
    }
}

/// Borrowed, zero-copy view of one resident collision cell.
///
/// Every slice points into the storage the decoder produced; constructing the
/// view allocates nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainCollisionCellView<'a> {
    sector: SectorId,
    revision: u64,
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    indices: &'a [[u32; 3]],
    patch: Option<TerrainCollisionPatchView<'a>>,
}

impl<'a> TerrainCollisionCellView<'a> {
    /// Returns the owning cell identity.
    #[must_use]
    pub const fn sector(&self) -> SectorId {
        self.sector
    }

    /// Returns the revision this view was published as.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns the borrowed position stream.
    #[must_use]
    pub const fn positions(&self) -> &'a [[f32; 3]] {
        self.positions
    }

    /// Returns the borrowed normal stream.
    #[must_use]
    pub const fn normals(&self) -> &'a [[f32; 3]] {
        self.normals
    }

    /// Returns the borrowed triangle stream.
    #[must_use]
    pub const fn indices(&self) -> &'a [[u32; 3]] {
        self.indices
    }

    /// Returns the borrowed patch lattice, when the cell carries one.
    #[must_use]
    pub const fn patch(&self) -> Option<TerrainCollisionPatchView<'a>> {
        self.patch
    }

    /// Returns the vertex count.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Returns the triangle count.
    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.indices.len()
    }

    /// Adapts the view into the physics-side triangle contract without copying.
    ///
    /// # Errors
    ///
    /// [`SdfTerrainContactError::NormalStreamLengthMismatch`] when the normal
    /// stream is not one entry per position. Decoded cells can never violate it;
    /// the error exists because the contract is fallible.
    pub fn triangles(self) -> Result<SdfTerrainTriangles<'a>, SdfTerrainContactError> {
        SdfTerrainTriangles::new(self.positions, self.normals, self.indices)
    }

    /// Returns the three positions of one triangle.
    #[must_use]
    pub fn triangle(&self, triangle: usize) -> Option<[[f32; 3]; 3]> {
        let corners = self.indices.get(triangle)?;
        let mut positions = [[0.0_f32; 3]; 3];
        for (slot, corner) in corners.iter().enumerate() {
            positions[slot] = *self.positions.get(*corner as usize)?;
        }
        Some(positions)
    }
}

/// Metadata of one resident collision cell, without borrowing geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainCollisionCellStats {
    /// Owning cell identity.
    pub sector: SectorId,
    /// Published revision.
    pub revision: u64,
    /// Geometry format.
    pub format: CollisionFormat,
    /// Vertex count.
    pub vertices: usize,
    /// Triangle count.
    pub triangles: usize,
    /// Inclusive minimum corner in metres.
    pub bounds_min: [f64; 3],
    /// Inclusive maximum corner in metres.
    pub bounds_max: [f64; 3],
    /// Retained logical bytes.
    pub bytes: usize,
    /// Canonical content hash.
    pub content_hash: u64,
}

/// Decoder for one complete terrain collision cell payload.
pub trait TerrainCollisionCellDecoder {
    /// Decoder-specific failure type.
    type Error;

    /// Decodes and validates a complete cell snapshot without mutating a host.
    fn decode(
        &mut self,
        manifest: &CellManifest,
        payload: &[u8],
    ) -> Result<TerrainCollisionCellSnapshot, Self::Error>;
}

/// Aggregate limits for resident collision cells.
///
/// Zero limits admit only an empty residency; a fully empty mesh is refused
/// before admission, so a zero `max_vertices` admits nothing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainCollisionResidencyBudget {
    /// Maximum resident cells.
    pub max_cells: usize,
    /// Maximum resident logical bytes.
    pub max_bytes: usize,
    /// Maximum resident triangles.
    pub max_triangles: usize,
    /// Maximum resident vertices.
    pub max_vertices: usize,
}

impl TerrainCollisionResidencyBudget {
    /// Creates aggregate limits from their plain values.
    #[must_use]
    pub const fn new(
        max_cells: usize,
        max_bytes: usize,
        max_triangles: usize,
        max_vertices: usize,
    ) -> Self {
        Self {
            max_cells,
            max_bytes,
            max_triangles,
            max_vertices,
        }
    }
}

/// Limits on geometry borrows handed to physics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainCollisionQueryBudget {
    /// Maximum borrowed views and triangle queries over the host's lifetime.
    pub max_queries: usize,
}

impl TerrainCollisionQueryBudget {
    /// Creates a query allowance.
    #[must_use]
    pub const fn new(max_queries: usize) -> Self {
        Self { max_queries }
    }
}

/// Failure raised before or during a collision cell transition.
#[derive(Debug)]
pub enum TerrainCollisionCellHostError<D, H> {
    /// The decoder rejected the payload.
    Decoder(D),
    /// The decoded snapshot belongs to another sector.
    ManifestSectorMismatch {
        /// Sector declared by the manifest.
        manifest: SectorId,
        /// Sector returned by the decoder.
        decoded: SectorId,
    },
    /// A same-cell replacement was not newer than the resident snapshot.
    StaleRevision {
        /// Resident revision.
        current: u64,
        /// Candidate revision.
        incoming: u64,
    },
    /// Resident cell count would exceed the aggregate bound.
    ResidentCellCapacityExceeded {
        /// Resident cells requested after replacement.
        required: usize,
        /// Maximum resident cells.
        capacity: usize,
    },
    /// Resident vertex count would exceed the aggregate bound.
    ResidentVertexBudgetExceeded {
        /// Vertices requested after replacement.
        required: usize,
        /// Maximum resident vertices.
        limit: usize,
    },
    /// Resident triangle count would exceed the aggregate bound.
    ResidentTriangleBudgetExceeded {
        /// Triangles requested after replacement.
        required: usize,
        /// Maximum resident triangles.
        limit: usize,
    },
    /// Resident logical bytes would exceed the aggregate bound.
    ResidentByteBudgetExceeded {
        /// Logical bytes requested after replacement.
        required: usize,
        /// Maximum resident logical bytes.
        limit: usize,
    },
    /// Checked aggregate accounting overflowed.
    AccountingOverflow,
    /// The adapter could not reserve a resident-cell index slot.
    AllocationFailed,
    /// The downstream scene host rejected the transition.
    Host(H),
}

impl<D: fmt::Display, H: fmt::Display> fmt::Display for TerrainCollisionCellHostError<D, H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decoder(error) => write!(f, "collision cell decode failed: {error}"),
            Self::ManifestSectorMismatch { manifest, decoded } => write!(
                f,
                "collision cell sector mismatch: manifest {manifest:?}, decoded {decoded:?}"
            ),
            Self::StaleRevision { current, incoming } => write!(
                f,
                "collision cell revision {incoming} is not newer than {current}"
            ),
            Self::ResidentCellCapacityExceeded { required, capacity } => write!(
                f,
                "collision residency needs {required} cells; capacity is {capacity}"
            ),
            Self::ResidentVertexBudgetExceeded { required, limit } => write!(
                f,
                "collision residency needs {required} vertices; limit is {limit}"
            ),
            Self::ResidentTriangleBudgetExceeded { required, limit } => write!(
                f,
                "collision residency needs {required} triangles; limit is {limit}"
            ),
            Self::ResidentByteBudgetExceeded { required, limit } => write!(
                f,
                "collision residency needs {required} bytes; limit is {limit}"
            ),
            Self::AccountingOverflow => f.write_str("collision residency accounting overflow"),
            Self::AllocationFailed => f.write_str("collision residency index allocation failed"),
            Self::Host(error) => write!(f, "scene host rejected collision cell: {error}"),
        }
    }
}

impl<D: std::error::Error + 'static, H: std::error::Error + 'static> std::error::Error
    for TerrainCollisionCellHostError<D, H>
{
}

/// Failure raised when a collision query is refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerrainCollisionQueryError {
    /// The cell has no resident collision snapshot, for example after eviction.
    Evicted {
        /// Cell that was queried.
        sector: SectorId,
    },
    /// The host's query allowance is exhausted until it is reset or republished.
    BudgetExhausted {
        /// Queries already charged.
        used: usize,
        /// Configured limit.
        limit: usize,
    },
    /// The physics-side triangle contract rejected the borrowed streams.
    Bridge(SdfTerrainContactError),
}

impl fmt::Display for TerrainCollisionQueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Evicted { sector } => {
                write!(f, "collision cell {sector:?} has no resident snapshot")
            }
            Self::BudgetExhausted { used, limit } => write!(
                f,
                "collision query budget exhausted: {used} of {limit} used"
            ),
            Self::Bridge(error) => write!(f, "collision triangle contract rejected: {error}"),
        }
    }
}

impl std::error::Error for TerrainCollisionQueryError {}

/// Scene-host decorator that atomically publishes collision cell snapshots.
pub struct TerrainCollisionCellHost<'a, H: SceneHost, D: TerrainCollisionCellDecoder> {
    host: &'a mut H,
    decoder: D,
    residency_budget: TerrainCollisionResidencyBudget,
    query_budget: TerrainCollisionQueryBudget,
    residents: Vec<(SectorId, TerrainCollisionCellSnapshot)>,
    resident_vertices: usize,
    resident_triangles: usize,
    resident_bytes: usize,
    queries_used: usize,
}

impl<'a, H: SceneHost, D: TerrainCollisionCellDecoder> TerrainCollisionCellHost<'a, H, D> {
    /// Creates an empty host with aggregate residency and query budgets.
    #[must_use]
    pub fn new(
        host: &'a mut H,
        decoder: D,
        residency_budget: TerrainCollisionResidencyBudget,
        query_budget: TerrainCollisionQueryBudget,
    ) -> Self {
        Self {
            host,
            decoder,
            residency_budget,
            query_budget,
            residents: Vec::new(),
            resident_vertices: 0,
            resident_triangles: 0,
            resident_bytes: 0,
            queries_used: 0,
        }
    }

    /// Returns the decoder.
    #[must_use]
    pub const fn decoder(&self) -> &D {
        &self.decoder
    }

    /// Returns mutable decoder access.
    pub fn decoder_mut(&mut self) -> &mut D {
        &mut self.decoder
    }

    /// Returns the resident snapshot for one cell.
    #[must_use]
    pub fn resident(&self, sector: SectorId) -> Option<&TerrainCollisionCellSnapshot> {
        self.index_of(sector).map(|index| &self.residents[index].1)
    }

    /// Returns cell statistics without charging the query budget.
    #[must_use]
    pub fn stats(&self, sector: SectorId) -> Option<TerrainCollisionCellStats> {
        self.resident(sector)
            .map(TerrainCollisionCellSnapshot::stats)
    }

    /// Returns aggregate resident `(cells, vertices, triangles, bytes)`.
    #[must_use]
    pub fn resident_usage(&self) -> (usize, usize, usize, usize) {
        (
            self.residents.len(),
            self.resident_vertices,
            self.resident_triangles,
            self.resident_bytes,
        )
    }

    /// Returns how many queries this host has charged.
    #[must_use]
    pub const fn queries_used(&self) -> usize {
        self.queries_used
    }

    /// Resets the query allowance without touching residency.
    pub fn reset_query_allowance(&mut self) {
        self.queries_used = 0;
    }

    /// Borrows one resident cell, charging one query.
    ///
    /// The returned view is a struct of slices into the decoded storage, so it
    /// allocates nothing and copies nothing.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionQueryError::Evicted`] when the cell has no resident
    /// snapshot, or [`TerrainCollisionQueryError::BudgetExhausted`] when the
    /// allowance is spent. A refused borrow publishes nothing.
    pub fn view(
        &mut self,
        sector: SectorId,
    ) -> Result<TerrainCollisionCellView<'_>, TerrainCollisionQueryError> {
        let index = self
            .index_of(sector)
            .ok_or(TerrainCollisionQueryError::Evicted { sector })?;
        self.charge_query()?;
        Ok(self.residents[index].1.view())
    }

    /// Adapts one resident cell into the physics triangle contract, charging one
    /// query. The slice layout is the decoded storage's own.
    ///
    /// # Errors
    ///
    /// As [`Self::view`], plus
    /// [`TerrainCollisionQueryError::Bridge`] when the streams violate the
    /// contract.
    pub fn terrain_triangles(
        &mut self,
        sector: SectorId,
    ) -> Result<SdfTerrainTriangles<'_>, TerrainCollisionQueryError> {
        self.view(sector)?
            .triangles()
            .map_err(TerrainCollisionQueryError::Bridge)
    }

    /// Returns the three positions of one resident triangle, charging one query.
    ///
    /// # Errors
    ///
    /// As [`Self::view`].
    pub fn triangle(
        &mut self,
        sector: SectorId,
        triangle: usize,
    ) -> Result<Option<[[f32; 3]; 3]>, TerrainCollisionQueryError> {
        let view = self.view(sector)?;
        Ok(view.triangle(triangle))
    }

    /// Drops only the derived collision snapshot of one cell.
    ///
    /// The authoritative cell and every other physics representation of the same
    /// sector stay resident. Returns whether a snapshot was present.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionCellHostError::AccountingOverflow`] if the resident
    /// accounting is inconsistent.
    pub fn evict_derived_cell(
        &mut self,
        sector: SectorId,
    ) -> Result<bool, TerrainCollisionCellHostError<D::Error, H::Error>> {
        let Some(index) = self.index_of(sector) else {
            return Ok(false);
        };
        let usage = self.usage_without(index)?;
        self.residents.remove(index);
        self.set_usage(usage);
        Ok(true)
    }

    fn index_of(&self, sector: SectorId) -> Option<usize> {
        self.residents
            .binary_search_by_key(&sector, |(key, _)| *key)
            .ok()
    }

    fn charge_query(&mut self) -> Result<(), TerrainCollisionQueryError> {
        if self.queries_used >= self.query_budget.max_queries {
            return Err(TerrainCollisionQueryError::BudgetExhausted {
                used: self.queries_used,
                limit: self.query_budget.max_queries,
            });
        }
        self.queries_used += 1;
        Ok(())
    }

    fn set_usage(&mut self, usage: (usize, usize, usize)) {
        self.resident_vertices = usage.0;
        self.resident_triangles = usage.1;
        self.resident_bytes = usage.2;
    }

    /// Returns the aggregate usage without the snapshot at `index`.
    fn usage_without(
        &self,
        index: usize,
    ) -> Result<(usize, usize, usize), TerrainCollisionCellHostError<D::Error, H::Error>> {
        let resident = &self.residents[index].1;
        let vertices = self
            .resident_vertices
            .checked_sub(resident.vertex_count())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let triangles = self
            .resident_triangles
            .checked_sub(resident.triangle_count())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let bytes = self
            .resident_bytes
            .checked_sub(resident.logical_bytes())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        Ok((vertices, triangles, bytes))
    }

    fn stage(
        &mut self,
        manifest: &CellManifest,
        decoded: &TerrainCollisionCellSnapshot,
    ) -> Result<(usize, usize, usize), TerrainCollisionCellHostError<D::Error, H::Error>> {
        if decoded.sector() != manifest.sector {
            return Err(TerrainCollisionCellHostError::ManifestSectorMismatch {
                manifest: manifest.sector,
                decoded: decoded.sector(),
            });
        }
        let replaced = self.index_of(manifest.sector);
        if let Some(index) = replaced {
            let current = self.residents[index].1.revision();
            if decoded.revision() <= current {
                return Err(TerrainCollisionCellHostError::StaleRevision {
                    current,
                    incoming: decoded.revision(),
                });
            }
        }
        let base = match replaced {
            Some(index) => self.usage_without(index)?,
            None => (
                self.resident_vertices,
                self.resident_triangles,
                self.resident_bytes,
            ),
        };
        let vertices = base
            .0
            .checked_add(decoded.vertex_count())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let triangles = base
            .1
            .checked_add(decoded.triangle_count())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let bytes = base
            .2
            .checked_add(decoded.logical_bytes())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        if replaced.is_none() && self.residents.len() >= self.residency_budget.max_cells {
            return Err(
                TerrainCollisionCellHostError::ResidentCellCapacityExceeded {
                    required: self.residents.len().saturating_add(1),
                    capacity: self.residency_budget.max_cells,
                },
            );
        }
        if vertices > self.residency_budget.max_vertices {
            return Err(
                TerrainCollisionCellHostError::ResidentVertexBudgetExceeded {
                    required: vertices,
                    limit: self.residency_budget.max_vertices,
                },
            );
        }
        if triangles > self.residency_budget.max_triangles {
            return Err(
                TerrainCollisionCellHostError::ResidentTriangleBudgetExceeded {
                    required: triangles,
                    limit: self.residency_budget.max_triangles,
                },
            );
        }
        if bytes > self.residency_budget.max_bytes {
            return Err(TerrainCollisionCellHostError::ResidentByteBudgetExceeded {
                required: bytes,
                limit: self.residency_budget.max_bytes,
            });
        }
        if replaced.is_none() {
            self.residents
                .try_reserve(1)
                .map_err(|_| TerrainCollisionCellHostError::AllocationFailed)?;
        }
        Ok((vertices, triangles, bytes))
    }

    fn commit(
        &mut self,
        sector: SectorId,
        decoded: TerrainCollisionCellSnapshot,
        usage: (usize, usize, usize),
    ) {
        match self
            .residents
            .binary_search_by_key(&sector, |(key, _)| *key)
        {
            Ok(index) => self.residents[index].1 = decoded,
            Err(index) => self.residents.insert(index, (sector, decoded)),
        }
        self.set_usage(usage);
    }
}

impl<H: SceneHost, D: TerrainCollisionCellDecoder> SceneHost
    for TerrainCollisionCellHost<'_, H, D>
{
    type Error = TerrainCollisionCellHostError<D::Error, H::Error>;

    fn load_cell(&mut self, manifest: &CellManifest, payload: &[u8]) -> Result<(), Self::Error> {
        let decoded = self
            .decoder
            .decode(manifest, payload)
            .map_err(TerrainCollisionCellHostError::Decoder)?;
        let usage = self.stage(manifest, &decoded)?;
        self.host
            .load_cell(manifest, payload)
            .map_err(TerrainCollisionCellHostError::Host)?;
        self.commit(manifest.sector, decoded, usage);
        Ok(())
    }

    fn evict_cell(&mut self, sector: SectorId) -> Result<(), Self::Error> {
        let staged = self.index_of(sector).map(|index| self.usage_without(index));
        let usage = staged.transpose()?;
        self.host
            .evict_cell(sector)
            .map_err(TerrainCollisionCellHostError::Host)?;
        if let Some(index) = self.index_of(sector) {
            self.residents.remove(index);
            if let Some(usage) = usage {
                self.set_usage(usage);
            }
        }
        Ok(())
    }
}
