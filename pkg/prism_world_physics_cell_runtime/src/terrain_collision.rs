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
//! # Switch windows
//!
//! A cell whose payload declares a representation-switch window keeps **two**
//! sides resident: the target side the payload carries and the outgoing side that
//! was already resident. Both sides answer until
//! [`TerrainCollisionCellHost::settle`] closes the window, which is what keeps a
//! physics query from falling through the floor while a representation is being
//! replaced. Opening a window never evicts the outgoing side first: an incoming
//! frame that does not fit *beside* the outgoing side is refused before anything
//! is published, so residency degrades to an explicit error instead of a hole.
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
use prism_world_terrain::{CollisionFormat, SwitchAnswer};

use crate::checksum::Fnv1a64;
use crate::terrain_collision_lod::{CellCollisionPhase, CellCollisionPhaseError, CollisionSide};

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

/// One decoded collision cell: its identity, revision, phase and mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainCollisionCellSnapshot {
    sector: SectorId,
    revision: u64,
    phase: CellCollisionPhase,
    mesh: TerrainCollisionMesh,
}

impl TerrainCollisionCellSnapshot {
    /// Associates a decoded mesh with its identity, revision and collision phase.
    ///
    /// # Errors
    ///
    /// [`CellCollisionPhaseError::RepresentationFormatMismatch`] when a declared
    /// side is a heightfield but the mesh carries no patch lattice, or when a
    /// declared side is dual-contoured but the mesh carries one. The check runs
    /// for both sides of a window, so an in-memory snapshot can never disagree
    /// with the frame [`encode_cell_payload`](crate::encode_cell_payload) writes.
    pub fn new(
        sector: SectorId,
        revision: u64,
        mesh: TerrainCollisionMesh,
        phase: CellCollisionPhase,
    ) -> Result<Self, CellCollisionPhaseError> {
        let patch = mesh.patch().is_some();
        let mut index = 0;
        while let Some(side) = phase.side(index) {
            if side.governs_lattice() != patch {
                return Err(CellCollisionPhaseError::RepresentationFormatMismatch {
                    kind: side.kind(),
                    patch,
                });
            }
            index += 1;
        }
        Ok(Self {
            sector,
            revision,
            phase,
            mesh,
        })
    }

    /// Returns the collision phase this cell was published under.
    #[must_use]
    pub const fn phase(&self) -> CellCollisionPhase {
        self.phase
    }

    /// Returns the side the payload carries, which is the window's target side.
    #[must_use]
    pub const fn side(&self) -> CollisionSide {
        self.phase.target()
    }

    /// Returns how many morph samples this payload's geometry owns.
    ///
    /// The payload carries exactly one mesh, so a window declares two sides but
    /// still owns one lattice. A heightfield geometry owns one sample per lattice
    /// vertex, because the morph ladder is defined on the lattice. A
    /// dual-contoured geometry owns none: the pool is adopted verbatim and its
    /// deviation bound is exactly `0.0`.
    #[must_use]
    pub fn morph_samples(&self) -> usize {
        self.mesh.patch().map_or(0, |patch| patch.heights().len())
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
///
/// The two switch-window dimensions are separate from the aggregate ones on
/// purpose. `max_bytes` bounds what a cell keeps in total, while
/// `max_transition_bytes` bounds only the outgoing sides a window holds on top of
/// their target sides; a transition budget that is smaller than one side makes
/// every window impossible, which is exactly the explicit refusal a caller with
/// no room for double residency wants. `max_morph_samples` bounds the morph
/// samples the resident heightfield sides own, so a coarse-to-fine switch cannot
/// quietly multiply the sample count the physics side has to walk.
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
    /// Maximum logical bytes held by outgoing sides of open switch windows.
    pub max_transition_bytes: usize,
    /// Maximum morph samples owned by resident heightfield sides.
    pub max_morph_samples: usize,
}

impl TerrainCollisionResidencyBudget {
    /// Creates aggregate limits from their plain values.
    #[must_use]
    pub const fn new(
        max_cells: usize,
        max_bytes: usize,
        max_triangles: usize,
        max_vertices: usize,
        max_transition_bytes: usize,
        max_morph_samples: usize,
    ) -> Self {
        Self {
            max_cells,
            max_bytes,
            max_triangles,
            max_vertices,
            max_transition_bytes,
            max_morph_samples,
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
    /// Outgoing-side bytes of open switch windows would exceed their bound.
    ResidentTransitionBudgetExceeded {
        /// Outgoing-side bytes requested after replacement.
        required: usize,
        /// Maximum outgoing-side bytes.
        limit: usize,
    },
    /// Resident morph samples would exceed the aggregate bound.
    ResidentMorphSampleBudgetExceeded {
        /// Morph samples requested after replacement.
        required: usize,
        /// Maximum resident morph samples.
        limit: usize,
    },
    /// A switch window named an outgoing side but nothing was resident to keep.
    OutgoingSideUnavailable {
        /// Cell the window was opened for.
        sector: SectorId,
    },
    /// A switch window named an outgoing side the host is not holding.
    OutgoingSideMismatch {
        /// Side the frame declared as outgoing.
        declared: CollisionSide,
        /// Side the resident cell answers with.
        resident: CollisionSide,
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
            Self::ResidentTransitionBudgetExceeded { required, limit } => write!(
                f,
                "collision switch windows need {required} outgoing bytes; limit is {limit}"
            ),
            Self::ResidentMorphSampleBudgetExceeded { required, limit } => write!(
                f,
                "collision residency needs {required} morph samples; limit is {limit}"
            ),
            Self::OutgoingSideUnavailable { sector } => write!(
                f,
                "collision switch window for {sector:?} has no resident outgoing side"
            ),
            Self::OutgoingSideMismatch { declared, resident } => write!(
                f,
                "collision switch window declared outgoing {declared} but {resident} is resident"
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

/// Height answered at one point by a cell's resident collision sides.
///
/// The answer follows `prism_world_terrain`'s switch contract rather than a new
/// one: when both sides cover the point the answer is their supremum and
/// [`SwitchAnswer::Both`]; when a window is open but only one side covers it the
/// answer is that side and [`SwitchAnswer::Degraded`]; when no window is open the
/// answer is [`SwitchAnswer::Single`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellCollisionHeight {
    /// Supremum over every answering side, `None` when no side covers the point.
    pub height: Option<f32>,
    /// Switch answer for this point.
    pub answer: SwitchAnswer,
    /// Height answered by the target side.
    pub target: Option<f32>,
    /// Height answered by the outgoing side, when a window is open.
    pub outgoing: Option<f32>,
}

impl CellCollisionHeight {
    /// Combines the two sides' answers under the switch contract.
    fn new(target: Option<f32>, outgoing: Option<f32>, window: bool) -> Self {
        let height = match (target, outgoing) {
            (Some(target), Some(outgoing)) => {
                Some(if target >= outgoing { target } else { outgoing })
            }
            (Some(value), None) | (None, Some(value)) => Some(value),
            (None, None) => None,
        };
        let answer = match (target.is_some(), outgoing.is_some()) {
            (true, true) => SwitchAnswer::Both,
            _ if window => SwitchAnswer::Degraded,
            _ => SwitchAnswer::Single,
        };
        Self {
            height,
            answer,
            target,
            outgoing,
        }
    }
}

/// Samples one patch lattice at `(x, z)`, splitting each cell along its
/// `h10`-`h01` diagonal.
///
/// The split is the one a heightfield LOD cell is defined on: two triangles per
/// cell, ascending through the diagonal. A point outside the lattice, or a side
/// that carries no lattice at all, answers `None` instead of guessing.
fn lattice_height(patch: &TerrainCollisionPatchView<'_>, x: f64, z: f64) -> Option<f32> {
    let spacing = patch.spacing();
    if !spacing[0].is_finite() || !spacing[1].is_finite() || spacing[0] <= 0.0 || spacing[1] <= 0.0
    {
        return None;
    }
    let origin = patch.origin();
    if !origin[0].is_finite() || !origin[1].is_finite() {
        return None;
    }
    let segments = u64::from(patch.segments());
    if segments == 0 {
        return None;
    }
    let side = usize::try_from(patch.side()).ok()?;
    if side < 2 {
        return None;
    }
    let heights = patch.heights();
    if heights.len() != side.checked_mul(side)? {
        return None;
    }
    let u = (x - origin[0]) / spacing[0];
    let v = (z - origin[1]) / spacing[1];
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    let columns = f64::from(patch.segments());
    if u < 0.0 || v < 0.0 || u > columns || v > columns {
        return None;
    }
    let column = (u.floor() as u64).min(segments.saturating_sub(1));
    let row = (v.floor() as u64).min(segments.saturating_sub(1));
    let fx = (u - column as f64) as f32;
    let fz = (v - row as f64) as f32;
    let base = usize::try_from(row).ok()?.checked_mul(side)?;
    let column = usize::try_from(column).ok()?;
    let lower = *heights.get(base.checked_add(column)?)?;
    let lower_right = *heights.get(base.checked_add(column)?.checked_add(1)?)?;
    let upper_base = base.checked_add(side)?;
    let upper = *heights.get(upper_base.checked_add(column)?)?;
    let upper_right = *heights.get(upper_base.checked_add(column)?.checked_add(1)?)?;
    let value = if fx + fz <= 1.0 {
        lower + (lower_right - lower) * fx + (upper - lower) * fz
    } else {
        upper_right + (upper - upper_right) * (1.0 - fx) + (lower_right - upper_right) * (1.0 - fz)
    };
    if value.is_finite() {
        Some(value)
    } else {
        None
    }
}

/// Samples one snapshot's own lattice, when it has one.
fn sample_side(snapshot: &TerrainCollisionCellSnapshot, x: f64, z: f64) -> Option<f32> {
    let patch = snapshot.mesh().patch()?;
    let view = patch.view();
    lattice_height(&view, x, z)
}

/// The collision sides resident for one cell.
#[derive(Clone, Debug, PartialEq)]
struct ResidentCollisionCell {
    target: TerrainCollisionCellSnapshot,
    outgoing: Option<TerrainCollisionCellSnapshot>,
}

impl ResidentCollisionCell {
    /// Returns `(vertices, triangles, bytes, morph samples)` over both sides.
    fn usage(&self) -> (usize, usize, usize, usize) {
        let mut usage = (
            self.target.vertex_count(),
            self.target.triangle_count(),
            self.target.logical_bytes(),
            self.target.morph_samples(),
        );
        if let Some(outgoing) = self.outgoing.as_ref() {
            usage = (
                usage.0.saturating_add(outgoing.vertex_count()),
                usage.1.saturating_add(outgoing.triangle_count()),
                usage.2.saturating_add(outgoing.logical_bytes()),
                usage.3.saturating_add(outgoing.morph_samples()),
            );
        }
        usage
    }

    /// Returns the bytes held by the outgoing side alone.
    fn transition_bytes(&self) -> usize {
        self.outgoing
            .as_ref()
            .map_or(0, TerrainCollisionCellSnapshot::logical_bytes)
    }
}

/// Scene-host decorator that atomically publishes collision cell snapshots.
pub struct TerrainCollisionCellHost<'a, H: SceneHost, D: TerrainCollisionCellDecoder> {
    host: &'a mut H,
    decoder: D,
    residency_budget: TerrainCollisionResidencyBudget,
    query_budget: TerrainCollisionQueryBudget,
    residents: Vec<(SectorId, ResidentCollisionCell)>,
    resident_vertices: usize,
    resident_triangles: usize,
    resident_bytes: usize,
    resident_transition_bytes: usize,
    resident_morph_samples: usize,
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
            resident_transition_bytes: 0,
            resident_morph_samples: 0,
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

    /// Returns the resident target snapshot for one cell.
    #[must_use]
    pub fn resident(&self, sector: SectorId) -> Option<&TerrainCollisionCellSnapshot> {
        self.index_of(sector)
            .map(|index| &self.residents[index].1.target)
    }

    /// Returns the outgoing snapshot a cell keeps resident while its window is open.
    #[must_use]
    pub fn resident_outgoing(&self, sector: SectorId) -> Option<&TerrainCollisionCellSnapshot> {
        self.index_of(sector)
            .and_then(|index| self.residents[index].1.outgoing.as_ref())
    }

    /// Returns the collision phase one cell was published under.
    #[must_use]
    pub fn phase(&self, sector: SectorId) -> Option<CellCollisionPhase> {
        self.resident(sector)
            .map(TerrainCollisionCellSnapshot::phase)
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

    /// Returns the logical bytes held by outgoing sides of open switch windows.
    ///
    /// This is a subset of [`Self::resident_usage`]'s byte count, not an extra
    /// charge: a window's two sides are both resident and both counted there.
    #[must_use]
    pub const fn transition_bytes(&self) -> usize {
        self.resident_transition_bytes
    }

    /// Returns the morph samples owned by resident heightfield sides.
    #[must_use]
    pub const fn morph_samples(&self) -> usize {
        self.resident_morph_samples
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
        Ok(self.residents[index].1.target.view())
    }

    /// Borrows every side a cell answers from, charging one query.
    ///
    /// During a switch window both sides are returned, target first, so a caller
    /// that needs the outgoing geometry never has to wait for the window to close
    /// (and never sees a gap while the target lands).
    ///
    /// # Errors
    ///
    /// As [`Self::view`].
    pub fn views(
        &mut self,
        sector: SectorId,
    ) -> Result<
        (
            TerrainCollisionCellView<'_>,
            Option<TerrainCollisionCellView<'_>>,
        ),
        TerrainCollisionQueryError,
    > {
        let index = self
            .index_of(sector)
            .ok_or(TerrainCollisionQueryError::Evicted { sector })?;
        self.charge_query()?;
        let slot = &self.residents[index].1;
        Ok((
            slot.target.view(),
            slot.outgoing
                .as_ref()
                .map(TerrainCollisionCellSnapshot::view),
        ))
    }

    /// Answers one point's height from every resident side, charging one query.
    ///
    /// A heightfield side is sampled on its own patch lattice; a dual-contoured
    /// side carries no lattice, so it answers `None` and the remaining side (or
    /// the open window's [`SwitchAnswer`]) is what the caller sees. When both
    /// sides answer, the answer is their supremum, which is the contract
    /// `prism_world_terrain` already defines for a switch window.
    ///
    /// # Errors
    ///
    /// As [`Self::view`].
    pub fn height_at(
        &mut self,
        sector: SectorId,
        x: f64,
        z: f64,
    ) -> Result<CellCollisionHeight, TerrainCollisionQueryError> {
        let index = self
            .index_of(sector)
            .ok_or(TerrainCollisionQueryError::Evicted { sector })?;
        self.charge_query()?;
        let slot = &self.residents[index].1;
        let target = sample_side(&slot.target, x, z);
        let outgoing = slot
            .outgoing
            .as_ref()
            .and_then(|side| sample_side(side, x, z));
        Ok(CellCollisionHeight::new(
            target,
            outgoing,
            slot.outgoing.is_some(),
        ))
    }

    /// Closes one cell's switch window, keeping only the target side.
    ///
    /// Returns the side that was dropped, or `None` when no window was open. The
    /// outgoing side is charged out of every counter it was charged into, so the
    /// aggregate residency falls back to exactly one side.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionCellHostError::AccountingOverflow`] if the resident
    /// accounting is inconsistent.
    pub fn settle(
        &mut self,
        sector: SectorId,
    ) -> Result<Option<CollisionSide>, TerrainCollisionCellHostError<D::Error, H::Error>> {
        let Some(index) = self.index_of(sector) else {
            return Ok(None);
        };
        let Some(outgoing) = self.residents[index].1.outgoing.as_ref() else {
            return Ok(None);
        };
        let side = outgoing.phase().target();
        let vertices = self
            .resident_vertices
            .checked_sub(outgoing.vertex_count())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let triangles = self
            .resident_triangles
            .checked_sub(outgoing.triangle_count())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let bytes = self
            .resident_bytes
            .checked_sub(outgoing.logical_bytes())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let transition = self
            .resident_transition_bytes
            .checked_sub(outgoing.logical_bytes())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let samples = self
            .resident_morph_samples
            .checked_sub(outgoing.morph_samples())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        self.residents[index].1.outgoing = None;
        self.set_usage((vertices, triangles, bytes), transition, samples);
        Ok(Some(side))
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
        self.set_usage((usage.0, usage.1, usage.2), usage.3, usage.4);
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

    fn set_usage(
        &mut self,
        usage: (usize, usize, usize),
        transition_bytes: usize,
        morph_samples: usize,
    ) {
        self.resident_vertices = usage.0;
        self.resident_triangles = usage.1;
        self.resident_bytes = usage.2;
        self.resident_transition_bytes = transition_bytes;
        self.resident_morph_samples = morph_samples;
    }

    /// Returns the aggregate usage without the snapshot at `index`.
    ///
    /// The result is `(vertices, triangles, bytes, outgoing bytes, morph samples)`
    /// and covers both sides of a cell whose window is open.
    fn usage_without(
        &self,
        index: usize,
    ) -> Result<
        (usize, usize, usize, usize, usize),
        TerrainCollisionCellHostError<D::Error, H::Error>,
    > {
        let slot = &self.residents[index].1;
        let (vertices, triangles, bytes, samples) = slot.usage();
        let vertices = self
            .resident_vertices
            .checked_sub(vertices)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let triangles = self
            .resident_triangles
            .checked_sub(triangles)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let bytes = self
            .resident_bytes
            .checked_sub(bytes)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let transition = self
            .resident_transition_bytes
            .checked_sub(slot.transition_bytes())
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let samples = self
            .resident_morph_samples
            .checked_sub(samples)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        Ok((vertices, triangles, bytes, transition, samples))
    }

    fn stage(
        &mut self,
        manifest: &CellManifest,
        decoded: &TerrainCollisionCellSnapshot,
    ) -> Result<
        (usize, usize, usize, usize, usize),
        TerrainCollisionCellHostError<D::Error, H::Error>,
    > {
        if decoded.sector() != manifest.sector {
            return Err(TerrainCollisionCellHostError::ManifestSectorMismatch {
                manifest: manifest.sector,
                decoded: decoded.sector(),
            });
        }
        let replaced = self.index_of(manifest.sector);
        if let Some(index) = replaced {
            let current = self.residents[index].1.target.revision();
            if decoded.revision() <= current {
                return Err(TerrainCollisionCellHostError::StaleRevision {
                    current,
                    incoming: decoded.revision(),
                });
            }
        }
        // A window must name the side the host is already holding: the outgoing
        // geometry is the resident target's own payload, never a second payload
        // from the wire. Anything else would publish a window whose outgoing side
        // has no geometry behind it, which is exactly the hole this refuses.
        let mut outgoing = None;
        if let Some(declared) = decoded.phase().outgoing() {
            let Some(index) = replaced else {
                return Err(TerrainCollisionCellHostError::OutgoingSideUnavailable {
                    sector: manifest.sector,
                });
            };
            let resident = self.residents[index].1.target.phase().target();
            if resident != declared {
                return Err(TerrainCollisionCellHostError::OutgoingSideMismatch {
                    declared,
                    resident,
                });
            }
            outgoing = Some(&self.residents[index].1.target);
        }
        let base = match replaced {
            Some(index) => self.usage_without(index)?,
            None => (
                self.resident_vertices,
                self.resident_triangles,
                self.resident_bytes,
                self.resident_transition_bytes,
                self.resident_morph_samples,
            ),
        };
        let mut added = (
            decoded.vertex_count(),
            decoded.triangle_count(),
            decoded.logical_bytes(),
            decoded.morph_samples(),
        );
        let mut transition = 0;
        if let Some(outgoing) = outgoing {
            added = (
                added.0.saturating_add(outgoing.vertex_count()),
                added.1.saturating_add(outgoing.triangle_count()),
                added.2.saturating_add(outgoing.logical_bytes()),
                added.3.saturating_add(outgoing.morph_samples()),
            );
            transition = outgoing.logical_bytes();
        }
        let vertices = base
            .0
            .checked_add(added.0)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let triangles = base
            .1
            .checked_add(added.1)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let bytes = base
            .2
            .checked_add(added.2)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let transition = base
            .3
            .checked_add(transition)
            .ok_or(TerrainCollisionCellHostError::AccountingOverflow)?;
        let samples = base
            .4
            .checked_add(added.3)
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
        if transition > self.residency_budget.max_transition_bytes {
            return Err(
                TerrainCollisionCellHostError::ResidentTransitionBudgetExceeded {
                    required: transition,
                    limit: self.residency_budget.max_transition_bytes,
                },
            );
        }
        if samples > self.residency_budget.max_morph_samples {
            return Err(
                TerrainCollisionCellHostError::ResidentMorphSampleBudgetExceeded {
                    required: samples,
                    limit: self.residency_budget.max_morph_samples,
                },
            );
        }
        if replaced.is_none() {
            self.residents
                .try_reserve(1)
                .map_err(|_| TerrainCollisionCellHostError::AllocationFailed)?;
        }
        Ok((vertices, triangles, bytes, transition, samples))
    }

    fn commit(
        &mut self,
        sector: SectorId,
        decoded: TerrainCollisionCellSnapshot,
        usage: (usize, usize, usize, usize, usize),
    ) {
        // Taking the previous slot out first means the outgoing side keeps its
        // own decoded storage: the window is two independently owned meshes, not
        // one mesh referenced twice.
        let previous = self
            .index_of(sector)
            .map(|index| self.residents.remove(index).1);
        let outgoing = if decoded.phase().is_transitioning() {
            previous.map(|slot| slot.target)
        } else {
            None
        };
        let slot = ResidentCollisionCell {
            target: decoded,
            outgoing,
        };
        match self
            .residents
            .binary_search_by_key(&sector, |(key, _)| *key)
        {
            Ok(index) => self.residents[index].1 = slot,
            Err(index) => self.residents.insert(index, (sector, slot)),
        }
        self.set_usage((usage.0, usage.1, usage.2), usage.3, usage.4);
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
                self.set_usage((usage.0, usage.1, usage.2), usage.3, usage.4);
            }
        }
        Ok(())
    }
}
