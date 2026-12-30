//! Representation transitions between a heightfield region and a dual-contoured one.
//!
//! [`representation`](crate::RepresentationChoice) decides *whether* a region
//! should convert and what that costs;
//! [`face_seam`](weld_face_seam) stitches one face edge to its neighbour. Nothing
//! in between owns the moment when a region actually changes the shape
//! representation it is built from, and that moment carries a geometric
//! obligation the cost model cannot express: the shared edge has to stay
//! watertight while the region's interior is replaced, and the replacement must
//! not add a second stitch on top of the seam machinery's own.
//!
//! This module is that layer, and it is deliberately thin:
//!
//! * **It never stitches.** [`weld_face_seam`] and [`bridge_face_seam`] are the
//!   only stitchers and are called verbatim, so a representation switch obeys the
//!   same pairing, gap, normal, LOD-distance and budget rules as a static seam.
//!   The nesting rule is reached only through [`bridge_face_seam`], which
//!   delegates to [`DcMultiLevelTransition`](crate::DcMultiLevelTransition); this
//!   module owns no stitch predicate of its own.
//! * **It never rebuilds a representation.** A switch publishes the seam and
//!   flips the active representation. The geometry of each representation stays
//!   the property of its own extractor, which is what makes the reverse switch
//!   bitwise exact: nothing is reconstructed from the previous step.
//! * **It is atomic.** The seam is built and admitted in local storage, the
//!   caller's output is appended through the shipped fail-closed
//!   [`FaceSeamWeld::append_to`], and the state is replaced last. Any failure
//!   leaves both the region and the output buffers untouched.
//!
//! # The switch contract
//!
//! A region is a [`TileKey`], and it is stitched to its neighbour across exactly
//! one [`TileEdge`]. Both sides sample that edge as a [`FaceSeamRow`] whose sample
//! `i` is the edge parameter `i / 2^lod`, so the two rows describe the same
//! lattice points in whatever frame the caller meshes in; this layer performs no
//! coordinate change and no re-projection. The rows are the contract:
//!
//! * A [`RegionSurface::heightfield`] derives its row from its own sample lattice
//!   with the shipped `z * side + x` order, so the heightfield side of the seam is
//!   never caller-supplied. A lattice that is not `(2^lod + 1)^2` for the
//!   region's LOD is refused rather than resampled.
//! * A [`RegionSurface::dual_contouring`] surface carries the row its extractor
//!   produced ([`RegionSurface::with_boundary_row`]). Dual-contoured vertices are
//!   not on the heightfield lattice, so this row is the only place the two
//!   representations can be made to agree, and it is an input, not an inference.
//!
//! # Policies
//!
//! [`TransitionBandPolicy`] chooses how the change stays watertight, and the two
//! choices are genuinely different obligations, not two spellings of one:
//!
//! * [`TransitionBandPolicy::SharedVertices`] states that the two sides share the
//!   boundary vertices. It welds, so the switch emits **no** triangle and a crack
//!   is structurally impossible - there is no second position to disagree with.
//!   The price is that the rows must actually agree, and the weld's own admission
//!   is what proves it: a row pair outside `max_seam_gap` / `min_normal_cos` is
//!   refused instead of silently stitched. This is the "boundary vertex lock"
//!   contract, and it is the one a product should prefer.
//! * [`TransitionBandPolicy::GeneratedBand`] states that the two rows are allowed
//!   to differ. It bridges, so the multi-level ladder fills the band and the
//!   count is the shipped closed form `3 * S * (2^d - 1)` for `S` coarse segments
//!   and a LOD distance `d`. The price is synthetic geometry: `S * (2^(d+1) - 1) +
//!   (d + 1)` pooled vertices, of which `(d - 2) * ... ` are synthetic rings, and
//!   an LOD distance of at least one (`d == 0` has no band and is refused as
//!   [`FaceSeamError::LodDeltaZero`] by the shipped seam).
//!
//! # Exactly one stitch per edge
//!
//! A double transition would show up as both mechanisms running on one edge: a
//! pool that identifies the two rows *and* a ladder that also separates them, or
//! two bands. Both are impossible here:
//!
//! * A [`RepresentationSwitchReceipt`] reports the single [`TransitionStitch`]
//!   that ran, and the shipped statistics make the two mechanisms mutually
//!   exclusive: a shared pool has `triangles == 0` and `shared_vertices > 0`, a
//!   band has `shared_vertices == 0` and `triangles > 0`. The receipt's
//!   [`region_to_pool`](RepresentationSwitchReceipt::region_to_pool) and
//!   [`neighbor_to_pool`](RepresentationSwitchReceipt::neighbor_to_pool) maps are
//!   disjoint for a band and identify paired samples for a pool.
//! * The API makes the composition unrepresentable: the stitchers consume two
//!   [`FaceSeamRow`]s and return one [`FaceSeamWeld`], so a caller cannot pass an
//!   already-stitched seam back in as a row.
//!
//! # Determinism
//!
//! Every decision is integer: LOD distance, lattice indices, parameter mapping,
//! and all counts are `usize`/`u32` arithmetic checked for overflow. Geometry is
//! a pure function of the two rows, so the same rows yield the same bits on every
//! run, and an `A -> B -> A` sequence reproduces the first `A` seam bit-for-bit
//! because the `A` surface itself was never rebuilt.
//!
//! See `docs/terrain_representation_transition_design_zh.md` for the contract,
//! the closed forms and the evidence record.

use alloc::vec::Vec;

use crate::cube_sphere::CubeFace;
use crate::dc_lod_multilevel::DcMultiLevelSeam;
use crate::face_seam::{
    bridge_face_seam, weld_face_seam, FaceEdge, FaceSeamError, FaceSeamLimits, FaceSeamRow,
    FaceSeamStats, FaceSeamVertex, FaceSeamWeld, FACE_SEAM_MAX_LOD,
};
use crate::representation::RepresentationKind;
use crate::tile::{TileEdge, TileKey};

/// The shape representation a terrain region is currently built from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegionRepresentation {
    /// A regular elevation grid baked into a triangle mesh.
    Heightfield,
    /// A dual-contoured surface extracted from a signed field.
    DualContouring,
}

impl RegionRepresentation {
    /// The data-layer representation family this surface belongs to.
    ///
    /// A dual-contoured surface is extracted from a signed field, so it reports
    /// [`RepresentationKind::Sdf`]; the heightfield reports itself.
    pub const fn kind(self) -> RepresentationKind {
        match self {
            Self::Heightfield => RepresentationKind::Heightfield,
            Self::DualContouring => RepresentationKind::Sdf,
        }
    }

    /// Returns `true` for [`RegionRepresentation::Heightfield`].
    pub const fn is_heightfield(self) -> bool {
        matches!(self, Self::Heightfield)
    }

    /// The surface representation of a data-layer family, when this layer stitches it.
    ///
    /// [`RepresentationKind::Voxel`] is a storage layout rather than a surface, so
    /// it has no surface representation here.
    pub const fn from_kind(kind: RepresentationKind) -> Option<Self> {
        match kind {
            RepresentationKind::Heightfield => Some(Self::Heightfield),
            RepresentationKind::Sdf => Some(Self::DualContouring),
            RepresentationKind::Voxel => None,
        }
    }
}

/// How a switch keeps the shared edge watertight.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransitionBandPolicy {
    /// The two sides must share the boundary vertices, so the switch welds them
    /// onto one pool and emits no triangle.
    ///
    /// The shipped weld admits the pair, which means the rows have to agree
    /// within [`FaceSeamLimits::max_seam_gap`] and
    /// [`FaceSeamLimits::min_normal_cos`]; a row pair that disagrees is refused.
    SharedVertices,
    /// The two rows stay distinct polylines and the multi-level ladder fills the
    /// band between them.
    ///
    /// Requires a LOD distance of at least one; the shipped seam reports
    /// [`FaceSeamError::LodDeltaZero`] otherwise.
    GeneratedBand,
}

/// The single mechanism that stitches the shared edge after a switch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransitionStitch {
    /// One vertex pool serves both sides; no transition triangle exists.
    SharedPool,
    /// A multi-level band of `3 * S * (2^d - 1)` triangles joins two distinct
    /// rows.
    MultiLevelBand,
}

/// Closed-form topology of one transition, for sizing output buffers up front.
///
/// The numbers are predictions, not a second admission rule: the shipped
/// stitcher still admits the seam, and [`switch_representation`] refuses the
/// switch when the built seam disagrees with the prediction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransitionForecast {
    /// The stitch the policy selects.
    pub stitch: TransitionStitch,
    /// LOD distance between the two rows.
    pub lod_delta: u32,
    /// Pooled seam vertices.
    pub pool_vertices: usize,
    /// Transition triangles; zero for a shared pool.
    pub band_triangles: usize,
    /// Vertices identified across the seam; zero for a band.
    pub shared_vertices: usize,
    /// Peak bytes the shipped stitcher holds while building.
    pub peak_bytes: usize,
}

/// One region's committed surface: representation, geometry, and at most one
/// boundary row.
///
/// The boundary row is the seam contract for a single edge. A heightfield surface
/// always carries the row its own lattice implies; a dual-contoured surface
/// carries the row its extractor published, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionSurface {
    tile: TileKey,
    representation: RegionRepresentation,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    boundary: Option<FaceSeamRow>,
}

impl RegionSurface {
    /// Builds a heightfield surface and derives its boundary row from the lattice.
    ///
    /// `positions` are in the region's local frame, ordered `z * side + x` with
    /// `side == 2^lod + 1` for the region's LOD, exactly as
    /// [`HeightfieldMesh`](crate::HeightfieldMesh) orders them. The row is read
    /// from that lattice, so a heightfield seam can never be supplied from
    /// outside.
    ///
    /// # Errors
    ///
    /// [`RepresentationTransitionError::NotASquareLattice`] when the vertex count
    /// is not the region's `(2^lod + 1)^2` grid,
    /// [`RepresentationTransitionError::AttributeMismatch`] when the position and
    /// normal streams are not parallel, and
    /// [`RepresentationTransitionError::NonFiniteAttribute`] /
    /// [`RepresentationTransitionError::IndexOutOfRange`] for an unusable stream.
    pub fn heightfield(
        tile: TileKey,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<u32>,
        edge: TileEdge,
    ) -> Result<Self, RepresentationTransitionError> {
        let lod = u32::from(tile.level());
        let side = samples(lod)?;
        let expected = side
            .checked_mul(side)
            .ok_or(RepresentationTransitionError::SizeOverflow)?;
        if positions.len() != expected {
            return Err(RepresentationTransitionError::NotASquareLattice);
        }
        validate_streams(&positions, &normals, &indices)?;
        let boundary = heightfield_row(tile.face(), lod, &positions, &normals, edge)?;
        Ok(Self {
            tile,
            representation: RegionRepresentation::Heightfield,
            positions,
            normals,
            indices,
            boundary: Some(boundary),
        })
    }

    /// Builds a dual-contoured surface without a boundary row.
    ///
    /// The extractor publishes the shared edge with
    /// [`RegionSurface::with_boundary_row`]; until then the surface can be
    /// committed but not switched across an edge.
    ///
    /// # Errors
    ///
    /// [`RepresentationTransitionError::AttributeMismatch`],
    /// [`RepresentationTransitionError::NonFiniteAttribute`] and
    /// [`RepresentationTransitionError::IndexOutOfRange`] for an unusable stream.
    pub fn dual_contouring(
        tile: TileKey,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        indices: Vec<u32>,
    ) -> Result<Self, RepresentationTransitionError> {
        validate_streams(&positions, &normals, &indices)?;
        Ok(Self {
            tile,
            representation: RegionRepresentation::DualContouring,
            positions,
            normals,
            indices,
            boundary: None,
        })
    }

    /// Attaches the boundary row the extractor produced for the shared edge.
    ///
    /// # Errors
    ///
    /// [`RepresentationTransitionError::BoundaryAlreadySet`] when this surface
    /// already carries a row (a heightfield always does),
    /// [`RepresentationTransitionError::BoundaryEdgeMismatch`] when the row is not
    /// on this region's face, and
    /// [`RepresentationTransitionError::BoundaryLodMismatch`] when the row is not
    /// sampled at this region's LOD.
    pub fn with_boundary_row(
        mut self,
        row: FaceSeamRow,
    ) -> Result<Self, RepresentationTransitionError> {
        if self.boundary.is_some() {
            return Err(RepresentationTransitionError::BoundaryAlreadySet);
        }
        if row.edge().face() != self.tile.face() {
            return Err(RepresentationTransitionError::BoundaryEdgeMismatch);
        }
        if row.lod() != u32::from(self.tile.level()) {
            return Err(RepresentationTransitionError::BoundaryLodMismatch);
        }
        self.boundary = Some(row);
        Ok(self)
    }

    /// Owning region.
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The representation this surface is built from.
    pub const fn representation(&self) -> RegionRepresentation {
        self.representation
    }

    /// The region's LOD, which is also the LOD of its boundary row.
    pub const fn lod(&self) -> u32 {
        self.tile.level() as u32
    }

    /// Surface positions in the region's local frame.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Unit normals, parallel to [`RegionSurface::positions`].
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Triangle indices.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// The boundary row this surface publishes, if any.
    pub fn boundary_row(&self) -> Option<&FaceSeamRow> {
        self.boundary.as_ref()
    }
}

/// The switching region's committed state.
///
/// A switch either replaces the active surface and reports the seam, or returns
/// an error and changes nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct RepresentationSwitchState {
    active: RegionSurface,
}

impl RepresentationSwitchState {
    /// Commits an initial surface.
    pub const fn new(active: RegionSurface) -> Self {
        Self { active }
    }

    /// The active representation.
    pub const fn representation(&self) -> RegionRepresentation {
        self.active.representation
    }

    /// Owning region.
    pub const fn tile(&self) -> TileKey {
        self.active.tile
    }

    /// The active surface.
    pub const fn surface(&self) -> &RegionSurface {
        &self.active
    }

    /// Consumes the state and returns the active surface.
    pub fn into_surface(self) -> RegionSurface {
        self.active
    }
}

/// Append-only output stream for transition geometry.
///
/// The layout matches [`FaceSeamWeld::append_to`] and therefore
/// [`DualContouringMesh`](crate::DualContouringMesh), so a pooled seam and an
/// extracted surface can share one draw stream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransitionBuffers {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl TransitionBuffers {
    /// Creates an empty stream.
    pub const fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// Pooled positions.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Pooled normals, parallel to [`TransitionBuffers::positions`].
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Transition triangles.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// The number of pooled vertices.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns `true` when nothing has been appended.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Drops every appended vertex and triangle.
    pub fn clear(&mut self) {
        self.positions.clear();
        self.normals.clear();
        self.indices.clear();
    }

    /// Appends a weld's pool and triangles, or nothing at all.
    fn append(&mut self, weld: &FaceSeamWeld) -> Result<u32, FaceSeamError> {
        weld.append_to(&mut self.positions, &mut self.normals, &mut self.indices)
    }
}

/// The committed switch: the new active representation plus the seam contract.
#[derive(Clone, Debug, PartialEq)]
pub struct RepresentationSwitchReceipt {
    previous: RegionRepresentation,
    active: RegionRepresentation,
    forecast: TransitionForecast,
    stats: FaceSeamStats,
    pool_base: u32,
    region_to_pool: Vec<u32>,
    neighbor_to_pool: Vec<u32>,
}

impl RepresentationSwitchReceipt {
    /// The representation the region left.
    pub const fn previous(&self) -> RegionRepresentation {
        self.previous
    }

    /// The representation the region committed to.
    pub const fn active(&self) -> RegionRepresentation {
        self.active
    }

    /// The single stitch this switch ran.
    pub const fn stitch(&self) -> TransitionStitch {
        self.forecast.stitch
    }

    /// The forecast the switch was admitted against.
    pub const fn forecast(&self) -> TransitionForecast {
        self.forecast
    }

    /// The shipped seam accounting of the stitch that ran.
    pub const fn stats(&self) -> FaceSeamStats {
        self.stats
    }

    /// LOD distance between the two rows.
    pub const fn lod_delta(&self) -> u32 {
        self.forecast.lod_delta
    }

    /// Where the pool landed in the caller's output stream.
    pub const fn pool_base(&self) -> u32 {
        self.pool_base
    }

    /// Pooled seam vertices.
    pub const fn pool_vertices(&self) -> usize {
        self.stats.welded_vertices
    }

    /// Transition triangles.
    pub const fn band_triangles(&self) -> usize {
        self.stats.triangles
    }

    /// Vertices identified across the seam.
    pub const fn shared_vertices(&self) -> usize {
        self.stats.shared_vertices
    }

    /// Largest distance measured between the two sides of a shared point.
    pub const fn max_seam_gap(&self) -> f32 {
        self.stats.max_seam_gap
    }

    /// For each region-row sample, the pooled vertex to use instead.
    pub fn region_to_pool(&self) -> &[u32] {
        &self.region_to_pool
    }

    /// For each neighbour-row sample, the pooled vertex to use instead.
    pub fn neighbor_to_pool(&self) -> &[u32] {
        &self.neighbor_to_pool
    }
}

/// Failure of a representation switch.
///
/// A failed switch publishes nothing: the region's active representation and the
/// caller's output buffers are left exactly as they were.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RepresentationTransitionError {
    /// The target representation is already active; there is nothing to switch.
    RepresentationUnchanged,
    /// The target surface does not belong to the switching region.
    TileMismatch,
    /// The target surface carries no boundary row, so the edge cannot be stitched.
    MissingBoundaryRow,
    /// The boundary row is not on the region's face.
    BoundaryEdgeMismatch,
    /// The boundary row is not sampled at the region's LOD.
    BoundaryLodMismatch,
    /// The surface already carries a boundary row.
    BoundaryAlreadySet,
    /// The vertex count is not the region's `(2^lod + 1)^2` heightfield lattice.
    NotASquareLattice,
    /// The position and normal streams are not parallel.
    AttributeMismatch,
    /// A position or normal is not finite.
    NonFiniteAttribute,
    /// An index names a vertex outside the stream.
    IndexOutOfRange,
    /// A count or index does not fit the target integer width.
    SizeOverflow,
    /// The allocator refused a bounded allocation.
    AllocationFailed,
    /// The built seam disagrees with its closed-form forecast.
    ForecastMismatch,
    /// The shipped seam stitcher rejected the transition.
    Seam(FaceSeamError),
}

impl From<FaceSeamError> for RepresentationTransitionError {
    fn from(error: FaceSeamError) -> Self {
        Self::Seam(error)
    }
}

/// Predicts the topology of the transition that `policy` selects.
///
/// The counts are the seam layer's own closed forms, re-derived from the LOD
/// distance only, so a renderer can size its buffers before anything is
/// allocated. [`switch_representation`] refuses a switch whose built seam
/// disagrees with the prediction.
///
/// # Errors
///
/// [`FaceSeamError::LodOutOfRange`] past [`FACE_SEAM_MAX_LOD`], and for
/// [`TransitionBandPolicy::GeneratedBand`] the shipped LOD-distance admission
/// ([`FaceSeamError::LodDeltaZero`] for a distance of zero,
/// [`FaceSeamError::LodDeltaTooLarge`] past the maximum).
pub fn predict_transition(
    policy: TransitionBandPolicy,
    region_lod: u32,
    neighbor_lod: u32,
) -> Result<TransitionForecast, RepresentationTransitionError> {
    if region_lod > FACE_SEAM_MAX_LOD || neighbor_lod > FACE_SEAM_MAX_LOD {
        return Err(RepresentationTransitionError::Seam(
            FaceSeamError::LodOutOfRange,
        ));
    }
    match policy {
        TransitionBandPolicy::SharedVertices => {
            // The pool is the finer row, and the weld identifies the coarse row's
            // samples onto it.
            let pool_vertices = samples(region_lod.max(neighbor_lod))?;
            let shared_vertices = samples(region_lod.min(neighbor_lod))?;
            let row_samples = samples(region_lod)?
                .checked_add(samples(neighbor_lod)?)
                .ok_or(RepresentationTransitionError::SizeOverflow)?;
            let peak_bytes = pool_vertices
                .checked_mul(48)
                .and_then(|bytes| {
                    row_samples
                        .checked_mul(4)
                        .and_then(|maps| bytes.checked_add(maps))
                })
                .ok_or(RepresentationTransitionError::SizeOverflow)?;
            Ok(TransitionForecast {
                stitch: TransitionStitch::SharedPool,
                lod_delta: region_lod.abs_diff(neighbor_lod),
                pool_vertices,
                band_triangles: 0,
                shared_vertices,
                peak_bytes,
            })
        }
        TransitionBandPolicy::GeneratedBand => {
            let seam = DcMultiLevelSeam::new(region_lod, neighbor_lod)
                .map_err(|error| RepresentationTransitionError::Seam(FaceSeamError::from(error)))?;
            let coarse_segments = segments(seam.coarse_lod())?;
            let delta = seam.delta();
            let band_scale = 1usize
                .checked_shl(delta)
                .ok_or(RepresentationTransitionError::SizeOverflow)?;
            // vertices = S * (2^(d+1) - 1) + (d + 1), open rails.
            let pool_vertices = coarse_segments
                .checked_mul(
                    band_scale
                        .checked_shl(1)
                        .and_then(|scale| scale.checked_sub(1))
                        .ok_or(RepresentationTransitionError::SizeOverflow)?,
                )
                .and_then(|vertices| {
                    usize::try_from(delta)
                        .ok()
                        .and_then(|rings| vertices.checked_add(rings + 1))
                })
                .ok_or(RepresentationTransitionError::SizeOverflow)?;
            // triangles = 3 * S * (2^d - 1).
            let band_triangles = coarse_segments
                .checked_mul(3)
                .and_then(|triangles| {
                    band_scale
                        .checked_sub(1)
                        .and_then(|count| triangles.checked_mul(count))
                })
                .ok_or(RepresentationTransitionError::SizeOverflow)?;
            // peak_bytes = 24 * vertices + 60 * triangles.
            let peak_bytes = pool_vertices
                .checked_mul(24)
                .and_then(|bytes| {
                    band_triangles
                        .checked_mul(60)
                        .and_then(|triangles| bytes.checked_add(triangles))
                })
                .ok_or(RepresentationTransitionError::SizeOverflow)?;
            Ok(TransitionForecast {
                stitch: TransitionStitch::MultiLevelBand,
                lod_delta: delta,
                pool_vertices,
                band_triangles,
                shared_vertices: 0,
                peak_bytes,
            })
        }
    }
}

/// Switches a region's representation, publishing the shared edge's stitch.
///
/// The seam is built, admitted and measured in local storage; `out` gains the
/// pool and the transition triangles only through the shipped fail-closed
/// append, and the region's active surface is replaced last. A failure at any
/// step leaves the state and `out` unchanged.
///
/// # Errors
///
/// [`RepresentationTransitionError::RepresentationUnchanged`] when `next` already
/// is the active representation, [`RepresentationTransitionError::TileMismatch`]
/// when `next` is another region, [`RepresentationTransitionError::MissingBoundaryRow`]
/// when `next` publishes no row, [`RepresentationTransitionError::ForecastMismatch`]
/// when the built seam contradicts [`predict_transition`], and
/// [`RepresentationTransitionError::Seam`] with the shipped stitcher's verdict -
/// in particular the weld's gap and normal admission for
/// [`TransitionBandPolicy::SharedVertices`], and
/// [`FaceSeamError::LodDeltaZero`] for a band across equal LODs.
pub fn switch_representation(
    state: &mut RepresentationSwitchState,
    next: RegionSurface,
    neighbor: &FaceSeamRow,
    policy: TransitionBandPolicy,
    limits: FaceSeamLimits,
    out: &mut TransitionBuffers,
) -> Result<RepresentationSwitchReceipt, RepresentationTransitionError> {
    let previous = state.active.representation;
    let active = next.representation;
    if active == previous {
        return Err(RepresentationTransitionError::RepresentationUnchanged);
    }
    if next.tile != state.active.tile {
        return Err(RepresentationTransitionError::TileMismatch);
    }
    let region_row = next
        .boundary
        .as_ref()
        .ok_or(RepresentationTransitionError::MissingBoundaryRow)?;
    let forecast = predict_transition(policy, region_row.lod(), neighbor.lod())?;

    // The region row is always the source, so the pool and both maps are a pure
    // function of the target representation alone and an A -> B -> A sequence
    // rebuilds A's seam exactly.
    let weld = match policy {
        TransitionBandPolicy::SharedVertices => weld_face_seam(region_row, neighbor, limits),
        TransitionBandPolicy::GeneratedBand => bridge_face_seam(region_row, neighbor, limits),
    }
    .map_err(RepresentationTransitionError::Seam)?;

    let stats = weld.stats();
    if stats.welded_vertices != forecast.pool_vertices
        || stats.triangles != forecast.band_triangles
        || stats.shared_vertices != forecast.shared_vertices
    {
        return Err(RepresentationTransitionError::ForecastMismatch);
    }

    let region_to_pool = copy_map(weld.source_to_welded())?;
    let neighbor_to_pool = copy_map(weld.neighbor_to_welded())?;
    let pool_base = out
        .append(&weld)
        .map_err(RepresentationTransitionError::Seam)?;

    let receipt = RepresentationSwitchReceipt {
        previous,
        active,
        forecast,
        stats,
        pool_base,
        region_to_pool,
        neighbor_to_pool,
    };
    state.active = next;
    Ok(receipt)
}

/// `2^lod` samples for one edge, or the edge's cell count.
fn segments(lod: u32) -> Result<usize, RepresentationTransitionError> {
    if lod > FACE_SEAM_MAX_LOD {
        return Err(RepresentationTransitionError::Seam(
            FaceSeamError::LodOutOfRange,
        ));
    }
    1usize
        .checked_shl(lod)
        .ok_or(RepresentationTransitionError::SizeOverflow)
}

/// `2^lod + 1` samples for one edge.
fn samples(lod: u32) -> Result<usize, RepresentationTransitionError> {
    segments(lod)?
        .checked_add(1)
        .ok_or(RepresentationTransitionError::SizeOverflow)
}

/// Copies one side's row-to-pool map into owned storage.
fn copy_map(map: &[u32]) -> Result<Vec<u32>, RepresentationTransitionError> {
    let mut copy = Vec::new();
    copy.try_reserve(map.len())
        .map_err(|_| RepresentationTransitionError::AllocationFailed)?;
    copy.extend_from_slice(map);
    Ok(copy)
}

/// Rejects a stream that cannot be indexed.
fn validate_streams(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> Result<(), RepresentationTransitionError> {
    if positions.len() != normals.len() {
        return Err(RepresentationTransitionError::AttributeMismatch);
    }
    for position in positions {
        if !position.iter().all(|value| value.is_finite()) {
            return Err(RepresentationTransitionError::NonFiniteAttribute);
        }
    }
    for normal in normals {
        if !normal.iter().all(|value| value.is_finite()) {
            return Err(RepresentationTransitionError::NonFiniteAttribute);
        }
    }
    let vertices =
        u64::try_from(positions.len()).map_err(|_| RepresentationTransitionError::SizeOverflow)?;
    for &index in indices {
        if u64::from(index) >= vertices {
            return Err(RepresentationTransitionError::IndexOutOfRange);
        }
    }
    Ok(())
}

/// Reads one boundary row out of a heightfield's `z * side + x` lattice.
///
/// Sample `i` is the tile edge's parameter `i / 2^lod`: the west and east edges
/// walk `+v`, the south and north edges walk `+u`, which is the order
/// [`FaceSeamRow`] documents and [`FaceEdge::param`] inverts.
fn heightfield_row(
    face: CubeFace,
    lod: u32,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    edge: TileEdge,
) -> Result<FaceSeamRow, RepresentationTransitionError> {
    let side = samples(lod)?;
    let last = side
        .checked_sub(1)
        .ok_or(RepresentationTransitionError::SizeOverflow)?;
    let mut vertices: Vec<FaceSeamVertex> = Vec::new();
    vertices
        .try_reserve(side)
        .map_err(|_| RepresentationTransitionError::AllocationFailed)?;
    for index in 0..side {
        let offset = match edge {
            TileEdge::West => index.checked_mul(side),
            TileEdge::East => index
                .checked_mul(side)
                .and_then(|offset| offset.checked_add(last)),
            TileEdge::South => Some(index),
            TileEdge::North => last
                .checked_mul(side)
                .and_then(|offset| offset.checked_add(index)),
        }
        .ok_or(RepresentationTransitionError::SizeOverflow)?;
        let position = *positions
            .get(offset)
            .ok_or(RepresentationTransitionError::NotASquareLattice)?;
        let normal = *normals
            .get(offset)
            .ok_or(RepresentationTransitionError::AttributeMismatch)?;
        vertices.push(FaceSeamVertex { position, normal });
    }
    FaceSeamRow::new(FaceEdge::new(face, edge), lod, vertices)
        .map_err(RepresentationTransitionError::Seam)
}
