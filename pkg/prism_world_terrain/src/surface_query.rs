//! Deterministic surface queries over a committed [`RegionSurface`].
//!
//! Terrain consumers keep asking the same three questions of a region that is
//! already built: *what does this ray hit*, *how high is the ground under this
//! XZ position*, and *where is the nearest point of the surface*. Until now the
//! only exact query in the crate was
//! [`PlanarHeightfieldSurface`](crate::PlanarHeightfieldSurface), which answers
//! the second question for one planar embedding of a baked tile, and the
//! dual-contoured path had no query at all.
//!
//! This module is the representation-independent answer. It owns no geometry: it
//! borrows one [`RegionSurface`], validates it once, and answers from it.
//!
//! # One entry, two internal paths
//!
//! [`SurfaceQuery::new`] dispatches on [`RegionSurface::representation`]:
//!
//! * A heightfield surface is a graph over its own lattice, so
//!   [`SurfaceQuery::height_at`] locates the cell by integer index arithmetic
//!   and evaluates the a-c-b / b-c-d triangle by hand. It reads at most four
//!   lattice corners and **never touches the triangle table**: the returned
//!   [`SurfaceQueryWork`] has `triangles_tested == 0` and `cells_visited == 0`,
//!   which is the O(1) evidence the contract asks for.
//! * A dual-contoured surface is an arbitrary triangle soup, so every query goes
//!   through a uniform grid built once per [`SurfaceQuery`]: the ray is walked
//!   cell by cell (3D DDA) and only the triangles of visited cells are tested.
//!   [`SurfaceQuery::raycast_linear`] is the same test without the grid, kept as
//!   the reference oracle and as the "no acceleration" arm of the measurement.
//!
//! Both representations answer all three queries through the same public
//! entry points; only the internal path differs.
//!
//! # Determinism
//!
//! Two runs of the same input are bitwise identical because nothing here
//! iterates a hash map, allocates in an address-dependent order, or consults a
//! clock. The specific rules are:
//!
//! * The lattice cell of a height query is chosen by `f64` division and `floor`,
//!   with the explicit tie rule that a position exactly on an internal grid line
//!   belongs to the cell on the positive side, and a position exactly on the
//!   shared diagonal `fx + fz == 1` belongs to the a-c-b triangle - the same
//!   rule [`PlanarHeightfieldSurface`](crate::PlanarHeightfieldSurface) ships.
//! * A ray/triangle hit is accepted inclusively at edges and vertices: each edge
//!   function is admitted down to `-slack` with
//!   `slack = RAY_EDGE_SLACK_ULPS * f64::EPSILON * (|p| + |q|)`, i.e. exactly the
//!   rounding error of the two products that form it. A ray through a shared edge
//!   is therefore never lost to the last bit: both incident triangles accept it.
//! * Competing hits are ordered by the total order
//!   `(floor(t / bucket), triangle_index)`, where
//!   `bucket = RAY_T_BUCKET_RELATIVE * mesh_diagonal`. Two hits that agree within
//!   the bucket therefore resolve to the **lower triangle index**, which is what
//!   makes the edge and vertex cases index-decided instead of
//!   rounding-decided. The bucket is `2^-40` of the mesh diagonal, four orders of
//!   magnitude below the `f32` quantum of the input coordinates, so it can never
//!   merge two geometrically distinct hits.
//! * The accelerated and the linear raycast are required to return the **same
//!   bits**; the ordering rule above is what makes the traversal order irrelevant.
//!
//! # Error bounds
//!
//! Inputs are `f32` positions and normals, which reach the arithmetic exactly.
//! Every result that is not an exact integer is an `f64` with a declared bound:
//!
//! * `height_at` on a heightfield: at most `HEIGHT_INTERPOLATION_ULPS` units in
//!   the last place of the largest corner height (three products, two sums, one
//!   comparison-free selection).
//! * `raycast`: the accepted band around each edge is the analytic rounding error
//!   of that edge function, and `t` is within `RAY_T_BUCKET_RELATIVE` of the mesh
//!   diagonal of the exact value. `position` is `origin + direction * t`, so it
//!   agrees with the barycentric surface point within the same bound.
//!
//! # Fail-closed
//!
//! Nothing is allocated and no result is returned before all of these are
//! refused: empty geometry, a non-triangle index stream, an index outside the
//! vertex stream, a non-finite coordinate or normal, a zero-length normal, a
//! zero-area triangle, a non-uniform heightfield lattice, a zero ray direction,
//! a non-finite or negative `t_max`, a height position outside the lattice, and
//! every budget in [`SurfaceQueryLimits`]. The error type
//! [`SurfaceQueryError`] is private to this module; no shipped enum is extended.
//!
//! # What this module does not do
//!
//! It does not transform coordinates, does not resample, does not mutate the
//! surface, and does not know the cube-sphere projection: `height_at` reads the
//! region's own local frame (`+Y` is up, which is the frame
//! [`RegionSurface::heightfield`] and the Dual Contouring extractor already
//! produce). A query against a rotated frame is the caller's projection.

use alloc::vec::Vec;
use core::fmt;

use crate::terrain_representation_transition::{RegionRepresentation, RegionSurface};
use crate::tile::TileKey;

/// Revision of the query contract, ordering rules and error bounds.
pub const SURFACE_QUERY_VERSION: u32 = 1;

/// Rounding-error allowance on one edge function, in units of the last place of
/// the two products that form it.
pub const RAY_EDGE_SLACK_ULPS: u32 = 4;

/// Width of the `t` tie bucket relative to the mesh's bounding-box diagonal.
///
/// `2^-40`, i.e. four orders of magnitude below the `f32` quantum of the input
/// coordinates, so two geometrically distinct hits can never share a bucket.
pub const RAY_T_BUCKET_RELATIVE: f64 = 1.0 / 1_099_511_627_776.0;

/// Rounding-error allowance on a heightfield height interpolation, in units of
/// the last place of the largest corner height.
pub const HEIGHT_INTERPOLATION_ULPS: u32 = 4;

/// Relative agreement demanded between a heightfield sample and the uniform
/// lattice the query derives from its corners.
///
/// `2^-20` is ~11x the `f32` relative rounding of an in-range coordinate, so an
/// `f32` lattice that was encoded from the same grid always passes, while a
/// genuinely non-uniform lattice is refused instead of silently projected.
pub const LATTICE_UNIFORMITY_RELATIVE: f64 = 1.0 / 1_048_576.0;

/// Failure to build a query or to answer one.
///
/// The variants are deliberately local to this module: no shipped error enum is
/// extended, and a caller that only wants "did the query work" can match on
/// [`core::result::Result`] without knowing the terrain's other failures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurfaceQueryError {
    /// The surface carries no triangle, so no query can be answered.
    EmptyGeometry,
    /// The position and normal streams are not parallel.
    AttributeMismatch,
    /// The index stream length is not a multiple of three.
    TriangleStreamMismatch,
    /// A position, normal, ray component or query coordinate is not finite.
    NonFiniteCoordinate,
    /// The ray direction is zero, so `t` has no meaning.
    ZeroDirection,
    /// `t_max` is negative or not finite.
    InvalidRange,
    /// A height query found no surface above the requested XZ position.
    OutsideSurface,
    /// A heightfield height query named a position outside the lattice span.
    OutsideLattice,
    /// An index names a vertex outside the position stream.
    IndexOutOfRange,
    /// A triangle has zero area, so no plane normal exists.
    DegenerateTriangle,
    /// A vertex normal, or an interpolated normal, has zero length.
    DegenerateNormal,
    /// The heightfield lattice is not a uniform grid, so `height_at` has no
    /// defined cell.
    NotAUniformLattice,
    /// The triangle count exceeds the limit.
    TriangleLimit,
    /// The grid cell count exceeds the limit.
    CellLimit,
    /// The cell/triangle incidence count exceeds the limit.
    CellPairLimit,
    /// The logical payload exceeds the limit.
    ByteLimit,
    /// A count or offset does not fit the target integer width.
    SizeOverflow,
    /// The allocator refused a bounded allocation.
    AllocationFailed,
}

impl fmt::Display for SurfaceQueryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::EmptyGeometry => "surface carries no triangle",
            Self::AttributeMismatch => "position and normal streams differ in length",
            Self::TriangleStreamMismatch => "index stream length is not a multiple of three",
            Self::NonFiniteCoordinate => "coordinate is not finite",
            Self::ZeroDirection => "ray direction is zero",
            Self::InvalidRange => "t_max is negative or not finite",
            Self::OutsideSurface => "no surface above the requested position",
            Self::OutsideLattice => "position is outside the heightfield lattice span",
            Self::IndexOutOfRange => "index names a vertex outside the stream",
            Self::DegenerateTriangle => "triangle has zero area",
            Self::DegenerateNormal => "normal has zero length",
            Self::NotAUniformLattice => "heightfield lattice is not a uniform grid",
            Self::TriangleLimit => "triangle count exceeds its limit",
            Self::CellLimit => "grid cell count exceeds its limit",
            Self::CellPairLimit => "cell/triangle incidence exceeds its limit",
            Self::ByteLimit => "logical payload exceeds its limit",
            Self::SizeOverflow => "count or offset does not fit the target integer width",
            Self::AllocationFailed => "allocator refused a bounded allocation",
        })
    }
}

impl core::error::Error for SurfaceQueryError {}

/// Allocation and work admission for one query surface.
///
/// Every field is checked before the corresponding allocation, so a refused
/// query leaves no partial acceleration structure behind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SurfaceQueryLimits {
    /// Largest accepted triangle count.
    pub max_triangles: usize,
    /// Largest accepted grid cell count.
    pub max_cells: usize,
    /// Largest accepted cell/triangle incidence count (a triangle may occupy
    /// several cells, so this is not the triangle count).
    pub max_cell_pairs: usize,
    /// Largest accepted logical payload: cell offsets, incidences and the
    /// triangle index stream.
    pub max_bytes: usize,
}

impl SurfaceQueryLimits {
    /// Builds a limit set from its four budgets.
    pub const fn new(
        max_triangles: usize,
        max_cells: usize,
        max_cell_pairs: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            max_triangles,
            max_cells,
            max_cell_pairs,
            max_bytes,
        }
    }
}

/// Work actually spent on one query.
///
/// The counters are the executable difference between the two internal paths:
/// a heightfield `height_at` reports zeros for cells and triangles and at most
/// four corner reads, while every dual-contoured query reports the cells its
/// traversal walked and the triangles it tested.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SurfaceQueryWork {
    /// Grid cells whose triangle list was examined.
    pub cells_visited: usize,
    /// Triangle tests performed, including a triangle reached through more than
    /// one cell.
    pub triangles_tested: usize,
    /// Lattice corners read by a heightfield height query.
    pub corner_reads: usize,
}

/// A validated ray in the region's local frame.
///
/// `t` is measured in multiples of `direction`, which is **not** normalised
/// here: a caller that wants metres must pass a unit direction. Both components
/// must be finite and the direction must be non-zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceRay {
    origin: [f64; 3],
    direction: [f64; 3],
}

impl SurfaceRay {
    /// Validates a ray.
    ///
    /// # Errors
    ///
    /// [`SurfaceQueryError::NonFiniteCoordinate`] for a non-finite component and
    /// [`SurfaceQueryError::ZeroDirection`] for a zero direction.
    pub fn new(origin: [f32; 3], direction: [f32; 3]) -> Result<Self, SurfaceQueryError> {
        let origin = origin.map(f64::from);
        let direction = direction.map(f64::from);
        if !origin
            .iter()
            .chain(direction.iter())
            .all(|value| value.is_finite())
        {
            return Err(SurfaceQueryError::NonFiniteCoordinate);
        }
        if direction.iter().all(|value| *value == 0.0) {
            return Err(SurfaceQueryError::ZeroDirection);
        }
        Ok(Self { origin, direction })
    }

    /// Builds a ray from already-widened components.
    ///
    /// # Errors
    ///
    /// The same validation as [`SurfaceRay::new`].
    pub fn from_f64(origin: [f64; 3], direction: [f64; 3]) -> Result<Self, SurfaceQueryError> {
        if !origin
            .iter()
            .chain(direction.iter())
            .all(|value| value.is_finite())
        {
            return Err(SurfaceQueryError::NonFiniteCoordinate);
        }
        if direction.iter().all(|value| *value == 0.0) {
            return Err(SurfaceQueryError::ZeroDirection);
        }
        Ok(Self { origin, direction })
    }

    /// The ray origin in the region's local frame.
    pub const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// The (possibly unnormalised) ray direction.
    pub const fn direction(&self) -> [f64; 3] {
        self.direction
    }

    /// The point `origin + direction * t`.
    pub fn at(&self, t: f64) -> [f64; 3] {
        add(self.origin, mul(self.direction, t))
    }
}

/// Which internal path produced a height sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurfaceHeightSource {
    /// The heightfield lattice path: the cell and the triangle inside it.
    Lattice {
        /// Cell `[i, j]` of the lattice, `i` along X and `j` along Z.
        cell: [u32; 2],
        /// `true` for the b-c-d triangle, `false` for a-c-b.
        upper: bool,
    },
    /// The triangle-soup path: the triangle the downward ray hit.
    Triangle {
        /// Triangle index in the surface's index stream.
        triangle: u32,
    },
}

/// A hit of one ray against one triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceRayHit {
    triangle: u32,
    t: f64,
    barycentric: [f64; 3],
    position: [f64; 3],
    normal: [f64; 3],
    geometric_normal: [f64; 3],
    tile: TileKey,
    representation: RegionRepresentation,
}

impl SurfaceRayHit {
    /// Triangle index in the surface's index stream, i.e. `indices[3t..3t+3]`.
    pub const fn triangle(&self) -> u32 {
        self.triangle
    }

    /// Ray parameter of the hit, in multiples of the ray direction.
    pub const fn t(&self) -> f64 {
        self.t
    }

    /// Barycentric weights of the hit, ordered as the triangle's three indices.
    pub const fn barycentric(&self) -> [f64; 3] {
        self.barycentric
    }

    /// `origin + direction * t`, in the region's local frame.
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// Interpolated unit normal: the vertex normals weighted by
    /// [`SurfaceRayHit::barycentric`] and normalised.
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// Unit normal of the hit triangle's own plane.
    pub const fn geometric_normal(&self) -> [f64; 3] {
        self.geometric_normal
    }

    /// The region the hit belongs to.
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The representation the region was built from.
    pub const fn representation(&self) -> RegionRepresentation {
        self.representation
    }
}

/// The surface point above one XZ position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceHeightSample {
    height: f64,
    normal: [f64; 3],
    geometric_normal: [f64; 3],
    position: [f64; 3],
    source: SurfaceHeightSource,
    tile: TileKey,
    representation: RegionRepresentation,
}

impl SurfaceHeightSample {
    /// Surface height (the local `Y` coordinate) at the queried XZ position.
    pub const fn height(&self) -> f64 {
        self.height
    }

    /// Interpolated unit normal at the sample.
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// Unit normal of the triangle the position fell in.
    pub const fn geometric_normal(&self) -> [f64; 3] {
        self.geometric_normal
    }

    /// The surface point `[x, height, z]`.
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// Which internal path produced the sample.
    pub const fn source(&self) -> SurfaceHeightSource {
        self.source
    }

    /// The region the sample belongs to.
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The representation the region was built from.
    pub const fn representation(&self) -> RegionRepresentation {
        self.representation
    }
}

/// The nearest surface point to a query position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceClosestPoint {
    triangle: u32,
    barycentric: [f64; 3],
    point: [f64; 3],
    distance: f64,
    normal: [f64; 3],
    geometric_normal: [f64; 3],
    tile: TileKey,
    representation: RegionRepresentation,
}

impl SurfaceClosestPoint {
    /// Triangle index in the surface's index stream.
    pub const fn triangle(&self) -> u32 {
        self.triangle
    }

    /// Barycentric weights of [`SurfaceClosestPoint::point`] on that triangle.
    pub const fn barycentric(&self) -> [f64; 3] {
        self.barycentric
    }

    /// The nearest point on the surface.
    pub const fn point(&self) -> [f64; 3] {
        self.point
    }

    /// Euclidean distance from the query position to [`SurfaceClosestPoint::point`].
    pub const fn distance(&self) -> f64 {
        self.distance
    }

    /// Interpolated unit normal at the closest point.
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// Unit normal of the triangle the point belongs to.
    pub const fn geometric_normal(&self) -> [f64; 3] {
        self.geometric_normal
    }

    /// The region the point belongs to.
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The representation the region was built from.
    pub const fn representation(&self) -> RegionRepresentation {
        self.representation
    }
}

/// The uniform lattice a heightfield surface is validated against.
///
/// The query derives it from the surface's own corners and refuses a surface
/// that does not match, so `height_at` never assumes an embedding: the lattice
/// it reports is the lattice it verified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightfieldLattice {
    segments: u32,
    side: u32,
    origin: [f64; 2],
    spacing: [f64; 2],
}

impl HeightfieldLattice {
    /// Cells along one edge, equal to the region's `2^lod`.
    pub const fn segments(&self) -> u32 {
        self.segments
    }

    /// Samples along one edge, equal to [`HeightfieldLattice::segments`] + 1.
    pub const fn side(&self) -> u32 {
        self.side
    }

    /// Local XZ position of lattice sample `[0, 0]`.
    pub const fn origin(&self) -> [f64; 2] {
        self.origin
    }

    /// Positive local XZ spacing between adjacent samples.
    pub const fn spacing(&self) -> [f64; 2] {
        self.spacing
    }
}

/// One validated query surface.
///
/// Building validates the whole surface and, for a triangle soup, buckets every
/// triangle once into a uniform grid. The structure borrows the surface, so the
/// surface must outlive the query and must not change while it is alive.
#[derive(Clone, Debug)]
pub struct SurfaceQuery<'a> {
    surface: &'a RegionSurface,
    lattice: Option<HeightfieldLattice>,
    acceleration: Option<Acceleration>,
    bounds: Aabb,
    t_bucket: f64,
    bytes: usize,
}

impl<'a> SurfaceQuery<'a> {
    /// Validates a surface and builds its acceleration structure.
    ///
    /// # Errors
    ///
    /// [`SurfaceQueryError::EmptyGeometry`] for an empty position or index
    /// stream, [`SurfaceQueryError::AttributeMismatch`],
    /// [`SurfaceQueryError::TriangleStreamMismatch`],
    /// [`SurfaceQueryError::IndexOutOfRange`],
    /// [`SurfaceQueryError::NonFiniteCoordinate`],
    /// [`SurfaceQueryError::DegenerateTriangle`],
    /// [`SurfaceQueryError::DegenerateNormal`],
    /// [`SurfaceQueryError::NotAUniformLattice`] for a heightfield whose samples
    /// do not sit on a uniform grid, and the budget failures
    /// [`SurfaceQueryError::TriangleLimit`], [`SurfaceQueryError::CellLimit`],
    /// [`SurfaceQueryError::CellPairLimit`], [`SurfaceQueryError::ByteLimit`],
    /// [`SurfaceQueryError::SizeOverflow`] and
    /// [`SurfaceQueryError::AllocationFailed`].
    pub fn new(
        surface: &'a RegionSurface,
        limits: SurfaceQueryLimits,
    ) -> Result<Self, SurfaceQueryError> {
        let positions = surface.positions();
        let normals = surface.normals();
        let indices = surface.indices();
        if positions.is_empty() || indices.len() < 3 {
            return Err(SurfaceQueryError::EmptyGeometry);
        }
        if positions.len() != normals.len() {
            return Err(SurfaceQueryError::AttributeMismatch);
        }
        if !indices.len().is_multiple_of(3) {
            return Err(SurfaceQueryError::TriangleStreamMismatch);
        }
        for position in positions {
            if !position.iter().all(|value| value.is_finite()) {
                return Err(SurfaceQueryError::NonFiniteCoordinate);
            }
        }
        for normal in normals {
            if !normal.iter().all(|value| value.is_finite()) {
                return Err(SurfaceQueryError::NonFiniteCoordinate);
            }
            let normal = normal.map(f64::from);
            if length(normal) == 0.0 {
                return Err(SurfaceQueryError::DegenerateNormal);
            }
        }
        let vertices = positions.len() as u64;
        for &index in indices {
            if u64::from(index) >= vertices {
                return Err(SurfaceQueryError::IndexOutOfRange);
            }
        }
        let triangles = indices.len() / 3;
        if triangles > limits.max_triangles {
            return Err(SurfaceQueryError::TriangleLimit);
        }
        let bounds = surface_bounds(positions);
        if !bounds.is_finite() {
            return Err(SurfaceQueryError::SizeOverflow);
        }
        let mut triangle_bounds: Vec<Aabb> = Vec::new();
        triangle_bounds
            .try_reserve(triangles)
            .map_err(|_| SurfaceQueryError::AllocationFailed)?;
        for triangle in 0..triangles {
            let [a, b, c] = triangle_vertices(indices, triangle)?;
            let a = vertex(positions, a)?;
            let b = vertex(positions, b)?;
            let c = vertex(positions, c)?;
            if length(cross(sub(b, a), sub(c, a))) == 0.0 {
                return Err(SurfaceQueryError::DegenerateTriangle);
            }
            triangle_bounds.push(Aabb::around(&[a, b, c]));
        }

        let lattice = if surface.representation() == RegionRepresentation::Heightfield {
            Some(HeightfieldLattice::derive(surface)?)
        } else {
            None
        };

        let mut bytes = triangle_bounds
            .len()
            .checked_mul(core::mem::size_of::<Aabb>())
            .ok_or(SurfaceQueryError::SizeOverflow)?;
        let acceleration = match lattice {
            // A heightfield is a graph, so the grid is exactly its lattice
            // footprint: one cell per lattice cell on X and Z, one slab on Y.
            Some(lattice) => Acceleration::build(
                &triangle_bounds,
                bounds,
                [lattice.segments, 1, lattice.segments],
                limits,
                &mut bytes,
            )?,
            None => {
                let resolution = cube_resolution(triangles);
                Acceleration::build(
                    &triangle_bounds,
                    bounds,
                    [resolution, resolution, resolution],
                    limits,
                    &mut bytes,
                )?
            }
        };
        let diagonal = length(bounds.extent());
        let t_bucket = if diagonal > 0.0 {
            diagonal * RAY_T_BUCKET_RELATIVE
        } else {
            RAY_T_BUCKET_RELATIVE
        };
        Ok(Self {
            surface,
            lattice,
            acceleration: Some(acceleration),
            bounds,
            t_bucket,
            bytes,
        })
    }

    /// The surface this query reads.
    pub const fn surface(&self) -> &'a RegionSurface {
        self.surface
    }

    /// The region this query reads.
    pub fn tile(&self) -> TileKey {
        self.surface.tile()
    }

    /// The representation this query reads.
    pub fn representation(&self) -> RegionRepresentation {
        self.surface.representation()
    }

    /// The validated heightfield lattice, when the surface is a heightfield.
    pub const fn lattice(&self) -> Option<HeightfieldLattice> {
        self.lattice
    }

    /// Inclusive local-frame bounds of the surface.
    pub const fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.bounds.min, self.bounds.max)
    }

    /// Triangle count.
    pub fn triangle_count(&self) -> usize {
        self.surface.indices().len() / 3
    }

    /// Grid cells in the acceleration structure.
    pub fn cell_count(&self) -> usize {
        self.acceleration
            .as_ref()
            .map_or(0, |acceleration| acceleration.cells())
    }

    /// Cell/triangle incidences in the acceleration structure.
    pub fn cell_pair_count(&self) -> usize {
        self.acceleration
            .as_ref()
            .map_or(0, |acceleration| acceleration.pairs)
    }

    /// Logical payload of this query, excluding the borrowed surface.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Casts a ray and returns the nearest accepted hit.
    ///
    /// The nearest hit is the minimum of `(floor(t / bucket), triangle)` over
    /// every accepted triangle, so edges and vertices resolve to the lower
    /// triangle index. A ray that hits nothing is `Ok(None)`, not an error.
    ///
    /// # Errors
    ///
    /// [`SurfaceQueryError::InvalidRange`] for a negative or non-finite `t_max`,
    /// and [`SurfaceQueryError::DegenerateNormal`] when the winning triangle's
    /// interpolated normal cancels.
    pub fn raycast(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<Option<SurfaceRayHit>, SurfaceQueryError> {
        self.raycast_counted(ray, t_max).map(|(hit, _)| hit)
    }

    /// [`SurfaceQuery::raycast`] plus the work it spent.
    ///
    /// # Errors
    ///
    /// The same failures as [`SurfaceQuery::raycast`].
    pub fn raycast_counted(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<(Option<SurfaceRayHit>, SurfaceQueryWork), SurfaceQueryError> {
        if !t_max.is_finite() || t_max < 0.0 {
            return Err(SurfaceQueryError::InvalidRange);
        }
        let mut work = SurfaceQueryWork::default();
        let candidate = match &self.acceleration {
            Some(acceleration) => self.raycast_accelerated(acceleration, ray, t_max, &mut work),
            None => self.linear_candidate(ray, t_max, &mut work),
        };
        match candidate {
            Some(candidate) => {
                let hit = self.hit_from_candidate(candidate, ray)?;
                Ok((Some(hit), work))
            }
            None => Ok((None, work)),
        }
    }

    /// The unaccelerated reference raycast.
    ///
    /// It is the oracle the accelerated path is tested against and the "no
    /// acceleration" arm of the operation-count comparison. It walks every
    /// triangle in index order with the same arithmetic and the same ordering
    /// rule, so it must return the same bits as [`SurfaceQuery::raycast`].
    ///
    /// # Errors
    ///
    /// The same failures as [`SurfaceQuery::raycast`].
    pub fn raycast_linear(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<Option<SurfaceRayHit>, SurfaceQueryError> {
        self.raycast_linear_counted(ray, t_max).map(|(hit, _)| hit)
    }

    /// [`SurfaceQuery::raycast_linear`] plus the work it spent.
    ///
    /// # Errors
    ///
    /// The same failures as [`SurfaceQuery::raycast`].
    pub fn raycast_linear_counted(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<(Option<SurfaceRayHit>, SurfaceQueryWork), SurfaceQueryError> {
        if !t_max.is_finite() || t_max < 0.0 {
            return Err(SurfaceQueryError::InvalidRange);
        }
        let mut work = SurfaceQueryWork::default();
        let candidate = self.linear_candidate(ray, t_max, &mut work);
        match candidate {
            Some(candidate) => {
                let hit = self.hit_from_candidate(candidate, ray)?;
                Ok((Some(hit), work))
            }
            None => Ok((None, work)),
        }
    }

    /// Measures the surface height above one local XZ position.
    ///
    /// A heightfield answers from its lattice in O(1): the cell is located by
    /// integer index arithmetic, the a-c-b / b-c-d triangle is selected, and the
    /// corner heights are interpolated. The triangle table is never consulted -
    /// [`SurfaceQueryWork::triangles_tested`] stays zero.
    ///
    /// A dual-contoured surface answers with a downward ray from above the
    /// surface bounds and reports the topmost hit, because such a surface may be
    /// multi-valued in `Y`.
    ///
    /// # Errors
    ///
    /// [`SurfaceQueryError::NonFiniteCoordinate`],
    /// [`SurfaceQueryError::OutsideLattice`] for a heightfield position outside
    /// the lattice span, [`SurfaceQueryError::OutsideSurface`] when no
    /// dual-contoured triangle lies above the position, and
    /// [`SurfaceQueryError::DegenerateNormal`].
    pub fn height_at(&self, xz: [f64; 2]) -> Result<SurfaceHeightSample, SurfaceQueryError> {
        self.height_at_counted(xz).map(|(sample, _)| sample)
    }

    /// [`SurfaceQuery::height_at`] plus the work it spent.
    ///
    /// # Errors
    ///
    /// The same failures as [`SurfaceQuery::height_at`].
    pub fn height_at_counted(
        &self,
        xz: [f64; 2],
    ) -> Result<(SurfaceHeightSample, SurfaceQueryWork), SurfaceQueryError> {
        if !xz.iter().all(|value| value.is_finite()) {
            return Err(SurfaceQueryError::NonFiniteCoordinate);
        }
        match self.lattice {
            Some(lattice) => self.height_from_lattice(lattice, xz),
            None => self.height_from_ray(xz),
        }
    }

    /// Returns the nearest point of the surface.
    ///
    /// # Errors
    ///
    /// [`SurfaceQueryError::NonFiniteCoordinate`] and
    /// [`SurfaceQueryError::DegenerateNormal`].
    pub fn closest_point(&self, point: [f64; 3]) -> Result<SurfaceClosestPoint, SurfaceQueryError> {
        self.closest_point_counted(point).map(|(hit, _)| hit)
    }

    /// [`SurfaceQuery::closest_point`] plus the work it spent.
    ///
    /// # Errors
    ///
    /// The same failures as [`SurfaceQuery::closest_point`].
    pub fn closest_point_counted(
        &self,
        point: [f64; 3],
    ) -> Result<(SurfaceClosestPoint, SurfaceQueryWork), SurfaceQueryError> {
        if !point.iter().all(|value| value.is_finite()) {
            return Err(SurfaceQueryError::NonFiniteCoordinate);
        }
        let mut work = SurfaceQueryWork::default();
        let acceleration = self
            .acceleration
            .as_ref()
            .ok_or(SurfaceQueryError::EmptyGeometry)?;
        let candidate = self.closest_candidate(acceleration, point, &mut work);
        match candidate {
            Some(candidate) => {
                let hit = self.closest_from_candidate(candidate, point)?;
                Ok((hit, work))
            }
            None => Err(SurfaceQueryError::EmptyGeometry),
        }
    }

    /// The unaccelerated reference for [`SurfaceQuery::closest_point`].
    ///
    /// # Errors
    ///
    /// The same failures as [`SurfaceQuery::closest_point`].
    pub fn closest_point_linear(
        &self,
        point: [f64; 3],
    ) -> Result<SurfaceClosestPoint, SurfaceQueryError> {
        if !point.iter().all(|value| value.is_finite()) {
            return Err(SurfaceQueryError::NonFiniteCoordinate);
        }
        let mut work = SurfaceQueryWork::default();
        let candidate = self.linear_closest_candidate(point, &mut work);
        match candidate {
            Some(candidate) => self.closest_from_candidate(candidate, point),
            None => Err(SurfaceQueryError::EmptyGeometry),
        }
    }

    /// The unaccelerated reference for [`SurfaceQuery::closest_point`], counted.
    ///
    /// # Errors
    ///
    /// The same failures as [`SurfaceQuery::closest_point`].
    pub fn closest_point_linear_counted(
        &self,
        point: [f64; 3],
    ) -> Result<(SurfaceClosestPoint, SurfaceQueryWork), SurfaceQueryError> {
        if !point.iter().all(|value| value.is_finite()) {
            return Err(SurfaceQueryError::NonFiniteCoordinate);
        }
        let mut work = SurfaceQueryWork::default();
        let candidate = self.linear_closest_candidate(point, &mut work);
        match candidate {
            Some(candidate) => {
                let hit = self.closest_from_candidate(candidate, point)?;
                Ok((hit, work))
            }
            None => Err(SurfaceQueryError::EmptyGeometry),
        }
    }

    /// Walks the grid with a 3D DDA and stops once the next cell cannot beat the
    /// best hit.
    fn raycast_accelerated(
        &self,
        acceleration: &Acceleration,
        ray: &SurfaceRay,
        t_max: f64,
        work: &mut SurfaceQueryWork,
    ) -> Option<Candidate> {
        let (t_enter, t_exit) = ray_box(ray, &self.bounds)?;
        let mut best: Option<Candidate> = None;
        if t_enter > t_max {
            return None;
        }
        let start = ray.at(t_enter);
        let mut cell = [
            acceleration.cell_index(0, start[0]),
            acceleration.cell_index(1, start[1]),
            acceleration.cell_index(2, start[2]),
        ];
        let mut step = [0_i32; 3];
        let mut t_next = [f64::INFINITY; 3];
        // Bounds of the entry cell along each axis, and the parameter at which
        // the ray crosses the far side of it.
        for axis in 0..3 {
            let component = ray.direction[axis];
            if component > 0.0 {
                step[axis] = 1;
                let boundary =
                    acceleration.origin[axis] + (cell[axis] as f64 + 1.0) * acceleration.cell[axis];
                t_next[axis] = t_enter + (boundary - start[axis]) / component;
            } else if component < 0.0 {
                step[axis] = -1;
                let boundary =
                    acceleration.origin[axis] + cell[axis] as f64 * acceleration.cell[axis];
                t_next[axis] = t_enter + (boundary - start[axis]) / component;
            }
        }
        // A hit sitting exactly on the box boundary must survive the clip, so
        // the exit parameter carries one bucket plus a few ulps of slack.
        let slack = self.t_bucket + f64::from(RAY_EDGE_SLACK_ULPS) * f64::EPSILON * t_exit.abs();
        let limit = t_max.min(t_exit + slack);
        loop {
            work.cells_visited = work.cells_visited.saturating_add(1);
            self.test_cell(acceleration, cell, ray, limit, &mut best, work);
            let (axis, next) = smallest(t_next);
            // Any hit still unvisited lies at or beyond `next`, so it can only
            // win through a lower ordering key. A key comparison can only go the
            // other way inside one `t` bucket, so the walk continues until the
            // whole bucket of the current best has been swept.
            let reach = match best {
                None => limit,
                Some(candidate) => (candidate.t + self.t_bucket).min(limit),
            };
            if next > reach || next.is_nan() {
                return best;
            }
            let mut advanced = cell;
            let stepped = cell[axis] as i64 + i64::from(step[axis]);
            if stepped < 0 || stepped >= i64::from(acceleration.dims[axis]) {
                return best;
            }
            advanced[axis] = stepped as u32;
            cell = advanced;
            t_next[axis] += acceleration.cell[axis] / ray.direction[axis].abs();
        }
    }

    /// Linear (unaccelerated) raycast over every triangle.
    fn linear_candidate(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
        work: &mut SurfaceQueryWork,
    ) -> Option<Candidate> {
        let mut best: Option<Candidate> = None;
        for triangle in 0..self.triangle_count() {
            self.test_triangle(triangle as u32, ray, t_max, &mut best, work);
        }
        best
    }

    /// Tests every triangle of one grid cell.
    fn test_cell(
        &self,
        acceleration: &Acceleration,
        cell: [u32; 3],
        ray: &SurfaceRay,
        t_max: f64,
        best: &mut Option<Candidate>,
        work: &mut SurfaceQueryWork,
    ) {
        let linear = acceleration.linear_index(cell);
        let (start, end) = acceleration.span(linear);
        for &triangle in acceleration.items.get(start..end).unwrap_or(&[]) {
            self.test_triangle(triangle, ray, t_max, best, work);
        }
    }

    /// Tests one triangle and keeps the better hit.
    fn test_triangle(
        &self,
        triangle: u32,
        ray: &SurfaceRay,
        t_max: f64,
        best: &mut Option<Candidate>,
        work: &mut SurfaceQueryWork,
    ) {
        work.triangles_tested = work.triangles_tested.saturating_add(1);
        let Some([a, b, c]) = self.triangle_vertices(triangle) else {
            return;
        };
        if let Some((t, barycentric)) = intersect_triangle(ray, a, b, c, t_max) {
            let key = bucket_key(t, self.t_bucket);
            let better = match best {
                None => true,
                Some(current) => (key, triangle) < (current.key, current.triangle),
            };
            if better {
                *best = Some(Candidate {
                    key,
                    t,
                    triangle,
                    barycentric,
                });
            }
        }
    }

    /// Reads the three vertices of one triangle.
    fn triangle_vertices(&self, triangle: u32) -> Option<[[f64; 3]; 3]> {
        let base = (triangle as usize).checked_mul(3)?;
        let indices = self.surface.indices();
        let a = *indices.get(base)?;
        let b = *indices.get(base.checked_add(1)?)?;
        let c = *indices.get(base.checked_add(2)?)?;
        let positions = self.surface.positions();
        Some([
            vertex(positions, a).ok()?,
            vertex(positions, b).ok()?,
            vertex(positions, c).ok()?,
        ])
    }

    /// Turns a ray candidate into a public hit, deriving position and normals.
    fn hit_from_candidate(
        &self,
        candidate: Candidate,
        ray: &SurfaceRay,
    ) -> Result<SurfaceRayHit, SurfaceQueryError> {
        let [a, b, c] = self
            .triangle_vertices(candidate.triangle)
            .ok_or(SurfaceQueryError::IndexOutOfRange)?;
        let geometric = cross(sub(b, a), sub(c, a));
        let geometric_normal = normalize(geometric).ok_or(SurfaceQueryError::DegenerateTriangle)?;
        let normals = self.surface.normals();
        let index_base = (candidate.triangle as usize) * 3;
        let indices = self.surface.indices();
        let corner = |offset: usize| -> Result<[f32; 3], SurfaceQueryError> {
            let index = *indices
                .get(
                    index_base
                        .checked_add(offset)
                        .ok_or(SurfaceQueryError::SizeOverflow)?,
                )
                .ok_or(SurfaceQueryError::IndexOutOfRange)?;
            normals
                .get(index as usize)
                .copied()
                .ok_or(SurfaceQueryError::IndexOutOfRange)
        };
        let na = corner(0)?;
        let nb = corner(1)?;
        let nc = corner(2)?;
        let interpolated = weighted_normal(
            [na.map(f64::from), nb.map(f64::from), nc.map(f64::from)],
            candidate.barycentric,
        )?;
        Ok(SurfaceRayHit {
            triangle: candidate.triangle,
            t: candidate.t,
            barycentric: candidate.barycentric,
            position: ray.at(candidate.t),
            normal: interpolated,
            geometric_normal,
            tile: self.surface.tile(),
            representation: self.surface.representation(),
        })
    }

    /// The O(1) heightfield path: locate the cell, pick the triangle, interpolate.
    fn height_from_lattice(
        &self,
        lattice: HeightfieldLattice,
        xz: [f64; 2],
    ) -> Result<(SurfaceHeightSample, SurfaceQueryWork), SurfaceQueryError> {
        let segments = lattice.segments;
        let u = (xz[0] - lattice.origin[0]) / lattice.spacing[0];
        let v = (xz[1] - lattice.origin[1]) / lattice.spacing[1];
        let span = f64::from(segments);
        if !(u >= 0.0 && u <= span && v >= 0.0 && v <= span) {
            return Err(SurfaceQueryError::OutsideLattice);
        }
        // The far edge is a legal graph position; it belongs to the last cell
        // with a remainder of one, which the weights below absorb.
        let last = segments - 1;
        let i = clamp_cell(u, last);
        let j = clamp_cell(v, last);
        let fx = u - f64::from(i);
        let fz = v - f64::from(j);
        let side = lattice.side;
        let positions = self.surface.positions();
        let normals = self.surface.normals();
        let corner = |x: u32, z: u32| -> Result<([f64; 3], [f64; 3]), SurfaceQueryError> {
            let offset = z
                .checked_mul(side)
                .and_then(|offset| offset.checked_add(x))
                .ok_or(SurfaceQueryError::SizeOverflow)? as usize;
            let position = positions
                .get(offset)
                .ok_or(SurfaceQueryError::NotAUniformLattice)?;
            let normal = normals
                .get(offset)
                .ok_or(SurfaceQueryError::NotAUniformLattice)?;
            Ok((position.map(f64::from), normal.map(f64::from)))
        };
        let a = corner(i, j)?;
        let b = corner(i + 1, j)?;
        let c = corner(i, j + 1)?;
        let mut work = SurfaceQueryWork {
            cells_visited: 0,
            triangles_tested: 0,
            corner_reads: 3,
        };
        // The a-c-b / b-c-d split, with the diagonal tie owned by a-c-b, is the
        // rule `PlanarHeightfieldSurface` already ships.
        let (height, weights, triangle, upper) = if fx + fz <= 1.0 {
            let wa = 1.0 - fx - fz;
            let height = a.0[1] * wa + b.0[1] * fx + c.0[1] * fz;
            (height, [wa, fx, fz], [a, b, c], false)
        } else {
            let d = corner(i + 1, j + 1)?;
            work.corner_reads = 4;
            let wb = 1.0 - fz;
            let wc = 1.0 - fx;
            let wd = fx + fz - 1.0;
            let height = b.0[1] * wb + c.0[1] * wc + d.0[1] * wd;
            (height, [wb, wc, wd], [b, c, d], true)
        };
        let geometric = cross(
            sub(triangle[1].0, triangle[0].0),
            sub(triangle[2].0, triangle[0].0),
        );
        let geometric_normal = normalize(geometric).ok_or(SurfaceQueryError::DegenerateTriangle)?;
        let normal = weighted_normal([triangle[0].1, triangle[1].1, triangle[2].1], weights)?;
        Ok((
            SurfaceHeightSample {
                height,
                normal,
                geometric_normal,
                position: [xz[0], height, xz[1]],
                source: SurfaceHeightSource::Lattice {
                    cell: [i, j],
                    upper,
                },
                tile: self.surface.tile(),
                representation: self.surface.representation(),
            },
            work,
        ))
    }

    /// The triangle-soup height path: cast down from above the surface bounds.
    fn height_from_ray(
        &self,
        xz: [f64; 2],
    ) -> Result<(SurfaceHeightSample, SurfaceQueryWork), SurfaceQueryError> {
        let extent = self.bounds.extent();
        let scale = 1.0_f64.max(extent[0]).max(extent[1]).max(extent[2]);
        let origin = [xz[0], self.bounds.max[1] + scale, xz[1]];
        let ray = SurfaceRay::from_f64(origin, [0.0, -1.0, 0.0])?;
        let t_max = extent[1] + 2.0 * scale;
        let (hit, work) = self.raycast_counted(&ray, t_max)?;
        let hit = hit.ok_or(SurfaceQueryError::OutsideSurface)?;
        let height = hit.position[1];
        Ok((
            SurfaceHeightSample {
                height,
                normal: hit.normal,
                geometric_normal: hit.geometric_normal,
                position: [xz[0], height, xz[1]],
                source: SurfaceHeightSource::Triangle {
                    triangle: hit.triangle,
                },
                tile: self.surface.tile(),
                representation: self.surface.representation(),
            },
            work,
        ))
    }

    /// Grid-driven closest-point search.
    ///
    /// The seed pass tests the cell holding the query point. If that cell holds
    /// a triangle, its distance is a valid radius: every point of the surface
    /// closer than that radius lies inside the query box of that radius, so one
    /// pass over the cells overlapping the box is exact. An empty seed cell has
    /// no radius to use and falls back to the full grid, which is still exact.
    fn closest_candidate(
        &self,
        acceleration: &Acceleration,
        point: [f64; 3],
        work: &mut SurfaceQueryWork,
    ) -> Option<Candidate> {
        let anchor = acceleration.anchor(point);
        let seed = [
            acceleration.cell_index(0, anchor[0]),
            acceleration.cell_index(1, anchor[1]),
            acceleration.cell_index(2, anchor[2]),
        ];
        let mut best: Option<Candidate> = None;
        self.test_cell_closest(acceleration, seed, point, &mut best, work);
        // The radius carries one bucket of slack so that a hit tied with the
        // seed's best - and therefore still able to win on triangle index - is
        // inside the scanned box instead of just outside it.
        let radius = best.map(|candidate| candidate.t + self.t_bucket);
        let mut low = [0_u32; 3];
        let mut high = [0_u32; 3];
        let mut wide = radius.is_none();
        if let Some(radius) = radius {
            low = [
                acceleration.cell_index(0, point[0] - radius),
                acceleration.cell_index(1, point[1] - radius),
                acceleration.cell_index(2, point[2] - radius),
            ];
            high = [
                acceleration.cell_index(0, point[0] + radius),
                acceleration.cell_index(1, point[1] + radius),
                acceleration.cell_index(2, point[2] + radius),
            ];
            // A box that covers half the grid is not worth walking cell by
            // cell: the flat scan touches every triangle exactly once, while a
            // cell walk pays for a triangle once per cell it overlaps. Both
            // paths return the same answer, because a triangle outside the box
            // cannot be closer than the seed's best.
            let volume = (high[0] - low[0] + 1) as usize
                * (high[1] - low[1] + 1) as usize
                * (high[2] - low[2] + 1) as usize;
            wide = volume * 2 >= acceleration.cells();
        }
        if wide {
            for linear in acceleration.full_range() {
                let cell = acceleration.cell_of(linear);
                self.test_cell_closest(acceleration, cell, point, &mut best, work);
            }
        } else {
            // The box is walked exactly, not as a linear index span: a span
            // would also touch the cells interleaved between the box corners.
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for x in low[0]..=high[0] {
                        self.test_cell_closest(acceleration, [x, y, z], point, &mut best, work);
                    }
                }
            }
        }
        best
    }

    /// Linear closest-point search over every triangle.
    fn linear_closest_candidate(
        &self,
        point: [f64; 3],
        work: &mut SurfaceQueryWork,
    ) -> Option<Candidate> {
        let mut best: Option<Candidate> = None;
        for triangle in 0..self.triangle_count() {
            work.triangles_tested = work.triangles_tested.saturating_add(1);
            let Some([a, b, c]) = self.triangle_vertices(triangle as u32) else {
                continue;
            };
            let (closest, barycentric) = closest_on_triangle(point, a, b, c);
            let distance = length(sub(closest, point));
            let key = bucket_key(distance, self.t_bucket);
            let better = match best {
                None => true,
                Some(current) => (key, triangle as u32) < (current.key, current.triangle),
            };
            if better {
                best = Some(Candidate {
                    key,
                    t: distance,
                    triangle: triangle as u32,
                    barycentric,
                });
            }
        }
        best
    }

    /// Tests one cell for the closest-point search.
    fn test_cell_closest(
        &self,
        acceleration: &Acceleration,
        cell: [u32; 3],
        point: [f64; 3],
        best: &mut Option<Candidate>,
        work: &mut SurfaceQueryWork,
    ) {
        work.cells_visited = work.cells_visited.saturating_add(1);
        let linear = acceleration.linear_index(cell);
        let (start, end) = acceleration.span(linear);
        for &triangle in acceleration.items.get(start..end).unwrap_or(&[]) {
            work.triangles_tested = work.triangles_tested.saturating_add(1);
            let Some([a, b, c]) = self.triangle_vertices(triangle) else {
                continue;
            };
            let (closest, barycentric) = closest_on_triangle(point, a, b, c);
            let distance = length(sub(closest, point));
            // A candidate that cannot beat the current best is dropped before it
            // can change the ordering key.
            if best.is_some_and(|current| distance > current.t + self.t_bucket) {
                continue;
            }
            let key = bucket_key(distance, self.t_bucket);
            let better = match best {
                None => true,
                Some(current) => (key, triangle) < (current.key, current.triangle),
            };
            if better {
                *best = Some(Candidate {
                    key,
                    t: distance,
                    triangle,
                    barycentric,
                });
            }
        }
    }

    /// Turns a closest-point candidate into a public hit.
    fn closest_from_candidate(
        &self,
        candidate: Candidate,
        query: [f64; 3],
    ) -> Result<SurfaceClosestPoint, SurfaceQueryError> {
        let [a, b, c] = self
            .triangle_vertices(candidate.triangle)
            .ok_or(SurfaceQueryError::IndexOutOfRange)?;
        let geometric_normal =
            normalize(cross(sub(b, a), sub(c, a))).ok_or(SurfaceQueryError::DegenerateTriangle)?;
        let normals = self.surface.normals();
        let index_base = (candidate.triangle as usize) * 3;
        let indices = self.surface.indices();
        let corner = |offset: usize| -> Result<[f32; 3], SurfaceQueryError> {
            let index = *indices
                .get(
                    index_base
                        .checked_add(offset)
                        .ok_or(SurfaceQueryError::SizeOverflow)?,
                )
                .ok_or(SurfaceQueryError::IndexOutOfRange)?;
            normals
                .get(index as usize)
                .copied()
                .ok_or(SurfaceQueryError::IndexOutOfRange)
        };
        let na = corner(0)?;
        let nb = corner(1)?;
        let nc = corner(2)?;
        let normal = weighted_normal(
            [na.map(f64::from), nb.map(f64::from), nc.map(f64::from)],
            candidate.barycentric,
        )?;
        let point = [
            a[0] * candidate.barycentric[0]
                + b[0] * candidate.barycentric[1]
                + c[0] * candidate.barycentric[2],
            a[1] * candidate.barycentric[0]
                + b[1] * candidate.barycentric[1]
                + c[1] * candidate.barycentric[2],
            a[2] * candidate.barycentric[0]
                + b[2] * candidate.barycentric[1]
                + c[2] * candidate.barycentric[2],
        ];
        Ok(SurfaceClosestPoint {
            triangle: candidate.triangle,
            barycentric: candidate.barycentric,
            point,
            distance: length(sub(point, query)),
            normal,
            geometric_normal,
            tile: self.surface.tile(),
            representation: self.surface.representation(),
        })
    }
}

impl HeightfieldLattice {
    /// Derives the lattice from the surface's own corners and verifies it.
    fn derive(surface: &RegionSurface) -> Result<Self, SurfaceQueryError> {
        let lod = surface.lod();
        if lod > 30 {
            return Err(SurfaceQueryError::SizeOverflow);
        }
        let segments = 1_u32 << lod;
        if segments == 0 {
            return Err(SurfaceQueryError::NotAUniformLattice);
        }
        let side = segments
            .checked_add(1)
            .ok_or(SurfaceQueryError::SizeOverflow)?;
        let samples = u64::from(side) * u64::from(side);
        if samples != surface.positions().len() as u64 {
            return Err(SurfaceQueryError::NotAUniformLattice);
        }
        let positions = surface.positions();
        let first = positions
            .first()
            .ok_or(SurfaceQueryError::EmptyGeometry)?
            .map(f64::from);
        let next_x = positions
            .get(1)
            .ok_or(SurfaceQueryError::EmptyGeometry)?
            .map(f64::from);
        let next_z = positions
            .get(side as usize)
            .ok_or(SurfaceQueryError::EmptyGeometry)?
            .map(f64::from);
        let origin = [first[0], first[2]];
        let spacing = [next_x[0] - origin[0], next_z[2] - origin[1]];
        if !(spacing[0] > 0.0 && spacing[1] > 0.0) {
            return Err(SurfaceQueryError::NotAUniformLattice);
        }
        for z in 0..side {
            for x in 0..side {
                let offset = (z as usize) * (side as usize) + (x as usize);
                let position = positions
                    .get(offset)
                    .ok_or(SurfaceQueryError::NotAUniformLattice)?
                    .map(f64::from);
                let expected_x = origin[0] + f64::from(x) * spacing[0];
                let expected_z = origin[1] + f64::from(z) * spacing[1];
                if !agrees(position[0], expected_x) || !agrees(position[2], expected_z) {
                    return Err(SurfaceQueryError::NotAUniformLattice);
                }
            }
        }
        Ok(Self {
            segments,
            side,
            origin,
            spacing,
        })
    }
}

/// A candidate hit under the shared ordering key.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    key: i64,
    t: f64,
    triangle: u32,
    barycentric: [f64; 3],
}

/// A uniform grid over the surface's bounding box.
#[derive(Clone, Debug)]
struct Acceleration {
    origin: [f64; 3],
    cell: [f64; 3],
    dims: [u32; 3],
    start: Vec<u32>,
    items: Vec<u32>,
    pairs: usize,
}

impl Acceleration {
    /// Buckets every triangle into every cell its bounding box overlaps.
    fn build(
        triangle_bounds: &[Aabb],
        bounds: Aabb,
        dims: [u32; 3],
        limits: SurfaceQueryLimits,
        bytes: &mut usize,
    ) -> Result<Self, SurfaceQueryError> {
        let extent = bounds.extent();
        // A flat box needs one layer, not a stack of empty ones: the extra
        // layers would only cost traversal steps.
        let dims = [
            if extent[0] > 0.0 { dims[0].max(1) } else { 1 },
            if extent[1] > 0.0 { dims[1].max(1) } else { 1 },
            if extent[2] > 0.0 { dims[2].max(1) } else { 1 },
        ];
        let cells = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|cells| cells.checked_mul(dims[2] as usize))
            .ok_or(SurfaceQueryError::SizeOverflow)?;
        if cells > limits.max_cells {
            return Err(SurfaceQueryError::CellLimit);
        }
        let mut cell = [1.0_f64; 3];
        for axis in 0..3 {
            if extent[axis] > 0.0 {
                cell[axis] = extent[axis] / f64::from(dims[axis]);
            }
        }
        let grid = Self {
            origin: bounds.min,
            cell,
            dims,
            start: Vec::new(),
            items: Vec::new(),
            pairs: 0,
        };

        // First pass: count incidences so the second pass can fill a flat array
        // without reallocating, and so an over-budget grid is refused before it
        // is allocated.
        let mut start = Vec::new();
        start
            .try_reserve(cells + 1)
            .map_err(|_| SurfaceQueryError::AllocationFailed)?;
        start.resize(cells + 1, 0_u32);
        let mut pairs: usize = 0;
        for triangle in triangle_bounds {
            let range = grid.cell_range(triangle);
            let count = (range[0].1 - range[0].0 + 1) as usize
                * (range[1].1 - range[1].0 + 1) as usize
                * (range[2].1 - range[2].0 + 1) as usize;
            pairs = pairs
                .checked_add(count)
                .ok_or(SurfaceQueryError::SizeOverflow)?;
            for z in range[2].0..=range[2].1 {
                for y in range[1].0..=range[1].1 {
                    for x in range[0].0..=range[0].1 {
                        let linear = ((z as usize) * (dims[1] as usize) + (y as usize))
                            * (dims[0] as usize)
                            + (x as usize);
                        let slot = start
                            .get_mut(linear + 1)
                            .ok_or(SurfaceQueryError::SizeOverflow)?;
                        *slot = slot.saturating_add(1);
                    }
                }
            }
        }
        if pairs > limits.max_cell_pairs {
            return Err(SurfaceQueryError::CellPairLimit);
        }
        for index in 1..start.len() {
            let previous = *start
                .get(index - 1)
                .ok_or(SurfaceQueryError::SizeOverflow)?;
            let slot = start
                .get_mut(index)
                .ok_or(SurfaceQueryError::SizeOverflow)?;
            *slot = slot
                .checked_add(previous)
                .ok_or(SurfaceQueryError::SizeOverflow)?;
        }
        let bytes_before = *bytes;
        let extra = start
            .len()
            .checked_mul(core::mem::size_of::<u32>())
            .and_then(|start_bytes| {
                pairs
                    .checked_mul(core::mem::size_of::<u32>())
                    .and_then(|item_bytes| start_bytes.checked_add(item_bytes))
            })
            .ok_or(SurfaceQueryError::SizeOverflow)?;
        *bytes = bytes_before
            .checked_add(extra)
            .ok_or(SurfaceQueryError::SizeOverflow)?;
        if *bytes > limits.max_bytes {
            return Err(SurfaceQueryError::ByteLimit);
        }
        let mut items: Vec<u32> = Vec::new();
        items
            .try_reserve(pairs)
            .map_err(|_| SurfaceQueryError::AllocationFailed)?;
        // `start` currently holds the exclusive prefix ends; walking it backwards
        // turns it into the cursor array the fill needs.
        let mut cursor: Vec<u32> = Vec::new();
        cursor
            .try_reserve(cells)
            .map_err(|_| SurfaceQueryError::AllocationFailed)?;
        for index in 0..cells {
            cursor.push(*start.get(index).ok_or(SurfaceQueryError::SizeOverflow)?);
        }
        items.resize(pairs, 0_u32);
        for (triangle, triangle_bounds) in triangle_bounds.iter().enumerate() {
            let range = grid.cell_range(triangle_bounds);
            for z in range[2].0..=range[2].1 {
                for y in range[1].0..=range[1].1 {
                    for x in range[0].0..=range[0].1 {
                        let linear = ((z as usize) * (dims[1] as usize) + (y as usize))
                            * (dims[0] as usize)
                            + (x as usize);
                        let slot = cursor
                            .get_mut(linear)
                            .ok_or(SurfaceQueryError::SizeOverflow)?;
                        let target = *slot as usize;
                        let entry = items
                            .get_mut(target)
                            .ok_or(SurfaceQueryError::SizeOverflow)?;
                        *entry = triangle as u32;
                        *slot = slot.saturating_add(1);
                    }
                }
            }
        }
        Ok(Self {
            origin: grid.origin,
            cell: grid.cell,
            dims,
            start,
            items,
            pairs,
        })
    }

    /// Grid cells.
    fn cells(&self) -> usize {
        self.start.len().saturating_sub(1)
    }

    /// Inclusive cell range covered by one triangle's bounding box.
    fn cell_range(&self, bounds: &Aabb) -> [(u32, u32); 3] {
        let mut range = [(0_u32, 0_u32); 3];
        for (axis, slot) in range.iter_mut().enumerate() {
            *slot = (
                self.cell_index(axis, bounds.min[axis]),
                self.cell_index(axis, bounds.max[axis]),
            );
        }
        range
    }

    /// The query point pulled into the grid box.
    ///
    /// Seeding the closest-point search from an unclamped point would pick a
    /// cell on the near wall of a box that the point sits outside of, which for
    /// a flat box lands on an empty layer.
    fn anchor(&self, point: [f64; 3]) -> [f64; 3] {
        let mut anchor = point;
        for (axis, value) in anchor.iter_mut().enumerate() {
            let low = self.origin[axis];
            let high = low + self.cell[axis] * f64::from(self.dims[axis]);
            if *value < low {
                *value = low;
            }
            if *value > high {
                *value = high;
            }
        }
        anchor
    }

    /// Cell along one axis, clamped to the grid.
    fn cell_index(&self, axis: usize, value: f64) -> u32 {
        let dims = self.dims[axis];
        if dims <= 1 {
            return 0;
        }
        let last = f64::from(dims - 1);
        let local = (value - self.origin[axis]) / self.cell[axis];
        if local.is_nan() || local <= 0.0 {
            return 0;
        }
        if local >= last {
            return dims - 1;
        }
        libm::floor(local) as u32
    }

    /// Flat index of one cell.
    fn linear_index(&self, cell: [u32; 3]) -> usize {
        ((cell[2] as usize) * (self.dims[1] as usize) + (cell[1] as usize))
            * (self.dims[0] as usize)
            + (cell[0] as usize)
    }

    /// Cell of one flat index.
    fn cell_of(&self, linear: usize) -> [u32; 3] {
        let x = linear % self.dims[0] as usize;
        let rest = linear / self.dims[0] as usize;
        let y = rest % self.dims[1] as usize;
        let z = rest / self.dims[1] as usize;
        [x as u32, y as u32, z as u32]
    }

    /// Half-open span of one cell's triangle list.
    fn span(&self, linear: usize) -> (usize, usize) {
        let start = self.start.get(linear).copied().unwrap_or(0) as usize;
        let end = self.start.get(linear + 1).copied().unwrap_or(0) as usize;
        (start.min(self.items.len()), end.min(self.items.len()))
    }

    /// Every flat cell index, in ascending order.
    fn full_range(&self) -> core::ops::Range<usize> {
        0..self.cells()
    }
}

/// An axis-aligned box, used for the surface bounds and per-triangle bounds.
#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: [f64; 3],
    max: [f64; 3],
}

impl Aabb {
    /// Bounds of a triangle's three vertices.
    fn around(points: &[[f64; 3]; 3]) -> Self {
        let mut min = points[0];
        let mut max = points[0];
        for point in points {
            for axis in 0..3 {
                if point[axis] < min[axis] {
                    min[axis] = point[axis];
                }
                if point[axis] > max[axis] {
                    max[axis] = point[axis];
                }
            }
        }
        Self { min, max }
    }

    /// Extent along each axis.
    fn extent(&self) -> [f64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// `true` when every component is finite.
    fn is_finite(&self) -> bool {
        self.min
            .iter()
            .chain(self.max.iter())
            .all(|value| value.is_finite())
    }
}

/// Inclusive bounds of every position in the stream.
fn surface_bounds(positions: &[[f32; 3]]) -> Aabb {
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
    Aabb { min, max }
}

/// The three indices of one triangle.
fn triangle_vertices(indices: &[u32], triangle: usize) -> Result<[u32; 3], SurfaceQueryError> {
    let base = triangle
        .checked_mul(3)
        .ok_or(SurfaceQueryError::SizeOverflow)?;
    let a = *indices
        .get(base)
        .ok_or(SurfaceQueryError::IndexOutOfRange)?;
    let b = *indices
        .get(base + 1)
        .ok_or(SurfaceQueryError::IndexOutOfRange)?;
    let c = *indices
        .get(base + 2)
        .ok_or(SurfaceQueryError::IndexOutOfRange)?;
    Ok([a, b, c])
}

/// One widened position.
fn vertex(positions: &[[f32; 3]], index: u32) -> Result<[f64; 3], SurfaceQueryError> {
    positions
        .get(index as usize)
        .map(|position| position.map(f64::from))
        .ok_or(SurfaceQueryError::IndexOutOfRange)
}

/// Grid resolution whose cube covers `triangles`, clamped to `1..=64`.
fn cube_resolution(triangles: usize) -> u32 {
    let mut resolution = 1_u32;
    while resolution < 64
        && (resolution as usize) * (resolution as usize) * (resolution as usize) < triangles
    {
        resolution += 1;
    }
    resolution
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

/// `true` when an `f32`-encoded coordinate agrees with its lattice prediction.
fn agrees(value: f64, expected: f64) -> bool {
    let tolerance = LATTICE_UNIFORMITY_RELATIVE * 1.0_f64.max(value.abs()).max(expected.abs());
    (value - expected).abs() <= tolerance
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

/// The axis with the smallest parameter, and that parameter.
fn smallest(values: [f64; 3]) -> (usize, f64) {
    let mut axis = 0;
    let mut value = values[0];
    for (candidate, &current) in values.iter().enumerate().skip(1) {
        if current < value {
            axis = candidate;
            value = current;
        }
    }
    (axis, value)
}

/// Entry and exit parameters of a ray against a box.
fn ray_box(ray: &SurfaceRay, bounds: &Aabb) -> Option<(f64, f64)> {
    let mut t_enter = 0.0_f64;
    let mut t_exit = f64::INFINITY;
    for axis in 0..3 {
        let direction = ray.direction[axis];
        let origin = ray.origin[axis];
        if direction == 0.0 {
            if origin < bounds.min[axis] || origin > bounds.max[axis] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / direction;
        let mut near = (bounds.min[axis] - origin) * inv;
        let mut far = (bounds.max[axis] - origin) * inv;
        if near > far {
            core::mem::swap(&mut near, &mut far);
        }
        if near > t_enter {
            t_enter = near;
        }
        if far < t_exit {
            t_exit = far;
        }
        if t_enter > t_exit {
            return None;
        }
    }
    Some((t_enter, t_exit))
}

/// Watertight ray/triangle intersection in the ray's dominant-axis plane.
///
/// The triangle is sheared so the ray becomes the `+Z` axis through the origin;
/// the three 2D edge functions are then the ray's barycentric numerators, each
/// admitted down to `-slack` where `slack` is that edge function's own rounding
/// error. Because two triangles sharing an edge evaluate the *same* products in
/// the opposite order, their shared edge function is an exact negation, so an
/// exact edge hit is accepted by both instead of being lost to the last bit.
/// Returns `(t, barycentric)` ordered as the three vertices.
fn intersect_triangle(
    ray: &SurfaceRay,
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    t_max: f64,
) -> Option<(f64, [f64; 3])> {
    let direction = ray.direction;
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
        let relative = sub(point, ray.origin);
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
    // A hit is on the same side of all three edges, within the rounding of each.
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

/// Rounding allowance of `left - right`, from the two rounded products.
fn slack(left: f64, right: f64) -> f64 {
    f64::from(RAY_EDGE_SLACK_ULPS) * f64::EPSILON * (left.abs() + right.abs())
}

/// Closest point on a triangle, with its barycentric weights.
///
/// The six Voronoi regions are the textbook classification; the plane region
/// weights are the area coordinates of the projection. Ties prefer the lower
/// vertex index because the region tests are evaluated in that order.
fn closest_on_triangle(
    point: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(point, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(point, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add(a, mul(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = sub(point, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add(a, mul(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add(b, mul(sub(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denominator = va + vb + vc;
    if denominator == 0.0 {
        // The triangle is degenerate; the build refuses those, so this is only a
        // numerical last resort: fall back to the first vertex.
        return (a, [1.0, 0.0, 0.0]);
    }
    let v = vb / denominator;
    let w = vc / denominator;
    (add(a, add(mul(ab, v), mul(ac, w))), [1.0 - v - w, v, w])
}

/// Interpolates three vertex normals and normalises the result.
fn weighted_normal(
    normals: [[f64; 3]; 3],
    weights: [f64; 3],
) -> Result<[f64; 3], SurfaceQueryError> {
    let blended = add(
        add(mul(normals[0], weights[0]), mul(normals[1], weights[1])),
        mul(normals[2], weights[2]),
    );
    normalize(blended).ok_or(SurfaceQueryError::DegenerateNormal)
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
