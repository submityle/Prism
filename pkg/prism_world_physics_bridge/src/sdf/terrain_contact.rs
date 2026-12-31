//! Terrain triangle contacts for the persistent SDF contact cache.
//!
//! [`SdfTerrainContactBatch`] turns a borrowed terrain triangle set into
//! [`ContactManifold`]s that
//! [`SdfContactCache::generate_terrain`](crate::SdfContactCache::generate_terrain)
//! folds into the persistent cache next to the SDF field, box, and body-pair
//! channels.
//!
//! # Input contract
//!
//! The batch consumes [`SdfTerrainTriangles`]: a borrowed view of a triangle
//! soup (`positions`, optional `normals`, `indices`) plus an optional
//! per-triangle material slice. The layout is exactly what a collision export
//! publishes as `positions()`, `normals()`, and `indices()`, so a caller adapts
//! such an export with zero copies, and this crate never has to own or depend
//! on the terrain crate's types.
//!
//! `normals` is optional: when it is empty the geometric normal of every
//! triangle (right-handed cross product of its corners) is used, which is the
//! same convention a smooth terrain export follows. When it is present it wins,
//! because the exporter is the only party that knows which side of a shell is
//! solid.
//!
//! # Key space
//!
//! Every staged contact lands in [`SdfContactKey`](crate::SdfContactKey) with
//! `sphere = SDF_TERRAIN_ORDINAL_BASE + rank` and `feature = point index
//! inside the manifold`, where `rank` is the position of the triangle in the
//! canonical geometry order the batch derives at build time (see
//! [`SdfTerrainContactBatch::new`]). Deriving the ordinal from geometry rather
//! than from the caller's triangle order makes two facts true at once: a
//! permuted triangle table produces the same keys, so a terrain edit that only
//! reorders triangles keeps warm-starting, and two runs over the same geometry
//! staged in different orders remain bit-identical. The field, box, and pair
//! channels all use `0..2^20`
//! for their ordinal slot, since those ordinals are per-call counts bounded by
//! the per-tick contact budget, so a terrain contact can never alias a field or
//! pair contact. That matters because terrain reuses the cache's warm-starting,
//! friction, sleeping, and budget machinery unchanged: an aliased key would
//! transplant an impulse from one channel into another.
//!
//! # Units
//!
//! Body state is read in metres and quantised to micrometres by the pair shape
//! constructors, then all narrow-phase arithmetic runs in `f64`. Contact points
//! are converted back to `f32` metres only at the manifold boundary.

use glam::Vec3;
use prism_physics_core::{
    BodyHandle, ContactManifold, ContactPoint, PhysicsWorld, MAX_MANIFOLD_POINTS,
};

use super::terrain_index::{SdfTerrainIndexStats, TerrainBrickIndex};
use super::SdfTerrainIndexLimits;
use super::{
    SdfContactMaterial, SdfFixedBasis, SdfPairBox, SdfPairCapsule, SdfPairContactError,
    SdfPairEndpoint, SdfPairShape, SdfPairSphere,
};

/// Base of the terrain contact ordinal space inside [`SdfContactKey`].
///
/// Field, box, and pair contacts occupy `0..SDF_TERRAIN_ORDINAL_BASE`; terrain
/// triangles own `SDF_TERRAIN_ORDINAL_BASE..SDF_TERRAIN_ORDINAL_LIMIT`. The two
/// ranges cannot alias, so one tick can mix all four channels.
///
/// [`SdfContactKey`]: crate::SdfContactKey
pub const SDF_TERRAIN_ORDINAL_BASE: u32 = 1 << 20;

/// Exclusive upper bound of the terrain ordinal space (2^30).
pub const SDF_TERRAIN_ORDINAL_LIMIT: u32 = 1 << 30;

/// Maximum number of triangles one batch may reference.
///
/// Chosen so `SDF_TERRAIN_ORDINAL_BASE + triangle` can never overflow `u32`.
pub const SDF_TERRAIN_MAX_TRIANGLES: usize =
    (SDF_TERRAIN_ORDINAL_LIMIT - SDF_TERRAIN_ORDINAL_BASE) as usize;

/// Work units charged for one conservative AABB rejection test.
pub const SDF_TERRAIN_WORK_PER_TRIANGLE: usize = 1;

/// Work units charged for one narrow-phase triangle query.
pub const SDF_TERRAIN_WORK_PER_QUERY: usize = 8;

/// Below this length a direction is treated as degenerate and the surface
/// normal is used instead.
const SDF_TERRAIN_TINY: f64 = 1.0e-12;

/// Two points closer than this (metres) that also agree on the normal are the
/// same contact seen from two adjacent triangles.
const SDF_TERRAIN_DEDUPE_DISTANCE_M: f64 = 5.0e-3;

/// Minimum dot product of two contact normals for them to be considered the
/// same surface patch while merging duplicates.
const SDF_TERRAIN_DEDUPE_NORMAL_DOT: f64 = 0.9;

/// Micrometre-to-metre conversion for the quantised shape parameters.
const SDF_TERRAIN_UM_TO_M: f64 = 1.0e-6;

/// One whole unit in the `Q16.16` fixed-point format the box path uses.
const SDF_TERRAIN_ONE_Q16: i32 = 1 << 16;

/// Millimetres per metre, for converting a box radius to micrometres.
const SDF_TERRAIN_MM_TO_M: f64 = 1.0e-3;

/// Borrowed view of a terrain triangle set.
///
/// The three slices are exactly the borrow shape a collision export already
/// exposes, so adapting one is a struct literal, never a copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfTerrainTriangles<'a> {
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    indices: &'a [[u32; 3]],
}

impl<'a> SdfTerrainTriangles<'a> {
    /// Wraps borrowed vertex and index streams.
    ///
    /// `normals` may be empty, in which case geometric normals are derived.
    ///
    /// # Errors
    ///
    /// Returns [`SdfTerrainContactError::NormalStreamLengthMismatch`] when a
    /// non-empty normal stream does not have one entry per vertex.
    pub fn new(
        positions: &'a [[f32; 3]],
        normals: &'a [[f32; 3]],
        indices: &'a [[u32; 3]],
    ) -> Result<Self, SdfTerrainContactError> {
        if !normals.is_empty() && normals.len() != positions.len() {
            return Err(SdfTerrainContactError::NormalStreamLengthMismatch {
                positions: positions.len(),
                normals: normals.len(),
            });
        }
        Ok(Self {
            positions,
            normals,
            indices,
        })
    }

    /// The vertex position stream.
    #[must_use]
    pub const fn positions(&self) -> &'a [[f32; 3]] {
        self.positions
    }

    /// The optional per-vertex normal stream.
    #[must_use]
    pub const fn normals(&self) -> &'a [[f32; 3]] {
        self.normals
    }

    /// The triangle index stream.
    #[must_use]
    pub const fn indices(&self) -> &'a [[u32; 3]] {
        self.indices
    }

    /// Number of triangles in the view.
    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.indices.len()
    }

    /// Number of vertices in the view.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// `true` when the view holds no triangles.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// One rigid body that the batch queries against the triangle set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdfTerrainBody {
    /// The body whose pose is read every time the batch runs.
    pub body: BodyHandle,
    /// Bounding shape of that body; spheres, boxes, and capsules are supported.
    pub shape: SdfPairShape,
}

impl SdfTerrainBody {
    /// Creates a body descriptor.
    #[must_use]
    pub const fn new(body: BodyHandle, shape: SdfPairShape) -> Self {
        Self { body, shape }
    }

    /// The described body handle.
    #[must_use]
    pub const fn body(&self) -> BodyHandle {
        self.body
    }

    /// The described shape.
    #[must_use]
    pub const fn shape(&self) -> SdfPairShape {
        self.shape
    }
}

/// Caps on what one terrain batch may consume.
///
/// Every cap is a fail-closed rejection: a batch that would exceed a cap
/// returns an error before publishing a single contact, and the cache that owns
/// it is left untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdfTerrainBatchLimits {
    /// Maximum number of queried bodies.
    pub max_bodies: usize,
    /// Maximum number of triangles the batch may reference.
    pub max_triangles: usize,
    /// Maximum contact points kept per triangle manifold, in `1..=4`.
    pub max_points_per_triangle: usize,
    /// Maximum contact points one `generate` call may publish.
    pub max_contacts: usize,
    /// Maximum triangle queries one `generate` call may run.
    pub max_queries: usize,
    /// Maximum terrain vertices one `generate` call may read.
    ///
    /// Each triangle query reads three vertices, so this is three times the
    /// query budget when the two are sized together; keeping them separate lets
    /// a caller bound vertex traffic (cache lines touched) independently of the
    /// triangle-query budget.
    pub max_vertices: usize,
    /// Maximum work units one `generate` call may spend.
    pub max_work: usize,
}

impl SdfTerrainBatchLimits {
    /// Creates explicit limits. Every value is validated when a batch is built.
    #[must_use]
    pub const fn new(
        max_bodies: usize,
        max_triangles: usize,
        max_points_per_triangle: usize,
        max_contacts: usize,
        max_queries: usize,
        max_vertices: usize,
        max_work: usize,
    ) -> Self {
        Self {
            max_bodies,
            max_triangles,
            max_points_per_triangle,
            max_contacts,
            max_queries,
            max_vertices,
            max_work,
        }
    }
}

impl Default for SdfTerrainBatchLimits {
    fn default() -> Self {
        Self::new(
            64,
            1 << 16,
            MAX_MANIFOLD_POINTS,
            256,
            1 << 14,
            3 * (1 << 14),
            1 << 20,
        )
    }
}

/// Failures a terrain batch can report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdfTerrainContactError {
    /// The terrain side handle is [`BodyHandle::INVALID`].
    InvalidTerrainBody,
    /// The triangle view holds no triangles.
    EmptyTriangleSet,
    /// The triangle view exceeds [`SdfTerrainBatchLimits::max_triangles`] or
    /// [`SDF_TERRAIN_MAX_TRIANGLES`].
    TriangleLimitExceeded {
        /// Number of triangles offered.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// `SDF_TERRAIN_ORDINAL_BASE + triangle` does not fit in the key slot.
    TriangleOrdinalOverflow {
        /// Offending triangle index.
        triangle: u32,
    },
    /// A triangle index points outside the position stream.
    InvalidTriangleIndex {
        /// Offending triangle index.
        triangle: u32,
        /// Corner `0..3` that is out of range.
        corner: u8,
        /// The out-of-range vertex index.
        index: u32,
        /// Number of vertices available.
        vertex_count: usize,
    },
    /// A vertex coordinate is not finite.
    NonFiniteVertex {
        /// Offending triangle index.
        triangle: u32,
        /// Corner `0..3` that is not finite.
        corner: u8,
        /// Axis `0..3` that is not finite.
        axis: u8,
    },
    /// The triangle has no area, so it has no plane to contact.
    DegenerateTriangle {
        /// Offending triangle index.
        triangle: u32,
    },
    /// A supplied per-vertex normal is not a finite non-zero direction.
    InvalidNormalStream {
        /// Vertex index whose normal is unusable.
        vertex: u32,
    },
    /// A non-empty normal stream does not match the position stream length.
    NormalStreamLengthMismatch {
        /// Number of positions.
        positions: usize,
        /// Number of normals.
        normals: usize,
    },
    /// A non-empty material stream does not have one entry per triangle.
    MaterialStreamLengthMismatch {
        /// Number of triangles.
        triangles: usize,
        /// Number of material entries.
        materials: usize,
    },
    /// A per-triangle material holds a non-finite or negative coefficient.
    InvalidMaterial {
        /// Offending triangle index.
        triangle: u32,
    },
    /// One of the batch limits is zero or otherwise unusable.
    InvalidLimits,
    /// [`SdfTerrainBatchLimits::max_points_per_triangle`] is outside `1..=4`.
    InvalidPointLimit {
        /// The rejected value.
        value: usize,
    },
    /// The batch holds no bodies.
    EmptyBodySet,
    /// The same body appears more than once in one batch.
    DuplicateBody(BodyHandle),
    /// The body count exceeds [`SdfTerrainBatchLimits::max_bodies`].
    BodyLimitExceeded {
        /// Number of bodies offered.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// A body shape is degenerate or out of range.
    Shape(SdfPairContactError),
    /// The batch would publish more than [`SdfTerrainBatchLimits::max_contacts`].
    ContactLimitExceeded {
        /// Number of contacts required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// The batch would run more than [`SdfTerrainBatchLimits::max_queries`].
    QueryLimitExceeded {
        /// Number of queries required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// The batch would read more than [`SdfTerrainBatchLimits::max_vertices`].
    VertexLimitExceeded {
        /// Number of vertices required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// The batch would spend more than [`SdfTerrainBatchLimits::max_work`].
    WorkLimitExceeded {
        /// Work units required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// A capacity computation overflowed.
    ArithmeticOverflow,
    /// A scratch buffer could not be reserved.
    AllocationFailed,
    /// The body has no world state.
    UnknownBody(BodyHandle),
    /// The body pose is not finite.
    NonFiniteBodyState(BodyHandle),
    /// The produced manifold carries an unusable normal.
    NonFiniteContact,
    /// A manifold needed more points than [`MAX_MANIFOLD_POINTS`].
    PointLimitExceeded {
        /// Points required.
        required: usize,
        /// Points accepted.
        limit: usize,
    },
    /// A [`SdfTerrainIndexLimits`] field is not positive.
    InvalidIndexLimits {
        /// Offending field name.
        field: &'static str,
    },
    /// The index would hold more triangles than its budget allows.
    IndexTriangleLimitExceeded {
        /// Triangles required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// The index would hold more bricks than its budget allows.
    IndexCellLimitExceeded {
        /// Bricks required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// The index would hold more `(brick, triangle)` pairs than its budget allows.
    IndexEntryLimitExceeded {
        /// Pairs required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// The index would occupy more resident bytes than its budget allows.
    IndexByteLimitExceeded {
        /// Bytes required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// Building the index would spend more work than its budget allows.
    IndexBuildWorkLimitExceeded {
        /// Work units required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// A triangle lies outside the indexable brick coordinate range.
    IndexCoordinateOutOfRange {
        /// Offending triangle interval index.
        triangle: u32,
        /// Axis `0..3` that is out of range.
        axis: u8,
    },
    /// One query would open more bricks than the index budget allows.
    IndexQueryCellLimitExceeded {
        /// Bricks required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
    /// One query would offer more candidates than the index budget allows.
    IndexCandidateLimitExceeded {
        /// Candidates required.
        required: usize,
        /// Maximum accepted.
        limit: usize,
    },
}

impl From<SdfPairContactError> for SdfTerrainContactError {
    fn from(error: SdfPairContactError) -> Self {
        Self::Shape(error)
    }
}

impl core::fmt::Display for SdfTerrainContactError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "SDF terrain contact error: {self:?}")
    }
}

impl std::error::Error for SdfTerrainContactError {}

/// One produced manifold plus the key slot and material it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfTerrainContact {
    ordinal: u32,
    manifold: ContactManifold,
    material: Option<SdfContactMaterial>,
}

impl SdfTerrainContact {
    /// The `sphere` slot this manifold must be staged under.
    ///
    /// Always `SDF_TERRAIN_ORDINAL_BASE + rank`, where `rank` is the triangle's
    /// position in the canonical geometry order, so the slot is independent of
    /// the order the caller listed the triangles in.
    #[must_use]
    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// The manifold itself.
    #[must_use]
    pub const fn manifold(&self) -> &ContactManifold {
        &self.manifold
    }

    /// The per-triangle material, when the caller supplied one.
    #[must_use]
    pub const fn material(&self) -> Option<SdfContactMaterial> {
        self.material
    }
}

/// What one `generate` call actually consumed and produced.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfTerrainBatchReport {
    /// Bodies queried.
    pub bodies: usize,
    /// Triangles in the view.
    pub triangles: usize,
    /// Manifolds published.
    pub manifolds: usize,
    /// Contact points published.
    pub contacts: usize,
    /// Bodies that produced at least one manifold.
    pub bodies_with_contacts: usize,
    /// Triangles whose bounds were tested (equals `triangles` without culling).
    pub triangles_tested: usize,
    /// Triangles that reached the narrow phase.
    pub queries: usize,
    /// Terrain vertices read by the narrow phase, three per query.
    pub vertices: usize,
    /// Work units spent.
    pub work: usize,
    /// Duplicate points merged into a neighbour.
    pub deduped: usize,
    /// Deepest penetration published, in metres.
    pub max_penetration_m: f32,
    /// Box bodies skipped because they sat entirely beneath the terrain.
    ///
    /// Terrain contact is one-sided, so a contact for such a body would push it
    /// up through the surface. The batch suppresses those contacts, counts the
    /// body here, and leaves the state visible to the caller instead of silently
    /// publishing a wrong-direction manifolds.
    pub boxes_below_terrain: usize,
    /// Bricks the index opened, summed over every body.
    ///
    /// Zero without an index, or when culling is off. This is where the index
    /// spends its time, so it is also the number to compare against
    /// [`Self::triangles_tested`] when judging whether the index pays off.
    pub index_cells: usize,
    /// Triangles the index offered to the exact pre-filter, summed over every
    /// body.
    ///
    /// Every candidate still runs the unchanged
    /// [`bounds_overlap`] test, so this is the count that shrinks from
    /// `bodies * triangles` to a per-body neighbourhood.
    pub index_candidates: usize,
}

/// Reusable terrain triangle contact generator.
///
/// A batch is built once from a triangle view and a body list and then run once
/// per tick, mirroring [`SdfPairContactBatch`](crate::SdfPairContactBatch). It
/// owns its scratch storage, so a steady-state tick allocates nothing.
///
/// # Deduplication
///
/// Two points produced for the same body by two different triangles are the
/// same contact when their normals agree to
/// [`SDF_TERRAIN_DEDUPE_NORMAL_DOT`] and their witness points sit within
/// five millimetres. A sphere straddling a shared edge, or a box resting across
/// one, therefore produces one contact instead of two, so the solver applies
/// the support impulse once. A sharp ridge keeps both contacts because the
/// normals disagree.
#[derive(Clone, Debug)]
pub struct SdfTerrainContactBatch {
    body_a: BodyHandle,
    bodies: Vec<SdfTerrainBody>,
    triangles: Vec<TerrainTriangle>,
    materials: Vec<Option<SdfContactMaterial>>,
    limits: SdfTerrainBatchLimits,
    scratch: Vec<SdfTerrainContact>,
    points: Vec<TerrainPoint>,
    index: Option<TerrainBrickIndex>,
    candidates: Vec<u32>,
}

impl SdfTerrainContactBatch {
    /// Builds a batch from a triangle view, an optional per-triangle material
    /// stream, and the bodies to query.
    ///
    /// `materials` may be empty (no overrides) or hold exactly one entry per
    /// triangle. Bodies are sorted by handle so the published order is stable
    /// and duplicate detection is a linear scan.
    ///
    /// # Errors
    ///
    /// Rejects an empty or oversized triangle set, malformed indices, vertices,
    /// or normals, a degenerate triangle, a material stream of the wrong
    /// length, an empty or oversized body list, a duplicated body, or a
    /// degenerate shape. Nothing is built and no cache is touched on error.
    pub fn new(
        body_a: BodyHandle,
        triangles: SdfTerrainTriangles<'_>,
        materials: &[Option<SdfContactMaterial>],
        bodies: Vec<SdfTerrainBody>,
        limits: SdfTerrainBatchLimits,
    ) -> Result<Self, SdfTerrainContactError> {
        if limits.max_bodies == 0
            || limits.max_triangles == 0
            || limits.max_contacts == 0
            || limits.max_queries == 0
            || limits.max_vertices == 0
            || limits.max_work == 0
        {
            return Err(SdfTerrainContactError::InvalidLimits);
        }
        if limits.max_points_per_triangle == 0
            || limits.max_points_per_triangle > MAX_MANIFOLD_POINTS
        {
            return Err(SdfTerrainContactError::InvalidPointLimit {
                value: limits.max_points_per_triangle,
            });
        }
        if body_a == BodyHandle::INVALID {
            return Err(SdfTerrainContactError::InvalidTerrainBody);
        }
        if triangles.is_empty() {
            return Err(SdfTerrainContactError::EmptyTriangleSet);
        }
        if triangles.triangle_count() > limits.max_triangles
            || triangles.triangle_count() > SDF_TERRAIN_MAX_TRIANGLES
        {
            return Err(SdfTerrainContactError::TriangleLimitExceeded {
                required: triangles.triangle_count(),
                limit: limits.max_triangles.min(SDF_TERRAIN_MAX_TRIANGLES),
            });
        }
        if !triangles.normals().is_empty() && triangles.normals().len() != triangles.vertex_count()
        {
            return Err(SdfTerrainContactError::NormalStreamLengthMismatch {
                positions: triangles.vertex_count(),
                normals: triangles.normals().len(),
            });
        }
        if !materials.is_empty() && materials.len() != triangles.triangle_count() {
            return Err(SdfTerrainContactError::MaterialStreamLengthMismatch {
                triangles: triangles.triangle_count(),
                materials: materials.len(),
            });
        }
        if bodies.is_empty() {
            return Err(SdfTerrainContactError::EmptyBodySet);
        }
        if bodies.len() > limits.max_bodies {
            return Err(SdfTerrainContactError::BodyLimitExceeded {
                required: bodies.len(),
                limit: limits.max_bodies,
            });
        }

        let mut built = Vec::new();
        built
            .try_reserve_exact(triangles.triangle_count())
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        for (index, corners) in triangles.indices().iter().enumerate() {
            let ordinal =
                u32::try_from(index).map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?;
            let triangle = build_triangle(ordinal, corners, &triangles)?;
            let entry = materials.get(index).copied().flatten();
            if let Some(material) = entry
                && (!material.static_friction.is_finite()
                    || !material.dynamic_friction.is_finite()
                    || !material.restitution.is_finite()
                    || material.static_friction < 0.0
                    || material.dynamic_friction < 0.0
                    || material.restitution < 0.0)
            {
                return Err(SdfTerrainContactError::InvalidMaterial { triangle: ordinal });
            }
            built.push(OrderedTriangle {
                key: triangle_order_key(&triangle, entry),
                triangle,
                material: entry,
            });
        }

        // Canonical geometry order. Every component of the key is derived from
        // the triangle itself (its corners, its unit normal, and its material),
        // never from the caller's index, so permuting the triangle table
        // permutes `built` without changing the sorted sequence.
        built.sort_unstable_by_key(|entry| entry.key);

        let mut cached = Vec::new();
        cached
            .try_reserve_exact(built.len())
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        let mut material_stream = Vec::new();
        material_stream
            .try_reserve_exact(built.len())
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        for entry in built {
            cached.push(entry.triangle);
            material_stream.push(entry.material);
        }

        let mut sorted = bodies;
        sorted.sort_unstable_by_key(|descriptor| handle_order(descriptor.body));
        for pair in sorted.windows(2) {
            if pair[0].body == pair[1].body {
                return Err(SdfTerrainContactError::DuplicateBody(pair[0].body));
            }
        }
        for descriptor in &sorted {
            validate_shape(descriptor.shape)?;
        }

        let mut batch = Self {
            body_a,
            bodies: sorted,
            triangles: cached,
            materials: material_stream,
            limits,
            scratch: Vec::new(),
            points: Vec::new(),
            index: None,
            candidates: Vec::new(),
        };
        batch
            .scratch
            .try_reserve_exact(batch.bodies.len())
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        batch
            .points
            .try_reserve_exact(batch.bodies.len() * limits.max_points_per_triangle)
            .map_err(|_| SdfTerrainContactError::AllocationFailed)?;
        Ok(batch)
    }

    /// The terrain side handle every manifold is built with.
    #[must_use]
    pub const fn terrain_body(&self) -> BodyHandle {
        self.body_a
    }

    /// The effective limits.
    #[must_use]
    pub const fn limits(&self) -> SdfTerrainBatchLimits {
        self.limits
    }

    /// Number of triangles in the view.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Number of queried bodies.
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// `true` when the batch queries no body.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// The bodies in stable handle order.
    #[must_use]
    pub fn bodies(&self) -> &[SdfTerrainBody] {
        &self.bodies
    }

    /// `true` when `body` is one of the queried bodies.
    #[must_use]
    pub fn contains_body(&self, body: BodyHandle) -> bool {
        self.bodies
            .binary_search_by_key(&handle_order(body), |descriptor| {
                handle_order(descriptor.body)
            })
            .is_ok()
    }

    /// Builds the optional brick index over the triangle bounds.
    ///
    /// The index is a conservative pre-filter for the pre-filter: it changes
    /// which triangles the exact [`bounds_overlap`] test looks at, never which
    /// contacts are published. Two runs of the same geometry and pose therefore
    /// agree bit for bit whether the index is on or off, which is the property
    /// the equivalence tests pin.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive budget field, more triangles than the index
    /// budget, a triangle outside the indexable coordinate range, and any build
    /// that would exceed the brick, entry, byte, or work budget. A rejected call
    /// leaves the batch exactly as it was, including a previously installed
    /// index.
    pub fn enable_index(
        &mut self,
        limits: SdfTerrainIndexLimits,
    ) -> Result<SdfTerrainIndexStats, SdfTerrainContactError> {
        let index = TerrainBrickIndex::build(limits, &self.triangles)?;
        let stats = index.stats();
        self.index = Some(index);
        Ok(stats)
    }

    /// Drops the brick index, returning the batch to the linear scan.
    pub fn disable_index(&mut self) {
        self.index = None;
    }

    /// What the installed index holds, or `None` when there is none.
    #[must_use]
    pub fn index_stats(&self) -> Option<SdfTerrainIndexStats> {
        self.index.as_ref().map(TerrainBrickIndex::stats)
    }

    /// Generates contacts with the conservative AABB pre-filter enabled.
    ///
    /// # Errors
    ///
    /// Fails closed on an unknown or non-finite body pose, an exceeded contact,
    /// query, or work budget, or a manifold that would need more points than a
    /// manifold can hold. A rejected call publishes nothing.
    pub fn generate(
        &mut self,
        world: &PhysicsWorld,
        output: &mut Vec<SdfTerrainContact>,
    ) -> Result<SdfTerrainBatchReport, SdfTerrainContactError> {
        self.run(true, world, output)
    }

    /// Generates contacts with every triangle queried.
    ///
    /// This is the reference path: results are bit-identical to [`Self::generate`]
    /// whenever the pre-filter is conservative, which is the property the
    /// pre-filter is tested against.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate`], except that a work budget sized for the
    /// culled path is likely to be exceeded when every triangle is queried.
    pub fn generate_exhaustive(
        &mut self,
        world: &PhysicsWorld,
        output: &mut Vec<SdfTerrainContact>,
    ) -> Result<SdfTerrainBatchReport, SdfTerrainContactError> {
        self.run(false, world, output)
    }

    fn run(
        &mut self,
        cull: bool,
        world: &PhysicsWorld,
        output: &mut Vec<SdfTerrainContact>,
    ) -> Result<SdfTerrainBatchReport, SdfTerrainContactError> {
        let Self {
            body_a,
            bodies,
            triangles,
            materials,
            limits,
            scratch,
            points,
            index,
            candidates,
        } = self;
        scratch.clear();
        points.clear();
        let mut report = SdfTerrainBatchReport {
            bodies: bodies.len(),
            triangles: triangles.len(),
            ..SdfTerrainBatchReport::default()
        };

        for descriptor in bodies.iter() {
            let placed = place(descriptor.body, descriptor.shape, world)?;
            let bounds = placed_bounds(&placed);
            let diagonal = bounds_diagonal(&bounds);
            let span_start = points.len();
            let mut below = BelowTerrainProbe::new(match &placed {
                SdfPairEndpoint::Box(shape) => quantise_um(box_radius_m(shape)),
                _ => 0,
            });
            let body_limits = *limits;
            let visit = |rank: usize,
                         triangle: &TerrainTriangle,
                         below: &mut BelowTerrainProbe,
                         points: &mut Vec<TerrainPoint>,
                         report: &mut SdfTerrainBatchReport|
             -> Result<(), SdfTerrainContactError> {
                narrow_phase(&placed, triangle, rank, body_limits, below, points, report)
            };
            match (cull, index.as_mut()) {
                (true, Some(index)) => {
                    // A box can need up to one body diagonal of margin on any
                    // axis, because the exact test margins by the triangle
                    // normal's component. Asking for the full diagonal here is
                    // the conservative envelope of every triangle's margin, so
                    // the index never drops a triangle the exact test accepts.
                    let margin = match &placed {
                        SdfPairEndpoint::Box(_) => [diagonal; 3],
                        _ => [0.0; 3],
                    };
                    index.query(bounds, margin, &mut report.index_cells, candidates)?;
                    // The query scans one bit word per 64 triangles, so charge
                    // that sweep into the same work budget as the candidates.
                    charge(&mut report.work, index.stamp_words(), limits.max_work)?;
                    report.index_candidates =
                        report.index_candidates.saturating_add(candidates.len());
                    for rank in candidates.iter().copied() {
                        charge(
                            &mut report.work,
                            SDF_TERRAIN_WORK_PER_TRIANGLE,
                            limits.max_work,
                        )?;
                        // The index is built from this slice, so a rank is
                        // always in range; treat a violation as corruption
                        // instead of panicking.
                        let triangle = triangles
                            .get(rank as usize)
                            .ok_or(SdfTerrainContactError::ArithmeticOverflow)?;
                        let margin = cull_margin(&placed, diagonal, triangle.normal);
                        if !bounds_overlap(&bounds, triangle, &margin) {
                            continue;
                        }
                        visit(rank as usize, triangle, &mut below, points, &mut report)?;
                    }
                }
                (true, None) => {
                    for (rank, triangle) in triangles.iter().enumerate() {
                        charge(
                            &mut report.work,
                            SDF_TERRAIN_WORK_PER_TRIANGLE,
                            limits.max_work,
                        )?;
                        let margin = cull_margin(&placed, diagonal, triangle.normal);
                        if !bounds_overlap(&bounds, triangle, &margin) {
                            continue;
                        }
                        visit(rank, triangle, &mut below, points, &mut report)?;
                    }
                }
                (false, _) => {
                    for (rank, triangle) in triangles.iter().enumerate() {
                        visit(rank, triangle, &mut below, points, &mut report)?;
                    }
                }
            }

            if below.entirely_below() {
                points.truncate(span_start);
                report.boxes_below_terrain += 1;
                continue;
            }

            let removed = {
                let span = &mut points[span_start..];
                dedupe(span)
            };
            report.deduped += removed;
            if removed != 0 {
                points.truncate(points.len() - removed);
            }
            if span_start == points.len() {
                continue;
            }
            report.bodies_with_contacts += 1;
            emit_manifolds(
                &mut points[span_start..],
                *body_a,
                descriptor.body,
                limits.max_points_per_triangle,
                materials,
                scratch,
                &mut report,
            )?;
        }

        output.extend_from_slice(scratch);
        Ok(report)
    }
}

/// Runs the narrow phase for one `(body, triangle)` pair and accounts for it.
///
/// Shared by the linear scan and the indexed candidate loop so both charge and
/// publish in exactly the same order; the index must not be able to change the
/// accounting either.
fn narrow_phase(
    placed: &SdfPairEndpoint,
    triangle: &TerrainTriangle,
    rank: usize,
    limits: SdfTerrainBatchLimits,
    below: &mut BelowTerrainProbe,
    points: &mut Vec<TerrainPoint>,
    report: &mut SdfTerrainBatchReport,
) -> Result<(), SdfTerrainContactError> {
    report.triangles_tested += 1;
    report.queries += 1;
    if report.queries > limits.max_queries {
        return Err(SdfTerrainContactError::QueryLimitExceeded {
            required: report.queries,
            limit: limits.max_queries,
        });
    }
    report.vertices += 3;
    if report.vertices > limits.max_vertices {
        return Err(SdfTerrainContactError::VertexLimitExceeded {
            required: report.vertices,
            limit: limits.max_vertices,
        });
    }
    charge(
        &mut report.work,
        SDF_TERRAIN_WORK_PER_QUERY,
        limits.max_work,
    )?;
    let ordinal = u32::try_from(rank).map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?;
    match placed {
        SdfPairEndpoint::Sphere(sphere) => {
            sphere_triangle(sphere, triangle, ordinal, points);
        }
        SdfPairEndpoint::Capsule(capsule) => {
            capsule_triangle(capsule, triangle, ordinal, points);
        }
        SdfPairEndpoint::Box(shape) => {
            box_triangle(shape, triangle, ordinal, below, points);
        }
    }
    if points.len() > limits.max_contacts {
        return Err(SdfTerrainContactError::ContactLimitExceeded {
            required: points.len(),
            limit: limits.max_contacts,
        });
    }
    Ok(())
}

/// A triangle resolved to world-space corners, a plane normal, and its bounds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TerrainTriangle {
    corners: [[f64; 3]; 3],
    normal: [f64; 3],
    min: [f64; 3],
    max: [f64; 3],
}

impl TerrainTriangle {
    /// The `(min, max)` corners of the triangle's axis-aligned bounds.
    pub(crate) const fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.min, self.max)
    }
}

/// Which feature of a triangle a closest point landed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriangleFeature {
    /// Inside the triangle, so the distance is a signed plane distance.
    Interior,
    /// On the edge between corner `n` and corner `n + 1`.
    Edge(u8),
    /// Exactly on corner `n`.
    Vertex(u8),
}

/// One candidate contact point before it becomes a manifold point.
#[derive(Clone, Copy, Debug)]
struct TerrainPoint {
    triangle: u32,
    normal: [f64; 3],
    point_a: [f64; 3],
    point_b: [f64; 3],
    penetration: f64,
}

/// A built triangle plus the geometry-only key that orders it.
///
/// The key deliberately excludes the caller's triangle index: it is the tuple
/// compared by [`SdfTerrainContactBatch::new`] to derive the canonical rank the
/// contact key uses, and excluding the index is what makes a permuted triangle
/// table produce the same ranks.
struct OrderedTriangle {
    key: TriangleOrderKey,
    triangle: TerrainTriangle,
    material: Option<SdfContactMaterial>,
}

/// Total order over triangle geometry: quantised corners, unit normal, and the
/// per-triangle material.
///
/// Corners are listed in winding order, so two triangles with the same corner
/// set but opposite winding (and therefore opposite normals) order differently.
/// The material is part of the key because two coincident triangles that carry
/// different friction laws must still be ordered without consulting the input
/// order.
type TriangleOrderKey = ([i64; 9], [i32; 3], [u32; 4]);

/// Orders a built triangle by geometry alone.
fn triangle_order_key(
    triangle: &TerrainTriangle,
    material: Option<SdfContactMaterial>,
) -> TriangleOrderKey {
    let mut corners = [0i64; 9];
    for (corner, position) in triangle.corners.iter().enumerate() {
        for (axis, &value) in position.iter().enumerate() {
            corners[corner * 3 + axis] = quantise_um(value);
        }
    }
    let normal = [
        quantise_q16(triangle.normal[0]),
        quantise_q16(triangle.normal[1]),
        quantise_q16(triangle.normal[2]),
    ];
    let material = match material {
        Some(material) => [
            1,
            material.static_friction.to_bits(),
            material.dynamic_friction.to_bits(),
            material.restitution.to_bits(),
        ],
        None => [0; 4],
    };
    (corners, normal, material)
}

/// Rounds a metre value onto the micrometre grid, half away from zero.
///
/// This is the only place a terrain vertex leaves `f32`: every decision below
/// reads the integer micrometre corners, so the contact geometry is a pure
/// function of the quantised input.
fn quantise_um(value: f64) -> i64 {
    (value * 1.0e6).round() as i64
}

/// Quantises a unit-vector component to `Q16.16`, rounding half away from zero.
fn quantise_q16(value: f64) -> i32 {
    (value * f64::from(SDF_TERRAIN_ONE_Q16)).round() as i32
}

fn build_triangle(
    ordinal: u32,
    corners: &[u32; 3],
    view: &SdfTerrainTriangles<'_>,
) -> Result<TerrainTriangle, SdfTerrainContactError> {
    let vertex_count = view.vertex_count();
    let mut resolved = [[0.0f64; 3]; 3];
    for (corner, &index) in corners.iter().enumerate() {
        let slot =
            usize::try_from(index).map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?;
        let position =
            view.positions()
                .get(slot)
                .ok_or(SdfTerrainContactError::InvalidTriangleIndex {
                    triangle: ordinal,
                    corner: u8::try_from(corner).unwrap_or(0),
                    index,
                    vertex_count,
                })?;
        for (axis, &value) in position.iter().enumerate() {
            if !value.is_finite() {
                return Err(SdfTerrainContactError::NonFiniteVertex {
                    triangle: ordinal,
                    corner: u8::try_from(corner).unwrap_or(0),
                    axis: u8::try_from(axis).unwrap_or(0),
                });
            }
            resolved[corner][axis] = f64::from(value);
        }
    }

    let normal = if let Some(&index) = corners.first() {
        let slot =
            usize::try_from(index).map_err(|_| SdfTerrainContactError::ArithmeticOverflow)?;
        match view.normals().get(slot) {
            Some(normal) => {
                let raw = [
                    f64::from(normal[0]),
                    f64::from(normal[1]),
                    f64::from(normal[2]),
                ];
                let length = length(raw);
                if !length.is_finite() || length <= SDF_TERRAIN_TINY {
                    return Err(SdfTerrainContactError::InvalidNormalStream { vertex: index });
                }
                scale(raw, 1.0 / length)
            }
            None => geometric_normal(ordinal, &resolved)?,
        }
    } else {
        geometric_normal(ordinal, &resolved)?
    };

    let mut min = resolved[0];
    let mut max = resolved[0];
    for corner in &resolved[1..] {
        for axis in 0..3 {
            if corner[axis] < min[axis] {
                min[axis] = corner[axis];
            }
            if corner[axis] > max[axis] {
                max[axis] = corner[axis];
            }
        }
    }
    Ok(TerrainTriangle {
        corners: resolved,
        normal,
        min,
        max,
    })
}

fn geometric_normal(
    ordinal: u32,
    corners: &[[f64; 3]; 3],
) -> Result<[f64; 3], SdfTerrainContactError> {
    let edge_ab = sub(corners[1], corners[0]);
    let edge_ac = sub(corners[2], corners[0]);
    let cross = cross_product(edge_ab, edge_ac);
    let area = length(cross);
    if !area.is_finite() || area <= SDF_TERRAIN_TINY {
        return Err(SdfTerrainContactError::DegenerateTriangle { triangle: ordinal });
    }
    Ok(scale(cross, 1.0 / area))
}

fn validate_shape(shape: SdfPairShape) -> Result<(), SdfTerrainContactError> {
    let centre = [0.0f64; 3];
    match shape {
        SdfPairShape::Box { half_extents_mm } => {
            SdfPairBox::new(half_extents_mm, SdfFixedBasis::IDENTITY, centre)?;
        }
        SdfPairShape::Sphere { radius_mm } => {
            SdfPairSphere::new(radius_mm, centre)?;
        }
        SdfPairShape::Capsule {
            half_segment_mm,
            radius_mm,
        } => {
            SdfPairCapsule::new(half_segment_mm, radius_mm, SdfFixedBasis::IDENTITY, centre)?;
        }
    }
    Ok(())
}

fn place(
    body: BodyHandle,
    shape: SdfPairShape,
    world: &PhysicsWorld,
) -> Result<SdfPairEndpoint, SdfTerrainContactError> {
    let position = world
        .bodies
        .position(body)
        .ok_or(SdfTerrainContactError::UnknownBody(body))?;
    if !position.is_finite() {
        return Err(SdfTerrainContactError::NonFiniteBodyState(body));
    }
    let centre = [
        f64::from(position.x),
        f64::from(position.y),
        f64::from(position.z),
    ];
    match shape {
        SdfPairShape::Box { half_extents_mm } => {
            let basis = read_basis(body, world)?;
            Ok(SdfPairEndpoint::Box(SdfPairBox::new(
                half_extents_mm,
                basis,
                centre,
            )?))
        }
        SdfPairShape::Sphere { radius_mm } => Ok(SdfPairEndpoint::Sphere(SdfPairSphere::new(
            radius_mm, centre,
        )?)),
        SdfPairShape::Capsule {
            half_segment_mm,
            radius_mm,
        } => {
            let basis = read_basis(body, world)?;
            Ok(SdfPairEndpoint::Capsule(SdfPairCapsule::new(
                half_segment_mm,
                radius_mm,
                basis,
                centre,
            )?))
        }
    }
}

fn read_basis(
    body: BodyHandle,
    world: &PhysicsWorld,
) -> Result<SdfFixedBasis, SdfTerrainContactError> {
    let orientation = world
        .bodies
        .orientation(body)
        .ok_or(SdfTerrainContactError::UnknownBody(body))?;
    SdfFixedBasis::from_quat(orientation)
        .map_err(|error| SdfTerrainContactError::Shape(SdfPairContactError::Shape(error)))
}

fn placed_bounds(endpoint: &SdfPairEndpoint) -> ([f64; 3], [f64; 3]) {
    let (min, max) = match endpoint {
        SdfPairEndpoint::Sphere(sphere) => {
            let centre = sphere.center_m();
            let radius = sphere.radius_um() as f64 * SDF_TERRAIN_UM_TO_M;
            (
                [centre[0] - radius, centre[1] - radius, centre[2] - radius],
                [centre[0] + radius, centre[1] + radius, centre[2] + radius],
            )
        }
        SdfPairEndpoint::Capsule(capsule) => {
            let centre = capsule.center_m();
            let radius = capsule.radius_um() as f64 * SDF_TERRAIN_UM_TO_M;
            let half = capsule.half_segment_um() as f64 * SDF_TERRAIN_UM_TO_M;
            let axis = capsule.axis_f64();
            let axis_length = length(axis);
            let unit = if axis_length.is_finite() && axis_length > SDF_TERRAIN_TINY {
                scale(axis, 1.0 / axis_length)
            } else {
                [0.0; 3]
            };
            let head = add(centre, scale(unit, half));
            let tail = sub(centre, scale(unit, half));
            let mut min = [0.0f64; 3];
            let mut max = [0.0f64; 3];
            for axis in 0..3 {
                min[axis] = head[axis].min(tail[axis]) - radius;
                max[axis] = head[axis].max(tail[axis]) + radius;
            }
            (min, max)
        }
        SdfPairEndpoint::Box(shape) => {
            let centre = shape.center_m();
            let columns = shape.basis().to_f64();
            let mut min = [f64::INFINITY; 3];
            let mut max = [f64::NEG_INFINITY; 3];
            for corner in box_corners(shape, &columns, centre) {
                for axis in 0..3 {
                    if corner[axis] < min[axis] {
                        min[axis] = corner[axis];
                    }
                    if corner[axis] > max[axis] {
                        max[axis] = corner[axis];
                    }
                }
            }
            (min, max)
        }
    };
    (min, max)
}

fn bounds_diagonal(bounds: &([f64; 3], [f64; 3])) -> f64 {
    length(sub(bounds.1, bounds.0))
}

/// Per-axis margin that keeps the box pre-filter conservative.
///
/// A class-1 box contact pushes a corner above the triangle plane, so the
/// penetration can never exceed the box extent along the plane normal, which is
/// at most the box diagonal. The witness offset along an axis is
/// `penetration * |normal|`, so widening the box AABB by
/// `diagonal * |normal|` per axis cannot hide a triangle that produces a
/// contact.
fn cull_margin(endpoint: &SdfPairEndpoint, diagonal: f64, normal: [f64; 3]) -> [f64; 3] {
    if matches!(endpoint, SdfPairEndpoint::Box(_)) {
        [
            diagonal * normal[0].abs(),
            diagonal * normal[1].abs(),
            diagonal * normal[2].abs(),
        ]
    } else {
        [0.0; 3]
    }
}

fn bounds_overlap(
    bounds: &([f64; 3], [f64; 3]),
    triangle: &TerrainTriangle,
    margin: &[f64; 3],
) -> bool {
    bounds.0[0] - margin[0] <= triangle.max[0]
        && triangle.min[0] <= bounds.1[0] + margin[0]
        && bounds.0[1] - margin[1] <= triangle.max[1]
        && triangle.min[1] <= bounds.1[1] + margin[1]
        && bounds.0[2] - margin[2] <= triangle.max[2]
        && triangle.min[2] <= bounds.1[2] + margin[2]
}

fn charge(work: &mut usize, units: usize, limit: usize) -> Result<(), SdfTerrainContactError> {
    let total = work
        .checked_add(units)
        .ok_or(SdfTerrainContactError::ArithmeticOverflow)?;
    if total > limit {
        return Err(SdfTerrainContactError::WorkLimitExceeded {
            required: total,
            limit,
        });
    }
    *work = total;
    Ok(())
}

fn sphere_triangle(
    sphere: &SdfPairSphere,
    triangle: &TerrainTriangle,
    ordinal: u32,
    points: &mut Vec<TerrainPoint>,
) {
    let radius = sphere.radius_um() as f64 * SDF_TERRAIN_UM_TO_M;
    let centre = sphere.center_m();
    let (closest, feature) = closest_point_on_triangle(centre, triangle.corners);
    let offset = sub(centre, closest);
    let distance = length(offset);
    let (normal, penetration) = if feature == TriangleFeature::Interior {
        let signed = dot(sub(centre, triangle.corners[0]), triangle.normal);
        (triangle.normal, radius - signed)
    } else {
        if !distance.is_finite() || distance <= SDF_TERRAIN_TINY {
            return;
        }
        (scale(offset, 1.0 / distance), radius - distance)
    };
    if !penetration.is_finite() || penetration <= 0.0 {
        return;
    }
    points.push(TerrainPoint {
        triangle: ordinal,
        normal,
        point_a: closest,
        point_b: sub(closest, scale(normal, penetration)),
        penetration,
    });
}

fn capsule_triangle(
    capsule: &SdfPairCapsule,
    triangle: &TerrainTriangle,
    ordinal: u32,
    points: &mut Vec<TerrainPoint>,
) {
    let integral = TriangleI::new(triangle);
    let radius_um = capsule.radius_um();
    let half_um = capsule.half_segment_um();
    let centre_um = capsule.center_um();
    let axis = capsule.basis().columns()[0];
    let mut offset = [0i64; 3];
    for component in 0..3 {
        offset[component] = div_round(
            i128::from(half_um) * i128::from(axis[component]),
            i128::from(SDF_TERRAIN_ONE_Q16),
        ) as i64;
    }
    let mut tail = centre_um;
    let mut head = centre_um;
    for component in 0..3 {
        tail[component] -= offset[component];
        head[component] += offset[component];
    }

    let tail_signed = signed_distance_um(&integral, tail);
    let head_signed = signed_distance_um(&integral, head);

    // Feature 1, "interior": the axis crosses the triangle plane inside the
    // triangle. The deepest point of the capsule is then on the crossing itself,
    // so the penetration is the whole radius and the normal is the triangle
    // normal. Both endpoints exactly on the plane (the axis lies in the plane) do
    // not report a crossing, exactly as the f64 predicate did before.
    if (tail_signed > 0) != (head_signed > 0) {
        let denominator = tail_signed - head_signed;
        if denominator != 0 {
            let mut crossing = tail;
            for component in 0..3 {
                crossing[component] = tail[component]
                    + div_round(
                        i128::from(head[component] - tail[component]) * i128::from(tail_signed),
                        i128::from(denominator),
                    ) as i64;
            }
            if point_in_triangle_um(crossing, &integral) {
                push_capsule_point(ordinal, triangle.normal, crossing, radius_um, points);
                return;
            }
        }
    }

    // Feature 2, "face": an endpoint projects inside the triangle, so the
    // penetration is `radius - signed_distance` along the triangle normal.
    // Feature 3, "edge"/"vertex": an endpoint projects outside, so the closest
    // triangle point lives on the boundary and the normal points from that point
    // towards the axis.
    let mut best: Option<CapsuleCandidate> = None;
    for endpoint in [tail, head] {
        let projected = project_onto_plane_um(&integral, endpoint);
        if point_in_triangle_um(projected, &integral) {
            let signed = signed_distance_um(&integral, endpoint);
            let candidate = CapsuleCandidate {
                squared: i128::from(signed) * i128::from(signed),
                axis_point: endpoint,
                closest: projected,
                face: true,
            };
            if best.is_none_or(|current| candidate.squared < current.squared) {
                best = Some(candidate);
            }
        } else {
            for edge in 0..3usize {
                let closest = closest_point_on_segment_um(
                    endpoint,
                    integral.corners[edge],
                    integral.corners[(edge + 1) % 3],
                );
                let candidate = CapsuleCandidate {
                    squared: squared_distance_um(endpoint, closest),
                    axis_point: endpoint,
                    closest,
                    face: false,
                };
                if best.is_none_or(|current| candidate.squared < current.squared) {
                    best = Some(candidate);
                }
            }
        }
    }

    // Feature 3 again, but from the other side: a capsule whose axis flies over
    // the triangle without putting an endpoint inside still touches, and for a
    // convex triangle the closest pair is then on an edge. The parameters of that
    // pair come from the f64 localisation the channel always used; the pair
    // itself is rounded onto the micrometre grid and every distance below is
    // exact integer arithmetic.
    for edge in 0..3usize {
        let (axis_point_m, closest_m, _) = closest_segment_segment(
            vec_um_to_m(tail),
            vec_um_to_m(head),
            vec_um_to_m(integral.corners[edge]),
            vec_um_to_m(integral.corners[(edge + 1) % 3]),
        );
        let axis_point = quantise_vec_um(axis_point_m);
        let closest = quantise_vec_um(closest_m);
        let candidate = CapsuleCandidate {
            squared: squared_distance_um(axis_point, closest),
            axis_point,
            closest,
            face: false,
        };
        if best.is_none_or(|current| candidate.squared < current.squared) {
            best = Some(candidate);
        }
    }

    let Some(candidate) = best else {
        return;
    };
    if candidate.face {
        let signed = signed_distance_um(&integral, candidate.axis_point);
        push_capsule_point(
            ordinal,
            triangle.normal,
            candidate.closest,
            radius_um - signed,
            points,
        );
        return;
    }
    // A boundary pair at zero distance is a touch, not a penetration: nothing is
    // published, which is what the channel did before and what a zero-radius
    // capsule relies on.
    if candidate.squared == 0 {
        return;
    }
    let distance = sqrt_round(candidate.squared) as i64;
    let penetration = radius_um - distance;
    if penetration <= 0 {
        return;
    }
    let delta = [
        candidate.axis_point[0] - candidate.closest[0],
        candidate.axis_point[1] - candidate.closest[1],
        candidate.axis_point[2] - candidate.closest[2],
    ];
    push_capsule_point(
        ordinal,
        unit_from_um(delta, triangle.normal),
        candidate.closest,
        penetration,
        points,
    );
}

/// One candidate closest pair between the capsule axis and a triangle.
#[derive(Clone, Copy)]
struct CapsuleCandidate {
    /// Squared distance in square micrometres, compared exactly.
    squared: i128,
    /// Point on the capsule axis, in micrometres.
    axis_point: [i64; 3],
    /// Closest point of the triangle, in micrometres.
    closest: [i64; 3],
    /// Whether the triangle point came from the face interior.
    face: bool,
}

/// Publishes one capsule contact with the shared witness convention.
fn push_capsule_point(
    ordinal: u32,
    normal: [f64; 3],
    point_a_um: [i64; 3],
    penetration_um: i64,
    points: &mut Vec<TerrainPoint>,
) {
    if penetration_um <= 0 {
        return;
    }
    let penetration = penetration_um as f64 * SDF_TERRAIN_UM_TO_M;
    let point_a = vec_um_to_m(point_a_um);
    points.push(TerrainPoint {
        triangle: ordinal,
        normal,
        point_a,
        point_b: sub(point_a, scale(normal, penetration)),
        penetration,
    });
}

/// Rounds a micrometre vector back onto the integer grid.
fn quantise_vec_um(point: [f64; 3]) -> [i64; 3] {
    [
        quantise_um(point[0]),
        quantise_um(point[1]),
        quantise_um(point[2]),
    ]
}

/// Squared distance between two micrometre points, exactly.
fn squared_distance_um(first: [i64; 3], second: [i64; 3]) -> i128 {
    let mut total = 0i128;
    for component in 0..3 {
        let delta = i128::from(first[component] - second[component]);
        total += delta * delta;
    }
    total
}

/// Closest point of the segment `[start, end]` to `point`, in micrometres.
fn closest_point_on_segment_um(point: [i64; 3], start: [i64; 3], end: [i64; 3]) -> [i64; 3] {
    let segment = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
    let relative = [
        point[0] - start[0],
        point[1] - start[1],
        point[2] - start[2],
    ];
    let mut length_squared = 0i128;
    let mut projection = 0i128;
    for component in 0..3 {
        length_squared += i128::from(segment[component]) * i128::from(segment[component]);
        projection += i128::from(segment[component]) * i128::from(relative[component]);
    }
    if length_squared <= 0 || projection <= 0 {
        return start;
    }
    if projection >= length_squared {
        return end;
    }
    let mut closest = start;
    for component in 0..3 {
        closest[component] = start[component]
            + div_round(i128::from(segment[component]) * projection, length_squared) as i64;
    }
    closest
}

/// Rounded integer square root, so a penetration length stays an integer.
///
/// `squared` is a squared distance in square micrometres; the result is the
/// nearest whole micrometre, which is the resolution every contact is published
/// at anyway.
fn sqrt_round(squared: i128) -> i128 {
    if squared <= 0 {
        return 0;
    }
    let value = squared as u128;
    let mut remainder = value;
    let mut root = 0u128;
    let mut bit = 1u128 << 126;
    while bit > remainder {
        bit >>= 2;
    }
    while bit != 0 {
        if remainder >= root + bit {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    let low = value - root * root;
    let high = (root + 1) * (root + 1) - value;
    if high < low {
        (root + 1) as i128
    } else {
        root as i128
    }
}

/// Unit normal from a micrometre offset, falling back to a caller normal.
fn unit_from_um(delta: [i64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let metres = vec_um_to_m(delta);
    let length = length(metres);
    if !length.is_finite() || length <= SDF_TERRAIN_TINY {
        return fallback;
    }
    scale(metres, 1.0 / length)
}

/// A terrain triangle on the integer grid the box path decides on.
///
/// Corners are integer micrometres and the normal is `Q16.16`, the same
/// quantisation [`SdfFixedBasis`](crate::SdfFixedBasis) uses for box
/// orientation. Every box predicate below reads only these integers and keeps
/// its intermediates in `i128`, so a box contact is a pure function of the
/// quantised triangle geometry and the quantised box pose: no `f64` rounding
/// takes part in a decision. The `f64` triangle is still used for the pre-filter
/// bounds and for the published normal, which is copied through unchanged.
struct TriangleI {
    corners: [[i64; 3]; 3],
    normal: [i32; 3],
}

impl TriangleI {
    fn new(triangle: &TerrainTriangle) -> Self {
        let mut corners = [[0i64; 3]; 3];
        for (corner, position) in triangle.corners.iter().enumerate() {
            for (axis, &value) in position.iter().enumerate() {
                corners[corner][axis] = quantise_um(value);
            }
        }
        Self {
            corners,
            normal: [
                quantise_q16(triangle.normal[0]),
                quantise_q16(triangle.normal[1]),
                quantise_q16(triangle.normal[2]),
            ],
        }
    }
}

/// Accumulates whether a box body sits entirely beneath the queried terrain.
///
/// Terrain contact is one-sided: the manifold normal is the triangle normal, so
/// a box that has tunnelled below the surface would be pushed up *through* the
/// terrain. The batch therefore recognises that state and reports it in
/// [`SdfTerrainBatchReport::boxes_below_terrain`] instead of publishing the
/// wrong-direction contacts. The predicate is exact and integer: the body is
/// entirely below a triangle plane once its centre is below that plane by more
/// than the box bounding radius, which puts every point of the box below the
/// plane. The probe is only "entirely below" when that holds for *every*
/// triangle the body queried, so a box that straddles a cliff edge still takes
/// the normal path.
struct BelowTerrainProbe {
    radius_um: i64,
    queried: usize,
    any_shallow: bool,
}

impl BelowTerrainProbe {
    fn new(radius_um: i64) -> Self {
        Self {
            radius_um,
            queried: 0,
            any_shallow: false,
        }
    }

    fn observe(&mut self, triangle: &TriangleI, centre: [i64; 3]) {
        self.queried += 1;
        if signed_distance_um(triangle, centre) >= -self.radius_um {
            self.any_shallow = true;
        }
    }

    const fn entirely_below(&self) -> bool {
        self.queried != 0 && !self.any_shallow
    }
}

/// Rounds `value / divisor` to nearest, halves away from zero, for either sign.
///
/// `box_exit_um` divides by the exit direction component, which is negative when
/// the exit face lies on the `-axis` side, so the sign cannot be assumed. The
/// sign is normalised here rather than at the call site: with a negative divisor
/// the `divisor / 2` correction used to be subtracted instead of added, and an
/// exact multiple came back one micrometre short (`6000` became `5999`).
fn div_round(value: i128, divisor: i128) -> i128 {
    let (value, divisor) = if divisor < 0 {
        (-value, -divisor)
    } else {
        (value, divisor)
    };
    if value >= 0 {
        (value + divisor / 2) / divisor
    } else {
        -((-value + divisor / 2) / divisor)
    }
}

/// `Q16.16` dot product against a micrometre vector, in `Q16.16 * um`.
fn dot_q16_um(direction: [i32; 3], vector: [i64; 3]) -> i128 {
    let mut sum = 0i128;
    for axis in 0..3 {
        sum += i128::from(direction[axis]) * i128::from(vector[axis]);
    }
    sum
}

/// Signed distance from `point` to the triangle plane, in micrometres.
///
/// Positive is the side the normal points to, i.e. above the terrain.
fn signed_distance_um(triangle: &TriangleI, point: [i64; 3]) -> i64 {
    let relative = [
        point[0] - triangle.corners[0][0],
        point[1] - triangle.corners[0][1],
        point[2] - triangle.corners[0][2],
    ];
    div_round(
        dot_q16_um(triangle.normal, relative),
        i128::from(SDF_TERRAIN_ONE_Q16),
    ) as i64
}

/// Moves `point` onto the triangle plane along the unit normal, in micrometres.
fn project_onto_plane_um(triangle: &TriangleI, point: [i64; 3]) -> [i64; 3] {
    let signed = signed_distance_um(triangle, point);
    let mut projected = point;
    for axis in 0..3 {
        let offset = div_round(
            i128::from(triangle.normal[axis]) * i128::from(signed),
            i128::from(SDF_TERRAIN_ONE_Q16),
        );
        projected[axis] = point[axis] - offset as i64;
    }
    projected
}

/// `true` when `point` projects inside the triangle, allowing 1 um of edge slack.
///
/// The test drops the dominant normal axis and runs three half-plane tests on
/// the remaining two coordinates. The slack is one micrometre measured
/// perpendicular to each edge, expressed as `|edge|_1` area units, so the answer
/// is stable for a point sitting exactly on a shared edge without leaking far
/// outside the triangle.
fn point_in_triangle_um(point: [i64; 3], triangle: &TriangleI) -> bool {
    let mut axis = 0;
    let mut widest = triangle.normal[0].unsigned_abs();
    for candidate in 1..3 {
        let width = triangle.normal[candidate].unsigned_abs();
        if width > widest {
            widest = width;
            axis = candidate;
        }
    }
    let (first, second) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let corner = |index: usize| {
        (
            triangle.corners[index][first],
            triangle.corners[index][second],
        )
    };
    let a = corner(0);
    let b = corner(1);
    let c = corner(2);
    let edge = |from: (i64, i64), to: (i64, i64)| (to.0 - from.0, to.1 - from.1);
    let area = cross_2d(edge(a, b), edge(a, c));
    if area == 0 {
        return false;
    }
    let orientation = if area > 0 { 1 } else { -1 };
    let origin = (point[first], point[second]);
    for (from, to) in [(a, b), (b, c), (c, a)] {
        let side = edge(from, to);
        let offset = edge(from, origin);
        let outside = cross_2d(side, offset) * orientation;
        let slack = (side.0.abs() + side.1.abs()).max(1);
        if outside < -i128::from(slack) {
            return false;
        }
    }
    true
}

fn cross_2d(first: (i64, i64), second: (i64, i64)) -> i128 {
    i128::from(first.0) * i128::from(second.1) - i128::from(first.1) * i128::from(second.0)
}

/// Half extents of a box in metres.
fn box_extents_m(shape: &SdfPairBox) -> [f64; 3] {
    let half = shape.half_extents_mm();
    [
        f64::from(half[0]) * SDF_TERRAIN_MM_TO_M,
        f64::from(half[1]) * SDF_TERRAIN_MM_TO_M,
        f64::from(half[2]) * SDF_TERRAIN_MM_TO_M,
    ]
}

/// Bounding radius of a box in metres.
fn box_radius_m(shape: &SdfPairBox) -> f64 {
    let extents = box_extents_m(shape);
    (extents[0] * extents[0] + extents[1] * extents[1] + extents[2] * extents[2]).sqrt()
}

/// The eight box corners in metres, in `(-x,-y,-z)` to `(+x,+y,+z)` order.
///
/// The pre-filter needs the world-space AABB of the box, so this stays in
/// `f64`; the narrow phase uses [`box_corners_um`] on the integer grid instead.
fn box_corners(shape: &SdfPairBox, columns: &[[f64; 3]; 3], centre: [f64; 3]) -> [[f64; 3]; 8] {
    let extents = box_extents_m(shape);
    let mut corners = [[0.0f64; 3]; 8];
    let mut index = 0;
    for x in [extents[0], -extents[0]] {
        for y in [extents[1], -extents[1]] {
            for z in [extents[2], -extents[2]] {
                let local = [x, y, z];
                for axis in 0..3 {
                    let mut corner = centre[axis];
                    for column in 0..3 {
                        corner += columns[column][axis] * local[column];
                    }
                    corners[index][axis] = corner;
                }
                index += 1;
            }
        }
    }
    corners
}

/// Box corners on the integer grid, in the same order as [`box_corners`].
fn box_corners_um(shape: &SdfPairBox) -> [[i64; 3]; 8] {
    let extents = shape.half_extents_um();
    let centre = shape.center_um();
    let columns = shape.basis().columns();
    let mut corners = [[0i64; 3]; 8];
    let mut index = 0;
    for x in [extents[0], -extents[0]] {
        for y in [extents[1], -extents[1]] {
            for z in [extents[2], -extents[2]] {
                let local = [x, y, z];
                for axis in 0..3 {
                    let mut corner = centre[axis];
                    for column in 0..3 {
                        corner += div_round(
                            i128::from(columns[column][axis]) * i128::from(local[column]),
                            i128::from(SDF_TERRAIN_ONE_Q16),
                        ) as i64;
                    }
                    corners[index][axis] = corner;
                }
                index += 1;
            }
        }
    }
    corners
}

/// Box coordinates of `point`, in micrometres along each box axis.
fn box_local_um(shape: &SdfPairBox, point: [i64; 3]) -> [i64; 3] {
    let centre = shape.center_um();
    let columns = shape.basis().columns();
    let relative = [
        point[0] - centre[0],
        point[1] - centre[1],
        point[2] - centre[2],
    ];
    let mut local = [0i64; 3];
    for (axis, slot) in local.iter_mut().enumerate() {
        *slot = div_round(
            dot_q16_um(columns[axis], relative),
            i128::from(SDF_TERRAIN_ONE_Q16),
        ) as i64;
    }
    local
}

/// `true` when `local` lies strictly inside the box half extents.
fn inside_box_um(shape: &SdfPairBox, local: [i64; 3]) -> bool {
    let half = shape.half_extents_um();
    (0..3).all(|axis| local[axis].abs() < half[axis])
}

/// Distance along a local box direction to the box face it leaves through.
///
/// The direction is `Q16.16` in box-local axes and the result is micrometres.
/// `None` means the ray never leaves the box, which can only happen for a
/// zero-length direction and is treated as "no class-2 point".
fn box_exit_um(shape: &SdfPairBox, local: [i64; 3], direction: [i32; 3]) -> Option<i64> {
    let half = shape.half_extents_um();
    let mut distance: Option<i64> = None;
    for axis in 0..3 {
        let component = direction[axis];
        if component.unsigned_abs() <= 1 {
            continue;
        }
        let face = if component > 0 {
            half[axis]
        } else {
            -half[axis]
        };
        let candidate = div_round(
            i128::from(face - local[axis]) * i128::from(SDF_TERRAIN_ONE_Q16),
            i128::from(component),
        ) as i64;
        if candidate <= 0 {
            continue;
        }
        distance = Some(distance.map_or(candidate, |current| current.min(candidate)));
    }
    distance
}

/// Narrow phase between one oriented box and one terrain triangle.
///
/// Two candidate families are generated per triangle, and only these two:
///
/// * **Class 1, corner-on-face:** each of the eight box corners whose signed
///   distance to the triangle plane is negative and whose projection lands
///   inside the triangle contributes one point, with the projection as the
///   terrain witness and the corner as the body witness. Penetration is the
///   corner depth.
/// * **Class 2, corner-in-box:** each of the three triangle corners strictly
///   inside the box contributes one point, with the corner as the terrain
///   witness and the point where the triangle normal leaves the box as the body
///   witness. Penetration is the exit distance.
///
/// So the *sampling policy* is explicit and assertable: at most eight class-1
/// candidates plus three class-2 candidates per triangle per box per tick, and
/// the batch then keeps at most
/// [`SdfTerrainBatchLimits::max_points_per_triangle`] of them by depth. A
/// triangle whose plane the box does not cross produces no candidate at all,
/// and a box corner exactly on the plane is *not* penetrating (the predicate is
/// strict), so exact tangency publishes zero contacts instead of a zero-depth
/// one.
fn box_triangle(
    shape: &SdfPairBox,
    triangle: &TerrainTriangle,
    ordinal: u32,
    probe: &mut BelowTerrainProbe,
    points: &mut Vec<TerrainPoint>,
) {
    let integer = TriangleI::new(triangle);
    probe.observe(&integer, shape.center_um());
    let mut candidate = TerrainPoint {
        triangle: ordinal,
        normal: triangle.normal,
        point_a: [0.0; 3],
        point_b: [0.0; 3],
        penetration: 0.0,
    };

    for corner in box_corners_um(shape) {
        let signed = signed_distance_um(&integer, corner);
        if signed >= 0 {
            continue;
        }
        let projection = project_onto_plane_um(&integer, corner);
        if !point_in_triangle_um(projection, &integer) {
            continue;
        }
        candidate.point_a = vec_um_to_m(projection);
        candidate.point_b = vec_um_to_m(corner);
        candidate.penetration = signed.unsigned_abs() as f64 * SDF_TERRAIN_UM_TO_M;
        points.push(candidate);
    }

    let columns = shape.basis().columns();
    for corner in integer.corners {
        let local = box_local_um(shape, corner);
        if !inside_box_um(shape, local) {
            continue;
        }
        let mut direction = [0i32; 3];
        for axis in 0..3 {
            direction[axis] = div_round(
                -dot_q16_um(
                    integer.normal,
                    [
                        i64::from(columns[axis][0]),
                        i64::from(columns[axis][1]),
                        i64::from(columns[axis][2]),
                    ],
                ),
                i128::from(SDF_TERRAIN_ONE_Q16),
            ) as i32;
        }
        let Some(exit) = box_exit_um(shape, local, direction) else {
            continue;
        };
        let mut exit_point = corner;
        for axis in 0..3 {
            exit_point[axis] = corner[axis]
                - div_round(
                    i128::from(integer.normal[axis]) * i128::from(exit),
                    i128::from(SDF_TERRAIN_ONE_Q16),
                ) as i64;
        }
        candidate.point_a = vec_um_to_m(corner);
        candidate.point_b = vec_um_to_m(exit_point);
        candidate.penetration = exit as f64 * SDF_TERRAIN_UM_TO_M;
        points.push(candidate);
    }
}

/// Converts one integer micrometre point to metres.
fn vec_um_to_m(point: [i64; 3]) -> [f64; 3] {
    [
        point[0] as f64 * SDF_TERRAIN_UM_TO_M,
        point[1] as f64 * SDF_TERRAIN_UM_TO_M,
        point[2] as f64 * SDF_TERRAIN_UM_TO_M,
    ]
}

fn closest_point_on_triangle(
    point: [f64; 3],
    corners: [[f64; 3]; 3],
) -> ([f64; 3], TriangleFeature) {
    let a = corners[0];
    let b = corners[1];
    let c = corners[2];
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(point, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, TriangleFeature::Vertex(0));
    }

    let bp = sub(point, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, TriangleFeature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denominator = d1 - d3;
        if denominator.abs() <= SDF_TERRAIN_TINY {
            return (a, TriangleFeature::Vertex(0));
        }
        return (
            add(a, scale(ab, d1 / denominator)),
            TriangleFeature::Edge(0),
        );
    }

    let cp = sub(point, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, TriangleFeature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denominator = d2 - d6;
        if denominator.abs() <= SDF_TERRAIN_TINY {
            return (a, TriangleFeature::Vertex(0));
        }
        return (
            add(a, scale(ac, d2 / denominator)),
            TriangleFeature::Edge(2),
        );
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denominator = (d4 - d3) + (d5 - d6);
        if denominator.abs() <= SDF_TERRAIN_TINY {
            return (b, TriangleFeature::Vertex(1));
        }
        return (
            add(b, scale(sub(c, b), (d4 - d3) / denominator)),
            TriangleFeature::Edge(1),
        );
    }

    let denominator = va + vb + vc;
    if denominator.abs() <= SDF_TERRAIN_TINY {
        return (a, TriangleFeature::Vertex(0));
    }
    let v = vb / denominator;
    let w = vc / denominator;
    (
        add(a, add(scale(ab, v), scale(ac, w))),
        TriangleFeature::Interior,
    )
}

fn closest_segment_segment(
    first_start: [f64; 3],
    first_end: [f64; 3],
    second_start: [f64; 3],
    second_end: [f64; 3],
) -> ([f64; 3], [f64; 3], f64) {
    let direction_a = sub(first_end, first_start);
    let direction_b = sub(second_end, second_start);
    let relative = sub(first_start, second_start);
    let a = dot(direction_a, direction_a);
    let e = dot(direction_b, direction_b);
    let f = dot(direction_b, relative);

    let mut s;
    let mut t;
    if a <= SDF_TERRAIN_TINY && e <= SDF_TERRAIN_TINY {
        s = 0.0;
        t = 0.0;
    } else if a <= SDF_TERRAIN_TINY {
        s = 0.0;
        t = clamp_unit(f / e);
    } else {
        let c = dot(direction_a, relative);
        if e <= SDF_TERRAIN_TINY {
            t = 0.0;
            s = clamp_unit(-c / a);
        } else {
            let b = dot(direction_a, direction_b);
            let denominator = a * e - b * b;
            s = if denominator > SDF_TERRAIN_TINY {
                clamp_unit((b * f - c * e) / denominator)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = clamp_unit(-c / a);
            } else if t > 1.0 {
                t = 1.0;
                s = clamp_unit((b - c) / a);
            }
        }
    }
    let point_a = add(first_start, scale(direction_a, s));
    let point_b = add(second_start, scale(direction_b, t));
    (point_a, point_b, length(sub(point_a, point_b)))
}

fn clamp_unit(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn dedupe(points: &mut [TerrainPoint]) -> usize {
    let total = points.len();
    let mut kept = 0;
    let mut index = 0;
    while index < total {
        let candidate = points[index];
        let mut duplicate = false;
        let mut prior = 0;
        while prior < kept {
            let existing = &mut points[prior];
            if dot(existing.normal, candidate.normal) >= SDF_TERRAIN_DEDUPE_NORMAL_DOT
                && length(sub(existing.point_b, candidate.point_b)) <= SDF_TERRAIN_DEDUPE_DISTANCE_M
            {
                duplicate = true;
                if candidate.penetration > existing.penetration {
                    *existing = candidate;
                }
                break;
            }
            prior += 1;
        }
        if !duplicate {
            points[kept] = candidate;
            kept += 1;
        }
        index += 1;
    }
    total - kept
}

fn emit_manifolds(
    points: &mut [TerrainPoint],
    terrain_body: BodyHandle,
    body: BodyHandle,
    max_points: usize,
    materials: &[Option<SdfContactMaterial>],
    scratch: &mut Vec<SdfTerrainContact>,
    report: &mut SdfTerrainBatchReport,
) -> Result<(), SdfTerrainContactError> {
    let total = points.len();
    let mut start = 0;
    while start < total {
        let triangle = points[start].triangle;
        let mut end = start + 1;
        while end < total && points[end].triangle == triangle {
            end += 1;
        }
        let group = &mut points[start..end];
        group.sort_by(|left, right| {
            right
                .penetration
                .total_cmp(&left.penetration)
                .then_with(|| left.point_b[0].total_cmp(&right.point_b[0]))
                .then_with(|| left.point_b[1].total_cmp(&right.point_b[1]))
                .then_with(|| left.point_b[2].total_cmp(&right.point_b[2]))
        });
        let ordinal = SDF_TERRAIN_ORDINAL_BASE
            .checked_add(triangle)
            .ok_or(SdfTerrainContactError::TriangleOrdinalOverflow { triangle })?;
        let mut manifold = ContactManifold::new(terrain_body, body, vec3(group[0].normal));
        let normal_length = manifold.normal.length();
        if !manifold.normal.is_finite() || !(0.5..=2.0).contains(&normal_length) {
            return Err(SdfTerrainContactError::NonFiniteContact);
        }
        let taken = group.len().min(max_points);
        for point in group.iter().take(taken) {
            let penetration = point.penetration as f32;
            let verified = ContactPoint::new(vec3(point.point_a), vec3(point.point_b), penetration);
            if !manifold.push(verified) {
                return Err(SdfTerrainContactError::PointLimitExceeded {
                    required: manifold.len() + 1,
                    limit: MAX_MANIFOLD_POINTS,
                });
            }
            report.max_penetration_m = report.max_penetration_m.max(penetration);
        }
        let material = materials.get(usize::try_from(triangle).unwrap_or(usize::MAX));
        report.contacts += manifold.len();
        report.manifolds += 1;
        scratch.push(SdfTerrainContact {
            ordinal,
            manifold,
            material: material.copied().flatten(),
        });
        start = end;
    }
    Ok(())
}

fn handle_order(body: BodyHandle) -> (u32, u32) {
    (body.index(), body.generation())
}

fn vec3(value: [f64; 3]) -> Vec3 {
    Vec3::new(value[0] as f32, value[1] as f32, value[2] as f32)
}

fn add(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
}

fn sub(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn scale(value: [f64; 3], factor: f64) -> [f64; 3] {
    [value[0] * factor, value[1] * factor, value[2] * factor]
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross_product(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn length(value: [f64; 3]) -> f64 {
    dot(value, value).sqrt()
}
