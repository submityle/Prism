//! Collision representation of a dual-contoured region: the display pool itself.
//!
//! A dual-contoured region has no heightfield lattice to interpolate, so this
//! module takes the opposite contract from
//! [`CollisionLodRepresentation`](crate::terrain_collision_lod::CollisionLodRepresentation):
//! instead of *rebuilding* a collision surface that stands in for the display
//! surface, it *adopts* the display vertex pool verbatim and then proves it did.
//!
//! Three guarantees are published, and each one is checkable from the outside:
//!
//! * **Same pool, published.** The collision triangle set is bit for bit the
//!   display pool: same positions, same normals, same index stream, same order,
//!   nothing dropped. [`build_dc_collision_lod`] asserts that *after* the
//!   export and refuses to publish a representation whose pool drifted
//!   ([`DcCollisionLodError::PoolCompacted`],
//!   [`DcCollisionLodError::PoolMismatch`]).
//!   [`DcCollisionLodRepresentation::pool_fingerprint`] is the 64 bit word the
//!   render side must match, and [`dc_collision_pool_fingerprint`] is the same
//!   function over any stream, so the check does not need this crate.
//! * **Zero error, not small error.** Because the two sides are the same
//!   numbers, the collision height *is* the display height:
//!   [`DcCollisionLodRepresentation::height_error_bound`] is `0.0` exactly.
//!   There is no morph, no blend and no envelope on this path - a
//!   dual-contoured region changes shape only through a representation switch,
//!   which [`crate::terrain_collision_switch`] owns.
//! * **Stitched bands are part of the pool.** A region whose display stream
//!   carries a [`DcMultiLevelTransition`](crate::dc_lod_multilevel::DcMultiLevelTransition)
//!   band must pass the *stitched* stream here, not the extraction-only stream:
//!   the band is the geometry that closes the crack, so a pool without it has a
//!   hole and a downward query falls through it. This module cannot tell a
//!   stitched soup from an unstitched one - both are just a soup - so the
//!   obligation is published rather than guessed, and
//!   [`DcCollisionLodRepresentation::verify_pool`] is the check a caller runs
//!   against the buffer it actually feeds the rasteriser.
//!
//! Every budget is checked before the first element is allocated, and the
//! representation that is published is the one whose counts the receipt
//! reported: `V` vertices, `T` triangles, `24 V + 12 T` bytes, `V + 4 T` work
//! units.

use crate::surface_query::SurfaceRay;
use crate::terrain_collision::{
    export_collision, CollisionExportLimits, CollisionFormat, CollisionHeightSample,
    CollisionRayHit, TerrainCollision, TerrainCollisionError,
};
use crate::terrain_collision_lod::{closest_on_triangle, fold, squared_distance, FNV_OFFSET};
use crate::terrain_representation_transition::{RegionSurface, RepresentationTransitionError};
use crate::tile::TileKey;
use alloc::vec::Vec;
use core::fmt;

/// Version of the dual-contoured collision contract.
pub const TERRAIN_COLLISION_DC_VERSION: u32 = 1;

/// Bytes one adopted vertex adds: a position and a normal, three `f32` each.
pub const DC_COLLISION_VERTEX_BYTES: usize = 24;

/// Bytes one adopted triangle adds: three `u32` corners.
pub const DC_COLLISION_TRIANGLE_BYTES: usize = 12;

/// Work units one adopted triangle costs: one corner lookup per corner, one more.
const DC_COLLISION_TRIANGLE_WORK: usize = 4;

/// Tag of the collision format in the fingerprint, so a soup can never collide
/// with a patch under the same word.
const DC_COLLISION_FORMAT_TAG: u64 = 0x64_63_73_6f_75_70;

/// Budgets of one dual-contoured collision representation.
///
/// Every field is an upper bound that is checked *before* the first allocation,
/// so exceeding one costs nothing and leaves no partial representation behind.
/// [`is_valid`](Self::is_valid) rejects the degenerate budgets (`0`, `NaN`,
/// infinite) up front instead of letting an empty budget masquerade as a
/// satisfied one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcCollisionLodLimits {
    /// Largest admitted vertex count.
    pub max_vertices: usize,
    /// Largest admitted triangle count.
    pub max_triangles: usize,
    /// Largest admitted resident size, `24 V + 12 T`.
    pub max_bytes: usize,
    /// Largest admitted build work, `V + 4 T`.
    pub max_work_units: usize,
    /// Largest admitted absolute coordinate, on any axis.
    pub max_abs_coordinate: f32,
    /// Largest admitted tile level.
    pub max_lod: u32,
}

impl DcCollisionLodLimits {
    /// Builds a limit set.
    #[must_use]
    pub const fn new(
        max_vertices: usize,
        max_triangles: usize,
        max_bytes: usize,
        max_work_units: usize,
        max_abs_coordinate: f32,
        max_lod: u32,
    ) -> Self {
        Self {
            max_vertices,
            max_triangles,
            max_bytes,
            max_work_units,
            max_abs_coordinate,
            max_lod,
        }
    }

    /// Whether every bound is usable.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.max_vertices > 0
            && self.max_triangles > 0
            && self.max_bytes > 0
            && self.max_work_units > 0
            && self.max_abs_coordinate.is_finite()
            && self.max_abs_coordinate > 0.0
    }
}

/// What one adopted representation cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcCollisionLodStats {
    /// Vertices adopted into the collision pool.
    pub vertices: usize,
    /// Triangles adopted into the collision pool.
    pub triangles: usize,
    /// Resident bytes, `24 V + 12 T`.
    pub bytes: usize,
    /// Build work units, `V + 4 T`.
    pub work_units: usize,
    /// Vertices the export dropped as unreferenced; always `0` when published.
    pub compacted_vertices: usize,
}

/// The closest point of the adopted pool to a query point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcCollisionClosestPoint {
    triangle: u32,
    position: [f64; 3],
    distance: f64,
}

impl DcCollisionClosestPoint {
    /// The triangle the closest point lies on.
    #[must_use]
    pub const fn triangle(&self) -> u32 {
        self.triangle
    }

    /// The closest point on the pool.
    #[must_use]
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// The distance from the query point to [`position`](Self::position).
    #[must_use]
    pub const fn distance(&self) -> f64 {
        self.distance
    }
}

/// The collision geometry of one dual-contoured region.
///
/// Built by [`build_dc_collision_lod`]; the pool inside is the display pool, so
/// [`height_error_bound`](Self::height_error_bound) is exactly `0.0` and every
/// query answers with the number the display surface carries.
#[derive(Clone, Debug)]
pub struct DcCollisionLodRepresentation {
    tile: TileKey,
    lod: u32,
    collision: TerrainCollision,
    stats: DcCollisionLodStats,
    fingerprint: u64,
    pool_fingerprint: u64,
}

impl DcCollisionLodRepresentation {
    /// The tile this representation covers.
    #[must_use]
    pub const fn tile(&self) -> TileKey {
        self.tile
    }

    /// The tile level, equal to the display side's LOD.
    #[must_use]
    pub const fn lod(&self) -> u32 {
        self.lod
    }

    /// The adopted collision geometry.
    #[must_use]
    pub const fn collision(&self) -> &TerrainCollision {
        &self.collision
    }

    /// What the build cost.
    #[must_use]
    pub const fn stats(&self) -> DcCollisionLodStats {
        self.stats
    }

    /// Resident bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.stats.bytes
    }

    /// Work units the build spent.
    #[must_use]
    pub const fn work_units(&self) -> usize {
        self.stats.work_units
    }

    /// The representation fingerprint: tile, LOD, counts, every position, normal
    /// and index bit, and the contract version.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The pool fingerprint the display side must reproduce with
    /// [`dc_collision_pool_fingerprint`].
    #[must_use]
    pub const fn pool_fingerprint(&self) -> u64 {
        self.pool_fingerprint
    }

    /// The declared height error, which is exactly `0.0`.
    ///
    /// This is not a tolerance: collision and display are the same triangles, so
    /// no interpolation, blend or envelope stands between them.
    #[must_use]
    pub const fn height_error_bound(&self) -> f32 {
        0.0
    }

    /// Whether the collision pool is the display pool. Always `true`; the flag
    /// exists so a downstream contract can assert it instead of assuming it.
    #[must_use]
    pub const fn shares_display_pool(&self) -> bool {
        true
    }

    /// Whether a display stream is bit for bit the pool this representation
    /// adopted.
    ///
    /// This is the check a caller runs against the buffer it hands the
    /// rasteriser, so "the collision geometry is what you see" is verified at the
    /// seam between the two systems instead of being asserted in a comment.
    #[must_use]
    pub fn verify_pool(
        &self,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        indices: &[u32],
    ) -> bool {
        positions.len() == self.collision.vertex_count()
            && normals.len() == positions.len()
            && indices.len() == self.collision.triangle_count() * 3
            && stream_matches(positions, self.collision.positions())
            && stream_matches(normals, self.collision.normals())
            && indices
                .iter()
                .zip(flatten(self.collision.indices()))
                .all(|(left, right)| *left == right)
            && dc_collision_pool_fingerprint(positions, normals, indices) == self.pool_fingerprint
    }

    /// The top of the collision surface above `xz`, as a downward ray sees it.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionError::NonFiniteCoordinate`] for a non-finite query and
    /// [`TerrainCollisionError::OutsideSurface`] when no triangle covers `xz`.
    pub fn height_at(&self, xz: [f64; 2]) -> Result<CollisionHeightSample, TerrainCollisionError> {
        self.collision.collision_height_at(xz)
    }

    /// The nearest ray hit of the collision surface.
    ///
    /// # Errors
    ///
    /// The errors of [`TerrainCollision::collision_raycast`].
    pub fn raycast(
        &self,
        ray: &SurfaceRay,
        t_max: f64,
    ) -> Result<Option<CollisionRayHit>, TerrainCollisionError> {
        self.collision.collision_raycast(ray, t_max)
    }

    /// The closest point of the collision surface to `point`.
    ///
    /// # Errors
    ///
    /// [`TerrainCollisionError::NonFiniteCoordinate`] for a non-finite point,
    /// [`TerrainCollisionError::EmptyGeometry`] for an empty pool and
    /// [`TerrainCollisionError::IndexOutOfRange`] for a broken index stream.
    pub fn closest_point(
        &self,
        point: [f64; 3],
    ) -> Result<DcCollisionClosestPoint, TerrainCollisionError> {
        if !point.iter().all(|value| value.is_finite()) {
            return Err(TerrainCollisionError::NonFiniteCoordinate);
        }
        if self.collision.indices().is_empty() {
            return Err(TerrainCollisionError::EmptyGeometry);
        }
        let mut best: Option<(f64, u32, [f64; 3])> = None;
        for (index, corners) in self.collision.indices().iter().enumerate() {
            let mut triangle = [[0.0_f64; 3]; 3];
            for (slot, corner) in corners.iter().enumerate() {
                let position = self
                    .collision
                    .positions()
                    .get(*corner as usize)
                    .ok_or(TerrainCollisionError::IndexOutOfRange)?;
                triangle[slot] = position.map(f64::from);
            }
            let candidate = closest_on_triangle(point, triangle);
            let distance = squared_distance(point, candidate);
            let better = match best {
                None => true,
                Some((current, triangle_index, _)) => {
                    distance < current || (distance == current && (index as u32) < triangle_index)
                }
            };
            if better {
                best = Some((distance, index as u32, candidate));
            }
        }
        match best {
            Some((distance, triangle, position)) => Ok(DcCollisionClosestPoint {
                triangle,
                position,
                distance: libm::sqrt(distance),
            }),
            None => Err(TerrainCollisionError::EmptyGeometry),
        }
    }
}

/// The 64 bit word a dual-contoured display pool must match.
///
/// FNV-1a over the vertex count, every position and normal bit, the triangle
/// count and every index. The render side computes it over the buffer it
/// uploads and compares it with
/// [`DcCollisionLodRepresentation::pool_fingerprint`]; equal words mean the
/// collision geometry and the drawn geometry are the same triangles.
#[must_use]
pub fn dc_collision_pool_fingerprint(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> u64 {
    let mut hash = fold(FNV_OFFSET, DC_COLLISION_FORMAT_TAG);
    hash = fold(hash, positions.len() as u64);
    for position in positions {
        for axis in position {
            hash = fold(hash, u64::from(axis.to_bits()));
        }
    }
    hash = fold(hash, normals.len() as u64);
    for normal in normals {
        for axis in normal {
            hash = fold(hash, u64::from(axis.to_bits()));
        }
    }
    hash = fold(hash, indices.len() as u64);
    for index in indices {
        hash = fold(hash, u64::from(*index));
    }
    hash
}

/// Adopts a dual-contoured display pool as the collision geometry of one region.
///
/// `positions`, `normals` and `indices` are the streams the region draws,
/// *including* any [`DcMultiLevelTransition`](crate::dc_lod_multilevel::DcMultiLevelTransition)
/// band stitched onto their boundary. The returned representation owns a copy
/// and the LOD is [`TileKey::level`] of `tile`, so the collision LOD cannot
/// disagree with the display LOD.
///
/// Admission runs in a fixed order and touches no allocation until every bound
/// holds: budget validity, LOD, stream shapes, counts against the four budgets,
/// finiteness, coordinate range, index range, and triangle area. Only then are
/// the three streams reserved and copied, exported, and *re-verified* against the
/// input bit for bit.
///
/// # Errors
///
/// [`DcCollisionLodError`] for an invalid budget, an out-of-range LOD, a
/// mismatched or empty stream, an out-of-range coordinate or index, a degenerate
/// triangle, an exceeded budget, a failed reservation, or a pool that the export
/// did not reproduce verbatim. Nothing is published on error.
pub fn build_dc_collision_lod(
    tile: TileKey,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    limits: DcCollisionLodLimits,
) -> Result<DcCollisionLodRepresentation, DcCollisionLodError> {
    if !limits.is_valid() {
        return Err(DcCollisionLodError::LimitsInvalid);
    }
    let lod = u32::from(tile.level());
    if lod > limits.max_lod {
        return Err(DcCollisionLodError::LodOutOfRange {
            lod,
            limit: limits.max_lod,
        });
    }
    if positions.len() != normals.len() {
        return Err(DcCollisionLodError::AttributeMismatch {
            positions: positions.len(),
            normals: normals.len(),
        });
    }
    if !indices.len().is_multiple_of(3) {
        return Err(DcCollisionLodError::TriangleStreamMismatch {
            indices: indices.len(),
        });
    }
    let vertices = positions.len();
    let triangles = indices.len() / 3;
    if vertices == 0 || triangles == 0 {
        return Err(DcCollisionLodError::EmptyGeometry);
    }
    let bytes = triangles
        .checked_mul(DC_COLLISION_TRIANGLE_BYTES)
        .and_then(|value| {
            vertices
                .checked_mul(DC_COLLISION_VERTEX_BYTES)
                .and_then(|vertices| vertices.checked_add(value))
        })
        .ok_or(DcCollisionLodError::SizeOverflow)?;
    let work_units = triangles
        .checked_mul(DC_COLLISION_TRIANGLE_WORK)
        .and_then(|value| vertices.checked_add(value))
        .ok_or(DcCollisionLodError::SizeOverflow)?;
    if vertices > limits.max_vertices {
        return Err(DcCollisionLodError::VertexLimit {
            needed: vertices,
            limit: limits.max_vertices,
        });
    }
    if triangles > limits.max_triangles {
        return Err(DcCollisionLodError::TriangleLimit {
            needed: triangles,
            limit: limits.max_triangles,
        });
    }
    if bytes > limits.max_bytes {
        return Err(DcCollisionLodError::ByteLimit {
            needed: bytes,
            limit: limits.max_bytes,
        });
    }
    if work_units > limits.max_work_units {
        return Err(DcCollisionLodError::WorkLimit {
            needed: work_units,
            limit: limits.max_work_units,
        });
    }
    // Every bound holds; the pre-pass below still allocates nothing, so a
    // rejection here leaves the caller with no partial representation either.
    for (index, position) in positions.iter().enumerate() {
        for axis in position {
            check_coordinate(*axis, index, limits.max_abs_coordinate)?;
        }
    }
    for (index, normal) in normals.iter().enumerate() {
        if !normal.iter().all(|axis| axis.is_finite()) {
            return Err(DcCollisionLodError::NonFiniteAttribute { index });
        }
    }
    for (index, value) in indices.iter().enumerate() {
        if *value as usize >= vertices {
            return Err(DcCollisionLodError::IndexOutOfRange {
                index,
                value: *value,
                vertices,
            });
        }
    }
    for (triangle, corners) in indices.chunks_exact(3).enumerate() {
        let [a, b, c] = [corners[0], corners[1], corners[2]];
        let corners = [a, b, c].map(|corner| positions[corner as usize].map(f64::from));
        if triangle_area(corners) == 0.0 {
            return Err(DcCollisionLodError::DegenerateTriangle { triangle });
        }
    }
    // Only now, with every bound cleared, is the first element allocated.
    let pool_positions = copy_stream(positions)?;
    let pool_normals = copy_stream(normals)?;
    let pool_indices = copy_indices(indices)?;
    let surface = RegionSurface::dual_contouring(tile, pool_positions, pool_normals, pool_indices)
        .map_err(DcCollisionLodError::Transition)?;
    let export_limits = CollisionExportLimits::new(
        limits.max_vertices,
        limits.max_triangles,
        limits.max_bytes,
        limits.max_work_units,
        limits.max_abs_coordinate,
    );
    let collision = export_collision(
        core::slice::from_ref(&surface),
        &[],
        CollisionFormat::TriangleSoup,
        export_limits,
    )
    .map_err(DcCollisionLodError::Collision)?;
    // The export is only trusted once it reproduces the input word for word.
    if collision.vertex_count() != vertices {
        return Err(DcCollisionLodError::PoolCompacted {
            display: vertices,
            collision: collision.vertex_count(),
        });
    }
    if collision.triangle_count() != triangles {
        return Err(DcCollisionLodError::PoolMismatch {
            index: collision.triangle_count(),
        });
    }
    if let Some(index) = first_stream_difference(positions, collision.positions()) {
        return Err(DcCollisionLodError::PoolMismatch { index });
    }
    if let Some(index) = first_stream_difference(normals, collision.normals()) {
        return Err(DcCollisionLodError::PoolMismatch {
            index: positions.len() * 3 + index,
        });
    }
    if let Some(index) = first_index_difference(indices, collision.indices()) {
        return Err(DcCollisionLodError::PoolMismatch {
            index: (positions.len() + normals.len()) * 3 + index,
        });
    }
    let stats = DcCollisionLodStats {
        vertices: collision.vertex_count(),
        triangles: collision.triangle_count(),
        bytes,
        work_units,
        compacted_vertices: collision.stats().compacted_vertices,
    };
    let pool_fingerprint = dc_collision_pool_fingerprint(positions, normals, indices);
    let fingerprint = representation_fingerprint(tile, lod, &collision, pool_fingerprint);
    Ok(DcCollisionLodRepresentation {
        tile,
        lod,
        collision,
        stats,
        fingerprint,
        pool_fingerprint,
    })
}

/// One committed dual-contoured collision representation.
///
/// [`active`](Self::active) is not an `Option`: a committed state always holds a
/// queryable representation, so a consumer can never observe "no collision
/// geometry" as a result of a *switch*. A refused
/// [`replace`](Self::replace) leaves every fingerprint bit as it was.
#[derive(Clone, Debug)]
pub struct DcCollisionLodState {
    active: DcCollisionLodRepresentation,
}

impl DcCollisionLodState {
    /// Commits `active` as the first representation.
    #[must_use]
    pub const fn new(active: DcCollisionLodRepresentation) -> Self {
        Self { active }
    }

    /// The committed representation.
    #[must_use]
    pub const fn active(&self) -> &DcCollisionLodRepresentation {
        &self.active
    }

    /// The committed representation's fingerprint.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.active.fingerprint
    }

    /// Takes the committed representation out of the state.
    #[must_use]
    pub fn into_active(self) -> DcCollisionLodRepresentation {
        self.active
    }

    /// Replaces the committed representation, single point of commitment.
    ///
    /// The budget of the incoming representation is checked first and both
    /// mutations that follow are infallible, so either the previous
    /// representation is still installed or the new one is - never neither.
    ///
    /// # Errors
    ///
    /// [`DcCollisionLodError`] for an invalid budget or an incoming
    /// representation outside it. The state is untouched.
    pub fn replace(
        &mut self,
        next: DcCollisionLodRepresentation,
        limits: DcCollisionLodLimits,
    ) -> Result<DcCollisionLodReceipt, DcCollisionLodError> {
        if !limits.is_valid() {
            return Err(DcCollisionLodError::LimitsInvalid);
        }
        let stats = next.stats();
        if stats.vertices > limits.max_vertices {
            return Err(DcCollisionLodError::VertexLimit {
                needed: stats.vertices,
                limit: limits.max_vertices,
            });
        }
        if stats.triangles > limits.max_triangles {
            return Err(DcCollisionLodError::TriangleLimit {
                needed: stats.triangles,
                limit: limits.max_triangles,
            });
        }
        if stats.bytes > limits.max_bytes {
            return Err(DcCollisionLodError::ByteLimit {
                needed: stats.bytes,
                limit: limits.max_bytes,
            });
        }
        if stats.work_units > limits.max_work_units {
            return Err(DcCollisionLodError::WorkLimit {
                needed: stats.work_units,
                limit: limits.max_work_units,
            });
        }
        let previous = self.active.fingerprint;
        let previous_lod = self.active.lod;
        let previous_tile = self.active.tile;
        let next_fingerprint = next.fingerprint;
        let next_lod = next.lod;
        let receipt = DcCollisionLodReceipt {
            previous,
            current: next_fingerprint,
            previous_tile,
            previous_lod,
            current_lod: next_lod,
            vertices: stats.vertices,
            triangles: stats.triangles,
            bytes: stats.bytes,
            work_units: stats.work_units,
        };
        // Single point of commitment: one infallible move, nothing between.
        self.active = next;
        Ok(receipt)
    }
}

/// What one [`DcCollisionLodState::replace`] changed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcCollisionLodReceipt {
    /// Fingerprint of the representation that was replaced.
    pub previous: u64,
    /// Fingerprint of the representation now installed.
    pub current: u64,
    /// Tile of the replaced representation.
    pub previous_tile: TileKey,
    /// LOD of the replaced representation.
    pub previous_lod: u32,
    /// LOD of the installed representation.
    pub current_lod: u32,
    /// Vertices of the installed representation.
    pub vertices: usize,
    /// Triangles of the installed representation.
    pub triangles: usize,
    /// Bytes of the installed representation.
    pub bytes: usize,
    /// Work units the installed representation cost.
    pub work_units: usize,
}

impl DcCollisionLodReceipt {
    /// Whether the replace also moved the LOD.
    #[must_use]
    pub const fn switched_lod(&self) -> bool {
        self.previous_lod != self.current_lod
    }
}

/// Errors of the dual-contoured collision layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DcCollisionLodError {
    /// A budget is zero, negative, or not finite.
    LimitsInvalid,
    /// The tile level exceeds [`DcCollisionLodLimits::max_lod`].
    LodOutOfRange {
        /// The tile level.
        lod: u32,
        /// The admitted maximum.
        limit: u32,
    },
    /// The pool has no vertex or no triangle.
    EmptyGeometry,
    /// Positions and normals have different lengths.
    AttributeMismatch {
        /// Length of the position stream.
        positions: usize,
        /// Length of the normal stream.
        normals: usize,
    },
    /// The index stream is not a multiple of three.
    TriangleStreamMismatch {
        /// Length of the index stream.
        indices: usize,
    },
    /// A stream holds a non-finite value.
    NonFiniteAttribute {
        /// Element index.
        index: usize,
    },
    /// A coordinate is outside [`DcCollisionLodLimits::max_abs_coordinate`].
    CoordinateRange {
        /// Element index.
        index: usize,
        /// The offending coordinate.
        value: f32,
        /// The admitted maximum.
        limit: f32,
    },
    /// A triangle names a vertex that does not exist.
    IndexOutOfRange {
        /// Element index in the index stream.
        index: usize,
        /// The offending index.
        value: u32,
        /// Number of vertices in the pool.
        vertices: usize,
    },
    /// A triangle has zero area.
    DegenerateTriangle {
        /// Triangle index.
        triangle: usize,
    },
    /// [`DcCollisionLodLimits::max_vertices`] was exceeded.
    VertexLimit {
        /// The count that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// [`DcCollisionLodLimits::max_triangles`] was exceeded.
    TriangleLimit {
        /// The count that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// [`DcCollisionLodLimits::max_bytes`] was exceeded.
    ByteLimit {
        /// The size that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// [`DcCollisionLodLimits::max_work_units`] was exceeded.
    WorkLimit {
        /// The work that was needed.
        needed: usize,
        /// The admitted maximum.
        limit: usize,
    },
    /// A count or size overflowed `usize`.
    SizeOverflow,
    /// A buffer could not be reserved.
    AllocationFailed,
    /// The export dropped vertices, so the pool is not the display pool.
    PoolCompacted {
        /// Vertices the display stream holds.
        display: usize,
        /// Vertices the export kept.
        collision: usize,
    },
    /// The export did not reproduce the display stream bit for bit.
    PoolMismatch {
        /// Ordinal of the first differing element of the flattened streams.
        index: usize,
    },
    /// The representation switch layer refused the surface.
    Transition(RepresentationTransitionError),
    /// The collision export refused the surface.
    Collision(TerrainCollisionError),
}

impl fmt::Display for DcCollisionLodError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitsInvalid => write!(formatter, "a dual-contoured collision limit is invalid"),
            Self::LodOutOfRange { lod, limit } => {
                write!(formatter, "tile level {lod} exceeds the admitted {limit}")
            }
            Self::EmptyGeometry => write!(formatter, "the pool has no triangle"),
            Self::AttributeMismatch { positions, normals } => {
                write!(formatter, "{positions} positions against {normals} normals")
            }
            Self::TriangleStreamMismatch { indices } => {
                write!(formatter, "{indices} indices are not a multiple of three")
            }
            Self::NonFiniteAttribute { index } => {
                write!(formatter, "attribute {index} is not finite")
            }
            Self::CoordinateRange {
                index,
                value,
                limit,
            } => write!(
                formatter,
                "coordinate {value} at {index} is outside +-{limit}"
            ),
            Self::IndexOutOfRange {
                index,
                value,
                vertices,
            } => write!(
                formatter,
                "index {value} at {index} names no vertex of {vertices}"
            ),
            Self::DegenerateTriangle { triangle } => {
                write!(formatter, "triangle {triangle} has zero area")
            }
            Self::VertexLimit { needed, limit } => {
                write!(formatter, "{needed} vertices exceed the admitted {limit}")
            }
            Self::TriangleLimit { needed, limit } => {
                write!(formatter, "{needed} triangles exceed the admitted {limit}")
            }
            Self::ByteLimit { needed, limit } => {
                write!(formatter, "{needed} bytes exceed the admitted {limit}")
            }
            Self::WorkLimit { needed, limit } => {
                write!(formatter, "{needed} work units exceed the admitted {limit}")
            }
            Self::SizeOverflow => write!(formatter, "a count overflowed usize"),
            Self::AllocationFailed => write!(formatter, "a buffer could not be reserved"),
            Self::PoolCompacted { display, collision } => write!(
                formatter,
                "the export kept {collision} of {display} display vertices"
            ),
            Self::PoolMismatch { index } => {
                write!(formatter, "the exported pool differs at element {index}")
            }
            Self::Transition(error) => {
                write!(formatter, "representation switch error: {error:?}")
            }
            Self::Collision(error) => write!(formatter, "collision export error: {error}"),
        }
    }
}

impl From<RepresentationTransitionError> for DcCollisionLodError {
    fn from(error: RepresentationTransitionError) -> Self {
        Self::Transition(error)
    }
}

impl From<TerrainCollisionError> for DcCollisionLodError {
    fn from(error: TerrainCollisionError) -> Self {
        Self::Collision(error)
    }
}

/// Refuses a coordinate that is not finite or outside the admitted range.
fn check_coordinate(value: f32, index: usize, limit: f32) -> Result<(), DcCollisionLodError> {
    if !value.is_finite() {
        return Err(DcCollisionLodError::NonFiniteAttribute { index });
    }
    if value.abs() > limit {
        return Err(DcCollisionLodError::CoordinateRange {
            index,
            value,
            limit,
        });
    }
    Ok(())
}

/// Twice the area of a triangle, in the `f64` arithmetic the export uses.
fn triangle_area([a, b, c]: [[f64; 3]; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    libm::sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2])
}

/// Copies a `[f32; 3]` stream, reporting a failed reservation instead of aborting.
fn copy_stream(stream: &[[f32; 3]]) -> Result<Vec<[f32; 3]>, DcCollisionLodError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(stream.len())
        .map_err(|_| DcCollisionLodError::AllocationFailed)?;
    copy.extend_from_slice(stream);
    Ok(copy)
}

/// Copies an index stream, reporting a failed reservation instead of aborting.
fn copy_indices(indices: &[u32]) -> Result<Vec<u32>, DcCollisionLodError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(indices.len())
        .map_err(|_| DcCollisionLodError::AllocationFailed)?;
    copy.extend_from_slice(indices);
    Ok(copy)
}

/// Flattens a corner stream, so a comparison does not need a buffer.
fn flatten(corners: &[[u32; 3]]) -> impl Iterator<Item = u32> + '_ {
    corners.iter().flat_map(|corner| corner.iter().copied())
}

/// Whether two `[f32; 3]` streams are bit for bit equal.
fn stream_matches(left: &[[f32; 3]], right: &[[f32; 3]]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.iter()
                .zip(right)
                .all(|(left, right)| left.to_bits() == right.to_bits())
        })
}

/// The ordinal of the first differing element, or `None` when bit for bit equal.
fn first_stream_difference(left: &[[f32; 3]], right: &[[f32; 3]]) -> Option<usize> {
    if left.len() != right.len() {
        return Some(left.len().min(right.len()));
    }
    let mut ordinal = 0;
    for (left, right) in left.iter().zip(right) {
        for (left, right) in left.iter().zip(right) {
            if left.to_bits() != right.to_bits() {
                return Some(ordinal);
            }
            ordinal += 1;
        }
    }
    None
}

/// The ordinal of the first differing corner, or `None` when bit for bit equal.
fn first_index_difference(left: &[u32], right: &[[u32; 3]]) -> Option<usize> {
    let count = right.len() * 3;
    if left.len() != count {
        return Some(left.len().min(count));
    }
    for (ordinal, (left, right)) in left.iter().zip(flatten(right)).enumerate() {
        if *left != right {
            return Some(ordinal);
        }
    }
    None
}

/// The representation fingerprint: contract version, tile, LOD, counts, the pool
/// word, and every adopted bit.
fn representation_fingerprint(
    tile: TileKey,
    lod: u32,
    collision: &TerrainCollision,
    pool_fingerprint: u64,
) -> u64 {
    let mut hash = fold(FNV_OFFSET, u64::from(TERRAIN_COLLISION_DC_VERSION));
    hash = fold(hash, DC_COLLISION_FORMAT_TAG);
    hash = fold(hash, tile.face() as u64);
    hash = fold(hash, u64::from(tile.level()));
    hash = fold(hash, u64::from(tile.x()));
    hash = fold(hash, u64::from(tile.y()));
    hash = fold(hash, u64::from(lod));
    hash = fold(hash, collision.vertex_count() as u64);
    hash = fold(hash, collision.triangle_count() as u64);
    hash = fold(hash, pool_fingerprint);
    for position in collision.positions() {
        for axis in position {
            hash = fold(hash, u64::from(axis.to_bits()));
        }
    }
    for normal in collision.normals() {
        for axis in normal {
            hash = fold(hash, u64::from(axis.to_bits()));
        }
    }
    for index in flatten(collision.indices()) {
        hash = fold(hash, u64::from(index));
    }
    hash
}
