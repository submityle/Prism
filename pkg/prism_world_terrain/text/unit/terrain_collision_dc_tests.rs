//! Unit tests for the dual-contouring collision representation.
//!
//! Every claim is checked from the outside, through the public ABI, against an
//! oracle the test builds itself:
//!
//! * the collision triangle pool **is** the display pool bit for bit — same
//!   positions, same normals, same indices, nothing compacted — so the declared
//!   deviation is exactly `0.0` rather than merely small;
//! * [`DcCollisionLodRepresentation::height_at`] agrees with an independent ray
//!   casting oracle over the whole footprint at every admitted LOD; the residue
//!   belongs to the second implementation, not to the representation;
//! * `raycast` returns the top surface and `closest_point` agrees with a
//!   brute-force oracle on the same pool;
//! * every budget refuses one unit short of the exact requirement, before the
//!   first allocation, and a refused [`DcCollisionLodState::replace`] leaves the
//!   fingerprint unchanged;
//! * two builds of the same input are bit-identical, and two different inputs
//!   get two different fingerprints;
//! * a multi-level seam band appended to the display stream is part of the
//!   collision pool, so a query cannot fall through the seam, while the same
//!   query against the un-stitched base mesh misses — the hole is real and the
//!   band is what closes it.

use super::*;
use alloc::vec::Vec;
extern crate std;

/// The tile every fixture in this file uses unless a test says otherwise.
const LEVEL: u8 = 3;
/// The `f64` residue of comparing two *different* height implementations.
///
/// The representation's own error is zero (the pools are equal bit for bit);
/// this bound covers only the difference between a downward ray and this file's
/// Möller–Trumbore sweep over coordinates of `+-8 m`, which is a few `1e-15 m`.
const ORACLE_RESIDUE: f64 = 1e-9;
/// The residue of a ray whose origin has to cross `f32`.
///
/// [`SurfaceRay`] stores `f32` origins, so a ray at `x = 1.6` starts within half
/// an `f32` ulp of the intended column. Over these slopes that moves the hit by
/// a few `1e-7 m`, which is still four orders of magnitude below any geometric
/// error a seam could hide.
const RAY_RESIDUE: f64 = 1e-5;

/// A test failure: either the code under test rejected something it should have
/// accepted, or an invariant does not hold.
enum TestError {
    /// The representation builder rejected an input the test expected it to
    /// accept.
    Dc(DcCollisionLodError),
    /// A query failed.
    Collision(TerrainCollisionError),
    /// The seam stitcher rejected a rail the test built.
    MultiLevel(DcMultiLevelError),
    /// A rail rejected its own vertices.
    Transition(DcTransitionError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
    /// The builder failed with a variant other than the one expected.
    WrongVariant(&'static str, DcCollisionLodError),
}

// The runtime prints a failing test's `Debug` output, so the message carries the
// underlying error instead of a bare variant name.
impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Dc(error) => write!(formatter, "representation error: {error}"),
            Self::Collision(error) => write!(formatter, "collision error: {error}"),
            Self::MultiLevel(error) => write!(formatter, "multi-level error: {error:?}"),
            Self::Transition(error) => write!(formatter, "transition error: {error:?}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
            Self::WrongVariant(expected, actual) => {
                write!(formatter, "expected {expected}, got {actual}")
            }
        }
    }
}

impl From<DcCollisionLodError> for TestError {
    fn from(error: DcCollisionLodError) -> Self {
        Self::Dc(error)
    }
}

impl From<TerrainCollisionError> for TestError {
    fn from(error: TerrainCollisionError) -> Self {
        Self::Collision(error)
    }
}

impl From<DcMultiLevelError> for TestError {
    fn from(error: DcMultiLevelError) -> Self {
        Self::MultiLevel(error)
    }
}

impl From<DcTransitionError> for TestError {
    fn from(error: DcTransitionError) -> Self {
        Self::Transition(error)
    }
}

/// Returns `Err(Invariant)` when `condition` is false.
fn invariant(condition: bool, message: &'static str) -> Result<(), TestError> {
    if condition {
        Ok(())
    } else {
        Err(TestError::Invariant(message))
    }
}

/// Requires that `result` failed with a variant `matches` accepts.
fn require_dc_error(
    result: Result<DcCollisionLodRepresentation, DcCollisionLodError>,
    matches: impl Fn(&DcCollisionLodError) -> bool,
    expected: &'static str,
) -> Result<(), TestError> {
    match result {
        Ok(_) => Err(TestError::Invariant(expected)),
        Err(error) if matches(&error) => Ok(()),
        Err(error) => Err(TestError::WrongVariant(expected, error)),
    }
}

/// The height at a lattice node.
///
/// Every factor is a dyadic rational and every product stays below `2^24`, so
/// the value is exactly representable in `f32` and the fixtures are bit
/// reproducible on any target.
fn node_height(x: usize, z: usize) -> f32 {
    let x = x as f32;
    let z = z as f32;
    let ridge = x * 0.25 - z * 0.125;
    let bump = x * z * 0.0625;
    ridge + bump - 1.0
}

/// A `+-0.25 m` lateral displacement of a lattice node, zero on the border ring.
///
/// The displacement is what makes the soup *not* a heightfield lattice: no
/// interior vertex sits above its own `(x, z)`, so a passing test cannot be
/// explained by accidentally reusing the lattice code path.
fn node_jitter(x: usize, z: usize, side: usize) -> (f32, f32) {
    if x == 0 || z == 0 || x + 1 == side || z + 1 == side {
        return (0.0, 0.0);
    }
    let first = ((x * 7 + z * 13) % 5) as f32;
    let second = ((x * 11 + z * 3) % 5) as f32;
    ((first - 2.0) * 0.125, (second - 2.0) * 0.125)
}

/// The `+y`-biased normal of a lattice node, from central differences.
fn node_normal(x: usize, z: usize, side: usize) -> [f32; 3] {
    let west = node_height(x.saturating_sub(1), z);
    let east = node_height((x + 1).min(side - 1), z);
    let south = node_height(x, z.saturating_sub(1));
    let north = node_height(x, (z + 1).min(side - 1));
    let vector = [west - east, 2.0, south - north];
    let length = libm::sqrtf(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);
    if length > 0.0 {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// The tile of a fixture at `level`.
fn tile_at(level: u8) -> Result<TileKey, TestError> {
    TileKey::new(CubeFace::PositiveZ, level, 0, 0).map_err(|_| TestError::Invariant("valid tile"))
}

/// A dual-contoured looking soup on a unit lattice with jittered vertices.
struct Pool {
    /// Vertex positions, `z * side + x` before jitter.
    positions: Vec<[f32; 3]>,
    /// Vertex normals, parallel to `positions`.
    normals: Vec<[f32; 3]>,
    /// Triangle corners.
    indices: Vec<u32>,
    /// Vertices per side.
    side: usize,
}

impl Pool {
    /// Builds the fixture at `level` over `[0, side-1]^2`.
    fn new(level: u8) -> Self {
        let side = (1_usize << u32::from(level)) + 1;
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        for z in 0..side {
            for x in 0..side {
                let (dx, dz) = node_jitter(x, z, side);
                positions.push([x as f32 + dx, node_height(x, z), z as f32 + dz]);
                normals.push(node_normal(x, z, side));
            }
        }
        let mut indices: Vec<u32> = Vec::new();
        for z in 0..side - 1 {
            for x in 0..side - 1 {
                let base = (z * side + x) as u32;
                let right = base + 1;
                let below = base + side as u32;
                let below_right = below + 1;
                indices.extend_from_slice(&[base, right, below]);
                indices.extend_from_slice(&[right, below_right, below]);
            }
        }
        Self {
            positions,
            normals,
            indices,
            side,
        }
    }

    /// The exact budgets this fixture needs, with every field tight.
    fn exact_limits(&self, level: u8) -> DcCollisionLodLimits {
        let vertices = self.positions.len();
        let triangles = self.indices.len() / 3;
        DcCollisionLodLimits::new(
            vertices,
            triangles,
            DC_COLLISION_VERTEX_BYTES * vertices + DC_COLLISION_TRIANGLE_BYTES * triangles,
            vertices + 4 * triangles,
            1.0e6,
            u32::from(level),
        )
    }

    /// Budgets no fixture in this file reaches.
    fn loose_limits(level: u8) -> DcCollisionLodLimits {
        DcCollisionLodLimits::new(1 << 22, 1 << 22, 1 << 28, 1 << 26, 1.0e6, u32::from(level))
    }

    /// Builds the representation of this pool.
    fn build(&self, level: u8) -> Result<DcCollisionLodRepresentation, TestError> {
        Ok(build_dc_collision_lod(
            tile_at(level)?,
            &self.positions,
            &self.normals,
            &self.indices,
            Self::loose_limits(level),
        )?)
    }

    /// The bits of every position, for bitwise comparisons.
    fn position_bits(&self) -> Vec<u32> {
        let mut bits = Vec::new();
        for position in &self.positions {
            for axis in position {
                bits.push(axis.to_bits());
            }
        }
        bits
    }

    /// The bits of every normal.
    fn normal_bits(&self) -> Vec<u32> {
        let mut bits = Vec::new();
        for normal in &self.normals {
            for axis in normal {
                bits.push(axis.to_bits());
            }
        }
        bits
    }
}

/// The height a representation reports, or a test failure.
fn height_of(
    representation: &DcCollisionLodRepresentation,
    xz: [f64; 2],
) -> Result<f64, TestError> {
    Ok(representation.height_at(xz)?.height())
}

/// An independent top-surface oracle: sweep every triangle with
/// Möller–Trumbore from `y = +1e3` downwards and keep the nearest hit.
///
/// This shares no arithmetic with the module's Woop-style traversal, so
/// agreement is evidence rather than a tautology.
fn oracle_height(positions: &[[f32; 3]], indices: &[u32], xz: [f64; 2]) -> Option<f64> {
    let origin = [xz[0], 1.0e3, xz[1]];
    let direction = [0.0, -1.0, 0.0];
    let mut best: Option<f64> = None;
    let mut corner = 0;
    while corner + 2 < indices.len() {
        let a = positions.get(indices[corner] as usize).copied();
        let b = positions.get(indices[corner + 1] as usize).copied();
        let c = positions.get(indices[corner + 2] as usize).copied();
        if let (Some(a), Some(b), Some(c)) = (a, b, c) {
            let a = a.map(f64::from);
            let b = b.map(f64::from);
            let c = c.map(f64::from);
            let edge1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let edge2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let pvec = [
                direction[1] * edge2[2] - direction[2] * edge2[1],
                direction[2] * edge2[0] - direction[0] * edge2[2],
                direction[0] * edge2[1] - direction[1] * edge2[0],
            ];
            let determinant = edge1[0] * pvec[0] + edge1[1] * pvec[1] + edge1[2] * pvec[2];
            if determinant != 0.0 {
                let inverse = 1.0 / determinant;
                let tvec = [origin[0] - a[0], origin[1] - a[1], origin[2] - a[2]];
                let u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inverse;
                if (0.0..=1.0).contains(&u) {
                    let qvec = [
                        tvec[1] * edge1[2] - tvec[2] * edge1[1],
                        tvec[2] * edge1[0] - tvec[0] * edge1[2],
                        tvec[0] * edge1[1] - tvec[1] * edge1[0],
                    ];
                    let v =
                        (direction[0] * qvec[0] + direction[1] * qvec[1] + direction[2] * qvec[2])
                            * inverse;
                    if v >= 0.0 && u + v <= 1.0 {
                        let t = (edge2[0] * qvec[0] + edge2[1] * qvec[1] + edge2[2] * qvec[2])
                            * inverse;
                        if t > 0.0 {
                            let height = origin[1] - t;
                            best = match best {
                                Some(current) if current >= height => Some(current),
                                _ => Some(height),
                            };
                        }
                    }
                }
            }
        }
        corner += 3;
    }
    best
}

/// The corner points of triangle `index`, in `f64`.
fn triangle_of(collision: &TerrainCollision, index: u32) -> Result<[[f64; 3]; 3], TestError> {
    let corners = collision
        .collision_triangle(index)
        .map_err(|_| TestError::Invariant("triangle exists"))?;
    let mut converted = [[0.0; 3]; 3];
    for (slot, corner) in corners.iter().enumerate() {
        converted[slot] = corner.map(f64::from);
    }
    Ok(converted)
}

/// The closest point of a triangle to `point`, brute force over the mesh.
fn oracle_closest(collision: &TerrainCollision, point: [f64; 3]) -> Result<(u32, f64), TestError> {
    let mut best: Option<(u32, f64)> = None;
    for index in 0..collision.triangle_count() as u32 {
        let corners = triangle_of(collision, index)?;
        let distance = point_triangle_distance(point, corners);
        best = match best {
            Some((_, current)) if current <= distance => best,
            _ => Some((index, distance)),
        };
    }
    best.ok_or(TestError::Invariant("the mesh has a triangle"))
}

/// A brute-force point-to-triangle distance, independent of the module's own.
fn point_triangle_distance(point: [f64; 3], corners: [[f64; 3]; 3]) -> f64 {
    let plane = plane_distance(point, corners);
    let mut best = plane;
    for edge in 0..3 {
        let start = corners[edge];
        let end = corners[(edge + 1) % 3];
        best = best.min(point_segment_distance(point, start, end));
    }
    for corner in corners {
        best = best.min(distance(point, corner));
    }
    best
}

/// The distance from `point` to the triangle's plane.
fn plane_distance(point: [f64; 3], corners: [[f64; 3]; 3]) -> f64 {
    let first = [
        corners[1][0] - corners[0][0],
        corners[1][1] - corners[0][1],
        corners[1][2] - corners[0][2],
    ];
    let second = [
        corners[2][0] - corners[0][0],
        corners[2][1] - corners[0][1],
        corners[2][2] - corners[0][2],
    ];
    let normal = [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ];
    let length = length_of(normal);
    if length == 0.0 {
        return f64::MAX;
    }
    let offset = [
        point[0] - corners[0][0],
        point[1] - corners[0][1],
        point[2] - corners[0][2],
    ];
    let signed = (normal[0] * offset[0] + normal[1] * offset[1] + normal[2] * offset[2]) / length;
    signed.abs()
}

/// The distance from `point` to a segment.
fn point_segment_distance(point: [f64; 3], start: [f64; 3], end: [f64; 3]) -> f64 {
    let direction = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
    let offset = [
        point[0] - start[0],
        point[1] - start[1],
        point[2] - start[2],
    ];
    let squared = length_of(direction);
    if squared == 0.0 {
        return distance(point, start);
    }
    let parameter =
        (direction[0] * offset[0] + direction[1] * offset[1] + direction[2] * offset[2]) / squared;
    let parameter = parameter.clamp(0.0, 1.0);
    distance(
        point,
        [
            start[0] + direction[0] * parameter,
            start[1] + direction[1] * parameter,
            start[2] + direction[2] * parameter,
        ],
    )
}

/// Euclidean length of a vector.
fn length_of(vector: [f64; 3]) -> f64 {
    libm::sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
}

/// Euclidean distance between two points.
fn distance(first: [f64; 3], second: [f64; 3]) -> f64 {
    length_of([
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    ])
}

/// A downward ray from above the mesh.
fn downward(xz: [f64; 2]) -> Result<SurfaceRay, TestError> {
    SurfaceRay::new([xz[0] as f32, 1.0e3, xz[1] as f32], [0.0, -1.0, 0.0])
        .map_err(|_| TestError::Invariant("valid ray"))
}

/// Appends a flat rectangle at `height` to a stream, wound to face `+y`.
fn push_rectangle(
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    indices: &mut Vec<u32>,
    min: [f32; 2],
    max: [f32; 2],
    height: f32,
) {
    let base = positions.len() as u32;
    for corner in [
        [min[0], height, min[1]],
        [max[0], height, max[1]],
        [max[0], height, min[1]],
        [min[0], height, max[1]],
    ] {
        positions.push(corner);
        normals.push([0.0, 1.0, 0.0]);
    }
    indices.extend_from_slice(&[base, base + 1, base + 2]);
    indices.extend_from_slice(&[base, base + 3, base + 1]);
}

/// Drops the vertices no triangle names, keeping the surviving order.
fn compact(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let mut used = alloc::vec![false; positions.len()];
    for index in indices {
        used[*index as usize] = true;
    }
    let mut remap = alloc::vec![u32::MAX; positions.len()];
    let mut kept_positions: Vec<[f32; 3]> = Vec::new();
    let mut kept_normals: Vec<[f32; 3]> = Vec::new();
    for (index, keep) in used.iter().enumerate() {
        if *keep {
            remap[index] = kept_positions.len() as u32;
            kept_positions.push(positions[index]);
            kept_normals.push(normals[index]);
        }
    }
    let kept_indices = indices.iter().map(|index| remap[*index as usize]).collect();
    (kept_positions, kept_normals, kept_indices)
}

/// The two rails of a planar `2^delta:1` seam at `x = -+0.25` spanning `z` in
/// `0..=segments`.
fn seam_rails(
    segments: u32,
    delta: u32,
) -> Result<(DcTransitionRail, DcTransitionRail), TestError> {
    let step = 1u32 << delta;
    let mut coarse: Vec<DcTransitionRailVertex> = Vec::new();
    for index in 0..=segments {
        coarse.push(DcTransitionRailVertex {
            position: [-0.25, 0.0, index as f32],
            normal: [0.0, 1.0, 0.0],
            face_uv: DcFaceParam::new(0, index * step),
        });
    }
    let mut fine: Vec<DcTransitionRailVertex> = Vec::new();
    for index in 0..=segments * step {
        fine.push(DcTransitionRailVertex {
            position: [0.25, 0.0, index as f32 / step as f32],
            normal: [0.0, 1.0, 0.0],
            face_uv: DcFaceParam::new(0, index),
        });
    }
    let coarse = DcTransitionRail::open(coarse)?;
    let fine = DcTransitionRail::open(fine)?;
    Ok((coarse, fine))
}

/// The transition budgets of this file.
fn seam_limits() -> DcMultiLevelLimits {
    DcMultiLevelLimits {
        max_delta: 4,
        max_vertices: 1 << 22,
        max_triangles: 1 << 22,
        max_work_units: 1 << 26,
        max_bytes: 1 << 28,
        max_abs_coordinate: 1.0e6,
    }
}

/// The stitched pool, the un-stitched block positions and normals, the
/// un-stitched index stream, and the number of triangles the blocks contribute.
type BandedPool = (Pool, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>, usize);

/// The display stream of a region that needs a seam: two flat blocks with a
/// `0.5 m` gap, plus the band that closes it.
///
/// Returns the stitched pool, the un-stitched block vertices, the un-stitched
/// index stream, and the number of triangles the blocks contribute.
fn banded_pool(delta: u32) -> Result<BandedPool, TestError> {
    let segments = 4;
    let (coarse, fine) = seam_rails(segments, delta)?;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    push_rectangle(
        &mut positions,
        &mut normals,
        &mut indices,
        [-4.0, 0.0],
        [-0.25, 4.0],
        0.0,
    );
    push_rectangle(
        &mut positions,
        &mut normals,
        &mut indices,
        [0.25, 0.0],
        [4.0, 4.0],
        0.0,
    );
    let block_positions = positions.clone();
    let block_normals = normals.clone();
    let block_indices = indices.clone();
    let block_triangles = indices.len() / 3;
    let band = DcMultiLevelTransition::build(
        DcMultiLevelSeam::new(1, 1 + delta)?,
        &coarse,
        &fine,
        seam_limits(),
    )?;
    let base = positions.len() as u32;
    positions.extend_from_slice(band.positions());
    normals.extend_from_slice(band.normals());
    for index in band.indices() {
        indices.push(base + index);
    }
    let (positions, normals, indices) = compact(&positions, &normals, &indices);
    Ok((
        Pool {
            positions,
            normals,
            indices,
            side: 0,
        },
        block_positions,
        block_normals,
        block_indices,
        block_triangles,
    ))
}

#[test]
fn the_collision_pool_is_the_display_pool_bit_for_bit() -> Result<(), TestError> {
    let pool = Pool::new(LEVEL);
    let representation = pool.build(LEVEL)?;
    let collision = representation.collision();
    invariant(
        representation.verify_pool(&pool.positions, &pool.normals, &pool.indices),
        "the collision pool is the display pool",
    )?;
    invariant(
        collision.vertex_count() == pool.positions.len(),
        "no display vertex is dropped",
    )?;
    invariant(
        collision.triangle_count() == pool.indices.len() / 3,
        "no display triangle is dropped",
    )?;
    invariant(
        representation.stats().compacted_vertices == 0,
        "nothing is compacted, so the pool is verbatim",
    )?;
    invariant(
        representation.height_error_bound() == 0.0,
        "the declared bound is zero, not merely small",
    )?;
    invariant(
        representation.shares_display_pool(),
        "the representation declares the shared pool",
    )?;

    let mut collision_position_bits: Vec<u32> = Vec::new();
    for position in collision.positions() {
        for axis in position {
            collision_position_bits.push(axis.to_bits());
        }
    }
    invariant(
        collision_position_bits == pool.position_bits(),
        "positions are bit-identical and in the same order",
    )?;
    let mut collision_normal_bits: Vec<u32> = Vec::new();
    for normal in collision.normals() {
        for axis in normal {
            collision_normal_bits.push(axis.to_bits());
        }
    }
    invariant(
        collision_normal_bits == pool.normal_bits(),
        "normals are bit-identical and in the same order",
    )?;
    let mut collision_indices: Vec<u32> = Vec::new();
    for triangle in collision.indices() {
        collision_indices.extend_from_slice(triangle);
    }
    invariant(
        collision_indices == pool.indices,
        "the index stream is bit-identical",
    )?;
    // The jitter is not decoration: without it the pool would be a heightfield
    // lattice and the zero deviation could be an accident of shared code.
    let mut off_lattice = 0;
    for (index, position) in pool.positions.iter().enumerate() {
        let x = (index % pool.side) as f32;
        let z = (index / pool.side) as f32;
        if position[0] != x || position[2] != z {
            off_lattice += 1;
        }
    }
    invariant(
        off_lattice > 0,
        "the soup is genuinely off the display lattice",
    )
}

#[test]
fn the_pool_fingerprint_is_the_display_fingerprint() -> Result<(), TestError> {
    let pool = Pool::new(LEVEL);
    let representation = pool.build(LEVEL)?;
    let published = dc_collision_pool_fingerprint(&pool.positions, &pool.normals, &pool.indices);
    invariant(
        published == representation.pool_fingerprint(),
        "the public helper reproduces the representation's pool fingerprint",
    )?;

    // A one-bit change anywhere in the display stream must be visible to the
    // display side, which is the whole point of publishing the fingerprint.
    let mut tampered_normals = pool.normals.clone();
    tampered_normals[7][1] = f32::from_bits(tampered_normals[7][1].to_bits() ^ 1);
    invariant(
        dc_collision_pool_fingerprint(&pool.positions, &tampered_normals, &pool.indices)
            != published,
        "a one-bit normal change changes the fingerprint",
    )?;
    let mut tampered_positions = pool.positions.clone();
    tampered_positions[0][0] = f32::from_bits(tampered_positions[0][0].to_bits() ^ 1);
    invariant(
        dc_collision_pool_fingerprint(&tampered_positions, &pool.normals, &pool.indices)
            != published,
        "a one-bit position change changes the fingerprint",
    )?;
    let mut tampered_indices = pool.indices.clone();
    tampered_indices[3] = tampered_indices[3].wrapping_add(1);
    invariant(
        dc_collision_pool_fingerprint(&pool.positions, &pool.normals, &tampered_indices)
            != published,
        "a one-index change changes the fingerprint",
    )?;
    invariant(
        !representation.verify_pool(&pool.positions, &tampered_normals, &pool.indices),
        "verify_pool rejects a tampered display pool",
    )
}

#[test]
fn the_height_is_the_display_height_over_the_footprint() -> Result<(), TestError> {
    let pool = Pool::new(LEVEL);
    let representation = pool.build(LEVEL)?;
    let span = (pool.side - 1) as f64;
    let mut worst = 0.0_f64;
    let mut samples = 0_usize;
    // 8 x 8 interior samples, strictly inside the footprint, so the border ring
    // (which carries no jitter) cannot be mistaken for a test of the interior.
    for row in 1..9 {
        for column in 1..9 {
            let x = span * f64::from(column) / 9.0;
            let z = span * f64::from(row) / 9.0;
            let reported = height_of(&representation, [x, z])?;
            let expected = oracle_height(&pool.positions, &pool.indices, [x, z])
                .ok_or(TestError::Invariant("the oracle hits the soup"))?;
            let deviation = (reported - expected).abs();
            if deviation > worst {
                worst = deviation;
            }
            samples += 1;
        }
    }
    invariant(samples == 64, "the sweep covers 64 interior samples")?;
    invariant(
        worst <= ORACLE_RESIDUE,
        "the representation and the oracle agree to the oracle's own residue",
    )?;
    // The deviation the representation itself claims is exactly zero, and the
    // residue above is the oracle's, not the representation's: the collision
    // pool and the display pool are the same bits, so no second surface exists
    // to differ from.
    invariant(
        representation.height_error_bound() == 0.0,
        "the representation claims zero, and claims it exactly",
    )
}

#[test]
fn every_admitted_lod_reports_zero_deviation() -> Result<(), TestError> {
    let mut reported = 0_usize;
    for level in 2..=5_u8 {
        let pool = Pool::new(level);
        let representation = pool.build(level)?;
        invariant(
            representation.lod() == u32::from(level),
            "the reported LOD is the tile's level",
        )?;
        invariant(
            representation.verify_pool(&pool.positions, &pool.normals, &pool.indices),
            "the pool is shared at every LOD",
        )?;
        invariant(
            representation.height_error_bound() == 0.0,
            "the deviation is zero at every LOD",
        )?;
        // A query in the middle of the tile must answer at every LOD, which is
        // the property that makes the LOD ladder safe to walk.
        let span = (pool.side - 1) as f64;
        let middle = [span * 0.5, span * 0.5];
        let reported_height = height_of(&representation, middle)?;
        let expected = oracle_height(&pool.positions, &pool.indices, middle).ok_or(
            TestError::Invariant("the oracle hits the middle of the tile"),
        )?;
        invariant(
            (reported_height - expected).abs() <= ORACLE_RESIDUE,
            "the middle of the tile agrees with the oracle at every LOD",
        )?;
        reported += 1;
    }
    invariant(reported == 4, "levels 2 to 5 were all exercised")
}

#[test]
fn the_raycast_returns_the_top_surface_and_the_closest_point_agrees() -> Result<(), TestError> {
    let pool = Pool::new(LEVEL);
    let representation = pool.build(LEVEL)?;
    let span = (pool.side - 1) as f64;
    for row in 1..5 {
        for column in 1..5 {
            let x = span * f64::from(column) / 5.0;
            let z = span * f64::from(row) / 5.0;
            let ray = downward([x, z])?;
            let hit = representation
                .raycast(&ray, 1.0e4)?
                .ok_or(TestError::Invariant("the downward ray hits the soup"))?;
            invariant(
                (hit.position()[0] - x).abs() <= RAY_RESIDUE
                    && (hit.position()[2] - z).abs() <= RAY_RESIDUE,
                "the hit lies on the query's vertical line",
            )?;
            let reported = height_of(&representation, [x, z])?;
            invariant(
                (hit.position()[1] - reported).abs() <= RAY_RESIDUE,
                "raycast and height_at agree on the same column",
            )?;
            // A point on the surface is at distance zero, and the triangle the
            // ray named must be one of the closest ones.
            let closest = representation.closest_point(hit.position())?;
            invariant(
                closest.distance() <= RAY_RESIDUE,
                "a point on the surface is at distance zero",
            )?;
            let (oracle_triangle, oracle_distance) =
                oracle_closest(representation.collision(), hit.position())?;
            invariant(
                (closest.distance() - oracle_distance).abs() <= RAY_RESIDUE,
                "closest_point distance agrees with the brute-force oracle",
            )?;
            invariant(
                closest.triangle() == oracle_triangle
                    || (closest.distance() <= RAY_RESIDUE && oracle_distance <= RAY_RESIDUE),
                "closest_point names a closest triangle",
            )?;
        }
    }
    // A ray that misses must say so, not invent a hit.
    let outside = downward([span + 10.0, span * 0.5])?;
    invariant(
        representation.raycast(&outside, 1.0e4)?.is_none(),
        "a ray outside the foot misses",
    )
}

#[test]
fn every_budget_refuses_one_unit_short_before_allocating() -> Result<(), TestError> {
    let pool = Pool::new(LEVEL);
    let tile = tile_at(LEVEL)?;
    let exact = pool.exact_limits(LEVEL);
    // The exact budgets are admitted ...
    let admitted =
        build_dc_collision_lod(tile, &pool.positions, &pool.normals, &pool.indices, exact)?;
    invariant(
        admitted.stats().vertices == pool.positions.len(),
        "the admitted build keeps every vertex",
    )?;
    invariant(
        admitted.stats().triangles == pool.indices.len() / 3,
        "the admitted build keeps every triangle",
    )?;
    // ... and each of them refused one unit short.
    let short_budgets = [
        (
            DcCollisionLodLimits::new(
                exact.max_vertices - 1,
                exact.max_triangles,
                exact.max_bytes,
                exact.max_work_units,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "the vertex budget",
        ),
        (
            DcCollisionLodLimits::new(
                exact.max_vertices,
                exact.max_triangles - 1,
                exact.max_bytes,
                exact.max_work_units,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "the triangle budget",
        ),
        (
            DcCollisionLodLimits::new(
                exact.max_vertices,
                exact.max_triangles,
                exact.max_bytes - 1,
                exact.max_work_units,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "the byte budget",
        ),
        (
            DcCollisionLodLimits::new(
                exact.max_vertices,
                exact.max_triangles,
                exact.max_bytes,
                exact.max_work_units - 1,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "the work budget",
        ),
    ];
    for (limits, expected) in short_budgets {
        let result =
            build_dc_collision_lod(tile, &pool.positions, &pool.normals, &pool.indices, limits);
        invariant(
            result.is_err(),
            match expected {
                "the vertex budget" => "a vertex budget of one less is refused",
                "the triangle budget" => "a triangle budget of one less is refused",
                "the byte budget" => "a byte budget of one less is refused",
                _ => "a work budget of one less is refused",
            },
        )?;
    }
    // The LOD budget has its own refusal, and it fires before the size checks.
    require_dc_error(
        build_dc_collision_lod(
            tile,
            &pool.positions,
            &pool.normals,
            &pool.indices,
            DcCollisionLodLimits::new(
                exact.max_vertices,
                exact.max_triangles,
                exact.max_bytes,
                exact.max_work_units,
                exact.max_abs_coordinate,
                u32::from(LEVEL) - 1,
            ),
        ),
        |error| matches!(error, DcCollisionLodError::LodOutOfRange { .. }),
        "a LOD budget of one less is refused",
    )?;
    // One unit larger is admitted again, which proves the refusals above were
    // about the budget and not about the fixture.
    let roomy = DcCollisionLodLimits::new(
        exact.max_vertices + 1,
        exact.max_triangles + 1,
        exact.max_bytes + 1,
        exact.max_work_units + 1,
        exact.max_abs_coordinate,
        exact.max_lod,
    );
    invariant(
        build_dc_collision_lod(tile, &pool.positions, &pool.normals, &pool.indices, roomy).is_ok(),
        "one unit of slack admits the same fixture",
    )
}

#[test]
fn a_refused_replace_keeps_the_fingerprint_unchanged() -> Result<(), TestError> {
    let small = Pool::new(2);
    let large = Pool::new(LEVEL);
    let mut state = DcCollisionLodState::new(small.build(2)?);
    let before = state.fingerprint();
    let active_before = state.active().fingerprint();
    // A budget the next representation cannot meet: the swap must be refused
    // without touching the active one.
    let tight = DcCollisionLodLimits::new(1, 1, 1, 1, 1.0e6, 8);
    let refused = state.replace(large.build(LEVEL)?, tight);
    invariant(
        matches!(refused, Err(DcCollisionLodError::VertexLimit { .. })),
        "the oversized swap is refused",
    )?;
    invariant(
        state.fingerprint() == before,
        "a refused swap keeps the state fingerprint",
    )?;
    invariant(
        state.active().fingerprint() == active_before,
        "a refused swap keeps the active representation",
    )?;
    invariant(
        state.active().lod() == 2,
        "a refused swap keeps the active LOD",
    )?;
    // An admitted swap does move, and the receipt names both ends.
    let receipt = state.replace(large.build(LEVEL)?, large.exact_limits(LEVEL))?;
    invariant(
        state.fingerprint() != before,
        "an admitted swap moves the fingerprint",
    )?;
    invariant(
        receipt.previous == active_before,
        "the receipt names the previous fingerprint",
    )?;
    invariant(
        receipt.current == state.fingerprint(),
        "the receipt names the current fingerprint",
    )?;
    invariant(receipt.switched_lod(), "the receipt reports a LOD move")?;
    invariant(
        receipt.previous_lod == 2 && receipt.current_lod == u32::from(LEVEL),
        "the receipt reports both LODs",
    )
}

#[test]
fn two_builds_are_bit_identical_and_distinct_inputs_differ() -> Result<(), TestError> {
    let pool = Pool::new(LEVEL);
    let first = pool.build(LEVEL)?;
    let second = pool.build(LEVEL)?;
    invariant(
        first.fingerprint() == second.fingerprint(),
        "two builds of the same input share a fingerprint",
    )?;
    invariant(
        first.pool_fingerprint() == second.pool_fingerprint(),
        "two builds of the same input share a pool fingerprint",
    )?;
    invariant(
        first.stats() == second.stats(),
        "two builds of the same input share their statistics",
    )?;

    // A single changed bit in the input must reach the fingerprint.
    let mut nudged = pool.positions.clone();
    nudged[pool.side + 1][1] = f32::from_bits(nudged[pool.side + 1][1].to_bits() ^ 1);
    let different = build_dc_collision_lod(
        tile_at(LEVEL)?,
        &nudged,
        &pool.normals,
        &pool.indices,
        Pool::loose_limits(LEVEL),
    )?;
    invariant(
        different.fingerprint() != first.fingerprint(),
        "a one-bit geometry change changes the representation fingerprint",
    )?;
    invariant(
        different.pool_fingerprint() != first.pool_fingerprint(),
        "a one-bit geometry change changes the pool fingerprint",
    )?;

    // A different LOD must reach the fingerprint too, even on identical
    // geometry, because the LOD is part of the representation's identity.
    let other_lod = build_dc_collision_lod(
        tile_at(2)?,
        &pool.positions,
        &pool.normals,
        &pool.indices,
        Pool::loose_limits(2),
    )?;
    invariant(
        other_lod.fingerprint() != first.fingerprint(),
        "a different LOD changes the representation fingerprint",
    )?;
    invariant(
        other_lod.pool_fingerprint() == first.pool_fingerprint(),
        "a different LOD keeps the pool fingerprint, since the pool is the same",
    )
}

#[test]
fn contract_violations_are_named() -> Result<(), TestError> {
    let pool = Pool::new(LEVEL);
    let tile = tile_at(LEVEL)?;
    let limits = Pool::loose_limits(LEVEL);

    require_dc_error(
        build_dc_collision_lod(
            tile,
            &pool.positions,
            &pool.normals,
            &pool.indices,
            DcCollisionLodLimits::new(0, 1, 1, 1, 1.0, 0),
        ),
        |error| matches!(error, DcCollisionLodError::LimitsInvalid),
        "an invalid limit set",
    )?;
    require_dc_error(
        build_dc_collision_lod(tile, &[], &[], &[], limits),
        |error| matches!(error, DcCollisionLodError::EmptyGeometry),
        "an empty stream",
    )?;
    require_dc_error(
        build_dc_collision_lod(
            tile,
            &pool.positions,
            &pool.normals[1..],
            &pool.indices,
            limits,
        ),
        |error| matches!(error, DcCollisionLodError::AttributeMismatch { .. }),
        "a short normal stream",
    )?;
    require_dc_error(
        build_dc_collision_lod(
            tile,
            &pool.positions,
            &pool.normals,
            &pool.indices[1..],
            limits,
        ),
        |error| matches!(error, DcCollisionLodError::TriangleStreamMismatch { .. }),
        "an index stream that is not a multiple of three",
    )?;
    let mut broken = pool.positions.clone();
    broken[3][0] = f32::NAN;
    require_dc_error(
        build_dc_collision_lod(tile, &broken, &pool.normals, &pool.indices, limits),
        |error| matches!(error, DcCollisionLodError::NonFiniteAttribute { .. }),
        "a non-finite position",
    )?;
    let mut broken_normals = pool.normals.clone();
    broken_normals[2] = [f32::INFINITY, 0.0, 0.0];
    require_dc_error(
        build_dc_collision_lod(
            tile,
            &pool.positions,
            &broken_normals,
            &pool.indices,
            limits,
        ),
        |error| matches!(error, DcCollisionLodError::NonFiniteAttribute { .. }),
        "a non-finite normal",
    )?;
    let mut out_of_range = pool.positions.clone();
    out_of_range[0][1] = 1.0e9;
    require_dc_error(
        build_dc_collision_lod(tile, &out_of_range, &pool.normals, &pool.indices, limits),
        |error| matches!(error, DcCollisionLodError::CoordinateRange { .. }),
        "a coordinate outside the admitted range",
    )?;
    let mut dangling = pool.indices.clone();
    dangling[0] = u32::MAX;
    require_dc_error(
        build_dc_collision_lod(tile, &pool.positions, &pool.normals, &dangling, limits),
        |error| matches!(error, DcCollisionLodError::IndexOutOfRange { .. }),
        "an index naming no vertex",
    )?;
    // Three collinear vertices: the export would reject this, so the builder has
    // to say so first, in its own vocabulary.
    let flat = alloc::vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],];
    let flat_normals = alloc::vec![[0.0_f32, 1.0, 0.0]; 3];
    require_dc_error(
        build_dc_collision_lod(tile, &flat, &flat_normals, &[0, 1, 2], limits),
        |error| matches!(error, DcCollisionLodError::DegenerateTriangle { .. }),
        "a zero-area triangle",
    )?;

    // The four size budgets have their own variants.
    let exact = pool.exact_limits(LEVEL);
    let size_budgets = [
        (
            DcCollisionLodLimits::new(
                exact.max_vertices - 1,
                exact.max_triangles,
                exact.max_bytes,
                exact.max_work_units,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "vertex",
        ),
        (
            DcCollisionLodLimits::new(
                exact.max_vertices,
                exact.max_triangles - 1,
                exact.max_bytes,
                exact.max_work_units,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "triangle",
        ),
        (
            DcCollisionLodLimits::new(
                exact.max_vertices,
                exact.max_triangles,
                exact.max_bytes - 1,
                exact.max_work_units,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "byte",
        ),
        (
            DcCollisionLodLimits::new(
                exact.max_vertices,
                exact.max_triangles,
                exact.max_bytes,
                exact.max_work_units - 1,
                exact.max_abs_coordinate,
                exact.max_lod,
            ),
            "work",
        ),
    ];
    for (limits, kind) in size_budgets {
        let result =
            build_dc_collision_lod(tile, &pool.positions, &pool.normals, &pool.indices, limits);
        let named = match result {
            Err(DcCollisionLodError::VertexLimit { .. }) => "vertex",
            Err(DcCollisionLodError::TriangleLimit { .. }) => "triangle",
            Err(DcCollisionLodError::ByteLimit { .. }) => "byte",
            Err(DcCollisionLodError::WorkLimit { .. }) => "work",
            _ => "nothing",
        };
        invariant(
            named == kind,
            "each size budget refuses with its own variant",
        )?;
    }

    // An unreferenced display vertex would make the pool differ from the
    // display's, so it is refused instead of silently compacted.
    let mut padded = pool.positions.clone();
    let mut padded_normals = pool.normals.clone();
    padded.push([0.5, 0.5, 0.5]);
    padded_normals.push([0.0, 1.0, 0.0]);
    require_dc_error(
        build_dc_collision_lod(
            tile,
            &padded,
            &padded_normals,
            &pool.indices,
            Pool::loose_limits(LEVEL),
        ),
        |error| matches!(error, DcCollisionLodError::PoolCompacted { .. }),
        "an unreferenced display vertex",
    )
}

#[test]
fn every_error_variant_has_a_message() {
    let messages = [
        DcCollisionLodError::LimitsInvalid,
        DcCollisionLodError::LodOutOfRange { lod: 9, limit: 3 },
        DcCollisionLodError::EmptyGeometry,
        DcCollisionLodError::AttributeMismatch {
            positions: 9,
            normals: 3,
        },
        DcCollisionLodError::TriangleStreamMismatch { indices: 9 },
        DcCollisionLodError::NonFiniteAttribute { index: 0 },
        DcCollisionLodError::CoordinateRange {
            index: 0,
            value: 1.0,
            limit: 0.0,
        },
        DcCollisionLodError::IndexOutOfRange {
            index: 0,
            value: 9,
            vertices: 3,
        },
        DcCollisionLodError::DegenerateTriangle { triangle: 0 },
        DcCollisionLodError::VertexLimit {
            needed: 9,
            limit: 3,
        },
        DcCollisionLodError::TriangleLimit {
            needed: 9,
            limit: 3,
        },
        DcCollisionLodError::ByteLimit {
            needed: 9,
            limit: 3,
        },
        DcCollisionLodError::WorkLimit {
            needed: 9,
            limit: 3,
        },
        DcCollisionLodError::SizeOverflow,
        DcCollisionLodError::AllocationFailed,
        DcCollisionLodError::PoolCompacted {
            display: 9,
            collision: 3,
        },
        DcCollisionLodError::PoolMismatch { index: 0 },
        DcCollisionLodError::Transition(RepresentationTransitionError::AttributeMismatch),
        DcCollisionLodError::Collision(TerrainCollisionError::EmptyGeometry),
    ];
    let mut seen = Vec::new();
    for error in messages {
        let message = alloc::format!("{error}");
        assert!(!message.is_empty(), "every variant carries a message");
        assert!(!seen.contains(&message), "messages are distinguishable");
        seen.push(message);
    }
    assert_eq!(seen.len(), 19, "all nineteen variants are covered");
}

#[test]
fn a_seam_band_is_part_of_the_pool_and_the_hole_is_real() -> Result<(), TestError> {
    // Three seam deltas: the shipped two-to-one case, and two multi-level ones.
    for delta in 1..=3_u32 {
        let (pool, block_positions, block_normals, block_indices, block_triangles) =
            banded_pool(delta)?;
        invariant(
            block_triangles == 4,
            "the un-stitched display stream is two two-triangle blocks",
        )?;
        let representation = build_dc_collision_lod(
            tile_at(2)?,
            &pool.positions,
            &pool.normals,
            &pool.indices,
            Pool::loose_limits(2),
        )?;
        invariant(
            representation.verify_pool(&pool.positions, &pool.normals, &pool.indices),
            "the band is part of the collision pool",
        )?;

        // 32 samples on each side of the seam line, all inside the band's span.
        let mut sampled = 0_usize;
        let mut on_plane = 0_usize;
        let mut worst = 0.0_f64;
        let mut from_band = 0_usize;
        for x in [-0.125_f64, 0.125] {
            for step in 0..32 {
                let z = 4.0 * (f64::from(step) + 0.5) / 32.0;
                let sample = representation.height_at([x, z])?;
                let height = sample.height();
                invariant(height.is_finite(), "a seam sample has a finite height")?;
                if height == 0.0 {
                    on_plane += 1;
                }
                if height.abs() > worst {
                    worst = height.abs();
                }
                match sample.source() {
                    CollisionHeightSource::Triangle { triangle } => {
                        invariant(
                            triangle as usize >= block_triangles,
                            "the sample was answered by a band triangle",
                        )?;
                        from_band += 1;
                    }
                    CollisionHeightSource::Patch { .. } => {
                        return Err(TestError::Invariant(
                            "a triangle soup never reports a patch source",
                        ));
                    }
                }
                sampled += 1;
            }
        }
        invariant(sampled == 64, "64 seam samples were taken")?;
        invariant(on_plane == 64, "every seam sample is exactly on the plane")?;
        invariant(from_band == 64, "all 64 came from the band")?;
        invariant(
            worst <= ORACLE_RESIDUE,
            "every seam sample is on the band's plane",
        )?;

        // The counterfactual: without the band, the same query has nowhere to
        // land. This is what "the seam cannot be fallen through" means.
        let unstitched = build_dc_collision_lod(
            tile_at(2)?,
            &block_positions,
            &block_normals,
            &block_indices,
            Pool::loose_limits(2),
        )?;
        for step in 0..32 {
            let z = 4.0 * (f64::from(step) + 0.5) / 32.0;
            invariant(
                unstitched.height_at([0.0, z]).is_err(),
                "without the band the seam has no surface",
            )?;
        }
    }
    Ok(())
}
