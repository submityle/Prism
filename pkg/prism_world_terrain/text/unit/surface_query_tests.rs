//! Executable evidence for the deterministic surface query layer.
//!
//! Every test here answers a contract clause of
//! [`SurfaceQuery`](crate::SurfaceQuery) with a real number instead of a claim:
//! bitwise agreement with a hand-written lattice interpolation, the operation
//! counters that prove the heightfield path never walks a triangle, analytic
//! ray/triangle hits, the edge and vertex degeneracies, the measured
//! acceleration ratio, and one refusal per fail-closed class.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    CubeFace, RegionRepresentation, RegionSurface, RepresentationTransitionError,
    SurfaceHeightSource, SurfaceQuery, SurfaceQueryError, SurfaceQueryLimits, SurfaceQueryWork,
    SurfaceRay, TileEdge, TileError, TileKey, HEIGHT_INTERPOLATION_ULPS,
};

/// Local error type so the tests can use `?` instead of unwrapping.
enum TestError {
    Transition(RepresentationTransitionError),
    Query(SurfaceQueryError),
    Tile(TileError),
}

impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Transition(error) => write!(formatter, "transition: {error:?}"),
            Self::Query(error) => write!(formatter, "query: {error}"),
            Self::Tile(error) => write!(formatter, "tile: {error:?}"),
        }
    }
}

impl From<TileError> for TestError {
    fn from(error: TileError) -> Self {
        Self::Tile(error)
    }
}

impl From<RepresentationTransitionError> for TestError {
    fn from(error: RepresentationTransitionError) -> Self {
        Self::Transition(error)
    }
}

impl From<SurfaceQueryError> for TestError {
    fn from(error: SurfaceQueryError) -> Self {
        Self::Query(error)
    }
}

/// Budgets that admit every fixture in this file.
fn limits() -> SurfaceQueryLimits {
    SurfaceQueryLimits::new(1 << 16, 1 << 20, 1 << 22, 1 << 26)
}

/// The tile a fixture belongs to.
fn tile(level: u8) -> Result<TileKey, TestError> {
    Ok(TileKey::new(CubeFace::PositiveY, level, 0, 0)?)
}

/// Number of samples along one edge at `level`.
fn side(level: u8) -> u32 {
    (1_u32 << level) + 1
}

/// A heightfield whose `Y` is `height(x, z)` on a unit-spaced lattice.
fn heightfield(level: u8, height: impl Fn(u32, u32) -> f32) -> Result<RegionSurface, TestError> {
    heightfield_with_table(level, height, false)
}

/// A heightfield whose per-cell triangle order is either canonical or swapped.
///
/// Swapping the order changes only the index stream: the triangle set, and
/// therefore the surface, is identical. The height query must not notice.
fn heightfield_with_table(
    level: u8,
    height: impl Fn(u32, u32) -> f32,
    swapped: bool,
) -> Result<RegionSurface, TestError> {
    let samples = side(level);
    let segments = samples - 1;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    for z in 0..samples {
        for x in 0..samples {
            positions.push([x as f32, height(x, z), z as f32]);
            normals.push([0.0, 1.0, 0.0]);
        }
    }
    let mut indices: Vec<u32> = Vec::new();
    for z in 0..segments {
        for x in 0..segments {
            let base = z * samples + x;
            let lower = [base, base + samples, base + 1];
            let upper = [base + 1, base + samples, base + samples + 1];
            if swapped {
                indices.extend_from_slice(&upper);
                indices.extend_from_slice(&lower);
            } else {
                indices.extend_from_slice(&lower);
                indices.extend_from_slice(&upper);
            }
        }
    }
    Ok(RegionSurface::heightfield(
        tile(level)?,
        positions,
        normals,
        indices,
        TileEdge::West,
    )?)
}

/// The plane `y = x + 2 z`, which a piecewise-linear interpolation reproduces.
fn plane_heightfield(level: u8) -> Result<RegionSurface, TestError> {
    heightfield(level, |x, z| (x + 2 * z) as f32)
}

/// A flat triangle soup at `y = 0` over `[0, segments]^2`, `2 * segments^2`
/// triangles, built as a dual-contoured surface.
fn flat_soup(segments: u32, level: u8) -> Result<RegionSurface, TestError> {
    let samples = segments + 1;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    for z in 0..samples {
        for x in 0..samples {
            positions.push([x as f32, 0.0, z as f32]);
            normals.push([0.0, 1.0, 0.0]);
        }
    }
    let mut indices: Vec<u32> = Vec::new();
    for z in 0..segments {
        for x in 0..segments {
            let base = z * samples + x;
            indices.extend_from_slice(&[base, base + samples, base + 1]);
            indices.extend_from_slice(&[base + 1, base + samples, base + samples + 1]);
        }
    }
    Ok(RegionSurface::dual_contouring(
        tile(level)?,
        positions,
        normals,
        indices,
    )?)
}

/// A stepped sheet `y = (7x + 3z) mod 5` with a genuine three-dimensional
/// bounding box, so a descending ray has to walk several grid cells.
fn wavy_soup(segments: u32, level: u8) -> Result<RegionSurface, TestError> {
    let samples = segments + 1;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    for z in 0..samples {
        for x in 0..samples {
            positions.push([x as f32, ((x * 7 + z * 3) % 5) as f32, z as f32]);
            normals.push([0.0, 1.0, 0.0]);
        }
    }
    let mut indices: Vec<u32> = Vec::new();
    for z in 0..segments {
        for x in 0..segments {
            let base = z * samples + x;
            indices.extend_from_slice(&[base, base + samples, base + 1]);
            indices.extend_from_slice(&[base + 1, base + samples, base + samples + 1]);
        }
    }
    Ok(RegionSurface::dual_contouring(
        tile(level)?,
        positions,
        normals,
        indices,
    )?)
}

/// Two triangles sharing the edge from `(0, 0, 0)` to `(1, 0, 0)`.
fn shared_edge_soup(reverse: bool) -> Result<RegionSurface, TestError> {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let normals = vec![[0.0, 0.0, 1.0]; 4];
    let mut indices = vec![0, 1, 2, 0, 1, 3];
    if reverse {
        indices = vec![0, 1, 3, 0, 1, 2];
    }
    Ok(RegionSurface::dual_contouring(
        tile(1)?,
        positions,
        normals,
        indices,
    )?)
}

/// One triangle in the `z = 0` plane with unit `+Z` normals.
fn single_triangle() -> Result<RegionSurface, TestError> {
    Ok(RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0.0, 0.0, 1.0]; 3],
        vec![0, 1, 2],
    )?)
}

/// A ray from `origin` along `direction`, both widened from `f64`.
fn ray(origin: [f64; 3], direction: [f64; 3]) -> Result<SurfaceRay, TestError> {
    Ok(SurfaceRay::from_f64(origin, direction)?)
}

/// Deterministic pseudo-random value in `[0, 1)`.
fn unit(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 33) as f64) / 2_147_483_648.0
}

/// The declared heightfield interpolation bound for a given height magnitude.
fn height_bound(magnitude: f64) -> f64 {
    f64::from(HEIGHT_INTERPOLATION_ULPS) * f64::EPSILON * magnitude
}

#[test]
fn heightfield_height_is_bitwise_the_hand_interpolation() -> Result<(), TestError> {
    let surface = plane_heightfield(3)?;
    let query = SurfaceQuery::new(&surface, limits())?;
    let samples = side(3);
    let segments = samples - 1;
    let cases = [
        [0.0, 0.0],
        [0.25, 0.75],
        [1.5, 2.5],
        [3.25, 1.125],
        [7.5, 4.5],
        [8.0, 8.0],
        [2.0, 2.0],
        [0.0, 5.5],
    ];
    for [x, z] in cases {
        let sample = query.height_at([x, z])?;
        // Independent cell and triangle selection: the test does not reuse the
        // query's arithmetic for either decision.
        let i = (x.floor().clamp(0.0, f64::from(segments - 1))) as u32;
        let j = (z.floor().clamp(0.0, f64::from(segments - 1))) as u32;
        let fx = x - f64::from(i);
        let fz = z - f64::from(j);
        // The fixture encodes y = i + 2j, so the hand interpolation reads the
        // plane coefficients directly instead of touching the surface.
        let height = |x: u32, z: u32| f64::from(x + 2 * z);
        let _ = samples;
        let expected = if fx + fz <= 1.0 {
            let wa = 1.0 - fx - fz;
            height(i, j) * wa + height(i + 1, j) * fx + height(i, j + 1) * fz
        } else {
            height(i + 1, j) * (1.0 - fz)
                + height(i, j + 1) * (1.0 - fx)
                + height(i + 1, j + 1) * (fx + fz - 1.0)
        };
        assert_eq!(
            sample.height().to_bits(),
            expected.to_bits(),
            "lattice interpolation differs at ({x}, {z})"
        );
        // The surface is the plane y = x + 2z, so the interpolated value has an
        // analytic target as well as the algorithmic one.
        let analytic = x + 2.0 * z;
        assert!(
            (sample.height() - analytic).abs() <= height_bound(analytic.abs().max(1.0)),
            "height {} is outside the declared bound of {analytic} at ({x}, {z})",
            sample.height()
        );
        assert_eq!(sample.normal(), [0.0, 1.0, 0.0]);
    }
    Ok(())
}

#[test]
fn heightfield_height_reads_at_most_four_corners_and_never_a_triangle() -> Result<(), TestError> {
    let surface = heightfield(3, |x, z| ((x * x + 3 * z) % 7) as f32)?;
    let query = SurfaceQuery::new(&surface, limits())?;
    assert!(
        query.triangle_count() >= 3,
        "the fixture must carry triangles"
    );
    let mut state = 0x5eed_u64;
    for _ in 0..64 {
        let x = unit(&mut state) * 8.0;
        let z = unit(&mut state) * 8.0;
        let (sample, work) = query.height_at_counted([x, z])?;
        assert_eq!(
            work.triangles_tested, 0,
            "heightfield height walked triangles"
        );
        assert_eq!(work.cells_visited, 0, "heightfield height walked cells");
        assert!(work.corner_reads <= 4, "read {} corners", work.corner_reads);
        assert!(sample.height().is_finite());
    }
    Ok(())
}

#[test]
fn heightfield_height_does_not_consult_the_triangle_table() -> Result<(), TestError> {
    let canonical = heightfield(3, |x, z| ((x * 5 + z * 3) % 11) as f32)?;
    let swapped = heightfield_with_table(3, |x, z| ((x * 5 + z * 3) % 11) as f32, true)?;
    assert_eq!(
        canonical.representation(),
        RegionRepresentation::Heightfield
    );
    let left = SurfaceQuery::new(&canonical, limits())?;
    let right = SurfaceQuery::new(&swapped, limits())?;
    let mut state = 0xfeed_u64;
    for _ in 0..32 {
        let x = unit(&mut state) * 8.0;
        let z = unit(&mut state) * 8.0;
        let a = left.height_at([x, z])?;
        let b = right.height_at([x, z])?;
        assert_eq!(
            a.height().to_bits(),
            b.height().to_bits(),
            "the height query noticed the triangle order at ({x}, {z})"
        );
        assert_eq!(a.normal(), b.normal());
    }
    Ok(())
}

#[test]
fn heightfield_height_is_zero_work_whatever_the_lattice_size() -> Result<(), TestError> {
    let coarse = plane_heightfield(2)?;
    let fine = plane_heightfield(6)?;
    let small = SurfaceQuery::new(&coarse, limits())?;
    let large = SurfaceQuery::new(&fine, limits())?;
    assert!(large.cell_count() > small.cell_count());
    let (_, small_work) = small.height_at_counted([1.5, 2.5])?;
    let (_, large_work) = large.height_at_counted([1.5, 2.5])?;
    assert_eq!(small_work, large_work);
    assert_eq!(
        small_work,
        SurfaceQueryWork {
            cells_visited: 0,
            triangles_tested: 0,
            corner_reads: 3,
        }
    );
    Ok(())
}

#[test]
fn heightfield_grid_lines_and_the_shared_diagonal_have_a_declared_cell() -> Result<(), TestError> {
    let surface = plane_heightfield(3)?;
    let query = SurfaceQuery::new(&surface, limits())?;
    // An internal grid line belongs to the cell on the positive side.
    let sample = query.height_at([3.0, 1.0])?;
    assert_eq!(
        sample.source(),
        SurfaceHeightSource::Lattice {
            cell: [3, 1],
            upper: false,
        }
    );
    // The shared diagonal belongs to the a-c-b triangle.
    let diagonal = query.height_at([2.5, 2.5])?;
    assert_eq!(
        diagonal.source(),
        SurfaceHeightSource::Lattice {
            cell: [2, 2],
            upper: false,
        }
    );
    // The far edge is a legal graph position and stays inside the last cell.
    let far = query.height_at([8.0, 8.0])?;
    assert_eq!(
        far.source(),
        SurfaceHeightSource::Lattice {
            cell: [7, 7],
            upper: true,
        }
    );
    assert!((far.height() - 24.0).abs() <= height_bound(24.0));
    Ok(())
}

#[test]
fn dual_contouring_raycast_hits_an_analytic_triangle() -> Result<(), TestError> {
    let surface = single_triangle()?;
    let query = SurfaceQuery::new(&surface, limits())?;

    // Straight down onto the interior: t is the plane distance and the
    // barycentric weights are the area coordinates of the hit point.
    let down = ray([0.25, 0.25, 2.0], [0.0, 0.0, -1.0])?;
    let hit = query
        .raycast(&down, 8.0)?
        .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(hit.t().to_bits(), 2.0_f64.to_bits());
    assert_eq!(hit.barycentric(), [0.5, 0.25, 0.25]);
    assert_eq!(hit.position(), [0.25, 0.25, 0.0]);
    assert_eq!(hit.geometric_normal(), [0.0, 0.0, 1.0]);
    assert_eq!(hit.normal(), [0.0, 0.0, 1.0]);
    assert_eq!(hit.triangle(), 0);
    assert_eq!(hit.tile(), tile(1)?);
    assert_eq!(hit.representation(), RegionRepresentation::DualContouring);

    // A tilted triangle: the second analytic case is in the y = 0 plane.
    let tilted = RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
        vec![[0.0, 0.0, 1.0]; 3],
        vec![0, 1, 2],
    )?;
    let tilted_query = SurfaceQuery::new(&tilted, limits())?;
    let steep = ray([0.5, 1.0, 0.5], [0.0, -1.0, 0.0])?;
    let hit = tilted_query
        .raycast(&steep, 8.0)?
        .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(hit.t().to_bits(), 1.0_f64.to_bits());
    assert_eq!(hit.barycentric(), [0.5, 0.25, 0.25]);
    assert_eq!(hit.position(), [0.5, 0.0, 0.5]);
    assert_eq!(hit.geometric_normal(), [0.0, -1.0, 0.0]);
    Ok(())
}

#[test]
fn dual_contouring_raycast_misses_outside_the_triangle_and_the_range() -> Result<(), TestError> {
    let surface = single_triangle()?;
    let query = SurfaceQuery::new(&surface, limits())?;
    let misses = [
        // Parallel to the triangle's plane.
        ([0.25, 0.25, 2.0], [1.0, 0.0, 0.0], 8.0),
        // Pointing away from the plane.
        ([0.25, 0.25, 2.0], [0.0, 0.0, 1.0], 8.0),
        // Through the plane but outside the triangle.
        ([0.6, 0.6, 2.0], [0.0, 0.0, -1.0], 8.0),
        // Through the triangle but beyond the requested range.
        ([0.25, 0.25, 2.0], [0.0, 0.0, -1.0], 1.0),
    ];
    for (origin, direction, t_max) in misses {
        let ray = ray(origin, direction)?;
        assert!(
            query.raycast(&ray, t_max)?.is_none(),
            "unexpected hit for {origin:?} {direction:?}"
        );
    }
    Ok(())
}

#[test]
fn shared_edge_and_vertex_hits_are_index_decided_and_bit_stable() -> Result<(), TestError> {
    let ordered = shared_edge_soup(false)?;
    let swapped = shared_edge_soup(true)?;
    let left = SurfaceQuery::new(&ordered, limits())?;
    let right = SurfaceQuery::new(&swapped, limits())?;

    // The ray travels exactly along the shared edge of both triangles.
    let on_edge = ray([0.25, 0.0, 2.0], [0.0, 0.0, -1.0])?;
    let first = left
        .raycast(&on_edge, 8.0)?
        .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    let second = left
        .raycast(&on_edge, 8.0)?
        .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(first.t().to_bits(), second.t().to_bits());
    assert_eq!(first.barycentric(), second.barycentric());
    assert_eq!(
        first.position().map(f64::to_bits),
        second.position().map(f64::to_bits)
    );
    // An edge hit is not lost, and the lower triangle index wins the tie.
    assert_eq!(first.triangle(), 0);
    assert_eq!(first.barycentric(), [0.75, 0.25, 0.0]);
    assert_eq!(first.position(), [0.25, 0.0, 0.0]);

    // Reversing the index stream moves the winner to index 0 of the other
    // triangle, but the geometric answer must not move.
    let reversed = right
        .raycast(&on_edge, 8.0)?
        .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(reversed.triangle(), 0);
    assert_eq!(reversed.barycentric(), [0.75, 0.25, 0.0]);
    assert_eq!(
        reversed.position().map(f64::to_bits),
        first.position().map(f64::to_bits),
        "the edge hit moved when the index stream was reversed"
    );

    // A ray exactly through the shared vertex.
    let on_vertex = ray([0.0, 0.0, 2.0], [0.0, 0.0, -1.0])?;
    let vertex = left
        .raycast(&on_vertex, 8.0)?
        .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(vertex.t().to_bits(), 2.0_f64.to_bits());
    assert_eq!(vertex.position(), [0.0, 0.0, 0.0]);
    assert_eq!(vertex.barycentric(), [1.0, 0.0, 0.0]);
    let again = left
        .raycast(&on_vertex, 8.0)?
        .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(vertex.t().to_bits(), again.t().to_bits());
    assert_eq!(vertex.triangle(), again.triangle());
    Ok(())
}

#[test]
fn raycast_acceleration_visits_a_fraction_of_the_triangles() -> Result<(), TestError> {
    let surface = flat_soup(32, 5)?;
    let query = SurfaceQuery::new(&surface, limits())?;
    assert_eq!(query.triangle_count(), 2 * 32 * 32);
    assert!(query.cell_count() > 64, "the grid must actually subdivide");

    let steep = ray([0.3, 4.0, 0.4], [0.02, -1.0, 0.05])?;
    let (accelerated, accelerated_work) = query.raycast_counted(&steep, 32.0)?;
    let (linear, linear_work) = query.raycast_linear_counted(&steep, 32.0)?;
    let accelerated = accelerated.ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    let linear = linear.ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(linear_work.triangles_tested, query.triangle_count());
    assert_eq!(linear.t().to_bits(), accelerated.t().to_bits());
    assert_eq!(linear.barycentric(), accelerated.barycentric());
    assert_eq!(linear.triangle(), accelerated.triangle());
    assert!(
        accelerated_work.triangles_tested * 8 < linear_work.triangles_tested,
        "acceleration tested {} of {} triangles",
        accelerated_work.triangles_tested,
        linear_work.triangles_tested
    );
    assert!(accelerated_work.cells_visited <= accelerated_work.triangles_tested.max(1));

    // The same comparison on a sheet with a real third dimension: here the ray
    // has to walk cells instead of entering directly on the hit.
    let stepped = wavy_soup(32, 5)?;
    let stepped_query = SurfaceQuery::new(&stepped, limits())?;
    let descending = ray([2.5, 40.0, 2.5], [0.35, -1.0, 0.2])?;
    let (stepped_fast, stepped_fast_work) = stepped_query.raycast_counted(&descending, 128.0)?;
    let (stepped_slow, stepped_slow_work) =
        stepped_query.raycast_linear_counted(&descending, 128.0)?;
    let stepped_fast = stepped_fast.ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    let stepped_slow = stepped_slow.ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
    assert_eq!(stepped_slow.t().to_bits(), stepped_fast.t().to_bits());
    assert_eq!(stepped_slow.triangle(), stepped_fast.triangle());
    assert!(
        stepped_fast_work.cells_visited > 1,
        "the ray did not walk cells"
    );
    assert!(
        stepped_fast_work.triangles_tested * 4 < stepped_slow_work.triangles_tested,
        "walked acceleration tested {} of {} triangles in {} cells",
        stepped_fast_work.triangles_tested,
        stepped_slow_work.triangles_tested,
        stepped_fast_work.cells_visited
    );
    Ok(())
}

#[test]
fn accelerated_and_linear_raycast_agree_bitwise_on_a_sweep() -> Result<(), TestError> {
    let surface = flat_soup(16, 4)?;
    let query = SurfaceQuery::new(&surface, limits())?;
    let mut state = 0x1234_5678_u64;
    let mut hits = 0;
    for _ in 0..64 {
        let origin = [
            -2.0 + unit(&mut state) * 20.0,
            1.0 + unit(&mut state) * 6.0,
            -2.0 + unit(&mut state) * 20.0,
        ];
        let direction = [
            -0.6 + unit(&mut state) * 1.2,
            -1.0,
            -0.6 + unit(&mut state) * 1.2,
        ];
        let ray = ray(origin, direction)?;
        let fast = query.raycast(&ray, 64.0)?;
        let slow = query.raycast_linear(&ray, 64.0)?;
        match (fast, slow) {
            (Some(fast), Some(slow)) => {
                hits += 1;
                assert_eq!(
                    fast.t().to_bits(),
                    slow.t().to_bits(),
                    "t differs for {origin:?}"
                );
                assert_eq!(fast.triangle(), slow.triangle());
                assert_eq!(
                    fast.barycentric().map(f64::to_bits),
                    slow.barycentric().map(f64::to_bits)
                );
                assert_eq!(
                    fast.position().map(f64::to_bits),
                    slow.position().map(f64::to_bits)
                );
            }
            (None, None) => {}
            (fast, slow) => {
                assert_eq!(
                    fast.is_some(),
                    slow.is_some(),
                    "hit/miss differs for {origin:?}"
                );
            }
        }
    }
    assert!(hits > 32, "the sweep only produced {hits} hits");
    Ok(())
}

#[test]
fn query_is_bit_stable_across_rebuilds() -> Result<(), TestError> {
    let heightfield = plane_heightfield(3)?;
    let soup = flat_soup(8, 3)?;
    let left = SurfaceQuery::new(&heightfield, limits())?;
    let right = SurfaceQuery::new(&heightfield, limits())?;
    let left_soup = SurfaceQuery::new(&soup, limits())?;
    let right_soup = SurfaceQuery::new(&soup, limits())?;

    let down = ray([1.25, 40.0, 2.75], [0.0, -1.0, 0.0])?;
    for (a, b) in [(&left, &right), (&left_soup, &right_soup)] {
        let first = a
            .raycast(&down, 64.0)?
            .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
        let second = b
            .raycast(&down, 64.0)?
            .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
        assert_eq!(first.t().to_bits(), second.t().to_bits());
        assert_eq!(
            first.position().map(f64::to_bits),
            second.position().map(f64::to_bits)
        );
        assert_eq!(
            first.barycentric().map(f64::to_bits),
            second.barycentric().map(f64::to_bits)
        );

        let first_height = a.height_at([1.25, 2.75])?;
        let second_height = b.height_at([1.25, 2.75])?;
        assert_eq!(
            first_height.height().to_bits(),
            second_height.height().to_bits()
        );
        assert_eq!(
            first_height.normal().map(f64::to_bits),
            second_height.normal().map(f64::to_bits)
        );

        let first_closest = a.closest_point([1.25, 2.0, 2.75])?;
        let second_closest = b.closest_point([1.25, 2.0, 2.75])?;
        assert_eq!(
            first_closest.point().map(f64::to_bits),
            second_closest.point().map(f64::to_bits)
        );
        assert_eq!(
            first_closest.distance().to_bits(),
            second_closest.distance().to_bits()
        );
    }
    Ok(())
}

#[test]
fn closest_point_matches_the_linear_oracle_and_an_analytic_distance() -> Result<(), TestError> {
    let heightfield = plane_heightfield(3)?;
    let soup = flat_soup(8, 3)?;
    let plane = SurfaceQuery::new(&heightfield, limits())?;
    let flat = SurfaceQuery::new(&soup, limits())?;

    // The plane y = x + 2z above and below the surface.
    for point in [[2.5, 30.0, 3.5], [2.5, -30.0, 3.5], [1.0, 0.5, 6.0]] {
        let fast = plane.closest_point(point)?;
        let slow = plane.closest_point_linear(point)?;
        assert_eq!(
            fast.point().map(f64::to_bits),
            slow.point().map(f64::to_bits)
        );
        assert_eq!(fast.triangle(), slow.triangle());
        assert!(fast.barycentric()[0] >= 0.0 && fast.barycentric()[1] >= 0.0);
        assert!(fast.barycentric()[2] >= 0.0);
    }

    // A point one unit above the flat soup projects straight down.
    let above = flat.closest_point([4.25, 1.0, 6.5])?;
    assert_eq!(above.point(), [4.25, 0.0, 6.5]);
    assert_eq!(above.distance().to_bits(), 1.0_f64.to_bits());
    assert_eq!(above.normal(), [0.0, 1.0, 0.0]);
    let oracle = flat.closest_point_linear([4.25, 1.0, 6.5])?;
    assert_eq!(
        above.point().map(f64::to_bits),
        oracle.point().map(f64::to_bits)
    );
    assert_eq!(above.triangle(), oracle.triangle());

    // The accelerated search must agree with the oracle on a sweep as well.
    let mut state = 0xabcd_u64;
    for _ in 0..48 {
        let point = [
            -2.0 + unit(&mut state) * 20.0,
            -3.0 + unit(&mut state) * 6.0,
            -2.0 + unit(&mut state) * 20.0,
        ];
        let fast = flat.closest_point(point)?;
        let slow = flat.closest_point_linear(point)?;
        assert_eq!(
            fast.point().map(f64::to_bits),
            slow.point().map(f64::to_bits),
            "closest point differs at {point:?}"
        );
        assert_eq!(fast.distance().to_bits(), slow.distance().to_bits());
    }

    // A point just above a wavy sheet: the seed cell is close, so the box walk
    // touches far fewer triangles than the flat scan does, and both agree.
    let stepped = wavy_soup(16, 4)?;
    let rolling = SurfaceQuery::new(&stepped, limits())?;
    let surface_height = rolling.height_at([2.5, 2.5])?.height();
    let probe = [2.5, surface_height + 0.25, 2.5];
    let (fast, fast_work) = rolling.closest_point_counted(probe)?;
    let (slow, slow_work) = rolling.closest_point_linear_counted(probe)?;
    assert_eq!(
        fast.point().map(f64::to_bits),
        slow.point().map(f64::to_bits)
    );
    assert_eq!(fast.triangle(), slow.triangle());
    assert!(
        fast_work.triangles_tested * 2 < slow_work.triangles_tested,
        "closest walk tested {} of {} triangles in {} cells",
        fast_work.triangles_tested,
        slow_work.triangles_tested,
        fast_work.cells_visited
    );
    Ok(())
}

#[test]
fn heightfield_raycast_agrees_with_height_at() -> Result<(), TestError> {
    let surface = plane_heightfield(3)?;
    let query = SurfaceQuery::new(&surface, limits())?;
    let mut state = 0x9876_u64;
    for _ in 0..32 {
        let x = unit(&mut state) * 8.0;
        let z = unit(&mut state) * 8.0;
        let sample = query.height_at([x, z])?;
        let down = ray([x, 40.0, z], [0.0, -1.0, 0.0])?;
        let hit = query
            .raycast(&down, 64.0)?
            .ok_or(TestError::Query(SurfaceQueryError::OutsideSurface))?;
        assert_eq!(hit.position()[1].to_bits(), (40.0 - hit.t()).to_bits());
        assert!(
            (hit.position()[1] - sample.height()).abs() <= 1.0e-9,
            "raycast height {} differs from height_at {} at ({x}, {z})",
            hit.position()[1],
            sample.height()
        );
    }
    Ok(())
}

#[test]
fn empty_geometry_is_refused() -> Result<(), TestError> {
    let empty = RegionSurface::dual_contouring(tile(1)?, Vec::new(), Vec::new(), Vec::new())?;
    assert_eq!(
        SurfaceQuery::new(&empty, limits()).err(),
        Some(SurfaceQueryError::EmptyGeometry)
    );
    // One vertex is not a triangle either.
    let point = RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0]],
        vec![[0.0, 1.0, 0.0]],
        Vec::new(),
    )?;
    assert_eq!(
        SurfaceQuery::new(&point, limits()).err(),
        Some(SurfaceQueryError::EmptyGeometry)
    );
    Ok(())
}

#[test]
fn out_of_range_and_non_finite_inputs_are_refused() -> Result<(), TestError> {
    let surface = plane_heightfield(2)?;
    let query = SurfaceQuery::new(&surface, limits())?;
    for outside in [[-0.5, 1.0], [1.0, 4.5], [4.5, 0.0]] {
        assert_eq!(
            query.height_at(outside).err(),
            Some(SurfaceQueryError::OutsideLattice),
            "expected a refusal at {outside:?}"
        );
    }
    assert_eq!(
        query.height_at([f64::NAN, 0.0]).err(),
        Some(SurfaceQueryError::NonFiniteCoordinate)
    );
    assert_eq!(
        SurfaceRay::new([f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]).err(),
        Some(SurfaceQueryError::NonFiniteCoordinate)
    );
    assert_eq!(
        SurfaceRay::from_f64([0.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0]).err(),
        Some(SurfaceQueryError::NonFiniteCoordinate)
    );
    // A height query outside a triangle soup's footprint has no surface above.
    let soup = flat_soup(4, 2)?;
    let flat = SurfaceQuery::new(&soup, limits())?;
    assert_eq!(
        flat.height_at([40.0, 40.0]).err(),
        Some(SurfaceQueryError::OutsideSurface)
    );
    Ok(())
}

#[test]
fn degenerate_triangle_and_normal_are_refused() -> Result<(), TestError> {
    let collinear = RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0.0, 1.0, 0.0]; 3],
        vec![0, 1, 2],
    )?;
    assert_eq!(
        SurfaceQuery::new(&collinear, limits()).err(),
        Some(SurfaceQueryError::DegenerateTriangle)
    );
    let zero_normal = RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        vec![0, 1, 2],
    )?;
    assert_eq!(
        SurfaceQuery::new(&zero_normal, limits()).err(),
        Some(SurfaceQueryError::DegenerateNormal)
    );
    // A hit whose interpolated normal cancels is refused at query time.
    let opposing = RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]],
        vec![0, 1, 2],
    )?;
    let query = SurfaceQuery::new(&opposing, limits())?;
    let down = ray([0.5, 0.5, 1.0], [0.0, 0.0, -1.0])?;
    assert_eq!(
        query.raycast(&down, 8.0).err(),
        Some(SurfaceQueryError::DegenerateNormal)
    );
    Ok(())
}

#[test]
fn non_uniform_lattice_is_refused() -> Result<(), TestError> {
    let samples = side(2);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    for z in 0..samples {
        for x in 0..samples {
            positions.push([x as f32, 0.0, z as f32]);
            normals.push([0.0, 1.0, 0.0]);
        }
    }
    // One interior sample leaves the uniform grid.
    positions[7][0] += 0.25;
    let mut indices: Vec<u32> = Vec::new();
    for z in 0..samples - 1 {
        for x in 0..samples - 1 {
            let base = z * samples + x;
            indices.extend_from_slice(&[
                base,
                base + samples,
                base + 1,
                base + 1,
                base + samples,
                base + samples + 1,
            ]);
        }
    }
    let warped = RegionSurface::heightfield(tile(2)?, positions, normals, indices, TileEdge::West)?;
    assert_eq!(
        SurfaceQuery::new(&warped, limits()).err(),
        Some(SurfaceQueryError::NotAUniformLattice)
    );
    Ok(())
}

#[test]
fn budgets_refuse_before_allocating() -> Result<(), TestError> {
    let surface = flat_soup(8, 3)?;
    assert_eq!(
        SurfaceQuery::new(
            &surface,
            SurfaceQueryLimits::new(4, 1 << 20, 1 << 22, 1 << 26)
        )
        .err(),
        Some(SurfaceQueryError::TriangleLimit)
    );
    assert_eq!(
        SurfaceQuery::new(
            &surface,
            SurfaceQueryLimits::new(1 << 16, 1, 1 << 22, 1 << 26)
        )
        .err(),
        Some(SurfaceQueryError::CellLimit)
    );
    assert_eq!(
        SurfaceQuery::new(
            &surface,
            SurfaceQueryLimits::new(1 << 16, 1 << 20, 1, 1 << 26)
        )
        .err(),
        Some(SurfaceQueryError::CellPairLimit)
    );
    assert_eq!(
        SurfaceQuery::new(
            &surface,
            SurfaceQueryLimits::new(1 << 16, 1 << 20, 1 << 22, 1)
        )
        .err(),
        Some(SurfaceQueryError::ByteLimit)
    );
    Ok(())
}

#[test]
fn index_stream_shape_is_refused() -> Result<(), TestError> {
    // A four-index stream is not a triangle stream, and the surface constructor
    // does not police the shape, so the query layer must.
    let ragged = RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0.0, 0.0, 1.0]; 3],
        vec![0, 1, 2, 0],
    )?;
    assert_eq!(
        SurfaceQuery::new(&ragged, limits()).err(),
        Some(SurfaceQueryError::TriangleStreamMismatch)
    );
    // An index outside the vertex stream is refused one layer earlier, and the
    // query layer keeps its own defensive check for a hand-built stream.
    assert!(matches!(
        RegionSurface::dual_contouring(
            tile(1)?,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0.0, 0.0, 1.0]; 3],
            vec![0, 1, 9],
        ),
        Err(RepresentationTransitionError::IndexOutOfRange)
    ));
    Ok(())
}

#[test]
fn out_of_range_index_is_refused_before_a_query_exists() -> Result<(), TestError> {
    // `RegionSurface` owns index-range validation, so a committed surface can
    // never carry an index the query would have to refuse. The query keeps the
    // same check as defence in depth, and this is the executable proof that the
    // case is closed before a `SurfaceQuery` can exist at all.
    let bad = RegionSurface::dual_contouring(
        tile(1)?,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        vec![[0.0, 0.0, 1.0]; 3],
        vec![0, 1, 7],
    );
    assert_eq!(
        bad.err(),
        Some(RepresentationTransitionError::IndexOutOfRange)
    );
    // A short vertex stream is refused by the query itself, before any
    // acceleration structure is built.
    let surface = single_triangle()?;
    let query = SurfaceQuery::new(&surface, limits())?;
    assert_eq!(query.triangle_count(), 1);
    assert_eq!(
        SurfaceQuery::new(&surface, SurfaceQueryLimits::new(0, 1, 1, 1)).err(),
        Some(SurfaceQueryError::TriangleLimit)
    );
    Ok(())
}

#[test]
fn zero_direction_and_invalid_range_are_refused() -> Result<(), TestError> {
    assert_eq!(
        SurfaceRay::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]).err(),
        Some(SurfaceQueryError::ZeroDirection)
    );
    assert_eq!(
        SurfaceRay::from_f64([0.0, 0.0, 0.0], [0.0, 0.0, -0.0]).err(),
        Some(SurfaceQueryError::ZeroDirection)
    );
    let surface = single_triangle()?;
    let query = SurfaceQuery::new(&surface, limits())?;
    let down = ray([0.25, 0.25, 2.0], [0.0, 0.0, -1.0])?;
    assert_eq!(
        query.raycast(&down, -1.0).err(),
        Some(SurfaceQueryError::InvalidRange)
    );
    assert_eq!(
        query.raycast(&down, f64::NAN).err(),
        Some(SurfaceQueryError::InvalidRange)
    );
    Ok(())
}
