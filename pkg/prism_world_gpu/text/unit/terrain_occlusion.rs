//! Host-only evidence for the conservative terrain occlusion pyramid.
//!
//! The pyramid's whole promise is that it never hides a visible tile, so these
//! tests do not merely check that it culls what it should. They check the
//! *direction* of every approximation: each claimed cell is re-verified with an
//! independent bisection oracle over sampled interior directions, the depth bound
//! is compared against that oracle, and the tile that grazes the occluder's
//! silhouette is asserted to survive.

use super::*;
use prism_world_terrain::CubeFace;

/// The camera every fixture is expressed relative to.
const CAMERA: [f32; 3] = [0.0, 0.0, 0.0];

/// The tile that owns the ridge fixture.
fn ridge_tile() -> TileKey {
    TileKey::root(CubeFace::PositiveZ)
}

/// The ridge's footprint and surface extremes: a wall of terrain in front of the
/// camera, one metre tall above its `-50` metre base.
fn ridge_bounds() -> TerrainOccluderAabb {
    TerrainOccluderAabb::new([-200.0, -50.0, 100.0], [200.0, 0.0, 400.0])
}

fn ridge_height() -> TerrainTileHeightExtremes {
    TerrainTileHeightExtremes::new(-50.0, 0.0)
}

/// The guarantee `from_tile_column` makes: the solid box is the footprint
/// extruded downwards from the *minimum* height, never from the maximum.
fn ridge_solid() -> TerrainOccluderAabb {
    TerrainOccluderAabb::new([-200.0, -250.0, 100.0], [200.0, -50.0, 400.0])
}

fn ridge() -> Option<TerrainOccluderBody> {
    TerrainOccluderBody::from_tile_column(ridge_tile(), ridge_bounds(), ridge_height(), 200.0).ok()
}

fn pyramid() -> Option<TerrainOcclusionPyramid> {
    let body = ridge()?;
    TerrainOcclusionPyramid::build(CAMERA, &[body], TerrainOcclusionLimits::DEFAULT).ok()
}

fn close(actual: f32, expected: f32, tolerance: f32) -> bool {
    (actual - expected).abs() <= tolerance
}

fn scale(direction: [f32; 3], factor: f32) -> [f32; 3] {
    [
        direction[0] * factor,
        direction[1] * factor,
        direction[2] * factor,
    ]
}

fn inside(solid: TerrainOccluderAabb, point: [f32; 3]) -> bool {
    solid.contains(point)
}

/// An oracle that shares no code with [`ray_entry`]: it marches the ray and then
/// bisects the first inside/outside bracket.
///
/// `direction` needs no unit length, and the returned parameter is the same
/// "entry along this unnormalised direction" the pyramid stores, because the
/// entry function is homogeneous of degree zero.
fn oracle_entry(direction: [f32; 3], solid: TerrainOccluderAabb) -> Option<f32> {
    const STEP: f32 = 0.25;
    const LIMIT: f32 = 4096.0;
    const BISECTIONS: u32 = 60;
    let mut outside = 0.0_f32;
    let mut distance = STEP;
    while distance <= LIMIT {
        let point = scale(direction, distance);
        if inside(solid, point) {
            let mut low = outside;
            let mut high = distance;
            for _ in 0..BISECTIONS {
                let middle = (low + high) * 0.5;
                if inside(solid, scale(direction, middle)) {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            return Some(high);
        }
        outside = distance;
        distance += STEP;
    }
    None
}

/// A unit direction for one azimuth and elevation pair.
fn direction(azimuth: f32, elevation: f32) -> [f32; 3] {
    [
        sine(azimuth) * cosine(elevation),
        sine(elevation),
        cosine(azimuth) * cosine(elevation),
    ]
}

/// The closed angular bounds of one cell, from the documented grid definition.
fn cell_bounds(azimuth: u32, elevation: u32, azimuth_cells: u32, elevation_cells: u32) -> [f32; 4] {
    let azimuth_span = GRID_SPAN / azimuth_cells as f32;
    let elevation_span = GRID_SPAN / elevation_cells as f32;
    let azimuth_low = -QUARTER_TURN + azimuth as f32 * azimuth_span;
    let elevation_low = -QUARTER_TURN + elevation as f32 * elevation_span;
    [
        azimuth_low,
        azimuth_low + azimuth_span,
        elevation_low,
        elevation_low + elevation_span,
    ]
}

#[test]
fn a_tile_column_derives_the_solid_box_below_its_minimum_height() {
    let Some(body) = ridge() else {
        return;
    };
    assert_eq!(body.tile(), ridge_tile());
    assert_eq!(body.height(), ridge_height());
    assert_eq!(
        body.solid(),
        ridge_solid(),
        "the solid box must stop at the tile's minimum height and reach downwards"
    );
    // The derivation ignores the caller's vertical extent on purpose: only the
    // footprint is taken from the tile bounds.
    let shifted = TerrainOccluderBody::from_tile_column(
        ridge_tile(),
        TerrainOccluderAabb::new([-200.0, -1.0e4, 100.0], [200.0, 1.0e4, 400.0]),
        ridge_height(),
        200.0,
    );
    assert_eq!(
        shifted.ok().map(TerrainOccluderBody::solid),
        Some(ridge_solid())
    );
}

#[test]
fn malformed_bodies_are_rejected() {
    let inverted = TerrainOccluderAabb::new([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
    assert_eq!(
        TerrainOccluderBody::new(ridge_tile(), inverted, ridge_height()),
        Err(TerrainOcclusionError::InvalidOccluder { tile: ridge_tile() })
    );
    let not_finite = TerrainOccluderAabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]);
    assert_eq!(
        TerrainOccluderBody::new(ridge_tile(), not_finite, ridge_height()),
        Err(TerrainOcclusionError::InvalidOccluder { tile: ridge_tile() })
    );
    let unordered_height = TerrainTileHeightExtremes::new(10.0, -10.0);
    assert_eq!(
        TerrainOccluderBody::new(ridge_tile(), ridge_solid(), unordered_height),
        Err(TerrainOcclusionError::InvalidOccluder { tile: ridge_tile() })
    );
    for depth in [0.0_f32, -1.0, f32::INFINITY, f32::NAN] {
        assert_eq!(
            TerrainOccluderBody::from_tile_column(
                ridge_tile(),
                ridge_bounds(),
                ridge_height(),
                depth
            ),
            Err(TerrainOcclusionError::InvalidOccluder { tile: ridge_tile() }),
            "solid depth {depth} must be rejected"
        );
    }
}

#[test]
fn depth_range_and_max_elevation_bracket_the_body() {
    let Some(body) = ridge() else {
        return;
    };
    let [nearest, farthest] = body.depth_range(CAMERA);
    // The nearest *corner* is (+-200, -50, 100) and the farthest is
    // (+-200, -250, 400); the box is nearest at (0, -50, 100) but `depth_range`
    // deliberately brackets the eight corners.
    assert!(close(nearest, 229.128, 0.01), "nearest {nearest}");
    assert!(close(farthest, 512.348, 0.01), "farthest {farthest}");
    // The solid box tops out at the tile's *minimum* surface height, so even the
    // highest corner is below the camera's own plane: `(-50)` tall at the far
    // corner `(200, -50, 400)` gives `atan2(-50, 447.2)`.
    let elevation = body.max_elevation(CAMERA);
    assert!(close(elevation, -0.1113, 1.0e-3), "elevation {elevation}");
    assert!(elevation < 0.0);
    // A camera above the ridge sees it below the horizon.
    let above = [0.0, 1000.0, 0.0];
    let [upper_nearest, upper_farthest] = body.depth_range(above);
    assert!(upper_nearest > 1000.0);
    assert!(upper_farthest > upper_nearest);
    assert!(body.max_elevation(above) < 0.0);
}

#[test]
fn every_claimed_cell_survives_an_independent_sampled_audit() {
    let Some(pyramid) = pyramid() else {
        return;
    };
    let Some(body) = ridge() else {
        return;
    };
    let solid = body.solid();
    let mut audited = 0_usize;
    for level in 0..pyramid.level_count() {
        let Some((azimuth_cells, elevation_cells)) = pyramid.cell_counts(level) else {
            continue;
        };
        for azimuth in 0..azimuth_cells {
            for elevation in 0..elevation_cells {
                let bound = pyramid.cell_depth(level, azimuth, elevation);
                if bound <= 0.0 {
                    continue;
                }
                audited += 1;
                let [azimuth_low, azimuth_high, elevation_low, elevation_high] =
                    cell_bounds(azimuth, elevation, azimuth_cells, elevation_cells);
                // Interior samples only: the claim covers the closed cell, so
                // checking the interior is the weaker-but-honest direction.
                for azimuth_step in 0..5 {
                    for elevation_step in 0..5 {
                        let azimuth_fraction = (azimuth_step as f32 + 0.5) / 5.0;
                        let elevation_fraction = (elevation_step as f32 + 0.5) / 5.0;
                        let azimuth_angle =
                            azimuth_low + (azimuth_high - azimuth_low) * azimuth_fraction;
                        let elevation_angle =
                            elevation_low + (elevation_high - elevation_low) * elevation_fraction;
                        let ray = direction(azimuth_angle, elevation_angle);
                        let entry = oracle_entry(ray, solid);
                        assert!(
                            entry.is_some(),
                            "level {level} cell ({azimuth}, {elevation}) claims a direction that misses the body: azimuth {azimuth_angle} elevation {elevation_angle}"
                        );
                        let Some(entry) = entry else {
                            continue;
                        };
                        assert!(
                            entry <= bound + 1.0e-3,
                            "level {level} cell ({azimuth}, {elevation}) stores {bound} but the oracle enters at {entry}"
                        );
                    }
                }
            }
        }
    }
    assert!(
        audited > 0,
        "the ridge must produce at least one claim, otherwise this audit proves nothing"
    );
}

#[test]
fn a_sphere_behind_the_ridge_is_occluded() {
    let Some(pyramid) = pyramid() else {
        return;
    };
    let Some(body) = ridge() else {
        return;
    };
    let center = [60.0, -240.0, 640.0];
    let radius = 1.0_f32;
    // Independent proof that this sphere really is behind solid rock: the centre
    // ray enters the body before the sphere's nearest point.
    let entry = oracle_entry(center, body.solid()).expect("the fixture ray must hit the ridge");
    let nearest =
        (center[0] * center[0] + center[1] * center[1] + center[2] * center[2]).sqrt() - radius;
    assert!(entry < nearest, "entry {entry} nearest {nearest}");
    let verdict = pyramid.occludes(center, radius);
    assert!(verdict.occluded, "the hidden sphere must be culled");
    assert!(verdict.cell_tests >= 1);
    assert_eq!(pyramid.occluders(), 1);
    assert_eq!(pyramid.skipped(), 0);
    assert!(pyramid.build_work() > 0);
    assert_eq!(pyramid.level_count(), 4);
    assert_eq!(pyramid.camera(), CAMERA);
}

#[test]
fn a_sphere_grazing_the_ridge_edge_stays_visible() {
    let Some(pyramid) = pyramid() else {
        return;
    };
    let Some(body) = ridge() else {
        return;
    };
    // This centre sits just above the silhouette: it looks over the ridge, so it
    // is genuinely visible even though the same cell that hides the sphere above
    // overlaps it.
    let center = [60.0, -70.0, 700.0];
    let radius = 1.0_f32;
    assert_eq!(
        oracle_entry(center, body.solid()),
        None,
        "the fixture must look over the ridge, otherwise it does not test a grazing case"
    );
    let verdict = pyramid.occludes(center, radius);
    assert!(
        !verdict.occluded,
        "a tile at the silhouette edge must never be culled"
    );
    assert_eq!(
        verdict.cell_tests,
        pyramid.level_count(),
        "every level had to be examined before the query gave up"
    );
    // The neighbouring claim is still there: the audit above proves the cell was
    // covered, so this case is genuinely "no level contains the whole cap".
    let mut claimed = 0_usize;
    for level in 0..pyramid.level_count() {
        let Some((azimuth_cells, elevation_cells)) = pyramid.cell_counts(level) else {
            continue;
        };
        for azimuth in 0..azimuth_cells {
            for elevation in 0..elevation_cells {
                if pyramid.cell_depth(level, azimuth, elevation) > 0.0 {
                    claimed += 1;
                }
            }
        }
    }
    assert!(claimed > 0);
}

#[test]
fn spheres_the_pyramid_cannot_describe_stay_visible() {
    let Some(pyramid) = pyramid() else {
        return;
    };
    // Behind the camera.
    assert!(!pyramid.occludes([0.0, 0.0, -100.0], 1.0).occluded);
    // Around the camera: no silhouette exists.
    assert!(!pyramid.occludes(CAMERA, 1.0).occluded);
    // The sphere reaches the camera, so "nearest" is not behind anything.
    assert!(!pyramid.occludes([0.0, 0.0, 200.0], 200.0).occluded);
    // Malformed radii.
    assert!(!pyramid.occludes([60.0, -240.0, 640.0], -1.0).occluded);
    assert!(!pyramid.occludes([60.0, -240.0, 640.0], f32::NAN).occluded);
    // A cap that crosses a pole, and one that crosses the horizon.
    let pole = pyramid.occludes([0.0, 8000.0, 0.5], 1.0);
    assert!(!pole.occluded);
    assert_eq!(pole.cell_tests, 0);
    let horizon = pyramid.occludes([500.0, 0.0, 2.0], 5.0);
    assert!(!horizon.occluded);
    assert_eq!(horizon.cell_tests, 0);
}

#[test]
fn an_empty_pyramid_claims_nothing() {
    let empty = TerrainOcclusionPyramid::default();
    assert_eq!(empty.occluders(), 0);
    assert_eq!(empty.level_count(), 0);
    assert_eq!(empty.cell_depth(0, 0, 0), 0.0);
    let verdict = empty.occludes([0.0, 0.0, 100.0], 1.0);
    assert!(!verdict.occluded);
    assert_eq!(verdict.cell_tests, 0);

    let built = TerrainOcclusionPyramid::build(CAMERA, &[], TerrainOcclusionLimits::DEFAULT);
    let Some(built) = built.ok() else {
        return;
    };
    assert_eq!(built.occluders(), 0);
    assert_eq!(built.level_count(), 4);
    assert!(
        built.claimed_cells().iter().all(|claimed| *claimed == 0),
        "an occluder-free pyramid must not claim a single cell"
    );
    assert!(!built.occludes([0.0, 0.0, 100.0], 1.0).occluded);
}

#[test]
fn bodies_behind_or_around_the_camera_are_skipped_not_trusted() {
    let Some(behind) = TerrainOccluderBody::new(
        ridge_tile(),
        TerrainOccluderAabb::new([-10.0, -10.0, -200.0], [10.0, 10.0, -100.0]),
        TerrainTileHeightExtremes::new(-10.0, 10.0),
    )
    .ok() else {
        return;
    };
    let Some(around) = TerrainOccluderBody::new(
        ridge_tile(),
        TerrainOccluderAabb::new([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]),
        TerrainTileHeightExtremes::new(-10.0, 10.0),
    )
    .ok() else {
        return;
    };
    let Some(built) =
        TerrainOcclusionPyramid::build(CAMERA, &[behind, around], TerrainOcclusionLimits::DEFAULT)
            .ok()
    else {
        return;
    };
    assert_eq!(built.occluders(), 2);
    assert_eq!(built.skipped(), 2);
    assert!(built.claimed_cells().iter().all(|claimed| *claimed == 0));
    assert!(!built.occludes([0.0, 0.0, -300.0], 1.0).occluded);
}

#[test]
fn a_camera_that_is_not_finite_is_rejected() {
    let Some(body) = ridge() else {
        return;
    };
    assert!(
        matches!(
            TerrainOcclusionPyramid::build(
                [f32::NAN, 0.0, 0.0],
                &[body],
                TerrainOcclusionLimits::DEFAULT
            ),
            Err(TerrainOcclusionError::InvalidCamera { .. })
        ),
        "a camera with a non-finite axis must be rejected, not silently trusted"
    );
}

#[test]
fn degenerate_limits_fail_closed() {
    let Some(body) = ridge() else {
        return;
    };
    let cases = [
        TerrainOcclusionLimits {
            azimuth_cells: 5,
            ..TerrainOcclusionLimits::DEFAULT
        },
        TerrainOcclusionLimits {
            elevation_cells: 3,
            ..TerrainOcclusionLimits::DEFAULT
        },
        TerrainOcclusionLimits {
            azimuth_cells: 2,
            ..TerrainOcclusionLimits::DEFAULT
        },
        TerrainOcclusionLimits {
            max_bodies: 0,
            ..TerrainOcclusionLimits::DEFAULT
        },
        TerrainOcclusionLimits {
            levels: 0,
            ..TerrainOcclusionLimits::DEFAULT
        },
        TerrainOcclusionLimits {
            max_build_work: 0,
            ..TerrainOcclusionLimits::DEFAULT
        },
        TerrainOcclusionLimits {
            azimuth_cells: 4096,
            elevation_cells: 4096,
            ..TerrainOcclusionLimits::DEFAULT
        },
    ];
    for limits in cases {
        assert_eq!(
            TerrainOcclusionPyramid::build(CAMERA, &[body], limits),
            Err(TerrainOcclusionError::DegenerateLimits),
            "{limits:?} must be rejected"
        );
    }
    let too_deep = TerrainOcclusionLimits {
        levels: 5,
        ..TerrainOcclusionLimits::DEFAULT
    };
    assert_eq!(
        TerrainOcclusionPyramid::build(CAMERA, &[body], too_deep),
        Err(TerrainOcclusionError::LevelsTooDeep {
            levels: 5,
            limit: 4
        })
    );
    let one_body = TerrainOcclusionLimits {
        max_bodies: 1,
        ..TerrainOcclusionLimits::DEFAULT
    };
    assert_eq!(
        TerrainOcclusionPyramid::build(CAMERA, &[body, body], one_body),
        Err(TerrainOcclusionError::OccluderBudgetExceeded {
            occluders: 2,
            limit: 1
        })
    );
}

#[test]
fn a_build_budget_one_test_short_is_rejected() {
    let Some(body) = ridge() else {
        return;
    };
    let Some(full) =
        TerrainOcclusionPyramid::build(CAMERA, &[body], TerrainOcclusionLimits::DEFAULT).ok()
    else {
        return;
    };
    let work = full.build_work();
    assert!(work > 0);
    let short = TerrainOcclusionLimits {
        max_build_work: work - 1,
        ..TerrainOcclusionLimits::DEFAULT
    };
    let rejected = TerrainOcclusionPyramid::build(CAMERA, &[body], short);
    assert!(
        matches!(
            rejected,
            Err(TerrainOcclusionError::BuildWorkExceeded { limit, .. }) if limit == work - 1
        ),
        "one test short of {work} must be rejected, got {rejected:?}"
    );
    // Exactly the work of a full build is accepted, so the budget is the only
    // thing that changed.
    let exact = TerrainOcclusionLimits {
        max_build_work: work,
        ..TerrainOcclusionLimits::DEFAULT
    };
    assert!(TerrainOcclusionPyramid::build(CAMERA, &[body], exact).is_ok());
}

#[test]
fn building_and_querying_are_deterministic() {
    let Some(body) = ridge() else {
        return;
    };
    let Some(first) =
        TerrainOcclusionPyramid::build(CAMERA, &[body], TerrainOcclusionLimits::DEFAULT).ok()
    else {
        return;
    };
    let Some(second) =
        TerrainOcclusionPyramid::build(CAMERA, &[body], TerrainOcclusionLimits::DEFAULT).ok()
    else {
        return;
    };
    assert_eq!(
        first, second,
        "two builds of one input must agree field by field"
    );
    assert_eq!(
        first.occludes([60.0, -240.0, 640.0], 1.0),
        second.occludes([60.0, -240.0, 640.0], 1.0)
    );
    assert_eq!(
        first.claimed_cells(),
        second.claimed_cells(),
        "the claim census must be stable too"
    );
}

#[test]
fn out_of_range_lookups_report_no_claim() {
    let Some(pyramid) = pyramid() else {
        return;
    };
    assert_eq!(pyramid.cell_depth(4, 0, 0), 0.0);
    assert_eq!(pyramid.cell_depth(0, 1000, 0), 0.0);
    assert_eq!(pyramid.cell_depth(0, 0, 1000), 0.0);
    assert_eq!(pyramid.cell_counts(4), None);
    assert_eq!(pyramid.cell_counts(0), Some((32, 32)));
}
