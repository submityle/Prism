//! Invariants of the cross-tile navigation host.
//!
//! The fixtures are flat level-2 tiles on the positive-X cube face: four cells per
//! side, one metre of lattice spacing, and no height variation, so a route's cost is
//! exactly the number of straight and diagonal steps times their published prices.
//! Blocking is expressed through cell regions instead of terrain, which keeps the
//! geometry identical between a case that detours and a case that cannot.
//!
//! What these tests pin down:
//!
//! * a route inside one tile is priced by the grid;
//! * a route across tiles is stitched through measured seam ports, and a blocked seam
//!   forces a detour or an explicit refusal;
//! * a missing grid becomes a demand that merges instead of growing, and a retry after
//!   the load succeeds;
//! * a source change drops the cached grid instead of reusing it;
//! * every one of the five budgets refuses at one unit short and leaves the host
//!   unchanged;
//! * two identical scripts leave two hosts in identical states.

use alloc::vec;
use alloc::vec::Vec;

use crate::nav_host::resample::derive_resampled_seam;
use crate::{
    NavHost, NavHostAnswer, NavHostConfig, NavHostError, NavHostPath, NavHostRequest,
    NavHostRouteRequest, NavHostState, NavLegCacheStats, NavRouteAnswer, NavRoutePath,
    NavSampleReduction, NavSeamContract, NavSeamField, NavSeamSide, NavSmoothing, NavTileCell,
};
use prism_world_terrain::{
    build_nav_grid, CollisionRepresentationKind, CubeFace, NavBuildLimits, NavCell, NavError,
    NavGrid, NavLattice, NavQueryLimits, NavRegion, NavSource, TileEdge, TileKey,
};

/// Level of every fixture tile, so `4 x 4` cells and `5 x 5` samples.
const LEVEL: u8 = 2;
/// Cells per tile side.
const SIDE: u32 = 4;
/// Lattice spacing in millimetres.
const SPACING_MM: u32 = 1_000;
/// Fingerprint of a grid built from the first collision surface.
const FIRST: u64 = 7;
/// Fingerprint of a grid built after the collision surface moved.
const SECOND: u64 = 8;

fn key(x: u32, y: u32) -> TileKey {
    TileKey::new(CubeFace::PositiveX, LEVEL, x, y).expect("fixture tile")
}

fn cross_key(face: CubeFace, x: u32, y: u32) -> TileKey {
    TileKey::new(face, LEVEL, x, y).expect("fixture cross-face tile")
}

fn cell(x: u32, z: u32) -> NavCell {
    NavCell::new(x, z)
}

fn nav_source(tile: TileKey, fingerprint: u64) -> NavSource {
    NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile,
        u32::from(LEVEL),
        fingerprint,
    )
}

/// Builds a grid for `tile`, marking the listed cells with the listed region.
fn grid(tile: TileKey, fingerprint: u64, marks: &[(u32, u32, NavRegion)]) -> NavGrid {
    build_with(tile, fingerprint, SPACING_MM, marks)
}

fn build_with(
    tile: TileKey,
    fingerprint: u64,
    spacing_mm: u32,
    marks: &[(u32, u32, NavRegion)],
) -> NavGrid {
    let samples = (SIDE + 1) * (SIDE + 1);
    let heights = vec![0i32; samples as usize];
    let mut regions = vec![NavRegion::OPEN; (SIDE * SIDE) as usize];
    for &(x, z, region) in marks {
        regions[(z * SIDE + x) as usize] = region;
    }
    let lattice = NavLattice::new(LEVEL, spacing_mm, &heights, &regions).expect("fixture lattice");
    let limits = NavBuildLimits::new(1 << 10, 1 << 10, 1 << 20, 1 << 20, 4_000, 4_096);
    build_nav_grid(&lattice, nav_source(tile, fingerprint), limits).expect("fixture grid")
}

/// Every cell of column `x`, blocked.
fn blocked_column(x: u32) -> Vec<(u32, u32, NavRegion)> {
    let mut marks = Vec::new();
    for z in 0..SIDE {
        marks.push((x, z, NavRegion::STRUCTURE));
    }
    marks
}

fn roomy() -> NavHostConfig {
    NavHostConfig::new(16, 64, 4_096, 1 << 22, 1 << 22)
}

fn limits() -> NavQueryLimits {
    NavQueryLimits::new(512, 65_536, 512, 4_096, 1 << 20)
}

fn bare_host(config: NavHostConfig) -> NavHost {
    NavHost::new(config).expect("fixture host")
}

/// A host holding the two-tile corridor `A = (1, 1)` and `B = (2, 1)`.
fn corridor(config: NavHostConfig) -> NavHost {
    let mut host = bare_host(config);
    host.install(grid(key(1, 1), FIRST, &[]))
        .expect("fixture install a");
    host.install(grid(key(2, 1), FIRST, &[]))
        .expect("fixture install b");
    host
}

fn corridor_request() -> NavHostRequest {
    NavHostRequest::new(
        NavTileCell::new(key(1, 1), cell(1, 1)),
        NavTileCell::new(key(2, 1), cell(2, 1)),
        limits(),
    )
}

fn ready(answer: NavHostAnswer) -> NavHostPath {
    match answer {
        NavHostAnswer::Ready(path) => path,
        other => panic!("expected a route, got {other:?}"),
    }
}

#[test]
fn single_tile_route_is_priced_by_the_grid() {
    let mut host = bare_host(roomy());
    host.install(grid(key(1, 1), FIRST, &[])).expect("install");
    let request = NavHostRequest::new(
        NavTileCell::new(key(1, 1), cell(0, 0)),
        NavTileCell::new(key(1, 1), cell(3, 3)),
        limits(),
    );
    let path = ready(host.query(&request).expect("single-tile query"));
    assert_eq!(path.tiles(), &[key(1, 1)]);
    assert_eq!(path.crossings().len(), 0);
    assert_eq!(path.segments().len(), 1);
    // Three diagonal steps at 14 each, and nothing else.
    assert_eq!(path.cost(), 42);
    assert_eq!(path.segments()[0].cells().len(), 4);
    assert_eq!(path.segments()[0].cost(), 42);
    assert_eq!(path.cell_count(), 4);
}

#[test]
fn cross_tile_route_stitches_two_legs_through_one_seam() {
    let mut host = corridor(roomy());
    let path = ready(host.query(&corridor_request()).expect("corridor query"));
    assert_eq!(path.tiles(), &[key(1, 1), key(2, 1)]);
    assert_eq!(path.segments().len(), 2);
    assert_eq!(path.crossings().len(), 1);
    let crossing = path.crossings()[0];
    assert_eq!(crossing.from(), key(1, 1));
    assert_eq!(crossing.to(), key(2, 1));
    assert_eq!(crossing.edge(), TileEdge::East);
    // The port is the one whose own frame sits opposite the goal, which is index 1 on
    // both sides: the two tiles share one cube face, so no sample is mirrored here.
    assert_eq!(crossing.from_cell(), cell(3, 1));
    assert_eq!(crossing.to_cell(), cell(0, 1));
    assert_eq!(crossing.from_cell().z(), crossing.to_cell().z());
    assert_eq!(crossing.cost(), 10);
    // The legs meet the crossing exactly: each leg ends where the crossing begins and
    // begins where the previous crossing ended.
    assert_eq!(
        path.segments()[0].cells().last(),
        Some(&crossing.from_cell())
    );
    assert_eq!(
        path.segments()[1].cells().first(),
        Some(&crossing.to_cell())
    );
    // Two straight steps in A, the crossing, two straight steps in B.
    assert_eq!(path.cost(), 20 + 10 + 20);
}

#[test]
fn blocked_seam_forces_a_detour_through_two_more_tiles() {
    let a = key(1, 1);
    let b = key(2, 1);
    let c = key(1, 2);
    let d = key(2, 2);
    let mut host = bare_host(roomy());
    host.install(grid(a, FIRST, &blocked_column(3)))
        .expect("install a");
    for tile in [b, c, d] {
        host.install(grid(tile, FIRST, &[])).expect("install");
    }
    let path = ready(host.query(&corridor_request()).expect("detour query"));
    // The direct seam is blocked, so the only remaining order is A -> C -> D -> B.
    assert_eq!(path.tiles(), &[a, c, d, b]);
    assert_eq!(path.crossings().len(), 3);
    assert_eq!(path.segments().len(), 4);
    let edges: Vec<TileEdge> = path
        .crossings()
        .iter()
        .map(|crossing| crossing.edge())
        .collect();
    assert_eq!(
        edges,
        vec![TileEdge::North, TileEdge::East, TileEdge::South]
    );
    for (index, crossing) in path.crossings().iter().enumerate() {
        assert_eq!(
            Some(&crossing.from_cell()),
            path.segments()[index].cells().last()
        );
        assert_eq!(
            Some(&crossing.to_cell()),
            path.segments()[index + 1].cells().first()
        );
    }
    assert!(path.cost() > 0);
}

#[test]
fn blocked_seam_without_a_detour_is_refused_and_changes_nothing() {
    let mut host = bare_host(roomy());
    host.install(grid(key(1, 1), FIRST, &blocked_column(3)))
        .expect("install a");
    host.install(grid(key(2, 1), FIRST, &[]))
        .expect("install b");
    let before = host.state();
    let error = host
        .query(&corridor_request())
        .expect_err("blocked seam must not answer");
    assert!(matches!(error, NavHostError::NoRoute { .. }), "{error:?}");
    assert_eq!(host.state(), before);
}

#[test]
fn missing_grid_records_one_merged_demand() {
    let mut host = bare_host(roomy());
    host.install(grid(key(1, 1), FIRST, &[]))
        .expect("install a");
    host.expect(nav_source(key(2, 1), FIRST)).expect("expect b");
    let first = host.query(&corridor_request()).expect("first query");
    match &first {
        NavHostAnswer::NeedsTiles { tiles } => {
            assert_eq!(tiles.len(), 1);
            assert_eq!(tiles[0].tile(), key(2, 1));
            assert_eq!(tiles[0].requests(), 1);
        }
        other => panic!("expected a demand, got {other:?}"),
    }
    let second = host.query(&corridor_request()).expect("second query");
    match &second {
        NavHostAnswer::NeedsTiles { tiles } => {
            assert_eq!(tiles.len(), 1);
            assert_eq!(tiles[0].requests(), 2);
        }
        other => panic!("expected a demand, got {other:?}"),
    }
    // The repeat merged: still one record, same registration order.
    let demands = host.demands();
    assert_eq!(demands.len(), 1);
    assert_eq!(demands[0].tile(), key(2, 1));
    assert_eq!(demands[0].requests(), 2);
    assert_eq!(demands[0].seq(), 0);
    assert!(!demands[0].satisfied());
    assert_eq!(host.pending_demands(), vec![key(2, 1)]);
    assert_eq!(host.grid_count(), 1);
}

#[test]
fn retry_serves_once_the_demanded_tile_arrives() {
    let mut host = bare_host(roomy());
    host.install(grid(key(1, 1), FIRST, &[]))
        .expect("install a");
    host.expect(nav_source(key(2, 1), FIRST)).expect("expect b");
    host.query(&corridor_request())
        .expect("query raises the demand");
    host.install(grid(key(2, 1), FIRST, &[]))
        .expect("install b");
    let path = ready(
        host.retry(&corridor_request(), &[key(2, 1)])
            .expect("retry after load"),
    );
    assert_eq!(path.tiles(), &[key(1, 1), key(2, 1)]);
    let demand = host.demand(key(2, 1)).expect("demand record");
    assert!(demand.satisfied());
    assert_eq!(demand.requests(), 1);
    // A second retry is idempotent: same route, same counts.
    let again = ready(
        host.retry(&corridor_request(), &[key(2, 1)])
            .expect("second retry"),
    );
    assert_eq!(again, path);
    assert_eq!(host.demand(key(2, 1)).expect("demand record"), demand);
    assert!(host.pending_demands().is_empty());
}

#[test]
fn retry_refuses_while_a_demanded_tile_is_still_missing() {
    let mut host = bare_host(roomy());
    host.install(grid(key(1, 1), FIRST, &[]))
        .expect("install a");
    host.expect(nav_source(key(2, 1), FIRST)).expect("expect b");
    host.query(&corridor_request())
        .expect("query raises the demand");
    let before = host.state();
    let error = host
        .retry(&corridor_request(), &[key(2, 1)])
        .expect_err("retry must wait");
    assert_eq!(
        error,
        NavHostError::DemandPending {
            missing: vec![key(2, 1)]
        }
    );
    assert_eq!(host.state(), before);
    let empty = host
        .retry(&corridor_request(), &[])
        .expect_err("empty retry");
    assert_eq!(empty, NavHostError::DemandEmpty);
}

#[test]
fn source_change_drops_the_cached_grid_instead_of_reusing_it() {
    let mut host = corridor(roomy());
    let path = ready(host.query(&corridor_request()).expect("first query"));
    assert_eq!(path.segments()[1].source(), nav_source(key(2, 1), FIRST));
    let receipt = host
        .expect(nav_source(key(2, 1), SECOND))
        .expect("expect moved source");
    assert!(receipt.invalidated());
    assert_eq!(receipt.previous(), Some(nav_source(key(2, 1), FIRST)));
    assert!(host.grid(key(2, 1)).is_none());
    assert_eq!(host.source(key(2, 1)), None);
    assert_eq!(host.grid_count(), 1);
    // The stale grid cannot answer any more, so the tile is a demand again.
    let answer = host
        .query(&corridor_request())
        .expect("query after invalidation");
    match &answer {
        NavHostAnswer::NeedsTiles { tiles } => {
            assert_eq!(tiles.len(), 1);
            assert_eq!(tiles[0].tile(), key(2, 1));
        }
        other => panic!("expected a demand, got {other:?}"),
    }
    host.install(grid(key(2, 1), SECOND, &[]))
        .expect("install rebuilt grid");
    let path = ready(
        host.retry(&corridor_request(), &[key(2, 1)])
            .expect("retry after rebuild"),
    );
    // The rebuilt grid is the one the route reports.
    assert_eq!(path.segments()[1].source(), nav_source(key(2, 1), SECOND));
    assert!(host.demand(key(2, 1)).expect("demand").satisfied());
}

#[test]
fn budgets_refuse_one_unit_short_and_change_nothing() {
    let measured = {
        let mut host = corridor(roomy());
        let path = ready(host.query(&corridor_request()).expect("baseline"));
        (
            path.nodes(),
            path.expanded(),
            path.work_units(),
            host.resident_bytes() + path.bytes(),
        )
    };
    let (nodes, expanded, work, bytes) = measured;
    type Refusal = fn(&NavHostError) -> bool;
    let cases: [(NavHostConfig, Refusal); 3] = [
        (
            NavHostConfig::new(16, nodes - 1, 4_096, 1 << 22, 1 << 22),
            |error| matches!(error, NavHostError::HighLevelNodeLimit { .. }),
        ),
        (
            NavHostConfig::new(16, 64, expanded - 1, 1 << 22, 1 << 22),
            |error| matches!(error, NavHostError::ExpandedLimit { .. }),
        ),
        (
            NavHostConfig::new(16, 64, 4_096, bytes - 1, 1 << 22),
            // The host hands each leg whatever byte budget it has left, so the byte
            // dimension refuses either at the seam/node reservation or inside the leg.
            |error| {
                matches!(
                    error,
                    NavHostError::ByteLimit { .. }
                        | NavHostError::Tile {
                            error: NavError::PathByteLimit { .. } | NavError::ScratchLimit { .. },
                            ..
                        }
                )
            },
        ),
    ];
    for (config, matches_error) in cases {
        let mut host = corridor(config);
        let before = host.state();
        let error = host
            .query(&corridor_request())
            .expect_err("one unit short must refuse");
        assert!(matches_error(&error), "{error:?}");
        assert_eq!(host.state(), before, "a refusal must change nothing");
    }
    // Work is measured separately because the seam scan charges it up front.
    let mut host = corridor(NavHostConfig::new(16, 64, 4_096, 1 << 22, work - 1));
    let before = host.state();
    let error = host
        .query(&corridor_request())
        .expect_err("work one short must refuse");
    assert!(matches!(error, NavHostError::WorkLimit { .. }), "{error:?}");
    assert_eq!(host.state(), before);
    // The tile budget refuses the second registration, not the query.
    let mut host = bare_host(NavHostConfig::new(1, 64, 4_096, 1 << 22, 1 << 22));
    host.install(grid(key(1, 1), FIRST, &[]))
        .expect("install a");
    let before = host.state();
    let error = host
        .install(grid(key(2, 1), FIRST, &[]))
        .expect_err("tile one short must refuse");
    assert_eq!(
        error,
        NavHostError::TileLimit {
            needed: 2,
            limit: 1
        }
    );
    assert_eq!(host.state(), before);
}

#[test]
fn two_identical_scripts_produce_identical_hosts() {
    fn script() -> (Vec<NavHostAnswer>, NavHostState) {
        let mut host = bare_host(roomy());
        host.install(grid(key(1, 1), FIRST, &[]))
            .expect("install a");
        host.expect(nav_source(key(2, 1), FIRST)).expect("expect b");
        let mut answers = Vec::new();
        answers.push(host.query(&corridor_request()).expect("needs"));
        answers.push(host.query(&corridor_request()).expect("needs again"));
        host.install(grid(key(2, 1), FIRST, &[]))
            .expect("install b");
        answers.push(
            host.retry(&corridor_request(), &[key(2, 1)])
                .expect("retry"),
        );
        answers.push(host.query(&corridor_request()).expect("ready"));
        answers.push(host.query(&corridor_request()).expect("ready again"));
        (answers, host.state())
    }
    let first = script();
    let second = script();
    assert_eq!(first.0, second.0);
    assert_eq!(first.1, second.1);
    // The counters the answers carry are part of the equality, and they are the ones a
    // cache would silently perturb.
    let path = ready(first.0.last().expect("last answer").clone());
    assert_eq!(path.cache_hits(), 2);
    assert_eq!(path.cache_misses(), 0);
}

#[test]
fn cross_face_seam_mirrors_the_sample_index() {
    let from = cross_key(CubeFace::PositiveX, 2, 0);
    // The positive-X south edge meets the negative-Y east edge with a reversed transform,
    // which is exactly the case a naive index pairing would get wrong. The neighbour is
    // resolved through the transform rather than assumed, so the test cannot pass by
    // storing two tiles that merely happen to sit next to each other.
    let (to, to_edge, _) = from
        .neighbor_edge_index(TileEdge::South, SIDE + 1, 0)
        .expect("fixture cross-face neighbour");
    assert_eq!(to.face(), CubeFace::NegativeY);
    assert_eq!(to_edge, TileEdge::East);
    let mut host = bare_host(roomy());
    host.install(grid(from, FIRST, &[])).expect("install from");
    host.install(grid(to, FIRST, &[])).expect("install to");
    let request = NavHostRequest::new(
        NavTileCell::new(from, cell(2, 2)),
        NavTileCell::new(to, cell(2, 2)),
        limits(),
    );
    let path = ready(host.query(&request).expect("cross-face query"));
    assert_eq!(path.tiles(), &[from, to]);
    let crossing = path.crossings()[0];
    assert_eq!(crossing.edge(), TileEdge::South);
    assert_eq!(crossing.to(), to);
    // South indexes along x and East along z; the mirrored transform means the two
    // indices sum to one less than the sample side.
    assert_eq!(crossing.from_cell().x() + crossing.to_cell().z(), SIDE - 1);
}

#[test]
fn rough_landing_prices_the_crossing_with_the_penalty() {
    let mut host = bare_host(roomy());
    host.install(grid(key(1, 1), FIRST, &[]))
        .expect("install a");
    let mut rough = Vec::new();
    for z in 0..SIDE {
        rough.push((0, z, NavRegion::ROUGH));
    }
    host.install(grid(key(2, 1), FIRST, &rough))
        .expect("install b");
    let path = ready(host.query(&corridor_request()).expect("rough query"));
    // The entering cell is rough, so the crossing costs a straight step times the
    // published rough multiplier.
    assert_eq!(path.crossings()[0].cost(), 20);
    assert_eq!(
        path.crossings()[0].to_cell(),
        cell(0, path.crossings()[0].to_cell().z())
    );
}

#[test]
fn mismatched_criteria_refuse_the_seam() {
    let mut host = bare_host(roomy());
    host.install(grid(key(1, 1), FIRST, &[]))
        .expect("install a");
    host.install(build_with(key(2, 1), FIRST, 2_000, &[]))
        .expect("install b");
    let before = host.state();
    let error = host
        .query(&corridor_request())
        .expect_err("a spacing mismatch has no seam");
    match error {
        NavHostError::SeamCriteriaMismatch { from, to, field } => {
            assert_eq!(from, key(1, 1));
            assert_eq!(to, key(2, 1));
            assert_eq!(field, NavSeamField::Spacing);
        }
        other => panic!("expected a seam refusal, got {other:?}"),
    }
    assert_eq!(host.state(), before);
}

// --- Multi-leg requests, smoothing, and declared resampling contracts ----------------
//
// The fixtures above are all one level and one spacing, so every boundary either matches
// or is refused. The cases below add the three things a mover actually needs: a request
// with waypoints, a path that has been shortcut, and a boundary between two levels of
// detail that the caller has promised to resample.

/// Level of the finer fixture: `8 x 8` cells, nine samples a side.
const FINE_LEVEL: u8 = 3;
/// Spacing of the finer fixture, exactly half of [`SPACING_MM`].
const FINE_SPACING_MM: u32 = 500;

/// Source token for a grid at an explicit level, so a tile key can carry finer data.
fn nav_source_at(tile: TileKey, level: u8, fingerprint: u64) -> NavSource {
    NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile,
        u32::from(level),
        fingerprint,
    )
}

/// Builds a grid at `level` with optional heights.
///
/// An empty `heights` slice means a flat surface, which is what every case except the
/// resampling counterexample wants: on a flat surface the only reason to refuse a port is
/// the reduction rule itself, not the terrain.
fn build_at(
    tile: TileKey,
    fingerprint: u64,
    level: u8,
    spacing_mm: u32,
    heights: &[i32],
    marks: &[(u32, u32, NavRegion)],
) -> NavGrid {
    let cells = 1u32 << level;
    let side = cells + 1;
    let mut regions = vec![NavRegion::OPEN; (cells * cells) as usize];
    for &(x, z, region) in marks {
        regions[(z * cells + x) as usize] = region;
    }
    let heights_mm: Vec<i32> = if heights.is_empty() {
        vec![0i32; (side * side) as usize]
    } else {
        heights.to_vec()
    };
    let lattice = NavLattice::new(level, spacing_mm, &heights_mm, &regions).expect("fine lattice");
    let limits = NavBuildLimits::new(1 << 10, 1 << 12, 1 << 20, 1 << 20, 4_000, 4_096);
    build_nav_grid(&lattice, nav_source_at(tile, level, fingerprint), limits).expect("fine grid")
}

fn route_start(start: NavTileCell, goal: NavTileCell) -> NavHostRouteRequest {
    NavHostRouteRequest::new(start, goal, limits())
}

fn ready_route(answer: NavRouteAnswer) -> NavRoutePath {
    match answer {
        NavRouteAnswer::Ready(path) => path,
        other => panic!("expected a route, got {other:?}"),
    }
}

/// The `2 x 2` block of tiles the waypoint cases walk around: `A` north-west, `B`
/// north-east, `D` south-east, `E` south-west.
fn block() -> NavHost {
    let mut host = bare_host(roomy());
    for (x, z) in [(1, 1), (2, 1), (2, 2), (1, 2)] {
        host.install(grid(key(x, z), FIRST, &[])).expect("install");
    }
    host
}

#[test]
fn waypoints_join_into_one_route_with_one_segment_per_tile() {
    let a = key(1, 1);
    let b = key(2, 1);
    let d = key(2, 2);
    let e = key(1, 2);
    let mut host = block();
    let request = NavHostRouteRequest::new(
        NavTileCell::new(a, cell(1, 1)),
        NavTileCell::new(e, cell(1, 1)),
        limits(),
    )
    .with_waypoints(&[
        NavTileCell::new(b, cell(1, 1)),
        NavTileCell::new(d, cell(1, 1)),
    ]);
    assert_eq!(request.leg_count(), 3);
    let route = ready_route(host.query_route(&request).expect("waypoint query"));
    // The three legs are three tiles in sequence, and the joined route keeps the
    // invariant the single-leg host already publishes.
    assert_eq!(route.tiles(), &[a, b, d, e]);
    assert_eq!(route.segments().len(), route.tiles().len());
    assert_eq!(route.crossings().len() + 1, route.tiles().len());
    assert_eq!(route.legs().len(), 3);
    for (index, leg) in route.legs().iter().enumerate() {
        assert_eq!(leg.index() as usize, index);
        assert!(!leg.cached());
    }
    // The shared corner cell appears once: each leg after the first drops the cell it
    // started on, which is the previous leg's last cell.
    let mut cells = 0;
    for segment in route.segments() {
        cells += segment.cells().len();
        assert!(segment.cells().iter().all(|cell| {
            host.grid(segment.tile())
                .and_then(|grid| grid.component_of(*cell))
                .is_some()
        }));
    }
    assert_eq!(route.cell_count(), cells);
    // The price of the joined route is its tiles' legs plus the seams between them; a
    // crossing is a step the mover pays for even though no tile owns it.
    let crossings: u64 = route
        .crossings()
        .iter()
        .map(|crossing| crossing.cost())
        .sum();
    assert_eq!(
        route.cost(),
        route
            .segments()
            .iter()
            .fold(crossings, |sum, segment| sum + segment.cost())
    );
    assert_eq!(crossings, 30);
}

#[test]
fn waypoints_inside_one_tile_collapse_into_a_single_segment() {
    let a = key(1, 1);
    let mut host = bare_host(roomy());
    host.install(grid(a, FIRST, &[])).expect("install");
    let request = NavHostRouteRequest::new(
        NavTileCell::new(a, cell(0, 0)),
        NavTileCell::new(a, cell(3, 3)),
        limits(),
    )
    .with_waypoint(NavTileCell::new(a, cell(1, 1)));
    let route = ready_route(host.query_route(&request).expect("tile-local waypoints"));
    assert_eq!(route.legs().len(), 2);
    // Two legs, one tile: the segments merge because they describe the same grid, and the
    // joined route is byte-for-byte the single-tile answer the host already published.
    assert_eq!(route.tiles(), &[a]);
    assert_eq!(route.segments().len(), 1);
    assert_eq!(route.crossings().len(), 0);
    assert_eq!(route.cost(), 42);
    assert_eq!(route.segments()[0].cells().len(), 4);
    // A repeated waypoint is not a leg: it has nowhere to go.
    let request = request.with_waypoint(NavTileCell::new(a, cell(3, 3)));
    let route = ready_route(host.query_route(&request).expect("repeated waypoint"));
    assert_eq!(route.legs().len(), 2);
    assert_eq!(route.cost(), 42);
}

#[test]
fn a_disconnected_leg_refuses_the_whole_request() {
    let a = key(1, 1);
    let b = key(2, 1);
    let c = key(2, 2);
    let mut host = bare_host(roomy());
    // The goal cell of `C` is walled in on all three sides, so it is a component no seam
    // port can reach, and `C` only borders `B`. The first leg is still perfectly walkable,
    // which is what makes the refusal a statement about the second leg.
    let walls = [
        (2, 2, NavRegion::STRUCTURE),
        (3, 2, NavRegion::STRUCTURE),
        (2, 3, NavRegion::STRUCTURE),
    ];
    host.install(grid(a, FIRST, &[])).expect("install a");
    host.install(grid(b, FIRST, &[])).expect("install b");
    host.install(grid(c, FIRST, &walls)).expect("install c");
    let before = host.state();
    let request = NavHostRouteRequest::new(
        NavTileCell::new(a, cell(1, 1)),
        NavTileCell::new(c, cell(3, 3)),
        limits(),
    )
    .with_waypoint(NavTileCell::new(b, cell(1, 1)));
    let error = host.query_route(&request).expect_err("leg must refuse");
    // A mover cannot consume a prefix, so a leg that cannot be found refuses the request
    // as a whole and names the leg that failed.
    assert!(
        matches!(error, NavHostError::Leg { leg: 1, .. }),
        "{error:?}"
    );
    assert_eq!(host.state(), before, "a refusal must change nothing");
}

#[test]
fn a_declared_contract_connects_a_finer_neighbour() {
    let a = key(1, 1);
    let b = key(2, 1);
    let mut host = bare_host(roomy());
    host.install(grid(a, FIRST, &[])).expect("install coarse");
    host.install(build_at(b, FIRST, FINE_LEVEL, FINE_SPACING_MM, &[], &[]))
        .expect("install fine");
    let contract = NavSeamContract::new(
        a,
        LEVEL,
        SPACING_MM,
        b,
        FINE_LEVEL,
        FINE_SPACING_MM,
        NavSeamSide::To,
    );
    let request = route_start(
        NavTileCell::new(a, cell(1, 1)),
        NavTileCell::new(b, cell(2, 1)),
    )
    .with_contract(contract);
    let route = ready_route(host.query_route(&request).expect("declared seam"));
    assert_eq!(route.tiles(), &[a, b]);
    assert_eq!(route.crossings().len(), 1);
    let crossing = route.crossings()[0];
    assert_eq!(crossing.edge(), TileEdge::East);
    // The coarse side keeps its own index, and the fine side is anchored on the first fine
    // sample of the group the coarse cell spans.
    assert_eq!(crossing.from_cell(), cell(3, 0));
    assert_eq!(crossing.to_cell(), cell(0, 0));
    assert_eq!(crossing.cost(), 10);
}

#[test]
fn an_undeclared_finer_neighbour_is_still_refused() {
    let a = key(1, 1);
    let b = key(2, 1);
    let mut host = bare_host(roomy());
    host.install(grid(a, FIRST, &[])).expect("install coarse");
    host.install(build_at(b, FIRST, FINE_LEVEL, FINE_SPACING_MM, &[], &[]))
        .expect("install fine");
    let before = host.state();
    // No contract: the boundary is refused exactly as before, and the refusal names the
    // first criterion that disagrees.
    let request = route_start(
        NavTileCell::new(a, cell(1, 1)),
        NavTileCell::new(b, cell(2, 1)),
    );
    let error = host
        .query_route(&request)
        .expect_err("undeclared seam must refuse");
    match error {
        NavHostError::Leg { error, .. } => {
            assert!(
                matches!(
                    *error,
                    NavHostError::SeamCriteriaMismatch {
                        field: NavSeamField::Level,
                        ..
                    }
                ),
                "{error:?}"
            );
        }
        other => panic!("expected a leg-wrapped criteria mismatch, got {other:?}"),
    }
    assert_eq!(host.state(), before);
}

/// A flat ramp in `z`: every sample of row `z` sits `step * z` millimetres high.
///
/// The step is the largest one the grid's own criterion allows at its spacing, so every
/// cell of the surface is walkable and the ramp is a legitimate terrain rather than a
/// spike the builder would have walled off.
fn ramp(side: u32, step: i32) -> Vec<i32> {
    (0..side)
        .flat_map(|z| core::iter::repeat_n(step * z as i32, side as usize))
        .collect()
}

#[test]
fn conservative_reduction_refuses_a_staircase_the_endpoints_would_allow() {
    let a = key(1, 1);
    let b = key(2, 1);
    // A ratio of four is the smallest one where the conservative rule and a naive
    // endpoint reading disagree. At ratio two the one skipped sample is also a corner of
    // a fine cell, so the fine grid's own build already rejects it; at four the group's
    // interior can climb one legal step at a time and still leave the coarse cell's
    // envelope, which only the reduction rule looks at.
    let coarse_heights = ramp(5, 4_000);
    let fine_heights = ramp(17, 1_000);
    let coarse = build_at(a, FIRST, LEVEL, SPACING_MM, &coarse_heights, &[]);
    let terrace = build_at(b, FIRST, 4, 250, &fine_heights, &[]);
    let contract = NavSeamContract::new(a, LEVEL, SPACING_MM, b, 4, 250, NavSeamSide::To);
    let plan = contract
        .resolve(&coarse, &terrace)
        .expect("ratio four resolves");
    // The two endpoints of the group under coarse index 1 agree exactly: `(4, 1)` and
    // `(0, 4)` are the same physical sample, as are `(4, 2)` and `(0, 8)`. An endpoint
    // reading therefore sees a perfectly connected boundary.
    assert_eq!(coarse.sample_height_mm(4, 1), Some(4_000));
    assert_eq!(terrace.sample_height_mm(0, 4), Some(4_000));
    assert_eq!(coarse.sample_height_mm(4, 2), Some(8_000));
    assert_eq!(terrace.sample_height_mm(0, 8), Some(8_000));
    // Between them the fine side climbs two legal steps, ending up 2000 above the coarse
    // start: legal per fine cell, illegal as a coarse cell, and hence no port.
    assert_eq!(terrace.sample_height_mm(0, 5), Some(5_000));
    assert_eq!(terrace.sample_height_mm(0, 6), Some(6_000));
    assert_eq!(terrace.sample_height_mm(0, 7), Some(7_000));
    let seam =
        derive_resampled_seam(&coarse, &terrace, TileEdge::East, plan).expect("terrace derivation");
    assert!(
        seam.pairs().is_empty(),
        "a staircase must not produce a port: {:?}",
        seam.pairs()
    );
    // The control: the same declaration on a flat pair does connect, so the refusal above
    // is the reduction rule and not the declaration being rejected wholesale.
    let flat_coarse = grid(a, FIRST, &[]);
    let flat_fine = build_at(b, FIRST, 4, 250, &[], &[]);
    let contract = NavSeamContract::new(a, LEVEL, SPACING_MM, b, 4, 250, NavSeamSide::To);
    let plan = contract
        .resolve(&flat_coarse, &flat_fine)
        .expect("flat resolves");
    let seam = derive_resampled_seam(&flat_coarse, &flat_fine, TileEdge::East, plan)
        .expect("flat derivation");
    assert_eq!(seam.pairs().len(), 4);
    assert!(seam
        .pairs()
        .iter()
        .all(|pair| pair.departure_cell().x() == 3 && pair.to_cell().x() == 0));
    // End to end the refusal is a route refusal, not a host error: the boundary simply
    // offers no port, exactly as a walled seam would.
    let mut host = bare_host(roomy());
    host.install(coarse).expect("install coarse");
    host.install(terrace).expect("install terrace");
    let request = route_start(
        NavTileCell::new(a, cell(1, 1)),
        NavTileCell::new(b, cell(2, 1)),
    )
    .with_contract(contract);
    let error = host
        .query_route(&request)
        .expect_err("a staircase has no port");
    match error {
        NavHostError::Leg { error, .. } => {
            assert!(matches!(*error, NavHostError::NoRoute { .. }), "{error:?}")
        }
        other => panic!("expected a leg-wrapped no-route, got {other:?}"),
    }
}

#[test]
fn best_case_reduction_is_refused_outright() {
    let a = key(1, 1);
    let b = key(2, 1);
    let mut host = bare_host(roomy());
    host.install(grid(a, FIRST, &[])).expect("install coarse");
    host.install(build_at(b, FIRST, FINE_LEVEL, FINE_SPACING_MM, &[], &[]))
        .expect("install fine");
    let before = host.state();
    let contract = NavSeamContract::new(
        a,
        LEVEL,
        SPACING_MM,
        b,
        FINE_LEVEL,
        FINE_SPACING_MM,
        NavSeamSide::To,
    )
    .with_reduction(NavSampleReduction::BestCase);
    let request = route_start(
        NavTileCell::new(a, cell(1, 1)),
        NavTileCell::new(b, cell(2, 1)),
    )
    .with_contract(contract);
    let error = host
        .query_route(&request)
        .expect_err("best case must refuse");
    match error {
        NavHostError::Leg { error, .. } => assert!(
            matches!(*error, NavHostError::SeamContractUnconservative { .. }),
            "{error:?}"
        ),
        other => panic!("expected an unconservative contract refusal, got {other:?}"),
    }
    assert_eq!(host.state(), before);
}

#[test]
fn smoothing_thins_the_cell_chain_without_moving_endpoints_or_price() {
    let a = key(1, 1);
    // The unsmoothed answer, taken from its own host so the two runs cannot share a cache.
    let mut plain_host = bare_host(roomy());
    plain_host
        .install(grid(a, FIRST, &[(2, 1, NavRegion::STRUCTURE)]))
        .expect("install plain");
    let plain = ready_route(
        plain_host
            .query_route(&route_start(
                NavTileCell::new(a, cell(0, 0)),
                NavTileCell::new(a, cell(3, 1)),
            ))
            .expect("plain route"),
    );
    let mut host = bare_host(roomy());
    host.install(grid(a, FIRST, &[(2, 1, NavRegion::STRUCTURE)]))
        .expect("install");
    let request = route_start(
        NavTileCell::new(a, cell(0, 0)),
        NavTileCell::new(a, cell(3, 1)),
    )
    .with_smoothing(NavSmoothing::PerSegment);
    let route = ready_route(host.query_route(&request).expect("smoothed route"));
    let report = route.smoothing();
    assert_eq!(report.requested(), NavSmoothing::PerSegment);
    assert_eq!(report.smoothed(), 1);
    assert_eq!(report.degraded(), 0);
    // Shortcutting never costs more than the search did, and the path is re-priced from
    // the cells it now holds rather than from the cells it used to hold.
    // The raw chain is already optimal for the grid's own step costs, so a shortcut can at
    // best tie: smoothing thins the chain, it cannot undercut the optimum.
    assert_eq!(report.cost_before(), plain.cost());
    assert_eq!(report.cost_after(), report.cost_before());
    assert!(
        route.cell_count() < plain.cell_count(),
        "{} vs {}",
        route.cell_count(),
        plain.cell_count()
    );
    assert_eq!(route.cost(), report.cost_after());
    assert_eq!(route.cost(), route.segments()[0].cost());
    let cells = route.segments()[0].cells();
    assert_eq!(cells.first(), Some(&cell(0, 0)));
    assert_eq!(cells.last(), Some(&cell(3, 1)));
    assert!(report.probes() > 0);
    assert!(report.work_units() > 0);
}

#[test]
fn smoothing_degrades_instead_of_failing_when_the_budget_is_spent() {
    let measured = {
        let mut host = corridor(roomy());
        let route = ready_route(
            host.query_route(&route_start(
                NavTileCell::new(key(1, 1), cell(1, 1)),
                NavTileCell::new(key(2, 1), cell(2, 1)),
            ))
            .expect("baseline route"),
        );
        (route.work_units(), route.cost())
    };
    let (work, cost) = measured;
    // The search alone spends exactly `work`; smoothing then finds nothing left and is
    // refused by the per-segment limits. The route must survive that: a leg that exists
    // is not lost because an optimisation ran out of budget.
    let mut host = corridor(NavHostConfig::new(16, 64, 4_096, 1 << 22, work));
    let request = route_start(
        NavTileCell::new(key(1, 1), cell(1, 1)),
        NavTileCell::new(key(2, 1), cell(2, 1)),
    )
    .with_smoothing(NavSmoothing::PerSegment);
    let route = ready_route(host.query_route(&request).expect("degraded route"));
    let report = route.smoothing();
    assert_eq!(report.smoothed(), 0);
    assert!(report.degraded_budget() > 0, "{report:?}");
    assert_eq!(report.cost_before(), report.cost_after());
    assert_eq!(route.cost(), cost);
    // The degradation is counted, not silent, and it cost the query nothing.
    assert_eq!(route.work_units(), work);
}

#[test]
fn a_cached_leg_is_not_researched() {
    let mut host = corridor(roomy());
    let request = route_start(
        NavTileCell::new(key(1, 1), cell(1, 1)),
        NavTileCell::new(key(2, 1), cell(2, 1)),
    );
    let first = ready_route(host.query_route(&request).expect("first route"));
    let stats = host.leg_cache_stats();
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 1);
    let second = ready_route(host.query_route(&request).expect("second route"));
    // A hit skips the search entirely, so the second answer reports no expansion at all
    // and the same price as the first.
    assert_eq!(second.expanded(), 0);
    assert_eq!(second.work_units(), 0);
    assert_eq!(second.cost(), first.cost());
    assert_eq!(second.cached_legs(), 1);
    let stats = host.leg_cache_stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hit_rate_permille(), Some(500));
    assert!(stats.bytes > 0);
}

#[test]
fn demands_merge_across_every_leg_of_a_request() {
    let a = key(1, 1);
    let b = key(2, 1);
    let d = key(2, 2);
    let mut host = bare_host(roomy());
    host.install(grid(a, FIRST, &[])).expect("install a");
    let request = NavHostRouteRequest::new(
        NavTileCell::new(a, cell(1, 1)),
        NavTileCell::new(d, cell(1, 1)),
        limits(),
    )
    .with_waypoint(NavTileCell::new(b, cell(1, 1)));
    let answer = host.query_route(&request).expect("needs route");
    let NavRouteAnswer::NeedsTiles {
        tiles,
        legs,
        pending,
    } = answer
    else {
        panic!("expected demands, got {answer:?}");
    };
    // Both missing tiles are demanded once, in tile order, even though the first leg only
    // ever asked for `B`; dropping the second leg's demand would lose `D` from the load.
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[0].tile(), b);
    assert_eq!(tiles[1].tile(), d);
    assert_eq!(tiles[0].requests(), 1);
    assert_eq!(tiles[1].requests(), 1);
    assert_eq!(pending, &[0, 1]);
    // The answer carries the legs that finished, and neither did: both are named as
    // pending instead of being reported as imaginary completions.
    assert!(legs.is_empty(), "{legs:?}");
    assert_eq!(host.stats().pending_demands, 2);
    // Once both tiles are resident the retry serves the request and closes the demands.
    host.install(grid(b, FIRST, &[])).expect("install b");
    host.install(grid(d, FIRST, &[])).expect("install d");
    let route = ready_route(
        host.retry_route(&request, &[b, d])
            .expect("retry after both tiles"),
    );
    assert_eq!(route.tiles(), &[a, b, d]);
    assert_eq!(host.stats().satisfied_demands, 2);
}

#[test]
fn route_budgets_refuse_one_unit_short_and_change_nothing() {
    let request = NavHostRouteRequest::new(
        NavTileCell::new(key(1, 1), cell(1, 1)),
        NavTileCell::new(key(2, 1), cell(2, 1)),
        limits(),
    )
    .with_waypoint(NavTileCell::new(key(1, 1), cell(2, 2)))
    .with_waypoint(NavTileCell::new(key(2, 1), cell(1, 1)));
    // The request folds to three legs, and one leg short must refuse before anything is
    // charged or cached.
    let mut host = corridor(roomy().with_route_legs(2));
    let before = host.state();
    let error = host
        .query_route(&request)
        .expect_err("leg one short must refuse");
    assert_eq!(
        error,
        NavHostError::RouteLegLimit {
            needed: 3,
            limit: 2
        }
    );
    assert_eq!(host.state(), before);
    assert_eq!(host.leg_cache_stats().entries, 0);
    // A cache with no room is legal and simply caches nothing.
    let mut host = corridor(roomy().with_leg_cache(0, 0));
    let route = ready_route(host.query_route(&request).expect("uncached route"));
    assert_eq!(route.cached_legs(), 0);
    assert_eq!(host.leg_cache_stats().entries, 0);
    assert_eq!(host.leg_cache_stats().bytes, 0);
}

#[test]
fn two_identical_route_scripts_produce_identical_hosts() {
    fn script() -> (Vec<NavRouteAnswer>, NavHostState, NavLegCacheStats) {
        let mut host = corridor(roomy());
        let request = NavHostRouteRequest::new(
            NavTileCell::new(key(1, 1), cell(1, 1)),
            NavTileCell::new(key(2, 1), cell(2, 1)),
            limits(),
        )
        .with_waypoint(NavTileCell::new(key(1, 1), cell(2, 2)))
        .with_smoothing(NavSmoothing::PerSegment);
        let answers = vec![
            host.query_route(&request).expect("first"),
            host.query_route(&request).expect("cached"),
            host.query_route(&request).expect("cached again"),
        ];
        (answers, host.state(), host.leg_cache_stats())
    }
    let first = script();
    let second = script();
    assert_eq!(first.0, second.0, "answers must be identical");
    assert_eq!(first.1, second.1, "states must be identical");
    assert_eq!(first.2, second.2, "cache statistics must be identical");
    // The two cached runs after the first are hits, and the hit rate says so.
    let stats = first.2;
    assert_eq!(stats.hits, 4);
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.hit_rate_permille(), Some(666));
    let route = ready_route(first.0[2].clone());
    // Nothing is searched a second time, so the only expansion left is the smoothing
    // pass, which runs on every answer because the cache stores the raw leg.
    assert_eq!(route.expanded(), route.smoothing().probes());
    assert_eq!(route.cached_legs(), 2);
}
