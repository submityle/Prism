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

use crate::{
    NavHost, NavHostAnswer, NavHostConfig, NavHostError, NavHostPath, NavHostRequest, NavHostState,
    NavSeamField, NavTileCell,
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
