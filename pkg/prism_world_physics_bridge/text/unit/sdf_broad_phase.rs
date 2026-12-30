//! Broad-phase grid-hash invariants: canonical ordering, order-independent
//! determinism, fingerprinted output, and fail-closed budgets.
//!
//! The scenarios use a uniform brick lattice of `EDGE_MM` millimetre cubes,
//! aligned with a power-of-two grid edge so each brick maps to one grid cell.
//! Cells are disjoint (`max = min + EDGE_MM - 1`) so any candidate beyond the
//! expected overlap is a real culling bug rather than a touching boundary.

use prism_world_physics_bridge::{
    SdfBroadPhase, SdfBroadPhaseCell, SdfBroadPhaseConfig, SdfBroadPhaseError, SdfBroadPhaseLimits,
    SdfBroadPhaseSphere,
};
use prism_world_residency::BrickCoord;

const EDGE_MM: i64 = 1_024;
const GRID_EDGE_MM: u32 = 1_024;
const TEMP_BYTES: usize = 1 << 20;

/// One disjoint brick of the lattice, addressed by integer brick coordinates.
fn brick_cell(cell: u32, coords: (i32, i32, i32), mip: u8) -> SdfBroadPhaseCell {
    let min_mm = [
        i64::from(coords.0) * EDGE_MM,
        i64::from(coords.1) * EDGE_MM,
        i64::from(coords.2) * EDGE_MM,
    ];
    let max_mm = min_mm.map(|value| value + EDGE_MM - 1);
    SdfBroadPhaseCell::new(
        cell,
        BrickCoord::new(coords.0, coords.1, coords.2, mip),
        min_mm,
        max_mm,
    )
}

/// The eight cells of a `2 x 2 x 2` lattice block, in a fixed canonical order.
fn block_cells() -> Vec<SdfBroadPhaseCell> {
    let mut cells = Vec::new();
    let mut cell = 0_u32;
    for z in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                cells.push(brick_cell(cell, (x, y, z), 0));
                cell += 1;
            }
        }
    }
    cells
}

fn phase(limits: SdfBroadPhaseLimits) -> SdfBroadPhase {
    SdfBroadPhase::new(SdfBroadPhaseConfig::new(GRID_EDGE_MM), limits).expect("broad phase")
}

fn generous_limits() -> SdfBroadPhaseLimits {
    SdfBroadPhaseLimits::new(64, 64, 16, 1 << 16, TEMP_BYTES)
}

#[test]
fn candidates_are_canonical_and_independent_of_input_order() {
    let cells = block_cells();
    let mut reversed = cells.clone();
    reversed.reverse();
    let mut rotated = cells.clone();
    rotated.rotate_left(3);

    let mut first = phase(generous_limits());
    let mut second = phase(generous_limits());
    let mut third = phase(generous_limits());
    first.update(&cells).expect("canonical order");
    second.update(&reversed).expect("reversed order");
    third.update(&rotated).expect("rotated order");

    // Two spheres: one inside the block, one far outside it.
    let spheres = [
        SdfBroadPhaseSphere::new(0, [1_500, 1_500, 1_500], 400),
        SdfBroadPhaseSphere::new(1, [40_000, 40_000, 40_000], 400),
    ];
    let published = first.query(&spheres).expect("query").to_vec();
    let again = second.query(&spheres).expect("query").to_vec();
    let rotated_published = third.query(&spheres).expect("query").to_vec();

    assert_eq!(published, again);
    assert_eq!(published, rotated_published);
    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(first.fingerprint(), third.fingerprint());

    // Published order is sphere-major, then (cell, brick).
    let mut expected = published.clone();
    expected.sort_unstable_by_key(|candidate| {
        (
            candidate.sphere,
            candidate.cell,
            candidate.brick.x,
            candidate.brick.y,
            candidate.brick.z,
            candidate.brick.mip,
        )
    });
    assert_eq!(published, expected);

    // The box [1100, 1900] of this sphere stays inside brick (1,1,1).
    assert_eq!(
        published
            .iter()
            .map(|candidate| (candidate.sphere, candidate.cell))
            .collect::<Vec<_>>(),
        vec![(0, 7)]
    );
    assert!(first.candidates_for(1).is_empty());
    assert!(first.candidates_for(9).is_empty());
    assert_eq!(first.candidates_for(0), &published[..1]);
}

#[test]
fn a_cell_spanning_several_grid_cells_is_reported_once() {
    let limits = generous_limits();
    let mut broad_phase = phase(limits);
    // One wide cell covering a 3 x 1 x 1 grid span, and one small neighbour.
    let wide = SdfBroadPhaseCell::new(
        0,
        BrickCoord::new(-1, 0, 0, 2),
        [-2_000, 0, 0],
        [2_000, 1_599, 1_599],
    );
    let small = SdfBroadPhaseCell::new(
        1,
        BrickCoord::new(3, 0, 0, 0),
        [4_800, 0, 0],
        [6_399, 1_599, 1_599],
    );
    broad_phase.update(&[wide, small]).expect("update");
    assert!(broad_phase.report().grid_cells >= 3);

    let spheres = [SdfBroadPhaseSphere::new(7, [0, 800, 800], 200)];
    let candidates = broad_phase.query(&spheres).expect("query");
    // Several probed grid cells hold the wide cell, but it is deduplicated.
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].cell, 0);
    assert_eq!(candidates[0].brick, BrickCoord::new(-1, 0, 0, 2));
}

#[test]
fn negative_coordinates_use_floor_grid_mapping() {
    let mut broad_phase = phase(generous_limits());
    // Brick (-1, 0, 0) occupies [-1600, -1]; the arithmetic shift must floor
    // -1 to grid -1, not truncate towards zero.
    broad_phase
        .update(&[brick_cell(0, (-1, 0, 0), 0)])
        .expect("update");
    let spheres = [
        SdfBroadPhaseSphere::new(0, [-1, 0, 0], 1),
        SdfBroadPhaseSphere::new(1, [0, 0, 0], 1),
        SdfBroadPhaseSphere::new(2, [-1_026, 0, 0], 1),
    ];
    let candidates = broad_phase.query(&spheres).expect("query");
    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate.sphere)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
}

#[test]
fn padding_widens_the_query_footprint() {
    let mut broad_phase = phase(generous_limits());
    broad_phase
        .update(&[brick_cell(0, (0, 0, 0), 0), brick_cell(1, (1, 0, 0), 0)])
        .expect("update");
    // The centre sits in the last millimetres of brick 0, but a trilinear query
    // also reads the lattice point at 1024, which belongs to brick 1.
    let unpadded = [SdfBroadPhaseSphere::new(0, [1_010, 800, 800], 5)];
    let padded = [SdfBroadPhaseSphere::new(0, [1_010, 800, 800], 5).padded(100)];
    let without = broad_phase.query(&unpadded).expect("query").to_vec();
    let with = broad_phase.query(&padded).expect("query").to_vec();
    assert_eq!(without.len(), 1);
    assert_eq!(without[0].cell, 0);
    assert_eq!(
        with.iter()
            .map(|candidate| candidate.cell)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
}

#[test]
fn empty_state_before_and_after_update_is_usable() {
    let mut broad_phase = phase(generous_limits());
    let spheres = [SdfBroadPhaseSphere::new(0, [0, 0, 0], 10)];
    assert!(broad_phase.query(&spheres).expect("query").is_empty());
    assert_eq!(broad_phase.report().spheres, 1);
    assert!(broad_phase.report().probes >= 1);

    broad_phase.update(&[]).expect("empty update");
    assert!(broad_phase.query(&spheres).expect("query").is_empty());
    assert!(broad_phase.candidates().is_empty());
    assert_eq!(broad_phase.cells().len(), 0);
    assert_eq!(broad_phase.grid_cells(), 0);
    assert!(broad_phase.query(&[]).expect("no spheres").is_empty());
}

#[test]
fn update_rejects_duplicate_ids_and_inverted_bounds_without_publishing() {
    let mut broad_phase = phase(generous_limits());
    let good = [brick_cell(0, (0, 0, 0), 0), brick_cell(1, (1, 0, 0), 0)];
    broad_phase.update(&good).expect("update");
    let spheres = [SdfBroadPhaseSphere::new(0, [800, 800, 800], 100)];
    let published = broad_phase.query(&spheres).expect("query").to_vec();
    let fingerprint = broad_phase.fingerprint();
    let report = broad_phase.report();

    let duplicate = [brick_cell(3, (5, 5, 5), 0), brick_cell(3, (6, 5, 5), 0)];
    assert_eq!(
        broad_phase.update(&duplicate),
        Err(SdfBroadPhaseError::DuplicateCellId(3))
    );
    let inverted = [SdfBroadPhaseCell::new(
        4,
        BrickCoord::new(0, 0, 0, 0),
        [10, 0, 0],
        [9, 1_599, 1_599],
    )];
    assert_eq!(
        broad_phase.update(&inverted),
        Err(SdfBroadPhaseError::InvalidCellBounds(4))
    );

    // The rejected updates must not have replaced anything.
    assert_eq!(broad_phase.candidates(), published);
    assert_eq!(broad_phase.fingerprint(), fingerprint);
    assert_eq!(broad_phase.report(), report);
    assert_eq!(broad_phase.cells(), &good);
}

#[test]
fn coordinate_spans_that_cannot_be_counted_fail_closed() {
    // With a one-millimetre grid the full `i64` range spans 2^64 cells per axis,
    // so the registration count would need 2^192 entries: checked arithmetic
    // must refuse it instead of truncating or looping.
    let mut broad_phase = SdfBroadPhase::new(
        SdfBroadPhaseConfig::new(1),
        SdfBroadPhaseLimits::new(8, 8, 4, 1 << 8, 4096),
    )
    .expect("broad phase");
    let huge = [SdfBroadPhaseCell::new(
        0,
        BrickCoord::new(0, 0, 0, 0),
        [i64::MIN; 3],
        [i64::MAX; 3],
    )];
    assert_eq!(
        broad_phase.update(&huge),
        Err(SdfBroadPhaseError::ArithmeticOverflow)
    );
    assert!(broad_phase.cells().is_empty());
    assert!(broad_phase.candidates().is_empty());
}

#[test]
fn query_rejects_invalid_spheres_without_publishing() {
    let mut broad_phase = phase(generous_limits());
    broad_phase
        .update(&[brick_cell(0, (0, 0, 0), 0)])
        .expect("update");
    let published = broad_phase
        .query(&[SdfBroadPhaseSphere::new(0, [800, 800, 800], 100)])
        .expect("query")
        .to_vec();

    assert_eq!(
        broad_phase.query(&[SdfBroadPhaseSphere::new(4, [0, 0, 0], 0)]),
        Err(SdfBroadPhaseError::ZeroRadius(4))
    );
    assert_eq!(
        broad_phase.query(&[SdfBroadPhaseSphere::new(5, [i64::MAX, 0, 0], 1)]),
        Err(SdfBroadPhaseError::SphereBoundsOverflow(5))
    );
    assert_eq!(
        broad_phase.query(&[SdfBroadPhaseSphere::new(6, [0, 0, 0], u32::MAX).padded(1)]),
        Err(SdfBroadPhaseError::SphereBoundsOverflow(6))
    );
    assert_eq!(broad_phase.candidates(), published);
}

#[test]
fn cell_and_grid_cell_limits_fail_closed() {
    let cells = block_cells();
    let mut too_small = phase(SdfBroadPhaseLimits::new(
        cells.len() - 1,
        64,
        16,
        1 << 16,
        TEMP_BYTES,
    ));
    assert_eq!(
        too_small.update(&cells),
        Err(SdfBroadPhaseError::CellLimitExceeded {
            required: cells.len(),
            limit: cells.len() - 1,
        })
    );
    assert!(too_small.cells().is_empty());

    let mut narrow_grid = phase(SdfBroadPhaseLimits::new(64, 4, 16, 1 << 16, TEMP_BYTES));
    assert_eq!(
        narrow_grid.update(&cells),
        Err(SdfBroadPhaseError::GridCellLimitExceeded {
            required: 8,
            limit: 4,
        })
    );
    assert!(narrow_grid.cells().is_empty());
}

#[test]
fn work_candidate_and_byte_limits_fail_closed() {
    let cells = block_cells();
    // Eight registrations exceed a four-unit build budget.
    let mut narrow_work = phase(SdfBroadPhaseLimits::new(64, 64, 16, 4, TEMP_BYTES));
    assert_eq!(
        narrow_work.update(&cells),
        Err(SdfBroadPhaseError::WorkLimitExceeded {
            required: 8,
            limit: 4,
        })
    );

    // A single cell builds, but probing a 3 x 3 x 3 neighbourhood exceeds the
    // query budget before the cluster scan can finish.
    let mut narrow_query = phase(SdfBroadPhaseLimits::new(64, 64, 16, 8, TEMP_BYTES));
    narrow_query
        .update(&[brick_cell(0, (0, 0, 0), 0)])
        .expect("update");
    assert_eq!(
        narrow_query.query(&[SdfBroadPhaseSphere::new(0, [800, 800, 800], 1_700)]),
        Err(SdfBroadPhaseError::WorkLimitExceeded {
            required: 9,
            limit: 8,
        })
    );

    let mut narrow_candidates = phase(SdfBroadPhaseLimits::new(64, 64, 1, 1 << 16, TEMP_BYTES));
    narrow_candidates
        .update(&[brick_cell(0, (0, 0, 0), 0), brick_cell(1, (1, 0, 0), 0)])
        .expect("update");
    assert_eq!(
        narrow_candidates.query(&[SdfBroadPhaseSphere::new(2, [1_024, 800, 800], 200)]),
        Err(SdfBroadPhaseError::CandidateLimitExceeded {
            sphere: 2,
            required: 2,
            limit: 1,
        })
    );

    // Construction needs the bucket table; a build needs the registration
    // scratch. Both are refused before anything is published.
    assert_eq!(
        SdfBroadPhase::new(
            SdfBroadPhaseConfig::new(GRID_EDGE_MM),
            SdfBroadPhaseLimits::new(16, 16, 4, 1 << 8, 8)
        )
        .err(),
        Some(SdfBroadPhaseError::InvalidLimits {
            field: "max_temp_bytes",
        })
    );
    // The constructor only needs the bucket table (260 bytes here); the update
    // additionally needs the cell and registration scratch.
    let mut narrow_bytes = phase(SdfBroadPhaseLimits::new(16, 64, 16, 1 << 16, 700));
    assert_eq!(
        narrow_bytes.update(&cells),
        Err(SdfBroadPhaseError::TempBytesExceeded {
            required: 996,
            limit: 700,
        })
    );
    assert!(narrow_bytes.cells().is_empty());
}

#[test]
fn configuration_and_limit_validation_is_explicit() {
    for edge in [0_u32, 3, 1_024 + 1] {
        assert_eq!(
            SdfBroadPhase::new(
                SdfBroadPhaseConfig::new(edge),
                SdfBroadPhaseLimits::new(8, 8, 4, 1 << 8, 4096)
            )
            .err(),
            Some(SdfBroadPhaseError::InvalidConfig {
                field: "grid_edge_mm",
            })
        );
    }
    // An edge of one is legal: it degenerates to millimetre buckets.
    assert!(SdfBroadPhase::new(
        SdfBroadPhaseConfig::new(1),
        SdfBroadPhaseLimits::new(8, 8, 4, 1 << 8, 4096)
    )
    .is_ok());
    // Doubling or rounding the bucket count must not overflow silently.
    assert_eq!(
        SdfBroadPhase::new(
            SdfBroadPhaseConfig::new(64),
            SdfBroadPhaseLimits::new(usize::MAX, 8, 4, 1 << 8, usize::MAX)
        )
        .err(),
        Some(SdfBroadPhaseError::InvalidLimits { field: "max_cells" })
    );
}

#[test]
fn report_counts_probes_scans_and_candidates() {
    let mut broad_phase = phase(generous_limits());
    broad_phase.update(&block_cells()).expect("update");
    assert_eq!(broad_phase.report().cells, 8);
    assert_eq!(broad_phase.report().grid_cells, 8);
    assert_eq!(
        broad_phase.report().buckets,
        broad_phase.report().buckets.next_power_of_two()
    );
    assert!(broad_phase.report().buckets >= 8);

    let spheres = [SdfBroadPhaseSphere::new(0, [800, 800, 800], 100)];
    let published = broad_phase.query(&spheres).expect("query").len();
    let report = broad_phase.report();
    assert_eq!(report.spheres, 1);
    assert_eq!(report.candidates, published);
    assert_eq!(report.work, report.probes + report.scanned);
    assert!(report.probes >= 1);
    assert_eq!(published, 1);
}
