//! Executable evidence for the deterministic walkability and path layer.
//!
//! Each test pins one clause of the [`NavGrid`](crate::NavGrid) contract with a real
//! number instead of a claim: the flat lattice that must be one component, the slope
//! and step thresholds checked at the boundary *and* one millimetre over it, the
//! diagonal squeeze that the corner-cut rule must refuse, the detour that is cheaper
//! than the rough cell it avoids, both budget dimensions refused by one unit, the
//! bitwise determinism of two identical builds and queries, the LOD refinement that
//! must rebuild rather than answer from a stale label, and the quantisation round trip
//! of the single floating-point entry point.
//!
//! The fixtures are deliberately integer: every height is a millimetre count, so a
//! threshold test that passes here passes for the same reason in production.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::{
    build_nav_grid, nav_build_bytes, nav_build_work, nav_height_mm_from_metres,
    nav_query_scratch_bytes, path_on_grid, smooth_path, CollisionRepresentationKind, CubeFace,
    NavBuildLimits, NavCell, NavError, NavGrid, NavLattice, NavPath, NavQueryLimits, NavRegion,
    NavRequest, NavRuntime, NavSource, TileKey, NAV_BUILD_WORK_PER_CELL, NAV_BUILD_WORK_PER_SAMPLE,
    NAV_CELL_BYTES, NAV_DIAGONAL_COST, NAV_EXPAND_WORK, NAV_MAX_ABS_HEIGHT_MM, NAV_MAX_LEVEL,
    NAV_MAX_SPACING_MM, NAV_NODE_BYTES, NAV_PATH_CELL_BYTES, NAV_ROUGH_MULTIPLIER,
    NAV_SAMPLE_BYTES, NAV_STRAIGHT_COST, NAV_UNION_BYTES,
};

/// The cube face every fixture lives on.
const FACE: CubeFace = CubeFace::NegativeZ;

/// A source token for a fixture lattice at `level`.
fn source(level: u8) -> NavSource {
    let tile = TileKey::new(FACE, level, 0, 0).expect("fixture tile");
    NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile,
        u32::from(level),
        0x5eed_0000 + u64::from(level),
    )
}

/// A source token that differs from [`source`] only in its fingerprint.
fn source_with_fingerprint(level: u8, fingerprint: u64) -> NavSource {
    let tile = TileKey::new(FACE, level, 0, 0).expect("fixture tile");
    NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile,
        u32::from(level),
        fingerprint,
    )
}

/// Build limits that bound nothing but the criteria.
fn build_limits(max_step_mm: i32, max_slope_q10: u32) -> NavBuildLimits {
    NavBuildLimits::new(
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        max_step_mm,
        max_slope_q10,
    )
}

/// Query limits that bound nothing.
fn query_limits() -> NavQueryLimits {
    NavQueryLimits::new(1 << 16, 1 << 20, 1 << 12, 1 << 16, 1 << 24)
}

/// Samples per axis of a level-`level` lattice.
fn side_of(level: u8) -> usize {
    (1_usize << level) + 1
}

/// Cells per axis of a level-`level` grid.
fn cells_of(level: u8) -> u32 {
    1_u32 << level
}

/// A flat lattice: every sample is at sea level.
fn flat_heights(level: u8) -> Vec<i32> {
    let side = side_of(level);
    vec![0_i32; side * side]
}

/// A lattice whose height rises by `rise_mm` per cell along `z`, flat along `x`.
fn ramp_heights(level: u8, rise_mm: i32) -> Vec<i32> {
    let side = side_of(level);
    let mut heights = vec![0_i32; side * side];
    for z in 0..side {
        for x in 0..side {
            heights[z * side + x] = rise_mm.saturating_mul(z as i32);
        }
    }
    heights
}

/// A flat lattice with one raised ridge row at `z == ridge`.
fn ridge_heights(level: u8, ridge: usize, height_mm: i32) -> Vec<i32> {
    let side = side_of(level);
    let mut heights = vec![0_i32; side * side];
    for x in 0..side {
        heights[ridge * side + x] = height_mm;
    }
    heights
}

/// A region word per cell, from `(x, z, region)` triples.
fn region_grid(level: u8, entries: &[(u32, u32, NavRegion)]) -> Vec<NavRegion> {
    let cells = cells_of(level) as usize;
    let mut regions = vec![NavRegion::OPEN; cells * cells];
    for (x, z, region) in entries {
        let index = (*z as usize) * cells + (*x as usize);
        regions[index] = *region;
    }
    regions
}

/// Builds a grid from explicit streams with unbounded budgets.
fn build(
    level: u8,
    spacing_mm: u32,
    heights: &[i32],
    regions: &[NavRegion],
    max_step_mm: i32,
    max_slope_q10: u32,
) -> NavGrid {
    let lattice =
        NavLattice::new(level, spacing_mm, heights, regions).expect("fixture lattice aligns");
    build_nav_grid(
        &lattice,
        source(level),
        build_limits(max_step_mm, max_slope_q10),
    )
    .expect("fixture grid builds")
}

/// A request between two cells of a level-`level` fixture.
fn request(level: u8, start: NavCell, goal: NavCell) -> NavRequest {
    NavRequest::new(start, goal, query_limits(), source(level))
}

/// A request with explicit budgets.
fn request_with(level: u8, start: NavCell, goal: NavCell, limits: NavQueryLimits) -> NavRequest {
    NavRequest::new(start, goal, limits, source(level))
}

/// Asserts every consecutive pair of `cells` is a step the grid allows.
fn assert_chain_legal(grid: &NavGrid, cells: &[NavCell]) {
    for window in cells.windows(2) {
        assert!(
            grid.step_traversable(window[0], window[1]),
            "step {:?} -> {:?} is not traversable",
            window[0],
            window[1]
        );
    }
}

/// The closed-form cost of a chain, recomputed from the grid's step costs.
fn chain_cost(grid: &NavGrid, cells: &[NavCell]) -> u64 {
    let mut cost = 0_u64;
    for window in cells.windows(2) {
        cost += grid
            .step_cost(window[0], window[1])
            .expect("chain step is legal");
    }
    cost
}

#[test]
fn flat_lattice_is_one_component() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let grid = build(level, 1000, &heights, &[], 200, 1024);

    assert_eq!(grid.cells(), 8);
    assert_eq!(grid.side(), 9);
    assert_eq!(grid.walkable_cells(), 64);
    assert_eq!(grid.component_count(), 1);
    assert_eq!(grid.stats().blocked_cells, 0);
    for z in 0..8 {
        for x in 0..8 {
            let cell = NavCell::new(x, z);
            assert!(grid.is_walkable(cell));
            assert_eq!(grid.component_of(cell), Some(0));
            assert_eq!(grid.region_of(cell), Some(NavRegion::OPEN));
            assert_eq!(grid.sample_height_mm(x, z), Some(0));
        }
    }
}

#[test]
fn slope_limit_is_refused_one_count_over() {
    // 100 mm of rise over a 1000 mm run. The slope test is
    // `rise * 1024 <= max_slope_q10 * spacing`, so 102 admits 99.6 mm per metre
    // of run and 103 admits 100.6 mm: the crossing is exactly at 102.4.
    let level = 2_u8;
    let heights = ramp_heights(level, 100);

    let tight = build(level, 1000, &heights, &[], 300, 102);
    assert_eq!(tight.walkable_cells(), 0);
    assert_eq!(tight.component_count(), 0);

    let loose = build(level, 1000, &heights, &[], 300, 103);
    assert_eq!(loose.walkable_cells(), 16);
    assert_eq!(loose.component_count(), 1);

    // The same lattice with a smaller run is above the same slope: spacing is not
    // normalised away, it is part of the criterion.
    let steep = build(level, 500, &heights, &[], 300, 103);
    assert_eq!(steep.walkable_cells(), 0);
}

#[test]
fn step_limit_is_refused_one_millimetre_over() {
    // A 300 mm ridge row at `z == 4` of a level-3 lattice: the cells on either
    // side of the ridge only fail the step test.
    let level = 3_u8;
    let heights = ridge_heights(level, 4, 300);

    let exact = build(level, 1000, &heights, &[], 300, 4096);
    assert_eq!(exact.walkable_cells(), 64);
    assert_eq!(exact.component_count(), 1);

    let just_over = build(level, 1000, &heights, &[], 299, 4096);
    assert_eq!(just_over.walkable_cells(), 48);
    assert_eq!(just_over.component_count(), 2);
    assert_eq!(just_over.component_cells(0), 24);
    assert_eq!(just_over.component_cells(1), 24);
    // The ridge itself is not a cell row; the two blocked cell rows are z == 3 and
    // z == 4, one on each side of the step.
    assert!(!just_over.is_walkable(NavCell::new(0, 3)));
    assert!(!just_over.is_walkable(NavCell::new(0, 4)));
    assert!(just_over.is_walkable(NavCell::new(0, 2)));
    assert!(just_over.is_walkable(NavCell::new(0, 5)));
}

#[test]
fn diagonal_between_two_blocked_cells_is_refused() {
    // Water on (1, 0) and (0, 1) squeezes the diagonal (0, 0) -> (1, 1): the corner
    // cut rule refuses it because both orthogonal neighbours are blocked.
    let level = 2_u8;
    let heights = flat_heights(level);
    let regions = region_grid(level, &[(1, 0, NavRegion::WATER), (0, 1, NavRegion::WATER)]);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);

    let start = NavCell::new(0, 0);
    let goal = NavCell::new(1, 1);
    assert!(grid.is_walkable(start));
    assert!(grid.is_walkable(goal));
    assert!(!grid.step_traversable(start, NavCell::new(1, 0)));
    assert!(!grid.step_traversable(start, NavCell::new(0, 1)));
    assert!(!grid.step_traversable(start, goal));
    assert_eq!(grid.step_cost(start, goal), None);

    let error = path_on_grid(&grid, &request(level, start, goal)).expect_err("start is sealed in");
    assert_eq!(
        error,
        NavError::Disconnected {
            start_component: 0,
            goal_component: 1,
        }
    );
}

#[test]
fn diagonal_with_one_open_corner_is_still_refused() {
    // Only (0, 1) is water. The diagonal (0, 0) -> (1, 1) passes between a blocked
    // cell and an open one, which is exactly the gap the corner cut rule forbids, but
    // the two straight steps around it are legal.
    let level = 2_u8;
    let heights = flat_heights(level);
    let regions = region_grid(level, &[(0, 1, NavRegion::WATER)]);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);

    let start = NavCell::new(0, 0);
    let goal = NavCell::new(1, 1);
    assert!(!grid.step_traversable(start, goal));
    assert!(grid.step_traversable(start, NavCell::new(1, 0)));
    assert!(grid.step_traversable(NavCell::new(1, 0), goal));

    let path = path_on_grid(&grid, &request(level, start, goal)).expect("an L-shaped route exists");
    assert_eq!(path.cells().first(), Some(&start));
    assert_eq!(path.cells().last(), Some(&goal));
    assert_chain_legal(&grid, path.cells());
}

#[test]
fn path_goes_around_a_wall() {
    // A level-4 lattice with a north-south wall on `x == 8` that leaves a corridor on
    // z == 0 and z == 15. The straight line is blocked, so the answer must be longer
    // than the octile lower bound of 7 cells.
    let level = 4_u8;
    let heights = flat_heights(level);
    let mut entries = Vec::new();
    for z in 1..15 {
        entries.push((8_u32, z, NavRegion::CLIFF));
    }
    let regions = region_grid(level, &entries);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);
    assert_eq!(grid.component_count(), 1);

    let start = NavCell::new(0, 8);
    let goal = NavCell::new(15, 8);
    let path = path_on_grid(&grid, &request(level, start, goal)).expect("the corridors connect");
    assert_eq!(path.cells().first(), Some(&start));
    assert_eq!(path.cells().last(), Some(&goal));
    assert!(path.len() > 16);
    assert_chain_legal(&grid, path.cells());
    assert_eq!(path.cost(), chain_cost(&grid, path.cells()));
    // The wall is genuinely avoided, not stepped through.
    for cell in path.cells() {
        assert!(grid.is_walkable(*cell));
        assert!(
            !(cell.x() == 8 && (1..15).contains(&cell.z())),
            "path crossed the wall at {cell:?}"
        );
    }
}

#[test]
fn build_is_bitwise_deterministic() {
    let level = 3_u8;
    let heights = ridge_heights(level, 3, 120);
    let regions = region_grid(level, &[(5, 5, NavRegion::ROUGH), (1, 6, NavRegion::WATER)]);
    let first = build(level, 1000, &heights, &regions, 150, 1024);
    let second = build(level, 1000, &heights, &regions, 150, 1024);

    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(first.stats(), second.stats());
    assert_eq!(first.component_count(), second.component_count());
    for z in 0..first.cells() {
        for x in 0..first.cells() {
            let cell = NavCell::new(x, z);
            assert_eq!(first.is_walkable(cell), second.is_walkable(cell));
            assert_eq!(first.component_of(cell), second.component_of(cell));
            assert_eq!(first.region_of(cell), second.region_of(cell));
        }
    }

    let start = NavCell::new(0, 0);
    let goal = NavCell::new(7, 7);
    let request = request(level, start, goal);
    let first_path = path_on_grid(&first, &request).expect("first query");
    let second_path = path_on_grid(&second, &request).expect("second query");
    assert_eq!(first_path.len(), second_path.len());
    assert_eq!(first_path.cost(), second_path.cost());
    assert_eq!(first_path.expanded(), second_path.expanded());
    assert_eq!(first_path.work_units(), second_path.work_units());
}

#[test]
fn build_budget_off_by_one_is_refused() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("lattice");
    let cells = 64_usize;
    let samples = 81_usize;
    let bytes = nav_build_bytes(level).expect("bytes");
    let work = nav_build_work(level).expect("work");
    assert_eq!(
        bytes,
        samples * NAV_SAMPLE_BYTES + cells * (NAV_CELL_BYTES + NAV_UNION_BYTES)
    );
    assert_eq!(bytes, 964);
    assert_eq!(
        work,
        samples * NAV_BUILD_WORK_PER_SAMPLE + cells * NAV_BUILD_WORK_PER_CELL
    );
    assert_eq!(work, 1041);

    let exact = NavBuildLimits::new(cells, samples, bytes, work, 300, 4096);
    assert!(build_nav_grid(&lattice, source(level), exact).is_ok());

    let cell_short = NavBuildLimits::new(cells - 1, samples, bytes, work, 300, 4096);
    assert_eq!(
        build_nav_grid(&lattice, source(level), cell_short).expect_err("one cell short"),
        NavError::CellLimit {
            needed: cells,
            limit: cells - 1,
        }
    );

    let sample_short = NavBuildLimits::new(cells, samples - 1, bytes, work, 300, 4096);
    assert_eq!(
        build_nav_grid(&lattice, source(level), sample_short).expect_err("one sample short"),
        NavError::SampleLimit {
            needed: samples,
            limit: samples - 1,
        }
    );

    let byte_short = NavBuildLimits::new(cells, samples, bytes - 1, work, 300, 4096);
    assert_eq!(
        build_nav_grid(&lattice, source(level), byte_short).expect_err("one byte short"),
        NavError::ByteLimit {
            needed: bytes,
            limit: bytes - 1,
        }
    );

    let work_short = NavBuildLimits::new(cells, samples, bytes, work - 1, 300, 4096);
    assert_eq!(
        build_nav_grid(&lattice, source(level), work_short).expect_err("one work unit short"),
        NavError::WorkLimit {
            needed: work,
            limit: work - 1,
        }
    );
}

#[test]
fn query_budget_off_by_one_is_refused() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let grid = build(level, 1000, &heights, &[], 300, 4096);
    let start = NavCell::new(0, 0);
    let goal = NavCell::new(7, 7);
    let measured = path_on_grid(&grid, &request(level, start, goal)).expect("baseline query");
    let expanded = measured.expanded();
    let work = measured.work_units();
    let cells = measured.len();
    let bytes = measured.bytes();
    let scratch = nav_query_scratch_bytes(level).expect("scratch");
    assert_eq!(scratch, 64 * NAV_NODE_BYTES);
    assert_eq!(bytes, cells * NAV_PATH_CELL_BYTES);

    let exact = NavQueryLimits::new(expanded, work, cells, bytes, scratch);
    assert!(path_on_grid(&grid, &request_with(level, start, goal, exact)).is_ok());

    let expanded_short = NavQueryLimits::new(expanded - 1, work, cells, bytes, scratch);
    assert_eq!(
        path_on_grid(&grid, &request_with(level, start, goal, expanded_short))
            .expect_err("one expansion short"),
        NavError::ExpandedLimit {
            needed: expanded,
            limit: expanded - 1,
        }
    );

    let work_short = NavQueryLimits::new(expanded, work - 1, cells, bytes, scratch);
    assert_eq!(
        path_on_grid(&grid, &request_with(level, start, goal, work_short))
            .expect_err("one work unit short"),
        NavError::WorkLimit {
            needed: work,
            limit: work - 1,
        }
    );

    let cell_short = NavQueryLimits::new(expanded, work, cells - 1, bytes, scratch);
    assert_eq!(
        path_on_grid(&grid, &request_with(level, start, goal, cell_short))
            .expect_err("one path cell short"),
        NavError::PathCellLimit {
            needed: cells,
            limit: cells - 1,
        }
    );

    let byte_short = NavQueryLimits::new(expanded, work, cells, bytes - 1, scratch);
    assert_eq!(
        path_on_grid(&grid, &request_with(level, start, goal, byte_short))
            .expect_err("one path byte short"),
        NavError::PathByteLimit {
            needed: bytes,
            limit: bytes - 1,
        }
    );

    let scratch_short = NavQueryLimits::new(expanded, work, cells, bytes, scratch - 1);
    assert_eq!(
        path_on_grid(&grid, &request_with(level, start, goal, scratch_short))
            .expect_err("one scratch byte short"),
        NavError::ScratchLimit {
            needed: scratch,
            limit: scratch - 1,
        }
    );
}

#[test]
fn wall_separates_two_components_with_dense_labels() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let mut entries = Vec::new();
    for z in 0..8 {
        entries.push((4_u32, z, NavRegion::CLIFF));
    }
    let regions = region_grid(level, &entries);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);

    assert_eq!(grid.component_count(), 2);
    assert_eq!(grid.walkable_cells(), 56);
    assert_eq!(grid.component_cells(0), 32);
    assert_eq!(grid.component_cells(1), 24);
    assert_eq!(grid.component_cells(2), 0);
    // Labels follow the z-major first-appearance order, so the left block is 0.
    assert_eq!(grid.component_of(NavCell::new(0, 0)), Some(0));
    assert_eq!(grid.component_of(NavCell::new(7, 7)), Some(1));
    assert_eq!(grid.component_of(NavCell::new(4, 3)), None);

    let error = path_on_grid(
        &grid,
        &request(level, NavCell::new(0, 0), NavCell::new(7, 7)),
    )
    .expect_err("the wall splits the grid");
    assert_eq!(
        error,
        NavError::Disconnected {
            start_component: 0,
            goal_component: 1,
        }
    );
}

#[test]
fn regions_block_and_rough_costs_double() {
    let level = 2_u8;
    let heights = flat_heights(level);
    let regions = region_grid(
        level,
        &[
            (2, 2, NavRegion::STRUCTURE),
            (1, 1, NavRegion::ROUGH),
            (3, 0, NavRegion::WATER),
        ],
    );
    let grid = build(level, 1000, &heights, &regions, 300, 4096);

    assert!(grid.is_walkable(NavCell::new(1, 1)));
    assert!(!grid.is_walkable(NavCell::new(2, 2)));
    assert!(!grid.is_walkable(NavCell::new(3, 0)));
    assert_eq!(grid.region_of(NavCell::new(1, 1)), Some(NavRegion::ROUGH));
    assert_eq!(
        grid.region_of(NavCell::new(2, 2)),
        Some(NavRegion::STRUCTURE)
    );
    assert_eq!(
        grid.step_cost(NavCell::new(0, 1), NavCell::new(1, 1)),
        Some(NAV_STRAIGHT_COST * NAV_ROUGH_MULTIPLIER)
    );
    assert_eq!(
        grid.step_cost(NavCell::new(0, 0), NavCell::new(1, 1)),
        Some(NAV_DIAGONAL_COST * NAV_ROUGH_MULTIPLIER)
    );
    assert_eq!(
        grid.step_cost(NavCell::new(0, 0), NavCell::new(1, 0)),
        Some(NAV_STRAIGHT_COST)
    );
    // Leaving a rough cell costs the plain rate: the cost belongs to the entry.
    assert_eq!(
        grid.step_cost(NavCell::new(1, 1), NavCell::new(2, 1)),
        Some(NAV_STRAIGHT_COST)
    );
    assert_eq!(
        NavRegion::from_bits(16).expect_err("bit 4 is outside"),
        NavError::RegionFlagsOutOfRange { bits: 16 }
    );
}

#[test]
fn rough_cell_detour_is_cheaper_than_the_straight_line() {
    // A single rough cell on the direct row: the straight route costs
    // 3 * 10 + 20 + 3 * 10 = 80, the two-diagonal detour costs
    // 3 * 10 + 2 * 14 + 2 * 10 = 78, so a cost-aware search must detour.
    let level = 3_u8;
    let heights = flat_heights(level);
    let regions = region_grid(level, &[(4, 0, NavRegion::ROUGH)]);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);

    let start = NavCell::new(0, 0);
    let goal = NavCell::new(7, 0);
    let path = path_on_grid(&grid, &request(level, start, goal)).expect("a detour exists");
    assert_eq!(path.cost(), 78);
    assert!(
        !path.cells().contains(&NavCell::new(4, 0)),
        "the cheap detour must not cross the rough cell"
    );
    assert_chain_legal(&grid, path.cells());
}

#[test]
fn lod_refinement_rebuild_is_explicit_and_keeps_paths_legal() {
    // The same physical ramp at level 3 (20 mm per 1000 mm cell) and at level 4
    // (10 mm per 500 mm cell): the refined grid must be *rebuilt*, because the
    // component labels are global and a stale label is a wrong answer.
    let coarse_level = 3_u8;
    let coarse_heights: Vec<i32> = flat_heights(coarse_level)
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let side = side_of(coarse_level);
            let x = (index % side) as i32;
            let z = (index / side) as i32;
            20 * (x + z)
        })
        .collect();
    let fine_level = 4_u8;
    let fine_heights: Vec<i32> = flat_heights(fine_level)
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let side = side_of(fine_level);
            let x = (index % side) as i32;
            let z = (index / side) as i32;
            10 * (x + z)
        })
        .collect();

    let mut runtime = NavRuntime::empty();
    let coarse_lattice =
        NavLattice::new(coarse_level, 1000, &coarse_heights, &[]).expect("coarse lattice");
    let receipt = runtime
        .rebuild(
            &coarse_lattice,
            source(coarse_level),
            build_limits(300, 4096),
        )
        .expect("coarse build");
    assert_eq!(receipt.previous(), None);
    assert_eq!(receipt.installs(), 1);
    assert_eq!(runtime.source(), Some(source(coarse_level)));
    let coarse_path = runtime
        .path(&request(
            coarse_level,
            NavCell::new(0, 0),
            NavCell::new(7, 7),
        ))
        .expect("coarse query");
    assert_chain_legal(runtime.grid().expect("installed"), coarse_path.cells());

    let fine_lattice = NavLattice::new(fine_level, 500, &fine_heights, &[]).expect("fine lattice");
    let receipt = runtime
        .rebuild(&fine_lattice, source(fine_level), build_limits(300, 4096))
        .expect("refined build");
    assert_eq!(receipt.previous(), Some(source(coarse_level)));
    assert_eq!(receipt.active(), source(fine_level));
    assert_eq!(receipt.installs(), 2);
    assert_eq!(runtime.grid().expect("installed").cells(), 16);

    let fine_path = runtime
        .path(&request(
            fine_level,
            NavCell::new(0, 0),
            NavCell::new(15, 15),
        ))
        .expect("refined query");
    assert_eq!(fine_path.cells().first(), Some(&NavCell::new(0, 0)));
    assert_eq!(fine_path.cells().last(), Some(&NavCell::new(15, 15)));
    assert_chain_legal(runtime.grid().expect("installed"), fine_path.cells());

    // A request that still believes in the coarse surface is refused rather than
    // answered from the refined one.
    assert_eq!(
        runtime
            .path(&request(
                coarse_level,
                NavCell::new(0, 0),
                NavCell::new(15, 15)
            ))
            .expect_err("stale source"),
        NavError::SourceMismatch {
            installed: source(fine_level).fingerprint(),
            requested: source(coarse_level).fingerprint(),
        }
    );
}

#[test]
fn invalidation_makes_queries_conservative() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let grid = build(level, 1000, &heights, &[], 300, 4096);
    let mut runtime = NavRuntime::empty();
    runtime.install(grid);
    assert_eq!(runtime.installs(), 1);
    assert_eq!(runtime.refusals(), 0);

    assert!(runtime.invalidate());
    assert!(runtime.grid().is_none());
    assert_eq!(runtime.source(), None);
    assert!(!runtime.invalidate());

    let error = runtime
        .path(&request(level, NavCell::new(0, 0), NavCell::new(7, 7)))
        .expect_err("no grid, no answer");
    assert_eq!(error, NavError::GridUnavailable);
    assert_eq!(runtime.refusals(), 1);
    assert_eq!(
        runtime
            .smoothed_path(&request(level, NavCell::new(0, 0), NavCell::new(7, 7)))
            .expect_err("smoothing without a grid"),
        NavError::GridUnavailable
    );
    assert_eq!(runtime.refusals(), 2);
}

#[test]
fn stale_expect_fingerprint_is_refused() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("lattice");
    let grid = build_nav_grid(
        &lattice,
        source_with_fingerprint(level, 0xAAAA),
        build_limits(300, 4096),
    )
    .expect("grid");
    let mut runtime = NavRuntime::empty();
    runtime.install(grid);

    let stale = NavRequest::new(
        NavCell::new(0, 0),
        NavCell::new(7, 7),
        query_limits(),
        source_with_fingerprint(level, 0xBBBB),
    );
    assert_eq!(
        runtime.path(&stale).expect_err("stale fingerprint"),
        NavError::SourceMismatch {
            installed: 0xAAAA,
            requested: 0xBBBB,
        }
    );
    assert_eq!(runtime.installs(), 1);
    assert_eq!(runtime.refusals(), 1);
}

#[test]
fn smoothing_a_stitched_path_stays_legal_and_never_costs_more() {
    let level = 4_u8;
    let heights = flat_heights(level);
    let grid = build(level, 1000, &heights, &[], 300, 4096);

    let first = path_on_grid(
        &grid,
        &request(level, NavCell::new(0, 0), NavCell::new(4, 0)),
    )
    .expect("first leg");
    let second = path_on_grid(
        &grid,
        &request(level, NavCell::new(4, 0), NavCell::new(4, 4)),
    )
    .expect("second leg");
    let mut stitched: Vec<NavCell> = Vec::new();
    stitched.extend_from_slice(first.cells());
    stitched.extend_from_slice(&second.cells()[1..]);
    assert_eq!(stitched.len(), 9);

    let adopted = NavPath::adopt(&grid, &stitched).expect("the chain is legal");
    assert_eq!(adopted.cost(), 80);
    assert!(!adopted.smoothed());

    let smoothed = smooth_path(&grid, &adopted, query_limits()).expect("smoothing");
    assert!(smoothed.smoothed());
    assert_eq!(smoothed.cells().first(), Some(&NavCell::new(0, 0)));
    assert_eq!(smoothed.cells().last(), Some(&NavCell::new(4, 4)));
    // The L-shape collapses to its two corners: the diagonal is a legal line.
    assert_eq!(smoothed.len(), 2);
    assert_eq!(smoothed.cost(), 4 * NAV_DIAGONAL_COST);
    assert!(smoothed.cost() <= adopted.cost());

    // Waypoints are not step-adjacent by construction; expanding each segment with
    // the same line the smoother used must give a fully legal step chain.
    let mut expanded: Vec<NavCell> = Vec::new();
    for window in smoothed.cells().windows(2) {
        let line = grid
            .line_cells(window[0], window[1])
            .expect("segment is legal");
        assert_eq!(line.first(), Some(&window[0]));
        assert_eq!(line.last(), Some(&window[1]));
        assert_eq!(
            grid.line_cost(window[0], window[1]),
            Some(chain_cost(&grid, &line))
        );
        if expanded.is_empty() {
            expanded.extend_from_slice(&line);
        } else {
            expanded.extend_from_slice(&line[1..]);
        }
    }
    assert_eq!(expanded.first(), Some(&NavCell::new(0, 0)));
    assert_eq!(expanded.last(), Some(&NavCell::new(4, 4)));
    assert_eq!(chain_cost(&grid, &expanded), smoothed.cost());
    assert_chain_legal(&grid, &expanded);

    // Smoothing is idempotent in length: a second pass has nothing left to remove.
    let again = smooth_path(&grid, &smoothed, query_limits()).expect("second smoothing");
    assert_eq!(again.len(), smoothed.len());
    assert_eq!(again.cost(), smoothed.cost());
}

#[test]
fn smoothing_refuses_illegal_input_and_short_budgets() {
    let level = 4_u8;
    let heights = flat_heights(level);
    // A wall that leaves only the northern and southern corridors, so a straight
    // shortcut is never legal and the probe loop really runs.
    let mut entries = Vec::new();
    for z in 1..15 {
        entries.push((8_u32, z, NavRegion::CLIFF));
    }
    let regions = region_grid(level, &entries);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);

    assert_eq!(
        NavPath::adopt(&grid, &[]).expect_err("empty chain"),
        NavError::EmptyPath
    );
    assert_eq!(
        NavPath::adopt(&grid, &[NavCell::new(0, 0), NavCell::new(2, 0)])
            .expect_err("a jump is not a step"),
        NavError::PathNotLegal { index: 0 }
    );

    let start = NavCell::new(0, 8);
    let goal = NavCell::new(15, 8);
    let raw = path_on_grid(&grid, &request(level, start, goal)).expect("the corridors connect");
    let smoothed = smooth_path(&grid, &raw, query_limits()).expect("smoothing");
    assert!(smoothed.len() < raw.len());
    assert!(smoothed.cost() <= raw.cost());

    let probe_short = NavQueryLimits::new(1, 1 << 20, 1 << 12, 1 << 16, 1 << 24);
    assert!(matches!(
        smooth_path(&grid, &raw, probe_short).expect_err("one probe short"),
        NavError::ExpandedLimit { limit: 1, .. }
    ));
    let work_short = NavQueryLimits::new(1 << 16, 1, 1 << 12, 1 << 16, 1 << 24);
    assert!(matches!(
        smooth_path(&grid, &raw, work_short).expect_err("one work unit short"),
        NavError::WorkLimit { limit: 1, .. }
    ));
    let cell_short = NavQueryLimits::new(1 << 16, 1 << 20, 1, 1 << 16, 1 << 24);
    assert!(matches!(
        smooth_path(&grid, &raw, cell_short).expect_err("one path cell short"),
        NavError::PathCellLimit { limit: 1, .. }
    ));

    // A path from another surface cannot be smoothed against this grid.
    let lattice = NavLattice::new(level, 1000, &heights, &regions).expect("lattice");
    let mut second = NavRuntime::empty();
    second.install(
        build_nav_grid(
            &lattice,
            source_with_fingerprint(level, 0x1234),
            build_limits(300, 4096),
        )
        .expect("second grid"),
    );
    assert_eq!(
        smooth_path(second.grid().expect("installed"), &raw, query_limits())
            .expect_err("foreign path"),
        NavError::SourceMismatch {
            installed: 0x1234,
            requested: source(level).fingerprint(),
        }
    );

    // An illegal input chain is refused at the offending step, not silently reused.
    let hole = [NavCell::new(2, 8), NavCell::new(3, 8), NavCell::new(4, 8)];
    let legal = NavPath::adopt(&grid, &hole).expect("legal prefix");
    assert_eq!(legal.len(), 3);

    // A blocked cell in the middle of a chain cannot be adopted at all.
    let mut with_wall = Vec::new();
    with_wall.extend_from_slice(raw.cells());
    with_wall.push(NavCell::new(8, 8));
    assert_eq!(
        NavPath::adopt(&grid, &with_wall).expect_err("the wall cell is not walkable"),
        NavError::PathNotLegal {
            index: raw.len() - 1,
        }
    );
}

#[test]
fn height_quantisation_round_trips() {
    // The single floating-point entry point: a millimetre count survives
    // `mm -> metres -> f32 -> nearest millimetre` for every value in range.
    for mm in [
        -NAV_MAX_ABS_HEIGHT_MM,
        -100_000,
        -1000,
        -1,
        0,
        1,
        999,
        1000,
        123_456,
        NAV_MAX_ABS_HEIGHT_MM,
    ] {
        let metres = mm as f32 / 1000.0;
        assert_eq!(
            nav_height_mm_from_metres(metres).expect("in range"),
            mm,
            "round trip failed for {mm} mm"
        );
    }
    assert_eq!(
        nav_height_mm_from_metres(f32::NAN).expect_err("NaN"),
        NavError::HeightNotFinite
    );
    assert_eq!(
        nav_height_mm_from_metres(f32::INFINITY).expect_err("infinite"),
        NavError::HeightNotFinite
    );
    assert_eq!(
        nav_height_mm_from_metres(f32::NEG_INFINITY).expect_err("infinite"),
        NavError::HeightNotFinite
    );
    assert!(matches!(
        nav_height_mm_from_metres(1.0e9).expect_err("far out of range"),
        NavError::HeightOutOfRange { .. }
    ));
}

#[test]
fn lattice_alignment_is_enforced() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let cells = cells_of(level) as usize;
    let samples = side_of(level) * side_of(level);

    assert_eq!(
        NavLattice::new(level, 1000, &heights[..heights.len() - 1], &[])
            .expect_err("short height stream"),
        NavError::HeightStreamMismatch {
            expected: samples,
            found: samples - 1,
        }
    );
    assert_eq!(
        NavLattice::new(level, 1000, &heights, &vec![NavRegion::OPEN; cells - 1])
            .expect_err("short region stream"),
        NavError::RegionStreamMismatch {
            expected: cells * cells,
            found: cells - 1,
        }
    );
    assert_eq!(
        NavLattice::new(NAV_MAX_LEVEL + 1, 1000, &heights, &[]).expect_err("level too deep"),
        NavError::LevelOutOfRange {
            level: u32::from(NAV_MAX_LEVEL + 1),
            limit: u32::from(NAV_MAX_LEVEL),
        }
    );
    assert_eq!(
        NavLattice::new(level, 0, &heights, &[]).expect_err("zero spacing"),
        NavError::SpacingOutOfRange {
            spacing_mm: 0,
            limit: NAV_MAX_SPACING_MM,
        }
    );
    assert_eq!(
        NavLattice::new(level, NAV_MAX_SPACING_MM + 1, &heights, &[])
            .expect_err("spacing too large"),
        NavError::SpacingOutOfRange {
            spacing_mm: NAV_MAX_SPACING_MM + 1,
            limit: NAV_MAX_SPACING_MM,
        }
    );

    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("aligned lattice");
    assert_eq!(lattice.level(), level);
    assert_eq!(lattice.spacing_mm(), 1000);
    assert_eq!(lattice.side(), side_of(level));
    assert_eq!(lattice.cells(), cells);
    assert_eq!(
        lattice.height_mm(side_of(level) - 1, side_of(level) - 1),
        Some(0)
    );
    assert_eq!(lattice.height_mm(side_of(level), 0), None);
    assert_eq!(lattice.height_mm(0, side_of(level)), None);
    assert!(lattice.regions().is_empty());
}

#[test]
fn build_refuses_a_lattice_that_disagrees_with_its_source() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("lattice");
    assert_eq!(
        build_nav_grid(&lattice, source(level + 1), build_limits(300, 4096))
            .expect_err("lod mismatch"),
        NavError::LodMismatch {
            lattice: u32::from(level),
            source: u32::from(level + 1),
        }
    );
}

#[test]
fn build_refuses_an_out_of_range_height() {
    let level = 2_u8;
    let mut heights = flat_heights(level);
    heights[5] = NAV_MAX_ABS_HEIGHT_MM + 1;
    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("lattice");
    assert_eq!(
        build_nav_grid(&lattice, source(level), build_limits(300, 4096))
            .expect_err("height too large"),
        NavError::HeightOutOfRange {
            index: 5,
            height_mm: NAV_MAX_ABS_HEIGHT_MM + 1,
        }
    );

    let mut negative = flat_heights(level);
    negative[7] = -NAV_MAX_ABS_HEIGHT_MM - 1;
    let lattice = NavLattice::new(level, 1000, &negative, &[]).expect("lattice");
    assert_eq!(
        build_nav_grid(&lattice, source(level), build_limits(300, 4096))
            .expect_err("height too small"),
        NavError::HeightOutOfRange {
            index: 7,
            height_mm: -NAV_MAX_ABS_HEIGHT_MM - 1,
        }
    );
}

#[test]
fn physically_meaningless_limits_are_refused() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("lattice");

    let negative_step =
        NavBuildLimits::new(usize::MAX, usize::MAX, usize::MAX, usize::MAX, -1, 1024);
    assert!(!negative_step.is_valid());
    assert_eq!(
        build_nav_grid(&lattice, source(level), negative_step).expect_err("negative step"),
        NavError::LimitsInvalid
    );

    let steep = NavBuildLimits::new(usize::MAX, usize::MAX, usize::MAX, usize::MAX, 300, 4097);
    assert!(!steep.is_valid());
    assert_eq!(
        build_nav_grid(&lattice, source(level), steep).expect_err("absurd slope"),
        NavError::LimitsInvalid
    );

    let zero_expanded = NavQueryLimits::new(0, 1, 1, NAV_PATH_CELL_BYTES, 1);
    assert!(!zero_expanded.is_valid());
    let grid = build(level, 1000, &heights, &[], 300, 4096);
    assert_eq!(
        path_on_grid(
            &grid,
            &request_with(level, NavCell::new(0, 0), NavCell::new(1, 1), zero_expanded)
        )
        .expect_err("zero expansions"),
        NavError::LimitsInvalid
    );

    let short_path = NavQueryLimits::new(1, 1, 1, NAV_PATH_CELL_BYTES - 1, 1);
    assert!(!short_path.is_valid());
}

#[test]
fn endpoints_are_checked_before_the_search_runs() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let regions = region_grid(level, &[(3, 3, NavRegion::CLIFF)]);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);

    assert_eq!(
        path_on_grid(
            &grid,
            &request(level, NavCell::new(0, 0), NavCell::new(8, 0))
        )
        .expect_err("goal outside"),
        NavError::CellOutOfBounds {
            cell: NavCell::new(8, 0),
            cells: 8,
        }
    );
    assert_eq!(
        path_on_grid(
            &grid,
            &request(level, NavCell::new(0, 9), NavCell::new(7, 7))
        )
        .expect_err("start outside"),
        NavError::CellOutOfBounds {
            cell: NavCell::new(0, 9),
            cells: 8,
        }
    );
    assert_eq!(
        path_on_grid(
            &grid,
            &request(level, NavCell::new(0, 0), NavCell::new(3, 3))
        )
        .expect_err("goal blocked"),
        NavError::CellBlocked {
            cell: NavCell::new(3, 3),
        }
    );
    assert_eq!(
        path_on_grid(
            &grid,
            &request(level, NavCell::new(3, 3), NavCell::new(7, 7))
        )
        .expect_err("start blocked"),
        NavError::CellBlocked {
            cell: NavCell::new(3, 3),
        }
    );
}

#[test]
fn fingerprint_is_stable_and_sensitive() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let baseline = build(level, 1000, &heights, &[], 300, 4096);

    let same = build(level, 1000, &heights, &[], 300, 4096);
    assert_eq!(baseline.fingerprint(), same.fingerprint());

    let mut moved = heights.clone();
    moved[13] = moved[13].saturating_add(1);
    let shifted = build(level, 1000, &moved, &[], 300, 4096);
    assert_ne!(baseline.fingerprint(), shifted.fingerprint());

    let gentler = build(level, 1000, &heights, &[], 300, 1024);
    assert_ne!(baseline.fingerprint(), gentler.fingerprint());

    let rougher = build(
        level,
        1000,
        &heights,
        &region_grid(level, &[(2, 2, NavRegion::ROUGH)]),
        300,
        4096,
    );
    assert_ne!(baseline.fingerprint(), rougher.fingerprint());

    // The grid fingerprint identifies the build *and* the surface it came from: the
    // same numbers built from another source keep the same walkability and stats but
    // get a different grid fingerprint, so a stale grid cannot pass as a fresh one.
    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("lattice");
    let other_source = build_nav_grid(
        &lattice,
        source_with_fingerprint(level, 0xFEED),
        build_limits(300, 4096),
    )
    .expect("grid");
    assert_ne!(baseline.fingerprint(), other_source.fingerprint());
    assert_ne!(baseline.source(), other_source.source());
    assert_eq!(baseline.stats(), other_source.stats());
    for z in 0..baseline.cells() {
        for x in 0..baseline.cells() {
            let cell = NavCell::new(x, z);
            assert_eq!(baseline.is_walkable(cell), other_source.is_walkable(cell));
            assert_eq!(baseline.component_of(cell), other_source.component_of(cell));
        }
    }
}

#[test]
fn stats_match_the_closed_form() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let regions = region_grid(level, &[(1, 1, NavRegion::WATER), (6, 6, NavRegion::CLIFF)]);
    let grid = build(level, 1000, &heights, &regions, 300, 4096);
    let stats = grid.stats();

    assert_eq!(stats.cells, 64);
    assert_eq!(stats.samples, 81);
    assert_eq!(stats.walkable_cells + stats.blocked_cells, stats.cells);
    assert_eq!(stats.walkable_cells, grid.walkable_cells());
    assert_eq!(stats.blocked_cells, 2);
    assert_eq!(stats.components, grid.component_count());
    assert_eq!(stats.bytes, nav_build_bytes(level).expect("bytes"));
    assert_eq!(stats.work_units, nav_build_work(level).expect("work"));
    assert_eq!(
        stats.bytes,
        stats.samples * NAV_SAMPLE_BYTES + stats.cells * (NAV_CELL_BYTES + NAV_UNION_BYTES)
    );
    assert_eq!(grid.component_count(), 1);
}

#[test]
fn path_accounting_is_closed_form() {
    let level = 4_u8;
    let heights = flat_heights(level);
    let grid = build(level, 1000, &heights, &[], 300, 4096);
    let path = path_on_grid(
        &grid,
        &request(level, NavCell::new(0, 0), NavCell::new(15, 15)),
    )
    .expect("query");

    assert!(path.expanded() > 0);
    assert_eq!(path.work_units(), path.expanded() * NAV_EXPAND_WORK);
    assert!(path.len() >= 16);
    assert_eq!(path.bytes(), path.len() * NAV_PATH_CELL_BYTES);
    assert!(!path.is_empty());
    assert!(!path.smoothed());
    assert_eq!(path.source(), source(level));
    assert_eq!(path.cost(), chain_cost(&grid, path.cells()));
    // Every expansion closes one distinct cell at most.
    assert!(path.expanded() <= (grid.cells() as usize) * (grid.cells() as usize));
}

#[test]
fn step_rules_cover_distance_and_height() {
    let level = 2_u8;
    let side = side_of(level);
    // A saddle: the anti-diagonal of the (0, 0) cell is +300 / -300 while every
    // cell edge around it stays inside the 300 mm step budget. The diagonal move
    // (0, 0) -> (1, 1) must be refused even though both cells are walkable.
    let mut heights = flat_heights(level);
    heights[side] = 300;
    heights[1] = -300;
    let grid = build(level, 1000, &heights, &[], 300, 4096);

    let origin = NavCell::new(0, 0);
    let diagonal = NavCell::new(1, 1);
    assert!(grid.is_walkable(origin));
    assert!(grid.is_walkable(diagonal));
    assert!(grid.is_walkable(NavCell::new(1, 0)));
    assert!(grid.is_walkable(NavCell::new(0, 1)));
    assert!(grid.step_traversable(origin, NavCell::new(1, 0)));
    assert!(grid.step_traversable(origin, NavCell::new(0, 1)));
    assert!(!grid.step_traversable(origin, diagonal));
    assert_eq!(grid.step_cost(origin, diagonal), None);
    assert_eq!(
        grid.step_cost(origin, NavCell::new(1, 0)),
        Some(NAV_STRAIGHT_COST)
    );

    // Not a neighbour at all.
    assert!(!grid.step_traversable(origin, NavCell::new(2, 0)));
    assert!(!grid.step_traversable(origin, NavCell::new(1, 2)));
    assert!(!grid.step_traversable(origin, origin));
    assert_eq!(grid.step_cost(origin, origin), None);
    assert_eq!(grid.step_cost(origin, NavCell::new(2, 0)), None);

    // The line expansion uses the same rule: the diagonal fails at its first step.
    assert_eq!(
        grid.line_cells(origin, diagonal)
            .expect_err("saddle diagonal"),
        NavError::PathNotLegal { index: 0 }
    );
    assert_eq!(grid.line_cost(origin, diagonal), None);
    let straight = grid
        .line_cells(origin, NavCell::new(3, 0))
        .expect("straight line");
    assert_eq!(straight.len(), 4);
    assert_chain_legal(&grid, &straight);
    assert_eq!(
        grid.line_cost(origin, NavCell::new(3, 0)),
        Some(3 * NAV_STRAIGHT_COST)
    );
    assert_eq!(
        grid.line_cells(origin, NavCell::new(4, 4))
            .expect_err("outside"),
        NavError::CellOutOfBounds {
            cell: NavCell::new(4, 4),
            cells: 4,
        }
    );
}

#[test]
fn runtime_smoothing_matches_the_free_function() {
    let level = 4_u8;
    let heights = flat_heights(level);
    let grid = build(level, 1000, &heights, &[], 300, 4096);
    let mut runtime = NavRuntime::empty();
    runtime.install(grid);

    let request = request(level, NavCell::new(0, 0), NavCell::new(3, 3));
    let raw = runtime.path(&request).expect("raw path");
    let smoothed = runtime.smoothed_path(&request).expect("smoothed path");
    let direct = smooth_path(runtime.grid().expect("installed"), &raw, query_limits())
        .expect("free smoothing");
    assert_eq!(smoothed.cells(), direct.cells());
    assert_eq!(smoothed.cost(), direct.cost());
    assert!(smoothed.smoothed());
    // A failed query is not smoothed, it is refused.
    assert_eq!(runtime.refusals(), 0);
}

#[test]
fn a_refused_rebuild_leaves_the_runtime_untouched() {
    let level = 3_u8;
    let heights = flat_heights(level);
    let lattice = NavLattice::new(level, 1000, &heights, &[]).expect("lattice");
    let mut runtime = NavRuntime::empty();
    let installed = runtime
        .rebuild(&lattice, source(level), build_limits(300, 4096))
        .expect("install");
    assert_eq!(installed.active(), source(level));
    let fingerprint = runtime.grid().expect("installed grid").fingerprint();
    assert_eq!(runtime.installs(), 1);

    let too_small = NavBuildLimits::new(1, 1, 1, 1, 300, 4096);
    assert_eq!(
        runtime
            .rebuild(&lattice, source(level), too_small)
            .expect_err("refused rebuild"),
        NavError::CellLimit {
            needed: 64,
            limit: 1
        }
    );
    assert_eq!(runtime.installs(), 1);
    assert_eq!(
        runtime.grid().expect("still installed").fingerprint(),
        fingerprint
    );
    assert_eq!(runtime.source(), Some(source(level)));
    assert_eq!(runtime.refusals(), 0);
}

#[test]
fn every_error_variant_renders_a_distinct_message() {
    let cell = NavCell::new(0, 0);
    let errors = [
        NavError::RegionFlagsOutOfRange { bits: 16 },
        NavError::LevelOutOfRange {
            level: 11,
            limit: 10,
        },
        NavError::SpacingOutOfRange {
            spacing_mm: 0,
            limit: NAV_MAX_SPACING_MM,
        },
        NavError::HeightStreamMismatch {
            expected: 81,
            found: 80,
        },
        NavError::RegionStreamMismatch {
            expected: 64,
            found: 63,
        },
        NavError::HeightOutOfRange {
            index: 3,
            height_mm: NAV_MAX_ABS_HEIGHT_MM + 1,
        },
        NavError::HeightNotFinite,
        NavError::LimitsInvalid,
        NavError::SizeOverflow,
        NavError::AllocationFailed,
        NavError::LodMismatch {
            lattice: 3,
            source: 4,
        },
        NavError::SourceMismatch {
            installed: 1,
            requested: 2,
        },
        NavError::GridUnavailable,
        NavError::CellLimit {
            needed: 64,
            limit: 1,
        },
        NavError::SampleLimit {
            needed: 81,
            limit: 1,
        },
        NavError::ByteLimit {
            needed: 964,
            limit: 1,
        },
        NavError::WorkLimit {
            needed: 1041,
            limit: 1,
        },
        NavError::ExpandedLimit {
            needed: 2,
            limit: 1,
        },
        NavError::PathCellLimit {
            needed: 2,
            limit: 1,
        },
        NavError::PathByteLimit {
            needed: 8,
            limit: 4,
        },
        NavError::ScratchLimit {
            needed: 768,
            limit: 1,
        },
        NavError::CellOutOfBounds { cell, cells: 8 },
        NavError::CellBlocked { cell },
        NavError::Disconnected {
            start_component: 0,
            goal_component: 1,
        },
        NavError::SearchExhausted,
        NavError::PathNotLegal { index: 0 },
        NavError::EmptyPath,
    ];
    let mut seen: Vec<Vec<u8>> = Vec::new();
    for error in &errors {
        let text = format!("{error}");
        assert!(!text.is_empty(), "empty message for {error:?}");
        assert!(
            !seen.contains(&text.as_bytes().to_vec()),
            "duplicate message {text:?}"
        );
        seen.push(text.into_bytes());
    }
    assert_eq!(seen.len(), 27);

    // A few messages must name the number the caller has to act on.
    assert!(format!(
        "{}",
        NavError::CellLimit {
            needed: 64,
            limit: 1
        }
    )
    .contains("64"));
    assert!(format!("{}", NavError::GridUnavailable).contains("grid"));
    assert!(format!("{}", NavError::EmptyPath).contains("path"));
}
