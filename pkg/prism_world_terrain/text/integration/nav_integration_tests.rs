//! Drives the navigation module from the committed collision representation.
//!
//! The unit tests pin the grid against hand-built lattices, which proves the
//! criteria but not the wiring. This file answers the questions the world system
//! actually asks:
//!
//! * does a grid built from a `RegionCollisionRepresentation` hold the same
//!   heights the representation reports, at the same lattice points;
//! * does a path over that grid stay legal and stay priceable in closed form;
//! * what happens to a query when the representation changes family (the
//!   heightfield/dual-contouring switch) or the LOD changes under it.
//!
//! The fixture surface is exact in `f32` (eighths of a metre), so quantising it
//! to millimetres is lossless and every expected number below is an integer.

use prism_world_terrain::{
    build_collision_lod, nav_height_mm_from_metres, CollisionLodBand, CollisionLodLimits,
    CollisionMorphMode, CollisionRepresentationKind, CubeFace, MorphWeight, NavBuildLimits,
    NavCell, NavError, NavGrid, NavLattice, NavQueryLimits, NavRequest, NavRuntime, NavSource,
    RegionCollisionRepresentation, TileEdge, TileKey,
};

/// LOD of the fine fixture.
const LOD: u8 = 3;

/// LOD of the coarse fixture, one level up.
const COARSE_LOD: u8 = 2;

/// Metres between lattice samples of the fine fixture.
const SPACING_MM: u32 = 1000;

/// Metres between lattice samples of the coarse fixture: `2 * SPACING_MM`.
const COARSE_SPACING_MM: u32 = 2000;

/// The tile the fixture lives on.
fn tile(level: u8) -> Result<TileKey, NavError> {
    TileKey::new(CubeFace::PositiveZ, level, 0, 0).map_err(|_| NavError::LevelOutOfRange {
        level: u32::from(level),
        limit: 0,
    })
}

/// A deterministic height in metres, exact in `f32`.
///
/// Adjacent columns differ by `7/8` or `9/8` of a metre and adjacent rows by
/// `3/8` or `13/8`, so the largest rise in the fixture is `1625 mm`. That number
/// is not incidental: it is the exact budget the last test below probes.
fn height_metres(x: usize, z: usize) -> f32 {
    let k = (x.wrapping_mul(7).wrapping_add(z.wrapping_mul(13))) % 16;
    (k as f32) / 8.0 - 1.0
}

/// The fixture lattice, in metres, `z * side + x`.
fn heights_metres(side: usize) -> Vec<f32> {
    let mut heights = Vec::with_capacity(side * side);
    for z in 0..side {
        for x in 0..side {
            heights.push(height_metres(x, z));
        }
    }
    heights
}

/// The same lattice quantised to millimetres, the only form the nav grid takes.
fn heights_mm(side: usize) -> Result<Vec<i32>, BoxError> {
    let mut heights = Vec::with_capacity(side * side);
    for value in heights_metres(side) {
        heights.push(nav_height_mm_from_metres(value)?);
    }
    Ok(heights)
}

/// The far corner cell of a level: `cells - 1` on both axes.
///
/// `NavGrid::cells()` is the cell count *per axis*, so the largest addressable
/// cell index is one less than that.
fn last_cell(level: u8) -> NavCell {
    let cells = 1_u32 << level;
    NavCell::new(cells.saturating_sub(1), cells.saturating_sub(1))
}

/// The largest rise between orthogonally adjacent samples, in millimetres.
///
/// The fixture's answer is `1125 mm`: neighbouring columns differ by `7/8` or
/// `9/8` of a metre, so a step budget of `1124 mm` must break the patch apart and
/// `1125 mm` must admit every edge.
fn max_rise_mm(heights: &[i32], side: usize) -> i32 {
    let mut worst = 0_i32;
    for z in 0..side {
        for x in 0..side {
            let here = heights[z * side + x];
            if x + 1 < side {
                let right = heights[z * side + x + 1];
                worst = worst.max((right - here).abs());
            }
            if z + 1 < side {
                let down = heights[(z + 1) * side + x];
                worst = worst.max((down - here).abs());
            }
        }
    }
    worst
}

/// A coarse lattice: every second sample of the fine one, at twice the spacing.
fn coarse_heights_mm(side: usize) -> Result<Vec<i32>, BoxError> {
    let fine = heights_mm(side)?;
    let coarse_side = side.div_ceil(2);
    let mut coarse = Vec::with_capacity(coarse_side * coarse_side);
    for z in 0..coarse_side {
        for x in 0..coarse_side {
            let index = (z * 2) * side + x * 2;
            coarse.push(fine[index]);
        }
    }
    Ok(coarse)
}

/// The committed collision representation of the fixture.
///
/// The band is built from the same seam row on both sides, so the representation
/// is a plain heightfield: this file is not testing the morph, it is testing that
/// the nav grid reads the surface the collision system committed.
fn representation(level: u8) -> Result<RegionCollisionRepresentation, BoxError> {
    let side = (1_usize << level) + 1;
    let tile = tile(level)?;
    let heights = heights_metres(side);
    let row: Vec<f32> = heights[..side].to_vec();
    let coarse: Vec<f32> = row.iter().copied().step_by(2).collect();
    let band = CollisionLodBand::new(tile, TileEdge::South, 1, &coarse, &row, band_limits(side)?)?;
    let collision = build_collision_lod(
        tile,
        TileEdge::South,
        &heights,
        &band,
        CollisionMorphMode::DisplayBlend,
        MorphWeight::fine(1)?,
        lod_limits(side),
    )?;
    Ok(RegionCollisionRepresentation::Heightfield(collision))
}

/// Budgets for building the fixture band.
fn band_limits(side: usize) -> Result<CollisionLodLimits, BoxError> {
    Ok(CollisionLodLimits::new(
        side * side,
        side * side,
        2 * side * side,
        1 << 24,
        1 << 24,
        f32::MAX,
        1.0e6,
    ))
}

/// Budgets for baking the fixture representation.
fn lod_limits(side: usize) -> CollisionLodLimits {
    let vertices = side * side;
    let triangles = 2 * (side - 1) * (side - 1);
    CollisionLodLimits::new(
        side,
        vertices,
        triangles,
        32 * vertices + 16 * triangles,
        vertices + 4 * triangles + side,
        f32::MAX,
        1.0e6,
    )
}

/// Build budgets that admit every edge of the fixture and leave the slope rule slack.
fn build_limits(max_rise_mm: i32) -> NavBuildLimits {
    NavBuildLimits::new(1 << 12, 1 << 12, 1 << 22, 1 << 22, max_rise_mm, 4096)
}

/// Query budgets.
fn query_limits() -> NavQueryLimits {
    NavQueryLimits::new(1 << 12, 1 << 20, 1 << 10, 1 << 16, 1 << 22)
}

/// A request whose expectation is the installed source.
fn request(start: NavCell, goal: NavCell, expect: NavSource) -> NavRequest {
    NavRequest::new(start, goal, query_limits(), expect)
}

/// A failure raised by the code under test.
type BoxError = Box<dyn std::error::Error>;

/// Asserts every consecutive pair of the chain is traversable.
fn assert_chain_legal(grid: &NavGrid, cells: &[NavCell]) {
    assert!(!cells.is_empty(), "chain is empty");
    for pair in cells.windows(2) {
        assert!(
            grid.step_traversable(pair[0], pair[1]),
            "illegal step {:?} -> {:?}",
            pair[0],
            pair[1]
        );
    }
}

/// Prices a single-step chain by summing its step costs.
fn chain_cost(grid: &NavGrid, cells: &[NavCell]) -> Option<u64> {
    let mut cost = 0_u64;
    for pair in cells.windows(2) {
        cost = cost.checked_add(grid.step_cost(pair[0], pair[1])?)?;
    }
    Some(cost)
}

#[test]
fn a_path_follows_the_committed_collision_surface() -> Result<(), BoxError> {
    let side = (1_usize << LOD) + 1;
    let representation = representation(LOD)?;
    let source = NavSource::from_representation(&representation);
    assert_eq!(source.kind(), CollisionRepresentationKind::Heightfield);
    assert_eq!(source.lod(), u32::from(LOD));

    let heights = heights_mm(side)?;
    let lattice = NavLattice::new(LOD, SPACING_MM, &heights, &[])?;
    let mut runtime = NavRuntime::empty();
    let receipt = runtime.rebuild(&lattice, source, build_limits(max_rise_mm(&heights, side)))?;
    assert_eq!(receipt.installs(), 1);
    assert_eq!(receipt.previous(), None);
    assert_eq!(receipt.active(), source);
    let grid = runtime.grid().ok_or("grid was not installed")?;

    // The grid holds the surface the collision system committed: every lattice
    // sample agrees with the representation, quantised the documented way.
    for z in 0..side {
        for x in 0..side {
            let surfaced = representation
                .height_at([x as f64, z as f64])
                .map_err(|error| format!("{error:?}"))? as f32;
            let expected = nav_height_mm_from_metres(surfaced)?;
            assert_eq!(
                grid.sample_height_mm(x as u32, z as u32),
                Some(expected),
                "height mismatch at ({x}, {z})"
            );
        }
    }

    // Every edge of the fixture is inside the step budget, so the patch is one
    // walkable component and the corner-to-corner query must answer.
    assert_eq!(grid.walkable_cells(), grid.stats().cells);
    assert_eq!(grid.component_count(), 1);

    let goal = last_cell(LOD);
    let path = runtime.path(&request(NavCell::new(0, 0), goal, source))?;
    assert_chain_legal(grid, path.cells());
    assert_eq!(path.cells().first().copied(), Some(NavCell::new(0, 0)));
    assert_eq!(path.cells().last().copied(), Some(goal));
    assert_eq!(path.cost(), chain_cost(grid, path.cells()).ok_or("cost")?);
    assert_eq!(path.source(), source);
    assert!(path.expanded() > 0);
    assert!(!path.smoothed());

    // Smoothing keeps the endpoints and never raises the price.
    let smoothed = runtime.smoothed_path(&request(NavCell::new(0, 0), goal, source))?;
    assert!(smoothed.smoothed());
    assert_eq!(smoothed.cells().first().copied(), Some(NavCell::new(0, 0)));
    assert_eq!(smoothed.cells().last().copied(), Some(goal));
    assert!(smoothed.cells().len() <= path.cells().len());
    assert!(smoothed.cost() <= path.cost());
    for pair in smoothed.cells().windows(2) {
        let line = grid.line_cells(pair[0], pair[1])?;
        assert_chain_legal(grid, &line);
    }
    Ok(())
}

#[test]
fn the_coarse_lattice_prices_the_same_surface_differently() -> Result<(), BoxError> {
    let fine_side = (1_usize << LOD) + 1;
    let coarse_side = (1_usize << COARSE_LOD) + 1;
    let fine = heights_mm(fine_side)?;
    let coarse = coarse_heights_mm(fine_side)?;
    assert_eq!(coarse.len(), coarse_side * coarse_side);

    let fine_grid = prism_world_terrain::build_nav_grid(
        &NavLattice::new(LOD, SPACING_MM, &fine, &[])?,
        NavSource::new(
            CollisionRepresentationKind::Heightfield,
            tile(LOD)?,
            u32::from(LOD),
            7,
        ),
        build_limits(max_rise_mm(&fine, fine_side)),
    )?;
    let coarse_grid = prism_world_terrain::build_nav_grid(
        &NavLattice::new(COARSE_LOD, COARSE_SPACING_MM, &coarse, &[])?,
        NavSource::new(
            CollisionRepresentationKind::Heightfield,
            tile(COARSE_LOD)?,
            u32::from(COARSE_LOD),
            7,
        ),
        build_limits(max_rise_mm(&coarse, coarse_side)),
    )?;

    // A one-level change halves the cells per axis (a quarter of the cells) and
    // doubles the spacing.
    assert_eq!(
        fine_grid.cells(),
        coarse_grid.cells().checked_mul(2).ok_or("cells")?
    );
    assert_eq!(coarse_grid.spacing_mm(), SPACING_MM * 2);
    // The coarse lattice samples the same surface, so the samples it does hold
    // agree with the fine grid bit for bit.
    for z in 0..coarse_side {
        for x in 0..coarse_side {
            assert_eq!(
                coarse_grid.sample_height_mm(x as u32, z as u32),
                fine_grid.sample_height_mm((x * 2) as u32, (z * 2) as u32)
            );
        }
    }
    // Both are walkable, and the coarse path is legal on the coarse grid.
    assert_eq!(coarse_grid.component_count(), 1);
    let goal = last_cell(COARSE_LOD);
    let mut runtime = NavRuntime::empty();
    runtime.rebuild(
        &NavLattice::new(COARSE_LOD, COARSE_SPACING_MM, &coarse, &[])?,
        coarse_grid.source(),
        build_limits(max_rise_mm(&coarse, coarse_side)),
    )?;
    let path = runtime.path(&request(NavCell::new(0, 0), goal, coarse_grid.source()))?;
    assert_chain_legal(&coarse_grid, path.cells());
    Ok(())
}

#[test]
fn a_representation_switch_refuses_stale_queries_until_the_grid_is_rebuilt() -> Result<(), BoxError>
{
    let side = (1_usize << LOD) + 1;
    let heights = heights_mm(side)?;
    let representation = representation(LOD)?;
    let heightfield = NavSource::from_representation(&representation);
    let lattice = NavLattice::new(LOD, SPACING_MM, &heights, &[])?;
    let mut runtime = NavRuntime::empty();
    runtime.rebuild(
        &lattice,
        heightfield,
        build_limits(max_rise_mm(&heights, side)),
    )?;
    let fine_cells = runtime.grid().ok_or("grid")?.cells();

    // The switch keeps the tile, the LOD and the surface fingerprint, and only
    // changes which family produced the geometry: exactly what a
    // heightfield/dual-contouring swap looks like to the navigation layer.
    let dual = NavSource::new(
        CollisionRepresentationKind::DualContouring,
        heightfield.tile(),
        heightfield.lod(),
        heightfield.fingerprint(),
    );
    assert_eq!(dual.tile(), heightfield.tile());
    assert_eq!(dual.fingerprint(), heightfield.fingerprint());

    let refused = runtime
        .path(&request(NavCell::new(0, 0), NavCell::new(1, 1), dual))
        .expect_err("a stale query must not answer");
    assert!(matches!(
        refused,
        NavError::SourceMismatch {
            installed,
            requested
        } if installed == heightfield.fingerprint() && requested == dual.fingerprint()
    ));
    assert_eq!(runtime.refusals(), 1);
    // A refused query does not drop the grid: the world keeps the old answer for
    // callers that still expect the old source, and gets refusals for the new one.
    assert_eq!(runtime.installs(), 1);
    assert!(runtime.grid().is_some());
    assert!(runtime
        .path(&request(
            NavCell::new(0, 0),
            NavCell::new(1, 1),
            heightfield
        ))
        .is_ok());

    // The explicit rebuild is the only way across the switch.
    let receipt = runtime.rebuild(&lattice, dual, build_limits(max_rise_mm(&heights, side)))?;
    assert_eq!(receipt.previous(), Some(heightfield));
    assert_eq!(receipt.active(), dual);
    assert_eq!(receipt.installs(), 2);
    let grid = runtime.grid().ok_or("grid")?;
    assert_eq!(grid.cells(), fine_cells);
    // Same heights, different family: the labels and the price are unchanged.
    let cell_count = usize::try_from(fine_cells).map_err(|_| "cells")?;
    assert_eq!(grid.walkable_cells(), cell_count * cell_count);
    assert_eq!(grid.component_count(), 1);
    let goal = last_cell(LOD);
    let path = runtime.path(&request(NavCell::new(0, 0), goal, dual))?;
    assert_chain_legal(grid, path.cells());
    assert_eq!(path.source(), dual);
    Ok(())
}

#[test]
fn a_lod_transition_without_a_rebuild_answers_nothing() -> Result<(), BoxError> {
    let side = (1_usize << LOD) + 1;
    let fine = heights_mm(side)?;
    let source = NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile(LOD)?,
        u32::from(LOD),
        11,
    );
    let mut runtime = NavRuntime::empty();
    runtime.rebuild(
        &NavLattice::new(LOD, SPACING_MM, &fine, &[])?,
        source,
        build_limits(max_rise_mm(&fine, side)),
    )?;

    // A morph starts: the world invalidates the grid first, so every query in the
    // transition window answers "no path" instead of walking the old surface.
    assert!(runtime.invalidate());
    assert!(!runtime.invalidate());
    assert!(runtime.grid().is_none());
    let refused = runtime
        .path(&request(NavCell::new(0, 0), NavCell::new(1, 1), source))
        .expect_err("an invalidated runtime must not answer");
    assert!(matches!(refused, NavError::GridUnavailable));
    assert_eq!(runtime.refusals(), 1);
    // The refused query did not resurrect anything.
    assert_eq!(runtime.installs(), 1);
    assert!(runtime.grid().is_none());

    // The transition installs the coarser lattice; queries answer again, on the
    // coarser grid, and still stay legal.
    let coarse = coarse_heights_mm(side)?;
    let coarse_side = (1_usize << COARSE_LOD) + 1;
    let coarse_source = NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile(COARSE_LOD)?,
        u32::from(COARSE_LOD),
        12,
    );
    let lattice = NavLattice::new(COARSE_LOD, COARSE_SPACING_MM, &coarse, &[])?;
    let receipt = runtime.rebuild(
        &lattice,
        coarse_source,
        build_limits(max_rise_mm(&coarse, coarse_side)),
    )?;
    // The invalidation forgot which source the grid came from, so the rebuild has
    // no predecessor to name.
    assert_eq!(receipt.previous(), None);
    assert_eq!(receipt.installs(), 2);
    let goal = last_cell(COARSE_LOD);
    let path = runtime.path(&request(NavCell::new(0, 0), goal, coarse_source))?;
    let grid = runtime.grid().ok_or("grid")?;
    assert_chain_legal(grid, path.cells());
    // The fine expectation is now stale, even though the lattice is the same
    // surface sampled more coarsely.
    let stale = runtime
        .path(&request(NavCell::new(0, 0), goal, source))
        .expect_err("the fine source is gone");
    assert!(matches!(stale, NavError::SourceMismatch { .. }));
    Ok(())
}

#[test]
fn the_fixture_sits_on_both_sides_of_the_step_budget() -> Result<(), BoxError> {
    let side = (1_usize << LOD) + 1;
    let heights = heights_mm(side)?;
    let rise = max_rise_mm(&heights, side);
    assert_eq!(rise, 1625, "fixture must exercise the 13/8-of-a-metre jump");
    let source = NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile(LOD)?,
        u32::from(LOD),
        13,
    );
    let lattice = NavLattice::new(LOD, SPACING_MM, &heights, &[])?;
    let grid_at = |max_step_mm: i32| {
        prism_world_terrain::build_nav_grid(
            &lattice,
            source,
            NavBuildLimits::new(1 << 12, 1 << 12, 1 << 22, 1 << 22, max_step_mm, 4096),
        )
    };

    // The budget that admits the rise makes the whole patch one component; one
    // millimetre more changes nothing, one millimetre less breaks it apart.
    let at_edge = grid_at(rise)?;
    assert_eq!(at_edge.walkable_cells(), at_edge.stats().cells);
    assert_eq!(at_edge.component_count(), 1);
    let one_over = grid_at(rise + 1)?;
    assert_eq!(one_over.walkable_cells(), at_edge.walkable_cells());
    assert_eq!(one_over.component_count(), at_edge.component_count());
    assert_ne!(one_over.fingerprint(), at_edge.fingerprint());

    let one_under = grid_at(rise - 1)?;
    assert!(one_under.walkable_cells() < at_edge.walkable_cells());
    assert!(one_under.component_count() > 1);
    assert_ne!(one_under.fingerprint(), at_edge.fingerprint());
    // Whatever survives is still a usable grid, not a partial one.
    assert_eq!(
        one_under.walkable_cells() + one_under.stats().blocked_cells,
        one_under.stats().cells
    );
    Ok(())
}

#[test]
fn the_slope_budget_binds_before_the_step_budget_on_a_ramp() -> Result<(), BoxError> {
    // A 1000 mm rise over a 1000 mm spacing is exactly 45 degrees: slope budget
    // 1024 admits it, 1023 does not, and the step budget of 1000 mm admits both.
    let mut heights = vec![0_i32; 9 * 9];
    for z in 0..9 {
        heights[z * 9 + 8] = 1000;
    }
    let lattice = NavLattice::new(3, 1000, &heights, &[])?;
    let source = NavSource::new(CollisionRepresentationKind::Heightfield, tile(3)?, 3, 17);
    let grid_at = |max_slope_q10: u32| {
        prism_world_terrain::build_nav_grid(
            &lattice,
            source,
            NavBuildLimits::new(1 << 12, 1 << 12, 1 << 22, 1 << 22, 1000, max_slope_q10),
        )
    };
    let refused = grid_at(1023)?;
    // Only the cells whose right edge is the ramp cell are refused: 8 of 64.
    assert_eq!(refused.walkable_cells(), 56);
    assert_eq!(refused.stats().blocked_cells, 8);
    assert_eq!(refused.component_count(), 1);
    let admitted = grid_at(1024)?;
    assert_eq!(admitted.walkable_cells(), admitted.stats().cells);
    assert_eq!(admitted.component_count(), 1);
    // A path over the admitted ramp is legal and crosses the rise.
    let mut runtime = NavRuntime::empty();
    runtime.rebuild(
        &lattice,
        source,
        NavBuildLimits::new(1 << 12, 1 << 12, 1 << 22, 1 << 22, 1000, 1024),
    )?;
    let path = runtime.path(&request(NavCell::new(0, 0), last_cell(3), source))?;
    let grid = runtime.grid().ok_or("grid")?;
    assert_chain_legal(grid, path.cells());
    Ok(())
}
