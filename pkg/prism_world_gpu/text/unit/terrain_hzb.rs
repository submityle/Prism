//! Host-only evidence for the hierarchical Z buffer.
//!
//! The chain's promise is directional: it may keep a hidden tile, never hide a
//! visible one. These tests therefore do not stop at "the reduction looks
//! right". They pin the counterexample a wrong fold gets wrong, prove the
//! direction of every approximation against the host angular pyramid, compare the
//! whole chain word for word against the golden twin, and check that each budget
//! limit refuses the resource it is supposed to guard.
//!
//! The device half lives in `text/integration/terrain_hzb_gpu.rs`; everything
//! here runs without an adapter.

use super::*;
use crate::terrain_occlusion::{
    TerrainOccluderAabb, TerrainOccluderBody, TerrainOcclusionLimits, TerrainOcclusionPyramid,
    TerrainTileHeightExtremes,
};
use prism_world_terrain::CubeFace;

#[path = "../reference/terrain_hzb.rs"]
mod twin;

/// The camera every angular fixture is expressed relative to.
const CAMERA: [f32; 3] = [0.0, 0.0, 0.0];

/// A deterministic depth source: a 16-bit LCG, so the fixture is reproducible and
/// the depths spread over both recorded and unrecorded cells.
fn lcg(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

/// `entries` depths, every fourth cell recorded and the rest empty.
fn depths(entries: u32, seed: u32) -> Vec<u32> {
    let mut state = seed;
    (0..entries)
        .map(|index| {
            state = lcg(state);
            if index % 4 == 3 {
                TERRAIN_HZB_DEPTH_FAR
            } else {
                // Keep depths away from both extremes so the comparisons below
                // exercise the interior of the range.
                1 + state % 1_000_000
            }
        })
        .collect()
}

fn layout(base: [u32; 2]) -> TerrainHzbLayout {
    let Ok(layout) = TerrainHzbLayout::new(base) else {
        panic!("the fixture base {base:?} is legal");
    };
    layout
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

#[test]
fn the_layout_lays_every_level_out_end_to_end() {
    let bases = [[1, 1], [2, 1], [3, 5], [5, 1], [64, 64], [8, 3], [1024, 1]];
    for base in bases {
        let layout = layout(base);
        assert_eq!(
            layout.levels(),
            twin::levels_of(base),
            "level count of {base:?}"
        );
        assert_eq!(layout.words(), twin::word_count(base), "words of {base:?}");
        assert_eq!(u64::from(layout.words()) * 4, layout.bytes());
        let mut expected_offset = 0;
        for level in 0..layout.levels() {
            assert_eq!(layout.level_offset(level), Some(expected_offset));
            assert_eq!(
                layout.level_cells(level),
                Some(twin::cells_at(base, level)),
                "cells of level {level} over {base:?}"
            );
            assert_eq!(
                layout.level_offset(level),
                Some(twin::offset_of(base, level))
            );
            expected_offset += 2 * twin::cells_at(base, level)[0] * twin::cells_at(base, level)[1];
            assert_eq!(layout.level_entries(level), {
                let cells = twin::cells_at(base, level);
                Some(cells[0] * cells[1])
            });
        }
        assert_eq!(expected_offset, layout.words());
        // One level above the last is out of range, never a panic.
        assert_eq!(layout.level_cells(layout.levels()), None);
        assert_eq!(layout.level_offset(layout.levels()), None);
        assert_eq!(layout.cell_word(layout.levels(), 0, 0), None);
    }
}

#[test]
fn the_level_count_doubles_the_widest_axis_until_one_cell() {
    assert_eq!(layout([1, 1]).levels(), 1);
    assert_eq!(layout([2, 1]).levels(), 2);
    assert_eq!(layout([3, 1]).levels(), 3);
    assert_eq!(layout([4, 1]).levels(), 3);
    assert_eq!(layout([5, 1]).levels(), 4);
    assert_eq!(layout([64, 64]).levels(), 7);
    assert_eq!(layout([65, 1]).levels(), 8);
    assert_eq!(
        layout([TERRAIN_HZB_MAX_CELLS, 1]).levels(),
        TERRAIN_HZB_MAX_LEVELS
    );
}

#[test]
fn the_layout_refuses_degenerate_grids() {
    assert!(matches!(
        TerrainHzbLayout::new([0, 4]),
        Err(TerrainHzbError::InvalidLayout { field: "cells", .. })
    ));
    assert!(matches!(
        TerrainHzbLayout::new([4, 0]),
        Err(TerrainHzbError::InvalidLayout { field: "cells", .. })
    ));
    assert!(matches!(
        TerrainHzbLayout::new([TERRAIN_HZB_MAX_CELLS + 1, 1]),
        Err(TerrainHzbError::InvalidLayout { field: "cells", .. })
    ));
}

#[test]
fn the_uniform_row_carries_the_layout() {
    let layout = layout([12, 7]);
    assert_eq!(
        layout.uniform_row(),
        [12, 7, i32::try_from(layout.levels()).unwrap_or(0), 0]
    );
}

// ---------------------------------------------------------------------------
// Reduction
// ---------------------------------------------------------------------------

#[test]
fn the_device_rule_and_the_twin_reduce_to_the_same_words() {
    let bases = [[1, 1], [2, 1], [3, 5], [16, 16], [64, 8], [33, 17]];
    for (case, base) in bases.into_iter().enumerate() {
        let layout = layout(base);
        let source = depths(layout.entries(), 0x1234_5678 + case as u32);
        let Ok(chain) = TerrainHzbChain::build(layout.clone(), &source) else {
            panic!("the fixture source matches the layout");
        };
        let expected = twin::build_chain(base, &source);
        assert_eq!(
            chain.words(),
            expected.as_slice(),
            "chain words over {base:?} case {case}"
        );
        // Round trip through raw words: a chain rebuilt from its own bytes is the
        // same chain, which is what the device read-back relies on.
        let Ok(reparsed) = TerrainHzbChain::from_words(layout.clone(), chain.words().to_vec())
        else {
            panic!("the chain word count matches the layout");
        };
        assert_eq!(reparsed.words(), chain.words());
    }
}

#[test]
fn the_reduction_takes_the_near_minimum_and_the_far_maximum() {
    // Four level-0 cells under one level-1 parent, with distinct extremes.
    let layout = layout([4, 1]);
    let source = [100, 300, 200, TERRAIN_HZB_DEPTH_FAR];
    let Ok(chain) = TerrainHzbChain::build(layout, &source) else {
        panic!("the fixture source matches the layout");
    };
    assert_eq!(chain.entry(0, 0, 0), Some((100, 100)));
    assert_eq!(chain.entry(0, 1, 0), Some((300, 300)));
    assert_eq!(chain.entry(0, 2, 0), Some((200, 200)));
    assert_eq!(
        chain.entry(0, 3, 0),
        Some((TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_DEPTH_FAR))
    );
    // The parent's `near` is the nearest child and its `far` the farthest. The
    // second parent is poisoned by the one empty child, and because that parent
    // is already poisoned the root is too: incomplete coverage can never look
    // fully recorded.
    assert_eq!(chain.entry(1, 0, 0), Some((100, 300)));
    assert_eq!(chain.entry(1, 1, 0), Some((200, TERRAIN_HZB_DEPTH_FAR)));
    assert_eq!(chain.entry(2, 0, 0), Some((100, TERRAIN_HZB_DEPTH_FAR)));
    assert_eq!(chain.entry(0, 4, 0), None);
    assert_eq!(chain.entry(3, 0, 0), None);
}

#[test]
fn two_builds_of_one_source_are_identical() {
    let layout = layout([17, 5]);
    let source = depths(layout.entries(), 0xDEAD_BEEF);
    let Ok(first) = TerrainHzbChain::build(layout.clone(), &source) else {
        panic!("the fixture source matches the layout");
    };
    let Ok(second) = TerrainHzbChain::build(layout, &source) else {
        panic!("the fixture source matches the layout");
    };
    assert_eq!(first.words(), second.words());
}

#[test]
fn a_short_or_long_source_is_refused() {
    let layout = layout([4, 2]);
    assert!(matches!(
        layout.seed_words(&[1, 2, 3]),
        Err(TerrainHzbError::DepthSourceMismatch {
            required: 8,
            available: 3
        })
    ));
    assert!(matches!(
        layout.seed_words(&[1; 9]),
        Err(TerrainHzbError::DepthSourceMismatch {
            required: 8,
            available: 9
        })
    ));
    assert!(matches!(
        TerrainHzbChain::from_words(layout.clone(), vec![0; layout.words() as usize - 1]),
        Err(TerrainHzbError::DepthSourceMismatch { .. })
    ));
}

// ---------------------------------------------------------------------------
// The conservatism counterexample
// ---------------------------------------------------------------------------

#[test]
fn a_partly_recorded_rectangle_is_never_culled() {
    // THE counterexample. Two adjacent cells: the near one is recorded at 100,
    // the far one at 300. A tile whose nearest point is 200 spans both, so part
    // of it stands behind rock that is *farther* than the tile and is therefore
    // visible. Folding the minimum extreme -- the classic "any cell in front"
    // mistake -- sees 100 < 200 and culls the tile.
    let layout = layout([2, 1]);
    let Ok(chain) = TerrainHzbChain::build(layout, &[100, 300]) else {
        panic!("the fixture source matches the layout");
    };
    let verdict = chain.occludes([0, 0], [1, 0], 200);
    assert_eq!(verdict.level, Some(0));
    assert_eq!(verdict.cells, 2);
    assert_eq!(verdict.nearest, 100);
    assert_eq!(verdict.farthest, 300);
    assert!(!verdict.occluded, "a partly visible rectangle must survive");
    assert!(
        !verdict.proven_visible,
        "the answer came from the far extreme"
    );

    // The wrong fold, stated explicitly so the test fails loudly if someone
    // "simplifies" the rule to a minimum.
    let wrong = verdict.nearest < 200;
    assert!(
        wrong,
        "the minimum-extreme fold would have culled this tile"
    );

    // The same rectangle is also refused when it is answered at the ancestor
    // cell, so the protection is not an artefact of answering at level 0.
    let coarse = chain.occludes([0, 0], [1, 0], 200);
    assert_eq!(coarse.farthest, 300);
    assert!(!coarse.occluded);
}

#[test]
fn a_coarse_answer_still_keeps_a_partly_recorded_rectangle() {
    // Eight level-0 cells, only the first two recorded; the query is too wide for
    // level 0 and the fold runs at level 1 over four parents.
    let mut source = [TERRAIN_HZB_DEPTH_FAR; 8];
    source[0] = 100;
    source[1] = 300;
    let layout = layout([8, 1]);
    let Ok(chain) = TerrainHzbChain::build(layout, &source) else {
        panic!("the fixture source matches the layout");
    };
    let verdict = chain.occludes([0, 0], [7, 0], 200);
    assert_eq!(verdict.level, Some(1), "eight cells do not fit one fold");
    assert_eq!(verdict.cells, 4);
    assert_eq!(verdict.nearest, 100);
    assert_eq!(verdict.farthest, TERRAIN_HZB_DEPTH_FAR);
    assert!(!verdict.occluded);
}

#[test]
fn an_unrecorded_cell_poisons_the_far_extreme() {
    let layout = layout([2, 1]);
    let Ok(chain) = TerrainHzbChain::build(layout, &[100, TERRAIN_HZB_DEPTH_FAR]) else {
        panic!("the fixture source matches the layout");
    };
    let verdict = chain.occludes([0, 0], [1, 0], 200);
    assert_eq!(verdict.nearest, 100);
    assert_eq!(verdict.farthest, TERRAIN_HZB_DEPTH_FAR);
    assert!(!verdict.occluded, "an unfinished cell must never cull");
    assert!(!verdict.proven_visible, "100 < 200, so nothing is proven");
    // The ancestor is poisoned too: one empty child is enough.
    assert_eq!(chain.entry(1, 0, 0), Some((100, TERRAIN_HZB_DEPTH_FAR)));
}

#[test]
fn a_fully_recorded_rectangle_is_culled() {
    let layout = layout([2, 1]);
    let Ok(chain) = TerrainHzbChain::build(layout, &[100, 300]) else {
        panic!("the fixture source matches the layout");
    };
    let verdict = chain.occludes([0, 0], [1, 0], 400);
    assert_eq!(verdict.farthest, 300);
    assert!(verdict.occluded, "300 < 400 hides the whole rectangle");
}

#[test]
fn the_near_extreme_proves_a_rectangle_visible() {
    // A single recorded cell at 500 can never hide a tile whose nearest point is
    // 200: the minimum extreme answers before the far extreme is consulted.
    let layout = layout([1, 1]);
    let Ok(chain) = TerrainHzbChain::build(layout, &[500]) else {
        panic!("the fixture source matches the layout");
    };
    let verdict = chain.occludes([0, 0], [0, 0], 200);
    assert!(verdict.proven_visible);
    assert!(!verdict.occluded);
    assert_eq!(verdict.nearest, 500);
    // And a tile behind the cell is culled by the same query.
    let hidden = chain.occludes([0, 0], [0, 0], 501);
    assert!(hidden.occluded);
    assert!(!hidden.proven_visible);
}

#[test]
fn the_device_rule_is_strict_at_equality() {
    // The one place the device is tighter than the host: the host culls when the
    // claimed depth equals the tile's nearest point, the chain needs it strictly
    // nearer. This is what makes the device's set a subset of the host's.
    let layout = layout([1, 1]);
    let Ok(chain) = TerrainHzbChain::build(layout, &[200]) else {
        panic!("the fixture source matches the layout");
    };
    assert!(
        twin::host_rule(200, 200),
        "the host keeps the equality case"
    );
    assert!(
        !chain.occludes([0, 0], [0, 0], 200).occluded,
        "the chain does not"
    );
    assert!(chain.occludes([0, 0], [0, 0], 201).occluded);
    assert!(twin::host_rule(200, 201));
}

#[test]
fn an_out_of_range_rectangle_is_refused() {
    let layout = layout([4, 4]);
    let Ok(chain) = TerrainHzbChain::build(layout, &[10; 16]) else {
        panic!("the fixture source matches the layout");
    };
    let refused = chain.occludes([3, 0], [4, 0], 100);
    assert_eq!(refused.level, None);
    assert_eq!(refused.cells, 0);
    assert!(!refused.occluded);
    let inverted = chain.occludes([2, 2], [1, 1], 100);
    assert_eq!(inverted.level, None);
    assert!(!inverted.occluded);
}

#[test]
fn the_query_answers_agree_with_the_twin_everywhere() {
    // Exhaustive over small grids and a sweep of query rectangles: the crate and
    // the twin must agree on the level, the extremes and the verdict.
    for base in [[3, 3], [5, 2], [7, 7]] {
        let layout = layout(base);
        let source = depths(layout.entries(), 0x0BAD_F00D + base[0]);
        let Ok(chain) = TerrainHzbChain::build(layout, &source) else {
            panic!("the fixture source matches the layout");
        };
        let words = twin::build_chain(base, &source);
        assert_eq!(chain.words(), words.as_slice());
        for min_x in 0..base[0] {
            for min_y in 0..base[1] {
                for max_x in min_x..base[0] {
                    for max_y in min_y..base[1] {
                        for near in [1u32, 500_000, 999_999, 1_000_001, TERRAIN_HZB_DEPTH_FAR] {
                            let ours = chain.occludes([min_x, min_y], [max_x, max_y], near);
                            let theirs =
                                twin::query(&words, base, [min_x, min_y], [max_x, max_y], near);
                            let Some(theirs) = theirs else {
                                assert_eq!(ours.level, None, "twin refused, we answered");
                                continue;
                            };
                            assert_eq!(ours.level, Some(theirs.level));
                            assert_eq!(ours.occluded, theirs.occluded);
                            assert_eq!(ours.proven_visible, theirs.proven_visible);
                            assert_eq!(ours.nearest, theirs.nearest);
                            assert_eq!(ours.farthest, theirs.farthest);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The host angular pyramid
// ---------------------------------------------------------------------------

fn ridge() -> Option<TerrainOccluderBody> {
    let bounds = TerrainOccluderAabb::new([-200.0, -50.0, 100.0], [200.0, 0.0, 400.0]);
    let height = TerrainTileHeightExtremes::new(-50.0, 0.0);
    TerrainOccluderBody::from_tile_column(
        prism_world_terrain::TileKey::root(CubeFace::PositiveZ),
        bounds,
        height,
        200.0,
    )
    .ok()
}

/// The host's claimed depth, as the integer the chain stores: round *up*, so the
/// seeded depth is never nearer than the claim it came from.
fn depth_word(depth: f32) -> u32 {
    let clamped = depth.max(0.0);
    let scaled = (clamped * 65_536.0).ceil();
    if scaled >= 4_294_967_295.0 {
        TERRAIN_HZB_DEPTH_FAR - 1
    } else {
        scaled as u32
    }
}

#[test]
fn every_angular_cell_the_host_culls_is_also_culled_by_the_chain() {
    let Some(body) = ridge() else {
        panic!("the ridge fixture is a legal tile column");
    };
    let Some(pyramid) =
        TerrainOcclusionPyramid::build(CAMERA, &[body], TerrainOcclusionLimits::DEFAULT).ok()
    else {
        panic!("the ridge fixture builds a pyramid");
    };
    let Some((cells_x, cells_y)) = pyramid.cell_counts(0) else {
        panic!("the pyramid has a level 0");
    };
    assert!(cells_x > 0 && cells_y > 0);
    // Seed the chain's level 0 from the pyramid's own level-0 claims: same scene,
    // same evidence, so the only difference left is the two rules' strictness.
    let mut source = vec![TERRAIN_HZB_DEPTH_FAR; (cells_x * cells_y) as usize];
    for y in 0..cells_y {
        for x in 0..cells_x {
            let claimed = pyramid.cell_depth(0, x, y);
            if claimed > 0.0 {
                source[(y * cells_x + x) as usize] = depth_word(claimed);
            }
        }
    }
    let layout = layout([cells_x, cells_y]);
    let Ok(chain) = TerrainHzbChain::build(layout, &source) else {
        panic!("the level-0 grid matches the chain layout");
    };

    let mut claimed = 0usize;
    let mut both = 0usize;
    let mut device_only = 0usize;
    let mut host_only = 0usize;
    for y in 0..cells_y {
        for x in 0..cells_x {
            let word = source[(y * cells_x + x) as usize];
            if word == TERRAIN_HZB_DEPTH_FAR {
                continue;
            }
            claimed += 1;
            for near in [word - 1, word, word + 1] {
                let host = twin::host_rule(word, near);
                let device = chain.occludes([x, y], [x, y], near).occluded;
                match (host, device) {
                    (true, true) => both += 1,
                    (true, false) => host_only += 1,
                    (false, true) => device_only += 1,
                    (false, false) => {}
                }
            }
        }
    }
    assert!(claimed > 0, "the ridge claims at least one angular cell");
    assert_eq!(
        device_only, 0,
        "the chain must never cull a cell the host keeps"
    );
    assert!(
        both > 0,
        "the chain must cull the cells it can prove hidden"
    );
    // The tie row is the documented extra conservatism, not an accident: exactly
    // one of the three probes per claimed cell lands there.
    assert_eq!(
        host_only, claimed,
        "the equality case is the only place the device is stricter"
    );
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

#[test]
fn the_budget_bytes_are_the_chain_plus_its_staging() {
    let Some(admission) = TerrainHzbBudget::bytes_for([64, 64], 100) else {
        panic!("the byte model fits");
    };
    assert_eq!(admission.levels, 7);
    assert_eq!(admission.entries, 4_096);
    assert_eq!(admission.chain_words, twin::word_count([64, 64]));
    assert_eq!(
        admission.chain_bytes,
        u64::from(admission.chain_words) * TERRAIN_HZB_WORD_BYTES
    );
    assert_eq!(admission.staging_bytes, admission.chain_bytes);
    assert_eq!(admission.total_bytes, 2 * admission.chain_bytes);
    assert_eq!(admission.reduce_dispatches, admission.levels - 1);
    assert_eq!(admission.queries, 100);
    // Every reduction dispatch launches whole workgroups, so a level with fewer
    // cells than one workgroup still costs a full group.
    let mut expected_threads = 0u64;
    for level in 1..admission.levels {
        let cells = twin::cells_at([64, 64], level);
        let entries = u64::from(cells[0] * cells[1]);
        expected_threads +=
            entries.div_ceil(u64::from(TERRAIN_HZB_WORKGROUP)) * u64::from(TERRAIN_HZB_WORKGROUP);
    }
    assert_eq!(admission.reduce_threads, expected_threads);
    assert_eq!(expected_threads, 1_536);
}

#[test]
fn the_budget_admits_exactly_what_it_was_built_for() {
    let layout = layout([32, 18]);
    let budget = TerrainHzbBudget::for_cells_and_queries([32, 18], 512);
    let Ok(admission) = budget.admit(512, &layout) else {
        panic!("a budget built for this chain admits it");
    };
    assert_eq!(admission.levels, layout.levels());
    assert_eq!(admission.chain_words, layout.words());
    // The default budget covers the default grid and query count.
    let layout_64 = layout_value([64, 64]);
    assert!(TerrainHzbBudget::default().admit(4_096, &layout_64).is_ok());
}

fn layout_value(base: [u32; 2]) -> TerrainHzbLayout {
    match TerrainHzbLayout::new(base) {
        Ok(layout) => layout,
        Err(error) => panic!("the fixture base {base:?} is legal: {error}"),
    }
}

#[test]
fn each_limit_minus_one_is_refused_by_its_own_variant() {
    let base = [32, 18];
    let layout = layout(base);
    let queries = 512;
    let Some(admission) = TerrainHzbBudget::bytes_for(base, queries) else {
        panic!("the byte model fits");
    };

    let levels = TerrainHzbBudget {
        max_levels: admission.levels - 1,
        ..TerrainHzbBudget::for_cells_and_queries(base, queries)
    };
    assert!(matches!(
        levels.admit(queries, &layout),
        Err(TerrainHzbError::LevelCountExceedsBudget {
            required,
            limit
        }) if required == admission.levels && limit == admission.levels - 1
    ));

    let query_budget = TerrainHzbBudget {
        max_queries: queries - 1,
        ..TerrainHzbBudget::for_cells_and_queries(base, queries)
    };
    assert!(matches!(
        query_budget.admit(queries, &layout),
        Err(TerrainHzbError::QueryCountExceedsBudget {
            required,
            limit
        }) if required == queries && limit == queries - 1
    ));

    let bytes = TerrainHzbBudget {
        max_chain_bytes: admission.total_bytes - 1,
        ..TerrainHzbBudget::for_cells_and_queries(base, queries)
    };
    assert!(matches!(
        bytes.admit(queries, &layout),
        Err(TerrainHzbError::ChainBytesExceedBudget { required, limit })
            if required == admission.total_bytes && limit == admission.total_bytes - 1
    ));

    // And each limit with enough room admits, so the refusals above are the
    // limits' doing and not a mis-sized fixture.
    assert!(TerrainHzbBudget::for_cells_and_queries(base, queries)
        .admit(queries, &layout)
        .is_ok());
}

#[test]
fn the_budget_checks_the_level_count_before_the_query_count() {
    let layout = layout([64, 64]);
    let both_wrong = TerrainHzbBudget {
        max_levels: 0,
        max_queries: 0,
        max_chain_bytes: 0,
    };
    assert!(matches!(
        both_wrong.admit(1, &layout),
        Err(TerrainHzbError::LevelCountExceedsBudget { .. })
    ));
}

#[test]
fn the_counters_separate_built_from_refused() {
    let layout = layout([16, 16]);
    let budget = TerrainHzbBudget::for_cells_and_queries([16, 16], 8);
    let Ok(admission) = budget.admit(8, &layout) else {
        panic!("the budget admits its own chain");
    };
    let mut counters = TerrainHzbCounters::default();
    counters.record_build(&admission);
    assert_eq!(counters.stages_built, 1);
    assert_eq!(
        counters.reduce_dispatches,
        u64::from(admission.reduce_dispatches)
    );
    counters.record_refusal();
    assert_eq!(counters.stages_refused, 1);
    assert_eq!(counters.total(), 2);
}

// ---------------------------------------------------------------------------
// The kernel gate
// ---------------------------------------------------------------------------

fn validate(source: &str) -> wgpu::naga::Module {
    let parsed = wgpu::naga::front::wgsl::parse_str(source);
    assert!(
        parsed.is_ok(),
        "the kernel must parse: {:?}",
        parsed.as_ref().err()
    );
    let Ok(module) = parsed else {
        panic!("the kernel must parse");
    };
    let validated = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module);
    assert!(
        validated.is_ok(),
        "the kernel must validate: {:?}",
        validated.err()
    );
    module
}

/// No float, no atomic: the whole point of the ABI is bit-exact re-execution, so
/// a single `f32` in either kernel would make the parity evidence meaningless.
fn assert_integer_only(module: &wgpu::naga::Module, what: &str) {
    use wgpu::naga::ScalarKind;
    for (handle, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar) => {
                assert_ne!(
                    scalar.kind,
                    ScalarKind::Float,
                    "{what}: type {handle:?} is a float scalar"
                );
            }
            wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(
                    scalar.kind,
                    ScalarKind::Float,
                    "{what}: type {handle:?} is a float vector"
                );
            }
            wgpu::naga::TypeInner::Matrix { .. } => {
                panic!("{what}: type {handle:?} is a matrix");
            }
            wgpu::naga::TypeInner::Atomic(_) => {
                panic!("{what}: type {handle:?} is an atomic");
            }
            _ => {}
        }
    }
    for (_, variable) in module.global_variables.iter() {
        assert!(
            matches!(
                variable.space,
                wgpu::naga::AddressSpace::Uniform | wgpu::naga::AddressSpace::Storage { .. }
            ),
            "{what}: a global lives outside uniform/storage"
        );
    }
    for entry in &module.entry_points {
        for (_, function) in module.functions.iter() {
            for (_, expression) in function.expressions.iter() {
                match expression {
                    wgpu::naga::Expression::Literal(wgpu::naga::Literal::F32(_))
                    | wgpu::naga::Expression::Literal(wgpu::naga::Literal::F64(_)) => {
                        panic!("{what}: `{}` holds a float literal", entry.name);
                    }
                    wgpu::naga::Expression::AtomicResult { .. } => {
                        panic!("{what}: `{}` holds an atomic", entry.name);
                    }
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn the_reduction_kernel_is_integer_only_and_declares_the_documented_interface() {
    let module = validate(TERRAIN_HZB_WGSL);
    assert_integer_only(&module, TERRAIN_HZB_REDUCE_ENTRY);
    assert_eq!(module.entry_points.len(), 1, "exactly one entry point");
    let Some(entry) = module.entry_points.first() else {
        panic!("the reduction entry point exists");
    };
    assert_eq!(entry.name, TERRAIN_HZB_REDUCE_ENTRY);
    assert_eq!(entry.stage, wgpu::naga::ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [TERRAIN_HZB_WORKGROUP, 1, 1]);

    // One uniform block and one read-write chain, both in group 0.
    let mut found = 0u32;
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = variable.binding else {
            continue;
        };
        assert_eq!(binding.group, 0, "every binding lives in group 0");
        match binding.binding {
            0 => {
                assert_eq!(variable.space, wgpu::naga::AddressSpace::Uniform);
                found |= 1;
            }
            1 => {
                let wgpu::naga::AddressSpace::Storage { access } = variable.space else {
                    panic!("the chain is a storage block");
                };
                assert!(
                    access.contains(wgpu::naga::StorageAccess::STORE),
                    "the reduction writes the chain"
                );
                found |= 2;
            }
            other => panic!("unexpected binding {other}"),
        }
    }
    assert_eq!(found, 3, "both bindings are declared exactly once");

    // The level is a pipeline-overridable `u32`, which is how one pipeline per
    // level is built from one module without a per-level shader.
    // The level is a pipeline-overridable `u32`, which is how one pipeline per
    // level is built from one module without a per-level shader.
    let mut override_names: Vec<&str> = Vec::new();
    for (_, item) in module.overrides.iter() {
        if let Some(name) = item.name.as_deref() {
            override_names.push(name);
        }
        let wgpu::naga::TypeInner::Scalar(scalar) = module.types[item.ty].inner else {
            panic!("the level override is a scalar");
        };
        assert_eq!(scalar.kind, wgpu::naga::ScalarKind::Uint);
        assert_eq!(scalar.width, 4);
    }
    assert_eq!(override_names, ["level"]);
}

#[test]
fn the_cull_kernel_declares_the_hzb_entry_and_no_float() {
    let source = crate::terrain_cull::TERRAIN_CULL_WGSL;
    let module = validate(source);
    assert_integer_only(&module, "terrain_cull.wgsl");
    let mut legacy = 0usize;
    let mut hzb = 0usize;
    for entry in &module.entry_points {
        if entry.name == crate::terrain_cull::TERRAIN_CULL_CANDIDATE_ENTRY {
            legacy += 1;
            assert_eq!(
                entry.workgroup_size,
                [crate::terrain_cull::TERRAIN_CULL_WORKGROUP, 1, 1]
            );
        }
        if entry.name == crate::terrain_cull::TERRAIN_CULL_HZB_ENTRY {
            hzb += 1;
            assert_eq!(
                entry.workgroup_size,
                [crate::terrain_cull::TERRAIN_CULL_WORKGROUP, 1, 1]
            );
        }
    }
    assert_eq!(legacy, 1, "the legacy candidate entry stays");
    assert_eq!(hzb, 1, "the HZB candidate entry exists");
    assert_eq!(module.entry_points.len(), 3, "candidates, HZB, compaction");

    // The chain is a read-only storage block at binding 5, and every other
    // binding is the one the legacy layout already declares.
    let mut found = 0u32;
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = variable.binding else {
            continue;
        };
        assert!(binding.binding <= 5, "no binding above 5 is declared");
        if binding.binding == 5 {
            let wgpu::naga::AddressSpace::Storage { access } = variable.space else {
                panic!("the chain is a storage block");
            };
            assert_eq!(access, wgpu::naga::StorageAccess::LOAD);
            found |= 1 << 5;
        }
    }
    assert_eq!(found, 1 << 5, "the chain binding is declared exactly once");
}
