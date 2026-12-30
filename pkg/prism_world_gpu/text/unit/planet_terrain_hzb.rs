//! Host-only evidence for the device-chain feed the frame planner consumes.
//!
//! The feed is the planner's entire view of the previous frame's depth: a chain
//! read back from the device, the declared metric-to-word conversion, the tiles
//! that chain may be asked about, and the host prior it falls back to. These
//! cases pin the two properties the frame path depends on — that the conversion
//! rounds toward keeping geometry, and that freshness is an exact equality — at
//! the level where they are decided, without building a frame.

use super::*;
use crate::terrain_hzb::{TerrainHzbLayout, TERRAIN_HZB_DEPTH_FAR};
use prism_world_terrain::CubeFace;

/// A chain over a 2x2 level-0 grid with the given per-cell depths.
fn chain(depths: [u32; 4]) -> Option<TerrainHzbChain> {
    let layout = TerrainHzbLayout::new([2, 2]).ok()?;
    TerrainHzbChain::build(layout, &depths).ok()
}

/// Eight word per metre, the rate every case below declares.
fn scale() -> Option<TerrainHzbDepthScale> {
    TerrainHzbDepthScale::new(8.0)
}

/// A feed over `chain` rendered by frame 7 from `[0, 1, 2]`.
fn plan_feed<'a>(
    chain: &'a TerrainHzbChain,
    tiles: &'a [PlanetTerrainHzbTile],
    depth: TerrainHzbDepthScale,
) -> PlanetTerrainHzbFeed<'a> {
    PlanetTerrainHzbFeed {
        chain,
        depth,
        rendered_frame: 7,
        rendered_camera: [0.0, 1.0, 2.0],
        tiles,
        host: None,
    }
}

fn rect(tile: TileKey, x: u32, y: u32, nearest_meters: f32) -> PlanetTerrainHzbTile {
    PlanetTerrainHzbTile::new(tile, [x, y], [x, y], nearest_meters)
}

fn key(level: u8, x: u32, y: u32) -> TileKey {
    let Ok(key) = TileKey::new(CubeFace::PositiveZ, level, x, y) else {
        return TileKey::root(CubeFace::PositiveZ);
    };
    key
}

#[test]
fn depth_word_floors_toward_the_keep_side() {
    let Some(scale) = scale() else {
        return;
    };
    assert_eq!(scale.depth_word(0.0), 0);
    assert_eq!(scale.depth_word(1.0), 8);
    assert_eq!(
        scale.depth_word(1.1),
        8,
        "8.8 rounds down, so a surface at 1.1 m is never described as farther away"
    );
    assert_eq!(scale.depth_word(1.9), 15, "15.2 rounds down");
    assert_eq!(scale.depth_word(0.0625), 0, "half a word rounds to zero");
}

#[test]
fn rounding_up_would_cull_a_tile_the_floor_keeps() {
    let Some(chain) = chain([
        8,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    let Some(scale) = scale() else {
        return;
    };
    // A tile whose nearest surface is 1.1 m away, and a cell holding 8 words of
    // depth: the tile is exactly as near as the depth that was rendered.
    let floored = scale.depth_word(1.1);
    assert_eq!(floored, 8);
    assert!(
        !chain.occludes([0, 0], [0, 0], floored).occluded,
        "an equally near surface is not behind the rendered depth"
    );
    // The counterexample: rounding 8.8 up to 9 makes the same cell strict-farther
    // than the tile, and the tile is culled by a rounding direction alone.
    assert!(
        chain.occludes([0, 0], [0, 0], floored + 1).occluded,
        "one word of upward bias is enough to cull a visible tile"
    );
}

#[test]
fn depth_word_never_reaches_the_empty_cell_sentinel() {
    let Some(scale) = scale() else {
        return;
    };
    assert_eq!(scale.depth_word(1.0e30), TERRAIN_HZB_DEPTH_FAR - 1);
    assert_eq!(
        scale.depth_word(1.0e9),
        TERRAIN_HZB_DEPTH_FAR - 1,
        "a far cell still sorts nearer than 'no geometry here'"
    );
}

#[test]
fn depth_word_treats_nonpositive_and_nonfinite_depths_as_zero() {
    let Some(scale) = scale() else {
        return;
    };
    assert_eq!(scale.depth_word(-1.0), 0);
    assert_eq!(scale.depth_word(f32::NAN), 0);
    assert_eq!(scale.depth_word(f32::INFINITY), 0);
}

#[test]
fn depth_scale_refuses_rates_it_cannot_divide_by() {
    assert!(TerrainHzbDepthScale::new(0.0).is_none());
    assert!(TerrainHzbDepthScale::new(-8.0).is_none());
    assert!(TerrainHzbDepthScale::new(f32::NAN).is_none());
    assert!(TerrainHzbDepthScale::new(f32::INFINITY).is_none());
}

#[test]
fn depth_scale_reports_the_rate_it_was_built_from() {
    let Some(scale) = TerrainHzbDepthScale::new(16.0) else {
        return;
    };
    assert_eq!(scale.units_per_meter(), 16.0);
    assert_eq!(scale.depth_word(2.0), 32);
}

#[test]
fn tile_well_formedness_rejects_reversed_rectangles_and_bad_depths() {
    let good = rect(key(1, 0, 0), 1, 2, 500.0);
    assert!(good.is_well_formed());
    let reversed = PlanetTerrainHzbTile::new(key(1, 0, 0), [2, 0], [1, 0], 500.0);
    assert!(!reversed.is_well_formed(), "min must not sort after max");
    let negative = PlanetTerrainHzbTile::new(key(1, 0, 0), [0, 0], [0, 0], -1.0);
    assert!(!negative.is_well_formed());
    let not_a_number = PlanetTerrainHzbTile::new(key(1, 0, 0), [0, 0], [0, 0], f32::NAN);
    assert!(!not_a_number.is_well_formed());
}

#[test]
fn freshness_is_the_exact_next_frame_and_the_same_camera() {
    let Some(chain) = chain([1, 2, 3, 4]) else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let tiles = [rect(key(1, 0, 0), 0, 0, 10.0)];
    let feed = plan_feed(&chain, &tiles, depth);
    assert!(feed.is_fresh_for(8, [0.0, 1.0, 2.0]));
    assert!(
        !feed.is_fresh_for(7, [0.0, 1.0, 2.0]),
        "a chain cannot be its own input"
    );
    assert!(
        !feed.is_fresh_for(9, [0.0, 1.0, 2.0]),
        "a skipped frame is not evidence"
    );
    assert!(
        !feed.is_fresh_for(8, [0.0, 1.0, 2.5]),
        "a chain rendered from another viewpoint is not evidence about this one"
    );
    assert!(
        !feed.is_fresh_for(0, [0.0, 1.0, 2.0]),
        "frame zero has no previous frame"
    );
}

#[test]
fn freshness_fails_across_the_end_of_the_frame_counter() {
    let Some(chain) = chain([1, 2, 3, 4]) else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let tiles = [rect(key(1, 0, 0), 0, 0, 10.0)];
    let mut feed = plan_feed(&chain, &tiles, depth);
    feed.rendered_frame = u64::MAX;
    assert!(
        !feed.is_fresh_for(0, [0.0, 1.0, 2.0]),
        "the counter must not wrap"
    );
}

#[test]
fn tiles_are_found_by_binary_search() {
    let Some(chain) = chain([1, 2, 3, 4]) else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let tiles = [
        rect(key(1, 0, 0), 0, 0, 10.0),
        rect(key(1, 0, 1), 1, 0, 20.0),
        rect(key(1, 1, 0), 1, 1, 30.0),
    ];
    let feed = plan_feed(&chain, &tiles, depth);
    assert_eq!(feed.tile(key(1, 0, 1)).map(|found| found.min), Some([1, 0]));
    assert!(feed.tile(key(2, 0, 0)).is_none());
}

#[test]
fn the_feed_debug_names_the_frame_and_the_tile_count() {
    let Some(chain) = chain([1, 2, 3, 4]) else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let tiles = [rect(key(1, 0, 0), 0, 0, 10.0)];
    let feed = plan_feed(&chain, &tiles, depth);
    let text = format!("{feed:?}");
    assert!(text.contains("rendered_frame: 7"), "{text}");
    assert!(text.contains("tiles: 1"), "{text}");
    assert!(text.contains("host: false"), "{text}");
}

#[test]
fn stats_start_at_zero_and_are_comparable() {
    let stats = PlanetTerrainHzbStats::default();
    assert_eq!(stats.queries, 0);
    assert_eq!(stats.answered, 0);
    assert_eq!(stats.occluded, 0);
    assert_eq!(stats.degraded, 0);
    assert_eq!(stats.level, None);
    assert_eq!(stats, PlanetTerrainHzbStats::default());
}
