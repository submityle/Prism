//! End-to-end evidence for incremental terrain editing at a size where the
//! difference between "rebuild the window" and "rebuild the world" is measurable.
//!
//! The unit tests pin the transaction contract on a five-sample tile; this test runs
//! the same contract on a sixteen-tile, sixty-five-sample block, and adds the two
//! claims that only a bigger fixture can honestly make:
//!
//! 1. **Bit equality with a from-zero rebuild.** The elevations a stroke commits are
//!    copied into a *fresh* store (which quantizes every tile from scratch) and the
//!    two stores are compared sample by sample, so "incremental equals full" is an
//!    equality of payloads, not a claim about timing.
//! 2. **The incremental path does less work.** The commit writes only the samples
//!    inside the stroke's windows and re-extracts only the bricks those windows
//!    touch; the printed numbers are the measured wall clock of that commit against
//!    the measured wall clock of rebuilding all sixteen tiles from zero.
//!
//! The revert is measured too: the pre-image dump is compared bit for bit, which is
//! what "undo restores the exact previous surface" has to mean.

use std::time::Instant;

use prism_world_terrain::{
    CubeFace, HeightEditBrickLayout, HeightEditBrush, HeightEditFalloff, HeightEditLattice,
    HeightEditLimits, HeightEditOp, HeightEditShape, HeightfieldEditStore, TileKey,
    HEIGHT_EDIT_BRICK_SAMPLES,
};

/// Cube face of the fixture.
const FACE: CubeFace = CubeFace::PositiveX;
/// LOD level of the fixture: `2^6 + 1 == 65` samples per tile edge.
const LEVEL: u8 = 6;
/// Samples per tile edge.
const SPE: u32 = 65;
/// Tiles per face edge at this LOD level (`2^6 == 64`).
const SIDE: u32 = 64;
/// Tiles per block edge, i.e. how many tiles the fixture loads.
const BLOCK: u32 = 4;
/// Sample spacing in millimetres.
const SPACING_MM: u32 = 1000;
/// Quantization step of the fixture payload.
const SCALE_MM: i64 = 10;

/// The fixture lattice.
fn lattice() -> HeightEditLattice {
    HeightEditLattice::new(FACE, LEVEL, SPACING_MM, [0, 0], [-400_000, 400_000])
        .expect("fixture lattice is valid")
}

/// The base field, a deterministic function of the global sample position.
fn base_height(global_x: u32, global_z: u32) -> i64 {
    // A smooth ridge plus a deterministic ripple: every sample is distinct, so a
    // window that rebuilds the wrong sample shows up as a mismatch rather than as a
    // coincidence.
    let x = i64::from(global_x);
    let z = i64::from(global_z);
    700 * x - 400 * z + 90 * ((x * 7 + z * 13) % 11)
}

/// A store with the whole fixture block loaded, and the heights it holds.
fn loaded_store() -> (HeightfieldEditStore, Vec<(TileKey, Vec<i64>)>) {
    let mut store = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("store is valid");
    let mut dumped = Vec::new();
    for y in 0..BLOCK {
        for x in 0..BLOCK {
            let tile = TileKey::new(FACE, LEVEL, x, y).expect("tile is valid");
            let mut heights = Vec::with_capacity((SPE * SPE) as usize);
            for z in 0..SPE {
                for sx in 0..SPE {
                    heights.push(base_height(x * SIDE + sx, y * SIDE + z));
                }
            }
            store
                .insert_heights(tile, &heights)
                .expect("fixture tile loads");
            dumped.push((tile, heights));
        }
    }
    (store, dumped)
}

/// The payload of every tile, for bit comparisons.
fn dump_samples(store: &HeightfieldEditStore) -> Vec<(TileKey, Vec<i16>)> {
    store
        .tiles()
        .map(|tile| {
            (
                tile,
                store
                    .snapshot(tile)
                    .expect("loaded tile has a snapshot")
                    .samples()
                    .to_vec(),
            )
        })
        .collect()
}

/// A stroke that crosses the corner shared by four tiles.
fn corner_brush() -> HeightEditBrush {
    HeightEditBrush::new(
        HeightEditShape::Disc {
            // The corner shared by tiles (1,1), (2,1), (1,2) and (2,2).
            center_mm: [
                2 * i64::from(SIDE) * i64::from(SPACING_MM),
                2 * i64::from(SIDE) * i64::from(SPACING_MM),
            ],
            radius_mm: 2_500,
            falloff: HeightEditFalloff::Smooth,
        },
        HeightEditOp::Raise { delta_mm: 2_345 },
    )
    .expect("brush is valid")
}

#[test]
fn incremental_commit_matches_a_from_zero_rebuild_bit_for_bit() {
    let (mut store, base) = loaded_store();
    let limits = HeightEditLimits::new(1 << 12, 1 << 20, 1 << 26, 1 << 30);
    let brush = corner_brush();

    let plan = store.prepare(&brush, limits).expect("the stroke previews");
    let affected = plan.tile_count();
    let written = plan.stats().written_samples;
    let changed = plan.stats().changed_samples;
    let total_samples = store.tile_count() * (SPE * SPE) as usize;
    assert_eq!(
        affected, 4,
        "the stroke reaches the four tiles of one corner"
    );
    assert!(changed > 0);
    assert!(
        written < total_samples / 4,
        "a window rebuild writes a small fraction of the block: {written} of {total_samples}"
    );

    let commit_start = Instant::now();
    let commit = store.apply(plan).expect("commit succeeds");
    let commit_elapsed = commit_start.elapsed();

    // The "from-zero" control: a fresh store that quantizes every tile of the whole
    // block from the committed millimetres.
    let rebuild_start = Instant::now();
    let mut rebuilt = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("store is valid");
    for tile in store.tiles() {
        let heights = store.heights(tile).expect("loaded");
        rebuilt
            .insert_heights(tile, heights)
            .expect("rebuild tile loads");
    }
    let rebuild_elapsed = rebuild_start.elapsed();

    // (1) Bit equality of the payload, tile by tile.
    assert_eq!(rebuilt.tile_count(), store.tile_count());
    assert_eq!(
        dump_samples(&rebuilt),
        dump_samples(&store),
        "the incremental payload equals a from-zero rebuild"
    );
    for tile in store.tiles() {
        assert_eq!(
            rebuilt.heights(tile).expect("loaded"),
            store.heights(tile).expect("loaded")
        );
    }

    // (2) The incremental commit did strictly less work than the block rebuild.
    assert!(
        commit.stats().written_samples < total_samples,
        "the commit staged {} of {total_samples} samples",
        commit.stats().written_samples
    );

    // (3) Determinism: the same stroke on the same base reaches the same state.
    let (mut twin, _) = loaded_store();
    let twin_plan = twin.prepare(&brush, limits).expect("previews");
    twin.apply(twin_plan).expect("commit succeeds");
    assert_eq!(twin.state_fingerprint(), store.state_fingerprint());
    assert_eq!(dump_samples(&twin), dump_samples(&store));

    // (4) The undo record restores the base bit for bit, including the scale.
    let revert = store.revert(&commit).expect("revert succeeds");
    assert_eq!(revert.restored_samples(), changed);
    for (tile, heights) in &base {
        assert_eq!(store.heights(*tile).expect("loaded"), heights.as_slice());
    }
    assert_eq!(
        dump_samples(&store),
        {
            let mut fresh = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("store is valid");
            for (tile, heights) in &base {
                fresh.insert_heights(*tile, heights).expect("tile loads");
            }
            dump_samples(&fresh)
        },
        "the reverted payload equals the original payload"
    );

    println!(
        "heightfield edit: tiles={affected} written={written} changed={changed} \
         total_block_samples={total_samples} commit={commit_elapsed:?} \
         from_zero_rebuild={rebuild_elapsed:?}"
    );
}

#[test]
fn brick_closure_scales_with_the_stroke_not_the_tile() {
    let (mut store, _) = loaded_store();
    let limits = HeightEditLimits::new(1 << 12, 1 << 20, 1 << 26, 1 << 30);
    let layout =
        HeightEditBrickLayout::new(SPE, HEIGHT_EDIT_BRICK_SAMPLES).expect("layout is valid");
    let per_tile = layout.brick_count().expect("counts");
    assert_eq!(per_tile, 81, "65 samples over 8-sample bricks is 9x9");

    let brush = corner_brush();
    let plan = store.prepare(&brush, limits).expect("previews");
    let bricks = plan.invalidation().bricks().len();
    let tile_bricks = plan.tile_count() * per_tile;
    assert!(
        bricks < tile_bricks,
        "the closure re-extracts {bricks} of {tile_bricks} bricks on the affected tiles"
    );
    assert!(bricks >= plan.tile_count(), "each affected tile is charged");

    let commit = store.apply(plan).expect("commit succeeds");
    println!(
        "heightfield edit bricks: affected_tiles={} rebuild_bricks={bricks} \
         bricks_on_affected_tiles={tile_bricks}",
        commit.invalidation().tiles().len()
    );
}
