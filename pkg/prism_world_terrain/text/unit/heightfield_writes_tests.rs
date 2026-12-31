//! Executable evidence for the direct write entry of
//! [`HeightfieldEditStore`](crate::HeightfieldEditStore), the path a simulation
//! write-back uses when it already knows the post-image of every sample.
//!
//! The brush contract is pinned by `heightfield_edit_tests.rs`; this file pins what
//! is specific to a *batch*: the batch must be strictly ordered so the merge inside
//! a window is one forward cursor, an unnamed sample inside the window keeps its
//! pre-image, a write outside the height range is clamped and *reported*, a border
//! sample written for both owners republishes both tiles, and every refusal (empty
//! batch, disorder, index off the edge, four budget dimensions, missing tile,
//! non-revertible plan, stale plan) leaves the store untouched.
//!
//! The fixture is the same integer field as the brush suite: spacing one thousand
//! millimetres, quantization step ten, base elevation `100 * (gx + 2 * gz)`, so
//! every expected number below can be redone by hand.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    CubeFace, HeightEditError, HeightEditLattice, HeightEditLimits, HeightEditSampleWrite,
    HeightfieldEditStore, TileEdge, TileKey,
};

/// The cube face every fixture lives on.
const FACE: CubeFace = CubeFace::PositiveX;
/// LOD level of the fixture lattice: `2^2 + 1 == 5` samples per tile edge.
const LEVEL: u8 = 2;
/// Sample spacing in millimetres.
const SPACING_MM: u32 = 1000;
/// Quantization step of the fixture payload.
const SCALE_MM: i64 = 10;
/// Samples per tile edge implied by `LEVEL` (`2^2 + 1 == 5`).
const SPE: u32 = 5;
/// Cells, and therefore tiles, per face edge implied by `LEVEL` (`2^2 == 4`).
const SIDE: u32 = 4;

/// The fixture lattice: one face, one level, origin at the face corner.
fn lattice() -> HeightEditLattice {
    HeightEditLattice::new(FACE, LEVEL, SPACING_MM, [0, 0], [-10_000, 10_000])
        .expect("fixture lattice is valid")
}

/// An empty store on the fixture lattice.
fn store() -> HeightfieldEditStore {
    HeightfieldEditStore::new(lattice(), SCALE_MM).expect("fixture store is valid")
}

/// A tile of the fixture face at the fixture level.
fn tile(x: u32, y: u32) -> TileKey {
    TileKey::new(FACE, LEVEL, x, y).expect("fixture tile is valid")
}

/// The base field: `100 * (global_x + 2 * global_z)` millimetres.
fn base_height(global_x: u32, global_z: u32) -> i64 {
    100 * (i64::from(global_x) + 2 * i64::from(global_z))
}

/// The base field in one tile's local indices.
fn tile_base(tile_x: u32, tile_y: u32) -> Vec<i64> {
    let mut heights = Vec::with_capacity((SPE * SPE) as usize);
    for z in 0..SPE {
        for x in 0..SPE {
            heights.push(base_height(tile_x * SIDE + x, tile_y * SIDE + z));
        }
    }
    heights
}

/// Loads the four tiles of a 2x2 block, so global indices up to `8` are resident.
fn loaded_store() -> HeightfieldEditStore {
    let mut store = store();
    for y in 0..2u32 {
        for x in 0..2u32 {
            store
                .insert_heights(tile(x, y), &tile_base(x, y))
                .expect("fixture tile loads");
        }
    }
    store
}

/// Limits that admit the fixture batches, so a test can lower exactly one dimension.
fn roomy() -> HeightEditLimits {
    HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
}

/// One write into a tile, index in `[x, z]` order.
fn write(tile_x: u32, tile_y: u32, index: [u32; 2], height_mm: i64) -> HeightEditSampleWrite {
    HeightEditSampleWrite::new(tile(tile_x, tile_y), index, height_mm)
}

/// Reads one global lattice sample out of the loaded 2x2 block.
fn height_at(store: &HeightfieldEditStore, global_x: u32, global_z: u32) -> i64 {
    store
        .height_mm(
            tile(global_x / SIDE, global_z / SIDE),
            [global_x % SIDE, global_z % SIDE],
        )
        .expect("sample is resident")
}

/// An empty batch is a caller bug, not a no-op: it would silently claim a commit.
#[test]
fn prepare_sample_writes_refuses_an_empty_batch() {
    let store = loaded_store();
    let error = store
        .prepare_sample_writes(&[], roomy())
        .expect_err("empty batch must be refused");
    assert_eq!(error, HeightEditError::EmptyWriteSet);
}

/// The merge inside a window is a single forward cursor, so disorder must be
/// refused rather than sorted behind the caller's back.
#[test]
fn prepare_sample_writes_requires_strict_order() {
    let store = loaded_store();
    let batch = vec![write(0, 0, [2, 0], 1), write(0, 0, [1, 0], 2)];
    let error = store
        .prepare_sample_writes(&batch, roomy())
        .expect_err("descending x must be refused");
    assert_eq!(error, HeightEditError::UnsortedWrites { at: 1 });

    // A repeated index would make the cursor stall on one height, so it is disorder
    // as well: strictly increasing, not merely non-decreasing.
    let batch = vec![write(0, 0, [1, 1], 1), write(0, 0, [1, 1], 2)];
    let error = store
        .prepare_sample_writes(&batch, roomy())
        .expect_err("a repeated index must be refused");
    assert_eq!(error, HeightEditError::UnsortedWrites { at: 1 });
}

/// `samples_per_edge` is a hard edge: index `SPE` is the neighbour's sample zero.
#[test]
fn prepare_sample_writes_rejects_an_index_off_the_edge() {
    let store = loaded_store();
    let batch = vec![write(0, 0, [SPE, 0], 1)];
    let error = store
        .prepare_sample_writes(&batch, roomy())
        .expect_err("index == samples_per_edge must be refused");
    assert_eq!(
        error,
        HeightEditError::WriteIndexOutOfRange {
            tile: tile(0, 0),
            index: [SPE, 0],
            samples_per_edge: SPE,
        }
    );
}

/// The batch writes exactly the samples it names; the window is only the bounding
/// box that carries them, so unnamed samples inside it keep their pre-image.
#[test]
fn prepare_sample_writes_writes_exactly_the_named_samples() {
    let mut store = loaded_store();
    let batch = vec![write(1, 1, [1, 1], 777), write(1, 1, [3, 2], 888)];
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");

    // Two changed samples carried by a 3x2 bounding box: written counts the box,
    // changed counts the samples the batch actually names.
    assert_eq!(plan.tile_count(), 1);
    assert_eq!(plan.stats().written_samples, 6);
    assert_eq!(plan.stats().changed_samples, 2);
    let window = plan.tiles()[0].write();
    assert_eq!(window.min(), [1, 1]);
    assert_eq!(window.max(), [3, 2]);
    // `was_clipped` is a brush concept: a write batch names real samples only.
    assert!(!plan.was_clipped());

    store.apply(plan).expect("plan applies");
    assert_eq!(height_at(&store, 5, 5), 777);
    assert_eq!(height_at(&store, 7, 6), 888);
    // Inside the window, not named: keeps its base elevation 100 * (6 + 2 * 6).
    assert_eq!(height_at(&store, 6, 6), 1800);
    // Outside the window, untouched.
    assert_eq!(height_at(&store, 4, 4), 1200);
    assert_eq!(store.revision(), 1);
}

/// Preparing is a pure read: no revision bump, no payload change, one fingerprint.
#[test]
fn prepare_sample_writes_leaves_no_trace() {
    let store = loaded_store();
    let before = store.state_fingerprint();
    let revision = store.revision();
    let batch = vec![write(0, 0, [1, 1], 1234)];
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");
    assert_eq!(store.revision(), revision);
    assert_eq!(store.state_fingerprint(), before);
    assert_eq!(height_at(&store, 1, 1), base_height(1, 1));
    // Two preparations of the same batch are interchangeable.
    let again = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");
    assert_eq!(plan, again);
}

/// A commit republishes the touched tiles and a revert restores the exact
/// pre-image, bit for bit. The revert is proved by the quantized payload rather
/// than by `state_fingerprint`, because that fingerprint folds in the revision and
/// a revert necessarily advances it (the brush suite states the same rule at
/// `heightfield_edit_tests.rs:278`).
#[test]
fn apply_then_revert_restores_the_exact_preimage() {
    let mut store = loaded_store();
    let touched = [tile(0, 0), tile(1, 1)];
    let preimage: Vec<Vec<i16>> = touched
        .iter()
        .map(|key| {
            let snapshot = store.snapshot(*key).expect("fixture loads the tile");
            snapshot.samples().to_vec()
        })
        .collect();
    let batch = vec![write(0, 0, [1, 1], 1234), write(1, 1, [2, 2], -4321)];
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");
    assert_eq!(plan.stats().written_samples, 2);
    let commit = store.apply(plan).expect("plan applies");
    assert_eq!(commit.revision(), 1);
    assert_eq!(commit.previous_revision(), 0);
    assert_eq!(height_at(&store, 1, 1), 1234);
    assert!(store.snapshot(tile(0, 0)).expect("loaded").samples() != preimage[0]);

    let reverted = store.revert(&commit).expect("commit reverts");
    assert_eq!(reverted.revision(), 2);
    assert_eq!(reverted.restored_samples(), commit.stats().written_samples);
    // The restore is bit-exact on both tiles, sample by sample.
    for (index, key) in touched.iter().enumerate() {
        let restored = store.snapshot(*key).expect("tile stays loaded");
        assert_eq!(restored.samples(), preimage[index].as_slice());
    }
    assert_eq!(height_at(&store, 1, 1), base_height(1, 1));
    assert_eq!(height_at(&store, 6, 6), base_height(6, 6));
}

/// A height outside the lattice range is clamped and counted in millimetres, never
/// silently truncated: `99999 - 10000 == 89999`.
#[test]
fn prepare_sample_writes_reports_a_clamped_write() {
    let mut store = loaded_store();
    let batch = vec![write(0, 0, [0, 0], 99_999), write(0, 0, [1, 0], -99_999)];
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");
    assert_eq!(plan.stats().clamped_samples, 2);
    // `clamped_mm_total` is signed: 89999 mm of surplus above the range and
    // 89999 mm of deficit below it cancel exactly. The magnitudes survive on the
    // tile plan, where the clamp is recorded sample by sample.
    assert_eq!(plan.stats().clamped_mm_total, 0);
    let staged = plan.tiles();
    assert_eq!(staged.len(), 1);
    assert_eq!(staged[0].before(), [0, 100]);
    assert_eq!(staged[0].after(), [10_000, -10_000]);
    assert_eq!(staged[0].max_abs_delta_mm(), 10_100);
    let commit = store.apply(plan).expect("plan applies");
    assert_eq!(height_at(&store, 0, 0), 10_000);
    assert_eq!(height_at(&store, 1, 0), -10_000);
    assert_eq!(commit.stats().clamped_samples, 2);
}

/// Re-writing a sample with the elevation it already has changes nothing: the
/// changed count stays zero while the window is still republished.
#[test]
fn prepare_sample_writes_counts_an_identical_write_as_unchanged() {
    let mut store = loaded_store();
    let base = base_height(2, 2);
    let batch = vec![write(0, 0, [2, 2], base)];
    let before = store.state_fingerprint();
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");
    assert_eq!(plan.stats().changed_samples, 0);
    assert_eq!(plan.stats().written_samples, 1);
    let commit = store.apply(plan).expect("plan applies");
    // The revision advances because the window was staged, but the quantized
    // payload is byte-identical, so no snapshot is republished: a no-op write
    // costs a revision and nothing else.
    assert_eq!(store.revision(), 1);
    assert_eq!(height_at(&store, 2, 2), base);
    assert_eq!(commit.snapshots().len(), 0);
    assert!(store.state_fingerprint() != before);
}

/// Both owners of a border sample are written, so a seam can never be half
/// republished: the two tiles report the same elevation afterwards.
#[test]
fn a_border_sample_republishes_both_of_its_owners() {
    let mut store = loaded_store();
    // Global index 4 is tile(0, 0) local x = 4 and tile(1, 0) local x = 0.
    let batch = vec![write(0, 0, [4, 0], 555), write(1, 0, [0, 0], 555)];
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");
    let invalidation = plan.invalidation().clone();
    assert_eq!(invalidation.tiles(), &[tile(0, 0), tile(1, 0)]);
    let seam = invalidation
        .seams()
        .iter()
        .find(|seam| seam.tile() == tile(0, 0) && seam.edge() == TileEdge::East)
        .expect("the shared border is a seam");
    assert_eq!(seam.neighbor_tile(), tile(1, 0));
    assert_eq!(seam.neighbor_edge(), TileEdge::West);
    assert!(seam.neighbor_in_store());
    assert_eq!(seam.shared_samples(), 1);
    assert!(!seam.cross_face());
    // Collision and navigation rebuild from the same two tiles.
    assert_eq!(invalidation.collision_tiles(), &[tile(0, 0), tile(1, 0)]);
    assert_eq!(invalidation.nav_tiles(), &[tile(0, 0), tile(1, 0)]);

    store.apply(plan).expect("plan applies");
    assert_eq!(height_at(&store, 4, 0), 555);
    // Both owners report one elevation, which is the whole point of writing both.
    assert_eq!(
        store.height_mm(tile(0, 0), [4, 0]),
        store.height_mm(tile(1, 0), [0, 0])
    );
}

/// A write into a tile that is not resident has no pre-image to undo, so it is
/// refused instead of being treated as a zero baseline.
#[test]
fn prepare_sample_writes_refuses_a_missing_tile() {
    let store = loaded_store();
    let batch = vec![write(3, 3, [0, 0], 1)];
    let error = store
        .prepare_sample_writes(&batch, roomy())
        .expect_err("a missing tile must be refused");
    assert_eq!(error, HeightEditError::MissingTile { tile: tile(3, 3) });
}

/// The same plan cannot be committed twice: the second apply sees a moved revision.
#[test]
fn a_committed_plan_is_stale() {
    let mut store = loaded_store();
    let batch = vec![write(0, 0, [1, 1], 111)];
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("batch is admissible");
    let copy = plan.clone();
    store.apply(plan).expect("plan applies");
    let error = store.apply(copy).expect_err("a committed plan is stale");
    assert_eq!(
        error,
        HeightEditError::StalePlan {
            expected: 0,
            actual: 1
        }
    );
    assert_eq!(height_at(&store, 1, 1), 111);
}

/// Four budget dimensions, each refused before any mutation.
#[test]
fn prepare_sample_writes_refuses_each_budget_dimension() {
    let store = loaded_store();
    let batch = vec![write(0, 0, [1, 1], 111), write(1, 1, [1, 1], 222)];

    let error = store
        .prepare_sample_writes(&batch, HeightEditLimits::new(1, 1 << 16, 1 << 24, 1 << 30))
        .expect_err("two tiles exceed max_tiles = 1");
    assert_eq!(error, HeightEditError::TileLimit { tiles: 2, limit: 1 });

    let error = store
        .prepare_sample_writes(&batch, HeightEditLimits::new(1 << 16, 1, 1 << 24, 1 << 30))
        .expect_err("two changes exceed max_samples = 1");
    assert_eq!(
        error,
        HeightEditError::SampleLimit {
            samples: 2,
            limit: 1
        }
    );

    let error = store
        .prepare_sample_writes(&batch, HeightEditLimits::new(1 << 16, 1 << 16, 1, 1 << 30))
        .expect_err("the work budget is far too small");
    assert!(matches!(error, HeightEditError::WorkLimit { limit: 1, .. }));

    let error = store
        .prepare_sample_writes(&batch, HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1))
        .expect_err("the byte budget is far too small");
    assert!(matches!(error, HeightEditError::ByteLimit { limit: 1, .. }));
}

/// A plan whose pre-image does not fit the undo budget is reported at preview time
/// and refused at apply time, so an unrevertible write can never land.
#[test]
fn an_unrevertible_plan_is_refused_at_apply() {
    let mut store = loaded_store();
    store.set_undo_budget(0);
    let batch = vec![write(0, 0, [1, 1], 111)];
    let plan = store
        .prepare_sample_writes(&batch, roomy())
        .expect("the batch is admissible");
    assert!(!plan.is_revertible());
    let error = store.apply(plan).expect_err("no undo budget, no apply");
    assert!(matches!(error, HeightEditError::NotRevertible { .. }));
    assert_eq!(store.revision(), 0);
    assert_eq!(height_at(&store, 1, 1), base_height(1, 1));
}
