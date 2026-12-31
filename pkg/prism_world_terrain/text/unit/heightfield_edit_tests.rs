//! Executable evidence for the transactional brush contract of
//! [`HeightfieldEditStore`](crate::HeightfieldEditStore).
//!
//! Every test pins one clause of the prepare/apply/revert triangle with a number
//! instead of a claim: a preview that leaves no trace (same state fingerprint, same
//! revision, same elevations), an apply that writes exactly the planned post-image
//! and nothing outside the planned window, a revert that restores the exact
//! pre-image bit for bit, a clamp that is *reported* in millimetres rather than
//! silently truncated, a smooth stroke whose halo is read through the lattice so
//! both sides of a tile border agree, four budget dimensions refused with zero
//! mutation, two identical strokes producing one fingerprint, a brick closure that
//! rewrites only the bricks a stroke reached, a sub-quantum stroke that leaves the
//! downstream invalidation lists empty, and the explicit seam/collision/nav
//! invalidation that names exactly the tiles the stroke touched.
//!
//! The fixtures are deliberately integer: spacing is one thousand millimetres, the
//! quantization step is ten, and the base field is `100 * (gx + 2 * gz)`, so every
//! expected value below is arithmetic a reader can redo by hand.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    CubeFace, HeightEditBrickLayout, HeightEditBrush, HeightEditError, HeightEditFalloff,
    HeightEditLattice, HeightEditLimits, HeightEditOp, HeightEditShape, HeightfieldEditStore,
    TileEdge, TileKey, HEIGHT_EDIT_BRICK_SAMPLES, HEIGHT_EDIT_WEIGHT_ONE,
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
/// Tiles per face edge implied by `LEVEL` (`2^2 == 4`).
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
///
/// It is a function of *global* lattice indices, so samples shared by two tiles get
/// the same elevation and a cross-border smooth has one honest answer.
fn base_height(global_x: u32, global_z: u32) -> i64 {
    100 * (i64::from(global_x) + 2 * i64::from(global_z))
}

/// The same base field expressed in one tile's local indices.
fn tile_base(tile_x: u32, tile_y: u32) -> Vec<i64> {
    let mut heights = Vec::with_capacity((SPE * SPE) as usize);
    for z in 0..SPE {
        for x in 0..SPE {
            heights.push(base_height(tile_x * SIDE + x, tile_y * SIDE + z));
        }
    }
    heights
}

/// Loads the four tiles of a 2x2 block with the base field.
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

/// Limits that admit the fixture strokes, so a test can lower exactly one dimension.
fn roomy() -> HeightEditLimits {
    HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
}

/// A one-millimetre-wide disc centred on one sample position.
fn point_brush(position_mm: [i64; 2], op: HeightEditOp) -> HeightEditBrush {
    HeightEditBrush::new(
        HeightEditShape::Disc {
            center_mm: position_mm,
            radius_mm: 1,
            falloff: HeightEditFalloff::Binary,
        },
        op,
    )
    .expect("fixture brush is valid")
}

/// A rectangle brush over an inclusive millimetre span.
fn rect_brush(min_mm: [i64; 2], max_mm: [i64; 2], op: HeightEditOp) -> HeightEditBrush {
    HeightEditBrush::new(HeightEditShape::Rect { min_mm, max_mm }, op)
        .expect("fixture brush is valid")
}

/// Every elevation of every loaded tile, in tile and sample order.
fn dump(store: &HeightfieldEditStore) -> Vec<(TileKey, Vec<i64>)> {
    store
        .tiles()
        .map(|tile| {
            (
                tile,
                store
                    .heights(tile)
                    .expect("loaded tile exposes its grid")
                    .to_vec(),
            )
        })
        .collect()
}

/// Every quantized sample of every loaded tile, in tile and sample order.
fn dump_samples(store: &HeightfieldEditStore) -> Vec<(TileKey, Vec<i16>)> {
    store
        .tiles()
        .map(|tile| {
            (
                tile,
                store
                    .snapshot(tile)
                    .expect("loaded tile exposes its snapshot")
                    .samples()
                    .to_vec(),
            )
        })
        .collect()
}

/// The index of a sample in a tile's `z * side + x` grid.
fn offset(x: u32, z: u32) -> usize {
    (z * SPE + x) as usize
}

/// A preview that only borrows the store, proving `prepare` needs no mutation.
fn preview_only(store: &HeightfieldEditStore) -> usize {
    let brush = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 500 });
    store
        .prepare(&brush, roomy())
        .expect("a point stroke on a loaded tile previews")
        .tile_count()
}

#[test]
fn prepare_previews_without_touching_state() {
    let store = loaded_store();
    let fingerprint = store.state_fingerprint();
    let revision = store.revision();
    let before = dump(&store);
    let brush = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 500 });
    let plan = store.prepare(&brush, roomy()).expect("stroke previews");

    // The plan is a complete, honest answer about the stroke.
    assert_eq!(plan.base_revision(), 0);
    assert_eq!(plan.tile_count(), 1);
    assert_eq!(plan.tiles()[0].tile(), tile(0, 0));
    assert_eq!(plan.tiles()[0].write().min(), [1, 1]);
    assert_eq!(plan.tiles()[0].write().max(), [1, 1]);
    assert_eq!(plan.stats().changed_samples, 1);
    assert_eq!(plan.stats().clamped_samples, 0);
    assert!(plan.is_revertible());
    assert!(plan.undo_bytes() > 0);
    assert!(!plan.was_clipped());

    // ...and it changed nothing: not one elevation, not the revision, not the hash.
    assert_eq!(store.state_fingerprint(), fingerprint);
    assert_eq!(store.revision(), revision);
    assert_eq!(dump(&store), before);

    // The signature itself is the guarantee: a shared reference is enough.
    assert_eq!(preview_only(&store), 1);
    assert_eq!(store.state_fingerprint(), fingerprint);
}

#[test]
fn apply_writes_exactly_the_planned_samples() {
    let mut store = loaded_store();
    let before = dump(&store);
    let brush = rect_brush(
        [1000, 1000],
        [2000, 2000],
        HeightEditOp::Raise { delta_mm: 750 },
    );
    let plan = store.prepare(&brush, roomy()).expect("rectangle previews");
    assert_eq!(plan.stats().changed_samples, 4, "2x2 samples, all raised");

    let mut expected = before.clone();
    for change in plan.tiles() {
        let heights = expected
            .iter_mut()
            .find(|(tile, _)| *tile == change.tile())
            .expect("planned tile is loaded");
        let mut index = 0usize;
        for z in change.write().min()[1]..=change.write().max()[1] {
            for x in change.write().min()[0]..=change.write().max()[0] {
                heights.1[offset(x, z)] = change.after()[index];
                index += 1;
            }
        }
    }

    let commit = store.apply(plan).expect("commit succeeds");
    assert_eq!(commit.previous_revision(), 0);
    assert_eq!(commit.revision(), 1);
    assert_eq!(store.revision(), 1);
    assert_eq!(
        dump(&store),
        expected,
        "apply writes the planned post-image"
    );
    assert_eq!(commit.stats().changed_samples, 4);
    assert_eq!(commit.snapshots().len(), 1);
    assert_eq!(
        commit.snapshots()[0].samples()[offset(1, 1)],
        ((base_height(1, 1) + 750) / SCALE_MM) as i16
    );

    // A sample outside the planned window is untouched, byte for byte.
    let untouched = &before[0].1[offset(0, 0)];
    assert_eq!(
        store.heights(tile(0, 0)).expect("loaded")[offset(0, 0)],
        *untouched
    );
}

#[test]
fn revert_restores_the_exact_preimage() {
    let mut store = loaded_store();
    let heights_before = dump(&store);
    let samples_before = dump_samples(&store);
    let fingerprint_before = store.state_fingerprint();

    let brush = rect_brush(
        [500, 500],
        [3500, 3500],
        HeightEditOp::Flatten { target_mm: 1234 },
    );
    let plan = store.prepare(&brush, roomy()).expect("flatten previews");
    let changed = plan.stats().changed_samples;
    let tile_count = plan.tile_count();
    assert!(changed > 1);

    let commit = store.apply(plan).expect("commit succeeds");
    assert_ne!(store.state_fingerprint(), fingerprint_before);

    let revert = store.revert(&commit).expect("revert succeeds");
    assert_eq!(revert.restored_samples(), changed);
    assert_eq!(revert.revision(), 2);
    assert_eq!(store.revision(), 2);
    assert_eq!(revert.snapshots().len(), tile_count);
    assert_eq!(
        revert.invalidation().tiles(),
        commit.invalidation().tiles(),
        "the undo record names the same tiles"
    );

    // Bit-exact: the same millimetres and the same quantized payload.
    assert_eq!(dump(&store), heights_before);
    assert_eq!(dump_samples(&store), samples_before);
    // The content is identical; only the history counter moved, which is why the
    // revert is proved by the bits above rather than by the state fingerprint.
    assert_ne!(store.state_fingerprint(), fingerprint_before);
}

#[test]
fn face_clamp_is_reported_not_silent() {
    let store = loaded_store();
    let brush = HeightEditBrush::new(
        HeightEditShape::Disc {
            center_mm: [0, 0],
            radius_mm: 1500,
            falloff: HeightEditFalloff::Binary,
        },
        HeightEditOp::Raise { delta_mm: 100 },
    )
    .expect("brush is valid");
    let plan = store
        .prepare(&brush, roomy())
        .expect("clipped stroke previews");

    assert!(plan.was_clipped());
    assert_eq!(plan.requested_footprint().min_mm, [-1500, -1500]);
    assert_eq!(plan.requested_footprint().max_mm, [1500, 1500]);
    assert_eq!(plan.clipped_footprint().min_mm, [0, 0]);
    assert_eq!(plan.clipped_footprint().max_mm, [1500, 1500]);

    // The discarded extent is the difference, stated in millimetres.
    let requested = plan.requested_footprint().extent_mm().expect("fits");
    let clipped = plan.clipped_footprint().extent_mm().expect("fits");
    assert_eq!(requested[0] - clipped[0], 1500);
    assert_eq!(requested[1] - clipped[1], 1500);

    // The four samples within 1500 mm of the face corner are inside the clipped
    // disc: the corner, the two axis neighbours, and the diagonal at 1414 mm.
    assert_eq!(plan.stats().changed_samples, 4);
}

#[test]
fn height_clamp_is_reported_in_millimetres() {
    let store = loaded_store();
    let brush = rect_brush(
        [1000, 1000],
        [3000, 3000],
        HeightEditOp::SetHeight { height_mm: 20_000 },
    );
    let plan = store.prepare(&brush, roomy()).expect("set-height previews");

    // Nine samples asked for 20000 mm; the lattice stop is 10000 mm.
    assert_eq!(plan.stats().changed_samples, 9);
    assert_eq!(plan.stats().clamped_samples, 9);
    assert_eq!(plan.stats().clamped_mm_total, 9 * 10_000);
    assert_eq!(plan.tiles()[0].clamped_mm_total(), 90_000);
    // The largest step is measured from the base field: 20000 - 10000 = 10000 at the
    // corner, but the tallest base sample only rises by 10000 - 300 = 9700.
    assert_eq!(plan.tiles()[0].max_abs_delta_mm(), 9_700);
    for value in plan.tiles()[0].after() {
        assert_eq!(*value, 10_000, "the clamp is inclusive of the stop");
    }
}

#[test]
fn smooth_reads_the_lattice_halo_across_a_tile_border() {
    let mut store = loaded_store();
    // The shared border sample sits at global x == 4, local x == 4 of tile 0 and
    // local x == 0 of tile 1. Its nine-sample halo spans both tiles.
    let brush = rect_brush(
        [4000, 2000],
        [4000, 2000],
        HeightEditOp::Smooth {
            strength_q16: HEIGHT_EDIT_WEIGHT_ONE,
        },
    );
    let plan = store
        .prepare(&brush, roomy())
        .expect("border smooth previews");
    assert_eq!(plan.tile_count(), 2, "both sides of the border are planned");

    // halo: global x 3..5, global z 1..3, heights 100 * (x + 2 z) ->
    // 3 * (300 + 400 + 500) + 3 * 2 * (100 + 200 + 300) = 3600 + 3600 = 7200; /9 = 800.
    let expected = 800i64;
    let commit = store.apply(plan).expect("commit succeeds");
    assert_eq!(store.height_mm(tile(0, 0), [4, 2]), Some(expected));
    assert_eq!(
        store.height_mm(tile(1, 0), [0, 2]),
        Some(expected),
        "the shared sample is written on both sides of the border"
    );

    // The seam the stroke crossed is named, and it knows its two tiles.
    let seams = commit.invalidation().seams();
    assert_eq!(seams.len(), 2);
    assert!(seams.iter().any(|seam| seam.tile() == tile(0, 0)
        && seam.edge() == TileEdge::East
        && seam.neighbor_tile() == tile(1, 0)
        && seam.neighbor_in_store()
        && !seam.cross_face()));
    assert!(seams
        .iter()
        .any(|seam| seam.tile() == tile(1, 0) && seam.edge() == TileEdge::West));
}

#[test]
fn all_four_budgets_refuse_without_changing_state() {
    let store = loaded_store();
    let fingerprint = store.state_fingerprint();
    let revision = store.revision();
    let face_brush = rect_brush([0, 0], [4000, 4000], HeightEditOp::Raise { delta_mm: 100 });
    let point = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 100 });

    let refusals: [(&str, HeightEditBrush, HeightEditLimits); 4] = [
        (
            "tiles",
            face_brush,
            HeightEditLimits::new(1, 1 << 16, 1 << 24, 1 << 30),
        ),
        (
            "samples",
            face_brush,
            HeightEditLimits::new(1 << 16, 1, 1 << 24, 1 << 30),
        ),
        (
            "work",
            face_brush,
            HeightEditLimits::new(1 << 16, 1 << 16, 1, 1 << 30),
        ),
        (
            "bytes",
            face_brush,
            HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1),
        ),
    ];
    for (name, brush, limits) in refusals {
        let error = store
            .prepare(&brush, limits)
            .expect_err("the budget refuses the stroke");
        match (name, error) {
            ("tiles", HeightEditError::TileLimit { tiles, limit }) => {
                assert_eq!(tiles, 4, "the face span touches four tiles");
                assert_eq!(limit, 1);
            }
            (_, HeightEditError::SampleLimit { limit, .. }) => assert_eq!(limit, 1),
            (_, HeightEditError::WorkLimit { limit, .. }) => assert_eq!(limit, 1),
            (_, HeightEditError::ByteLimit { limit, .. }) => assert_eq!(limit, 1),
            (_, other) => panic!("unexpected refusal: {other:?}"),
        }
        // Fail-closed: a refusal is not a partial write.
        assert_eq!(
            store.state_fingerprint(),
            fingerprint,
            "no mutation on refusal"
        );
        assert_eq!(store.revision(), revision);
    }

    // A stroke that fits the same store proves the refusals were about the budget.
    let plan = store
        .prepare(&point, roomy())
        .expect("the point stroke fits");
    assert_eq!(plan.stats().changed_samples, 1);
    assert_eq!(store.state_fingerprint(), fingerprint);
}

#[test]
fn identical_strokes_are_bitwise_identical() {
    let mut first = loaded_store();
    let mut second = loaded_store();
    let brush = HeightEditBrush::new(
        HeightEditShape::Disc {
            center_mm: [1800, 2400],
            radius_mm: 1300,
            falloff: HeightEditFalloff::Smooth,
        },
        HeightEditOp::Raise { delta_mm: 4321 },
    )
    .expect("brush is valid");

    let plan_a = first.prepare(&brush, roomy()).expect("previews");
    let plan_b = second.prepare(&brush, roomy()).expect("previews");
    assert_eq!(plan_a, plan_b, "the same stroke plans the same numbers");
    assert!(first.apply(plan_a).is_ok());
    assert!(second.apply(plan_b).is_ok());
    assert_eq!(first.state_fingerprint(), second.state_fingerprint());
    assert_eq!(dump(&first), dump(&second));
    assert_eq!(dump_samples(&first), dump_samples(&second));
}

#[test]
fn brick_plan_rebuilds_only_the_dirty_bricks() {
    // A level-5 tile has 33 samples per edge and 5x5 bricks, so a one-sample stroke
    // can be compared against a tile-wide rebuild without being degenerate.
    let level = 5u8;
    let samples_per_edge = 33u32;
    let lattice = HeightEditLattice::new(FACE, level, SPACING_MM, [0, 0], [-10_000, 10_000])
        .expect("lattice is valid");
    let mut store = HeightfieldEditStore::new(lattice, SCALE_MM).expect("store is valid");
    let tile = TileKey::new(FACE, level, 0, 0).expect("tile is valid");
    let mut base = Vec::with_capacity((samples_per_edge * samples_per_edge) as usize);
    for z in 0..samples_per_edge {
        for x in 0..samples_per_edge {
            base.push(100 * (i64::from(x) + 2 * i64::from(z)));
        }
    }
    store.insert_heights(tile, &base).expect("tile loads");

    let layout =
        HeightEditBrickLayout::new(samples_per_edge, HEIGHT_EDIT_BRICK_SAMPLES).expect("layout");
    let all_bricks = layout.brick_count().expect("counts");
    assert_eq!(all_bricks, 25);

    let brush = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 500 });
    let plan = store.prepare(&brush, roomy()).expect("previews");
    let dirty: Vec<_> = plan
        .invalidation()
        .bricks()
        .iter()
        .filter(|brick| brick.tile() == tile)
        .map(|brick| brick.brick())
        .collect();
    // One sample dirties one brick, and the closed brick neighbourhood of a corner
    // brick is a 2x2 block: four bricks to re-extract out of twenty-five.
    let dirty_brick = layout.brick_of_sample([1, 1]).expect("inside");
    assert_eq!(dirty.len(), 4, "the invalidation list is the rebuild set");
    assert!(dirty.contains(&dirty_brick));
    for brick in &dirty {
        assert!(brick.coords()[0] <= 1 && brick.coords()[1] <= 1);
    }

    let brick_plan = layout
        .plan(&[dirty_brick])
        .expect("the brick closure plans");
    assert_eq!(brick_plan.dirty(), &[dirty_brick]);
    assert!(brick_plan.is_rebuilt(dirty_brick));
    assert_eq!(brick_plan.rebuild(), dirty.as_slice());
    // The closed neighbourhood of the dirty brick is what a rebuild must re-extract:
    // never smaller than the dirty set, never the whole tile.
    assert!(brick_plan.rebuild_count() >= 1);
    assert!(
        brick_plan.rebuild_count() < all_bricks,
        "incremental means fewer bricks than the tile has"
    );
    assert_eq!(
        brick_plan.retained_count().expect("counts") + brick_plan.rebuild_count(),
        all_bricks
    );

    // After the commit, every sample outside the written window is bit-identical to
    // the pre-image: the rebuild did not disturb the bricks it did not reach.
    let window = plan.tiles()[0].write();
    let commit = store.apply(plan).expect("commit succeeds");
    assert!(!commit.invalidation().bricks().is_empty());
    let after = store.heights(tile).expect("loaded");
    let mut index = 0usize;
    for z in 0..samples_per_edge {
        for x in 0..samples_per_edge {
            let inside = window.min()[0] <= x
                && x <= window.max()[0]
                && window.min()[1] <= z
                && z <= window.max()[1];
            if inside {
                index += 1;
            } else {
                assert_eq!(
                    after[(z * samples_per_edge + x) as usize],
                    base[(z * samples_per_edge + x) as usize]
                );
            }
        }
    }
    assert_eq!(index, window.count().expect("counts"));
}

#[test]
fn sub_quantum_stroke_leaves_downstream_invalidations_empty() {
    let mut store = loaded_store();
    let brush = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 4 });
    let plan = store.prepare(&brush, roomy()).expect("previews");

    // The millimetre state moved but the ten-millimetre payload did not: nothing
    // downstream can observe the stroke, so nothing is invalidated.
    assert_eq!(plan.stats().changed_samples, 1);
    assert!(!plan.tiles()[0].snapshot_changed());
    assert!(plan.invalidation().is_empty());
    let commit = store.apply(plan).expect("commit succeeds");
    assert_eq!(
        store.height_mm(tile(0, 0), [1, 1]),
        Some(base_height(1, 1) + 4)
    );
    assert!(commit.snapshots().is_empty());
}

#[test]
fn seam_collision_and_nav_invalidations_name_the_touched_tiles() {
    let store = loaded_store();
    let brush = rect_brush(
        [3500, 1500],
        [4500, 2500],
        HeightEditOp::Raise { delta_mm: 250 },
    );
    let plan = store.prepare(&brush, roomy()).expect("previews");
    let invalidation = plan.invalidation();

    assert_eq!(invalidation.tiles(), &[tile(0, 0), tile(1, 0)]);
    assert!(!invalidation.crosses_faces(), "a stroke stays on one face");
    assert!(!invalidation.has_unloaded_neighbor());
    assert_eq!(invalidation.collision_tiles(), invalidation.tiles());
    assert_eq!(invalidation.nav_tiles(), invalidation.tiles());
    assert!(!invalidation.seams().is_empty());
    for seam in invalidation.seams() {
        assert_eq!(seam.lod(), LEVEL);
        assert!(seam.shared_samples() >= 1);
        // A same-face border has no seam-owner handle; only a cube-face border does.
        assert!(seam.source_face_edge().is_none());
        assert!(seam.neighbor_face_edge().is_none());
        assert_eq!(seam.neighbor_tile().face(), FACE);
    }
    assert!(invalidation.bricks().len() >= 2);
}

#[test]
fn non_revertible_plan_is_refused_before_writing() {
    let mut store = loaded_store();
    store.set_undo_budget(0);
    let before = dump(&store);
    let brush = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 500 });
    let plan = store.prepare(&brush, roomy()).expect("previews");

    assert!(!plan.is_revertible(), "an exact pre-image needs bytes");
    assert!(plan.undo_bytes() > 0);
    assert_eq!(plan.undo_budget_bytes(), 0);

    let error = store.apply(plan).expect_err("refused");
    assert!(matches!(error, HeightEditError::NotRevertible { .. }));
    assert_eq!(dump(&store), before, "a refusal is not a write");
    assert_eq!(store.revision(), 0);
}

#[test]
fn stale_plan_and_stale_preimage_are_refused() {
    let mut store = loaded_store();
    let brush = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 500 });
    let plan = store.prepare(&brush, roomy()).expect("previews");
    let _commit = store.apply(plan.clone()).expect("first commit wins");
    let after_commit = dump(&store);

    // Same plan, one revision late.
    let error = store.apply(plan).expect_err("a spent plan is refused");
    match error {
        HeightEditError::StalePlan { expected, actual } => {
            assert_eq!(expected, 0);
            assert_eq!(actual, 1);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(dump(&store), after_commit);

    // A base that drifted under the plan is refused by the exact pre-image check.
    let mut store = loaded_store();
    let plan = store.prepare(&brush, roomy()).expect("previews");
    let mut drifted = tile_base(0, 0);
    drifted[offset(1, 1)] += 5_000;
    store
        .insert_heights(tile(0, 0), &drifted)
        .expect("base drifts");
    let before = dump(&store);
    let error = store.apply(plan).expect_err("the pre-image does not match");
    assert!(matches!(error, HeightEditError::StalePreimage { .. }));
    assert_eq!(dump(&store), before, "a stale plan cannot write");
    assert_eq!(store.revision(), 0);

    // And a revert of a superseded commit is refused the same way.
    let mut store = loaded_store();
    let brush = point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 500 });
    let plan = store.prepare(&brush, roomy()).expect("previews");
    let commit = store.apply(plan).expect("commit succeeds");
    let another = point_brush([2000, 2000], HeightEditOp::Raise { delta_mm: 100 });
    let plan = store.prepare(&another, roomy()).expect("previews");
    store.apply(plan).expect("second commit succeeds");
    let error = store
        .revert(&commit)
        .expect_err("a superseded commit is refused");
    assert!(matches!(error, HeightEditError::StaleCommit { .. }));
}

#[test]
fn falloff_ramps_hit_the_exact_millimetre() {
    // A linear disc of radius 2000 is at half weight 1000 mm out, so a 1000 mm raise
    // adds exactly 500 mm on the axis neighbours and nothing on the rim.
    let mut store = loaded_store();
    let brush = HeightEditBrush::new(
        HeightEditShape::Disc {
            center_mm: [1000, 1000],
            radius_mm: 2000,
            falloff: HeightEditFalloff::Linear,
        },
        HeightEditOp::Raise { delta_mm: 1000 },
    )
    .expect("brush is valid");
    let plan = store.prepare(&brush, roomy()).expect("previews");
    store.apply(plan).expect("commit succeeds");

    let centre = store.height_mm(tile(0, 0), [1, 1]).expect("loaded");
    assert_eq!(
        centre,
        base_height(1, 1) + 1000,
        "full weight at the centre"
    );
    let half = store.height_mm(tile(0, 0), [2, 1]).expect("loaded");
    assert_eq!(
        half,
        base_height(2, 1) + 500,
        "half weight at half the radius"
    );
    let rim = store.height_mm(tile(0, 0), [3, 1]).expect("loaded");
    assert_eq!(rim, base_height(3, 1), "zero weight on the rim itself");

    // The falloff curve is exact at its endpoints and monotone in between.
    assert_eq!(
        HeightEditFalloff::Linear.weight_q16(0, 1000),
        HEIGHT_EDIT_WEIGHT_ONE
    );
    assert_eq!(
        HeightEditFalloff::Linear.weight_q16(500, 1000),
        HEIGHT_EDIT_WEIGHT_ONE / 2
    );
    assert_eq!(HeightEditFalloff::Linear.weight_q16(999, 1000), 65);
    assert_eq!(HeightEditFalloff::Linear.weight_q16(1000, 1000), 0);
    assert_eq!(
        HeightEditFalloff::Binary.weight_q16(1000, 1000),
        HEIGHT_EDIT_WEIGHT_ONE
    );
    assert_eq!(
        HeightEditFalloff::Smooth.weight_q16(500, 1000),
        HEIGHT_EDIT_WEIGHT_ONE / 2
    );
}

#[test]
fn operations_cover_raise_lower_setheight_and_flatten() {
    let brush = |op| point_brush([1000, 1000], op);
    let cases: [(HeightEditOp, i64); 4] = [
        (
            HeightEditOp::Raise { delta_mm: 300 },
            base_height(1, 1) + 300,
        ),
        (
            HeightEditOp::Lower { delta_mm: 300 },
            base_height(1, 1) - 300,
        ),
        (HeightEditOp::SetHeight { height_mm: 7_000 }, 7_000),
        (HeightEditOp::Flatten { target_mm: 7_000 }, 7_000),
    ];
    for (op, expected) in cases {
        let mut store = loaded_store();
        let plan = store.prepare(&brush(op), roomy()).expect("previews");
        let commit = store.apply(plan).expect("commit succeeds");
        assert_eq!(
            store.height_mm(tile(0, 0), [1, 1]),
            Some(expected),
            "op {op:?}"
        );
        assert_eq!(commit.stats().changed_samples, 1, "op {op:?}");
        store.revert(&commit).expect("revert succeeds");
        assert_eq!(
            store.height_mm(tile(0, 0), [1, 1]),
            Some(base_height(1, 1)),
            "op {op:?} reverts"
        );
    }
}

#[test]
fn unloaded_tiles_and_foreign_tiles_are_refused() {
    let store = loaded_store();
    // A footprint that spans no sample at all is refused as empty, not silently
    // written as "nothing to do".
    let brush = rect_brush(
        [3500, 500],
        [9000, 500],
        HeightEditOp::Raise { delta_mm: 100 },
    );
    let error = store
        .prepare(&brush, roomy())
        .expect_err("no sample in the span");
    assert!(matches!(error, HeightEditError::EmptyFootprint));

    // A span that does reach samples but runs over an unloaded tile is refused.
    let brush = rect_brush([3500, 0], [9000, 0], HeightEditOp::Raise { delta_mm: 100 });
    let error = store
        .prepare(&brush, roomy())
        .expect_err("a tile is missing");
    assert!(matches!(error, HeightEditError::MissingTile { .. }));

    // A tile of another level or face is not addressable from this lattice.
    let mut store = loaded_store();
    let foreign = TileKey::new(FACE, LEVEL + 1, 0, 0).expect("valid tile");
    let error = store
        .insert_heights(foreign, &vec![0i64; 81])
        .expect_err("a foreign level is refused");
    assert!(matches!(error, HeightEditError::TileLevelMismatch { .. }));

    // The lattice is the plan's identity: a plan cannot cross stores.
    let other =
        HeightEditLattice::new(FACE, LEVEL, 500, [0, 0], [-10_000, 10_000]).expect("valid lattice");
    let mut other_store = HeightfieldEditStore::new(other, SCALE_MM).expect("valid store");
    let plan = store
        .prepare(
            &point_brush([1000, 1000], HeightEditOp::Raise { delta_mm: 10 }),
            roomy(),
        )
        .expect("previews");
    let error = other_store
        .apply(plan)
        .expect_err("a plan is bound to its lattice");
    assert!(matches!(error, HeightEditError::LatticeMismatch));
}
