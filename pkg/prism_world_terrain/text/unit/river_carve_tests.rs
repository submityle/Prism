//! Executable evidence for the carve pipeline of
//! [`prepare_carve`](crate::prepare_carve) and its transaction.
//!
//! Every test pins one clause with a number instead of a claim: a sample on a
//! lattice point moves exactly that point, a sample between four points is split
//! by area (`1000` mm across four corners is `250` each), an awkward fraction
//! conserves every millimetre through the telescoping share rule, repeated
//! positions merge before splatting, input order does not change the result, a
//! border sample writes both owners and dirties both tiles, a reach cuts its
//! channel to the running upstream minimum (`-3600` mm over eight stations) while
//! a reach pointing the other way cuts nothing, two reaches combine with `min`
//! rather than a sum in either submission order, a commit reverts to the exact
//! pre-image, an out-of-lattice sample is either refused or clipped with every
//! dropped millimetre counted, the four budget dimensions fail closed, and each
//! refusal path reports its own cause.
//!
//! The fixtures are the same integers as the brush suite: spacing one thousand
//! millimetres, quantization ten, and the base field `100 * (gx + 2 * gz)`, so
//! every expected value below is arithmetic a reader can redo by hand.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    apply_carve, prepare_carve, revert_carve, CarveBounds, CarveError, CarveLimits, CarveReach,
    CarveRequest, CarveSample, CarveSampleKind, CubeFace, HeightEditError, HeightEditLattice,
    HeightEditLimits, HeightfieldEditStore, TileKey,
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
/// Cells along one face edge, i.e. the largest legal lattice index.
const FACE_SIDE: u32 = SIDE * SIDE;

/// The fixture lattice: one face, one level, origin at the face corner.
fn lattice() -> HeightEditLattice {
    HeightEditLattice::new(FACE, LEVEL, SPACING_MM, [0, 0], [-10_000, 10_000])
        .expect("fixture lattice is valid")
}

/// The base field: `100 * (global_x + 2 * global_z)` millimetres.
///
/// It is a function of *global* lattice indices, so the two owners of a border
/// sample start out equal and any disagreement a test introduces is deliberate.
fn base_height(global_x: u32, global_z: u32) -> i64 {
    100 * (i64::from(global_x) + 2 * i64::from(global_z))
}

/// The base field expressed in one tile's local indices.
fn tile_base(tile_x: u32, tile_z: u32) -> Vec<i64> {
    let mut heights = Vec::with_capacity((SPE * SPE) as usize);
    for z in 0..SPE {
        for x in 0..SPE {
            heights.push(base_height(tile_x * SIDE + x, tile_z * SIDE + z));
        }
    }
    heights
}

/// A tile of the fixture face at the fixture level.
fn tile(x: u32, z: u32) -> TileKey {
    TileKey::new(FACE, LEVEL, x, z).expect("fixture tile is valid")
}

/// A store with a 2x2 block loaded, which is what a border sample needs.
fn block_store() -> HeightfieldEditStore {
    let mut store = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("fixture store is valid");
    for z in 0..2u32 {
        for x in 0..2u32 {
            store
                .insert_heights(tile(x, z), &tile_base(x, z))
                .expect("fixture tile loads");
        }
    }
    store
}

/// A store with the whole face loaded, so no sample can fall on a missing tile.
fn face_store() -> HeightfieldEditStore {
    let mut store = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("fixture store is valid");
    for z in 0..SIDE {
        for x in 0..SIDE {
            store
                .insert_heights(tile(x, z), &tile_base(x, z))
                .expect("fixture tile loads");
        }
    }
    store
}

/// Elevation of a global lattice sample, read through its owning tile.
fn height_at(store: &HeightfieldEditStore, global_x: u32, global_z: u32) -> i64 {
    let tile_x = (global_x / SIDE).min(SIDE - 1);
    let tile_z = (global_z / SIDE).min(SIDE - 1);
    let local_x = if global_x == FACE_SIDE {
        SIDE
    } else {
        global_x % SIDE
    };
    let local_z = if global_z == FACE_SIDE {
        SIDE
    } else {
        global_z % SIDE
    };
    store
        .height_mm(tile(tile_x, tile_z), [local_x, local_z])
        .expect("fixture sample is loaded")
}

/// Carve limits that admit the fixture batches, so a test can lower one dimension.
fn roomy() -> CarveLimits {
    CarveLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
}

/// Edit limits that admit the staged writes of every fixture batch.
fn edit_roomy() -> HeightEditLimits {
    HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
}

/// Every quantized sample of every loaded tile, in tile and sample order.
fn dump_samples(store: &HeightfieldEditStore) -> Vec<(TileKey, Vec<i16>)> {
    store
        .tiles()
        .map(|key| {
            let snapshot = store
                .snapshot(key)
                .expect("loaded tile exposes its snapshot");
            (key, snapshot.samples().to_vec())
        })
        .collect()
}

/// A sample that raises the surface.
fn up(position_mm: [i64; 2], delta_mm: i32) -> CarveSample {
    CarveSample::deposition(position_mm, delta_mm).expect("fixture sample is valid")
}

/// A sample that lowers the surface.
fn down(position_mm: [i64; 2], delta_mm: i32) -> CarveSample {
    CarveSample::erosion(position_mm, -delta_mm).expect("fixture sample is valid")
}

/// A sample placed exactly on one lattice point moves that point and nothing else:
/// the Q16 weight of the upper neighbour is zero, so the whole cell share lands on
/// the lower corner.
#[test]
fn a_sample_on_a_lattice_point_moves_only_that_point() {
    let mut store = face_store();
    let batch = vec![up([2000, 3000], 500)];
    let request = CarveRequest::new(&batch, &[]);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("batch is admissible");

    assert_eq!(plan.ledger().samples, 1);
    assert_eq!(plan.ledger().merged_samples, 1);
    assert_eq!(plan.ledger().grid_points, 1);
    assert_eq!(plan.ledger().splatted_mm, 500);
    assert_eq!(plan.ledger().dropped_mm, 0);
    assert_eq!(plan.ledger().applied_mm, 500);
    assert_eq!(plan.ledger().written_samples, 1);
    assert_eq!(plan.ledger().tiles, 1);
    assert!(plan.ledger().is_conserved());
    // One lattice cell is one spacing square, so volume is millimetres times this.
    assert_eq!(plan.cell_area_mm2(), i64::from(SPACING_MM).pow(2) as i128);

    apply_carve(&mut store, plan).expect("plan applies");
    assert_eq!(height_at(&store, 2, 3), base_height(2, 3) + 500);
    // Its four neighbours keep the base field.
    assert_eq!(height_at(&store, 1, 3), base_height(1, 3));
    assert_eq!(height_at(&store, 3, 3), base_height(3, 3));
    assert_eq!(height_at(&store, 2, 2), base_height(2, 2));
    assert_eq!(height_at(&store, 2, 4), base_height(2, 4));
}

/// A sample halfway between four lattice points is split by area: `1000` mm over
/// four equal Q16 corners is `250` mm each, and the ledger says so.
#[test]
fn a_sample_between_lattice_points_is_split_by_area() {
    let mut store = face_store();
    let batch = vec![up([1500, 2500], 1000)];
    let request = CarveRequest::new(&batch, &[]);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("batch is admissible");

    assert_eq!(plan.ledger().grid_points, 4);
    assert_eq!(plan.ledger().splatted_mm, 1000);
    assert_eq!(plan.ledger().applied_mm, 1000);
    assert_eq!(plan.ledger().written_samples, 4);
    assert!(plan.ledger().is_conserved());

    apply_carve(&mut store, plan).expect("plan applies");
    for (x, z) in [(1u32, 2u32), (2, 2), (1, 3), (2, 3)] {
        assert_eq!(
            height_at(&store, x, z),
            base_height(x, z) + 250,
            "corner ({x}, {z}) receives one quarter of the sample"
        );
    }
}

/// An awkward fraction still conserves every millimetre: the four shares are
/// successive differences of `floor(delta * cumulative / 2^32)`, so they telescope
/// to exactly the input delta and the remainder is zero rather than "close enough".
#[test]
fn an_awkward_fraction_conserves_every_millimetre() {
    let mut store = face_store();
    let batch = vec![up([1234, 567], 999)];
    let request = CarveRequest::new(&batch, &[]);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("batch is admissible");

    assert_eq!(plan.ledger().requested_mm, 999);
    assert_eq!(plan.ledger().splatted_mm, 999);
    assert_eq!(plan.ledger().allocation_remainder_mm(), 0);
    assert_eq!(plan.ledger().grid_points, 4);

    apply_carve(&mut store, plan).expect("plan applies");
    let mut moved = 0i64;
    for (x, z) in [(1u32, 0u32), (2, 0), (1, 1), (2, 1)] {
        moved += height_at(&store, x, z) - base_height(x, z);
    }
    assert_eq!(moved, 999, "the four shares add up to the sample exactly");
}

/// Equal positions merge before splatting, so a raise and a cut at the same place
/// cost one lattice visit and land as their sum.
#[test]
fn repeated_positions_merge_before_splatting() {
    let mut store = face_store();
    let batch = vec![up([2000, 2000], 300), down([2000, 2000], 100)];
    let request = CarveRequest::new(&batch, &[]);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("batch is admissible");

    assert_eq!(plan.ledger().samples, 2);
    assert_eq!(plan.ledger().merged_samples, 1);
    assert_eq!(plan.ledger().requested_mm, 200);
    assert_eq!(plan.ledger().splatted_mm, 200);
    assert_eq!(plan.ledger().grid_points, 1);

    apply_carve(&mut store, plan).expect("plan applies");
    assert_eq!(height_at(&store, 2, 2), base_height(2, 2) + 200);
}

/// The result depends on the set of samples, not on the order they arrive in:
/// both submissions produce an equal plan and an equal field.
#[test]
fn sample_order_does_not_change_the_result() {
    let forward = vec![
        up([0, 0], 100),
        down([1500, 1500], 400),
        up([3000, 2000], 700),
        down([7000, 500], 250),
        up([4000, 4000], 50),
    ];
    let mut backward = Vec::new();
    for sample in forward.iter().rev() {
        backward.push(*sample);
    }

    let mut first = face_store();
    let mut second = face_store();
    let plan_a = prepare_carve(
        &first,
        &CarveRequest::new(&forward, &[]),
        roomy(),
        edit_roomy(),
    )
    .expect("forward batch is admissible");
    let plan_b = prepare_carve(
        &second,
        &CarveRequest::new(&backward, &[]),
        roomy(),
        edit_roomy(),
    )
    .expect("backward batch is admissible");
    assert_eq!(plan_a.fingerprint(), plan_b.fingerprint());
    assert_eq!(
        plan_a, plan_b,
        "the staged edits are identical, not merely equal in size"
    );

    apply_carve(&mut first, plan_a).expect("forward plan applies");
    apply_carve(&mut second, plan_b).expect("backward plan applies");
    assert_eq!(first.state_fingerprint(), second.state_fingerprint());
    assert_eq!(dump_samples(&first), dump_samples(&second));
}

/// A sample on a tile border is owned by both tiles, so both are written with one
/// elevation and both sides of the seam are invalidated — a seam can never be half
/// carved.
#[test]
fn a_border_sample_updates_both_owners() {
    let mut store = block_store();
    let batch = vec![up([4000, 2000], 300)];
    let request = CarveRequest::new(&batch, &[]);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("batch is admissible");

    // One lattice sample changed, but it is staged once per owning tile.
    assert_eq!(plan.ledger().written_samples, 1);
    assert_eq!(plan.ledger().tiles, 2);
    assert_eq!(
        plan.edit()
            .expect("batch has an edit")
            .stats()
            .changed_samples,
        2
    );
    let invalidation = plan.invalidation();
    assert_eq!(invalidation.tiles(), [tile(0, 0), tile(1, 0)]);
    assert_eq!(invalidation.collision_tiles().len(), 2);
    assert_eq!(invalidation.nav_tiles().len(), 2);
    assert!(
        !invalidation.seams().is_empty(),
        "the shared edge is a seam"
    );

    apply_carve(&mut store, plan).expect("plan applies");
    assert_eq!(
        store.height_mm(tile(0, 0), [4, 2]),
        store.height_mm(tile(1, 0), [0, 2]),
        "both owners report one elevation"
    );
    assert_eq!(height_at(&store, 4, 2), base_height(4, 2) + 300);
}

/// A sample on the far face edge belongs to the last tile, at its outer local index
/// `side`, and does not spill: the face border is a wall, not a wrap.
#[test]
fn a_face_corner_sample_uses_the_last_tile() {
    let mut store = face_store();
    let batch = vec![up([16000, 16000], 250)];
    let request = CarveRequest::new(&batch, &[]);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("batch is admissible");

    assert_eq!(plan.ledger().written_samples, 1);
    assert_eq!(plan.ledger().tiles, 1);
    assert_eq!(plan.invalidation().tiles(), [tile(3, 3)]);

    apply_carve(&mut store, plan).expect("plan applies");
    assert_eq!(height_at(&store, 16, 16), base_height(16, 16) + 250);
}

/// A reach with no samples still cuts: the running upstream minimum of the reach is
/// `200` mm at the first station, and every downstream axis sample of the corridor
/// is cut down to it, so the bed reads `200` for eight stations and nothing outside
/// the corridor moves.
#[test]
fn a_reach_cuts_the_channel_to_the_upstream_bed() {
    let mut store = face_store();
    assert_eq!(
        height_at(&store, 1, 1),
        300,
        "the bed starts above the inlet"
    );
    let reaches = vec![CarveReach::new(&[[0, 1000], [8000, 1000]], 1000).expect("reach is valid")];
    let request = CarveRequest::new(&[], &reaches);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("reach is admissible");

    assert_eq!(plan.ledger().splatted_mm, 0);
    assert_eq!(plan.ledger().stations, 17);
    assert_eq!(plan.ledger().corridor_points, 9);
    assert_eq!(plan.ledger().monotone_adjusted_samples, 8);
    // 100 + 200 + ... + 800 millimetres of bed cut away on the way downstream.
    assert_eq!(plan.ledger().monotone_mm, -3600);
    assert_eq!(plan.ledger().applied_mm, -3600);
    assert!(plan.ledger().is_conserved());

    apply_carve(&mut store, plan).expect("plan applies");
    // The inlet is already the lowest point of the reach, so it is untouched.
    assert_eq!(height_at(&store, 0, 1), base_height(0, 1));
    let mut previous = height_at(&store, 0, 1);
    for x in 1..=8u32 {
        let bed = height_at(&store, x, 1);
        assert_eq!(bed, 200, "station {x} is cut to the inlet elevation");
        assert!(bed <= previous, "the bed never rises downstream");
        previous = bed;
    }
    // The corridor is one cell wide, so the bank keeps its base elevation.
    assert_eq!(height_at(&store, 9, 1), base_height(9, 1));
    assert_eq!(height_at(&store, 1, 2), base_height(1, 2));
}

/// The flow direction is semantic: the same reach submitted the other way round
/// starts its running minimum at the *other* end, finds the bed already falling, and
/// therefore cuts nothing at all.
#[test]
fn a_reach_follows_its_declared_direction() {
    let mut store = face_store();
    let before = store.state_fingerprint();
    let reaches = vec![CarveReach::new(&[[8000, 1000], [0, 1000]], 1000).expect("reach is valid")];
    let request = CarveRequest::new(&[], &reaches);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("reach is admissible");

    assert_eq!(plan.ledger().monotone_adjusted_samples, 0);
    assert_eq!(plan.ledger().applied_mm, 0);
    assert!(plan.is_empty(), "a monotone bed needs no commit");

    let commit = apply_carve(&mut store, plan).expect("empty plan applies");
    assert!(commit.edit().is_none());
    assert_eq!(store.state_fingerprint(), before);
}

/// Reaches combine with `min`, not with a sum, and the combination does not depend
/// on the order they are submitted in: the longer reach already constrains the bed
/// to `200`, so the shorter one changes nothing, in either order.
#[test]
fn two_reaches_combine_in_any_order() {
    let long = CarveReach::new(&[[0, 1000], [8000, 1000]], 1000).expect("reach is valid");
    let short = CarveReach::new(&[[2000, 1000], [8000, 1000]], 1000).expect("reach is valid");
    let forward = vec![long.clone(), short.clone()];
    let backward = vec![short, long];

    let mut first = face_store();
    let mut second = face_store();
    let plan_a = prepare_carve(
        &first,
        &CarveRequest::new(&[], &forward),
        roomy(),
        edit_roomy(),
    )
    .expect("forward reaches are admissible");
    let plan_b = prepare_carve(
        &second,
        &CarveRequest::new(&[], &backward),
        roomy(),
        edit_roomy(),
    )
    .expect("backward reaches are admissible");

    assert_eq!(plan_a.fingerprint(), plan_b.fingerprint());
    assert_eq!(plan_a, plan_b);
    // The minimum, not the sum: the short reach would have added another cut.
    assert_eq!(plan_a.ledger().monotone_mm, -3600);

    apply_carve(&mut first, plan_a).expect("forward plan applies");
    apply_carve(&mut second, plan_b).expect("backward plan applies");
    assert_eq!(first.state_fingerprint(), second.state_fingerprint());
}

/// A commit republishes the touched tiles and a revert restores the exact
/// pre-image, sample by sample, on a batch that mixes splatted samples with a
/// channel cut.
#[test]
fn a_carve_commits_and_reverts_exactly() {
    let mut store = face_store();
    let touched: Vec<TileKey> = store.tiles().collect();
    let preimage: Vec<Vec<i16>> = touched
        .iter()
        .map(|key| {
            let snapshot = store.snapshot(*key).expect("fixture loads the tile");
            snapshot.samples().to_vec()
        })
        .collect();

    let batch = vec![up([1500, 2500], 800), down([6000, 2000], 400)];
    let reaches = vec![CarveReach::new(&[[0, 1000], [8000, 1000]], 1000).expect("reach is valid")];
    let request = CarveRequest::new(&batch, &reaches);
    let plan = prepare_carve(&store, &request, roomy(), edit_roomy()).expect("batch is admissible");
    let ledger = *plan.ledger();
    let fingerprint = plan.fingerprint();

    let commit = apply_carve(&mut store, plan).expect("plan applies");
    assert_eq!(commit.revision(), 1);
    assert_eq!(commit.ledger(), &ledger);
    assert!(!commit.snapshots().is_empty());
    assert_eq!(height_at(&store, 1, 1), 200, "the channel cut landed");

    let reverted = revert_carve(&mut store, &commit).expect("commit reverts");
    assert_eq!(reverted.revision(), 2);
    // A revert rewrites exactly the samples the commit changed, not the whole
    // bounding window the store staged.
    assert_eq!(
        reverted.restored_samples(),
        commit.edit().expect("edit").stats().changed_samples
    );
    for (index, key) in touched.iter().enumerate() {
        let restored = store.snapshot(*key).expect("tile stays loaded");
        assert_eq!(restored.samples(), preimage[index].as_slice());
    }
    // The same input prepared again reproduces the same batch fingerprint.
    let again = prepare_carve(
        &store,
        &CarveRequest::new(&batch, &reaches),
        roomy(),
        edit_roomy(),
    )
    .expect("batch is admissible again");
    assert_eq!(again.fingerprint(), fingerprint);
}

/// A batch with neither samples nor reaches commits nothing and touches no
/// revision: an empty plan is a valid plan.
#[test]
fn an_empty_batch_commits_nothing() {
    let mut store = face_store();
    let before = store.state_fingerprint();
    let plan = prepare_carve(&store, &CarveRequest::new(&[], &[]), roomy(), edit_roomy())
        .expect("empty batch is admissible");

    assert!(plan.is_empty());
    assert!(plan.edit().is_none());
    assert_eq!(plan.ledger(), &crate::CarveLedger::default());
    assert!(plan.invalidation().is_empty());
    assert_eq!(plan.cell_area_mm2(), 0);

    let commit = apply_carve(&mut store, plan).expect("empty plan applies");
    assert!(commit.edit().is_none());
    assert_eq!(store.revision(), 0);
    assert_eq!(store.state_fingerprint(), before);

    let reverted = revert_carve(&mut store, &commit).expect("empty commit reverts");
    assert_eq!(reverted.restored_samples(), 0);
    assert_eq!(store.revision(), 0);
}

/// A sample whose two right-hand corners fall off the face is refused by default and
/// clipped on request, and the clipped millimetres are reported rather than dropped
/// silently: `800 = 400 kept + 400 dropped`.
#[test]
fn an_out_of_lattice_sample_is_refused_or_clipped() {
    let mut store = face_store();
    let batch = vec![up([16500, 500], 800)];

    let refused = prepare_carve(
        &store,
        &CarveRequest::new(&batch, &[]),
        roomy(),
        edit_roomy(),
    );
    assert!(matches!(
        refused,
        Err(CarveError::OutsideLattice {
            position_mm: [16500, 500]
        })
    ));
    assert_eq!(store.revision(), 0, "a refusal mutates nothing");

    let clipped = prepare_carve(
        &store,
        &CarveRequest::new(&batch, &[]).with_bounds(CarveBounds::Clip),
        roomy(),
        edit_roomy(),
    )
    .expect("clipped batch is admissible");
    assert_eq!(clipped.ledger().requested_mm, 800);
    assert_eq!(clipped.ledger().splatted_mm, 400);
    assert_eq!(clipped.ledger().dropped_mm, 400);
    assert_eq!(clipped.ledger().out_of_lattice_samples, 1);
    assert!(clipped.ledger().is_conserved());

    apply_carve(&mut store, clipped).expect("clipped plan applies");
    assert_eq!(height_at(&store, 16, 0), base_height(16, 0) + 200);
    assert_eq!(height_at(&store, 16, 1), base_height(16, 1) + 200);
}

/// Each of the four admission dimensions refuses on its own and leaves the store
/// untouched, so a caller learns which budget to raise.
#[test]
fn a_carve_refuses_each_budget_dimension() {
    let store = face_store();
    let batch = vec![up([1500, 2500], 800), down([6000, 2000], 400)];
    let before = store.state_fingerprint();

    let sample_limited = prepare_carve(
        &store,
        &CarveRequest::new(&batch, &[]),
        CarveLimits::new(1, 1 << 16, 1 << 24, 1 << 30),
        edit_roomy(),
    );
    assert!(matches!(
        sample_limited,
        Err(CarveError::SampleLimit {
            samples: 2,
            limit: 1
        })
    ));

    let grid_limited = prepare_carve(
        &store,
        &CarveRequest::new(&batch[..1], &[]),
        CarveLimits::new(1 << 16, 1, 1 << 24, 1 << 30),
        edit_roomy(),
    );
    assert!(matches!(
        grid_limited,
        Err(CarveError::GridLimit {
            points: 2,
            limit: 1
        })
    ));

    let work_limited = prepare_carve(
        &store,
        &CarveRequest::new(&batch[..1], &[]),
        CarveLimits::new(1 << 16, 1 << 16, 4, 1 << 30),
        edit_roomy(),
    );
    assert!(matches!(
        work_limited,
        Err(CarveError::WorkLimit {
            work_units: 5,
            limit: 4
        })
    ));

    let byte_limited = prepare_carve(
        &store,
        &CarveRequest::new(&batch[..1], &[]),
        CarveLimits::new(1 << 16, 1 << 16, 1 << 24, 160),
        edit_roomy(),
    );
    assert!(matches!(
        byte_limited,
        Err(CarveError::ByteLimit {
            bytes: 200,
            limit: 160
        })
    ));
    assert_eq!(store.state_fingerprint(), before);
}

/// A delta that contradicts its kind is refused at construction, and a zero delta is
/// refused as empty: the sample type carries the sign convention so the carve pass
/// never has to guess.
#[test]
fn a_carve_refuses_a_sample_with_the_wrong_sign() {
    assert!(matches!(
        CarveSample::erosion([0, 0], 5),
        Err(CarveError::SampleSign { delta_mm: 5 })
    ));
    assert!(matches!(
        CarveSample::deposition([0, 0], -5),
        Err(CarveError::SampleSign { delta_mm: -5 })
    ));
    assert!(matches!(
        CarveSample::new(CarveSampleKind::Erosion, [0, 0], 0),
        Err(CarveError::EmptySample)
    ));
}

/// A reach needs two points, a positive width and a non-zero length, because a
/// station walk over a degenerate polyline has no direction to be monotone in.
#[test]
fn a_carve_refuses_an_unusable_reach() {
    assert!(matches!(
        CarveReach::new(&[[0, 0]], 1000),
        Err(CarveError::InvalidReach)
    ));
    assert!(matches!(
        CarveReach::new(&[[0, 0], [1000, 0]], 0),
        Err(CarveError::InvalidReach)
    ));
    assert!(matches!(
        CarveReach::new(&[[500, 500], [500, 500]], 1000),
        Err(CarveError::InvalidReach)
    ));
}

/// A touched lattice sample whose owner tile is not loaded is named rather than
/// skipped: the carve never invents elevation for a tile the store does not hold.
#[test]
fn a_carve_refuses_a_missing_owner_tile() {
    let store = block_store();
    let batch = vec![up([9000, 9000], 100)];
    let refused = prepare_carve(
        &store,
        &CarveRequest::new(&batch, &[]),
        roomy(),
        edit_roomy(),
    );
    assert!(matches!(
        refused,
        Err(CarveError::MissingTile { tile: missing }) if missing == tile(2, 2)
    ));
    assert_eq!(store.revision(), 0);
}

/// Two loaded owners that disagree about the sample they share are a corrupted
/// store, not a carve input: the pass reports both elevations instead of picking one.
#[test]
fn a_carve_refuses_disagreeing_owners() {
    let mut store = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("fixture store is valid");
    store
        .insert_heights(tile(0, 0), &tile_base(0, 0))
        .expect("fixture tile loads");
    // The right-hand tile holds its border column 500 mm higher than its neighbour.
    let mut shifted = tile_base(1, 0);
    for z in 0..SPE {
        shifted[(z * SPE) as usize] += 500;
    }
    store
        .insert_heights(tile(1, 0), &shifted)
        .expect("fixture tile loads");

    let batch = vec![up([4000, 2000], 300)];
    let refused = prepare_carve(
        &store,
        &CarveRequest::new(&batch, &[]),
        roomy(),
        edit_roomy(),
    );
    assert!(matches!(
        refused,
        Err(CarveError::BorderSampleMismatch {
            position_mm: [4000, 2000],
            previous_mm: 1300,
            height_mm: 800,
        })
    ));
}

/// A plan prepared against one revision cannot be committed against another: the
/// stale write is refused before any sample lands, and so is a second revert of the
/// same commit.
#[test]
fn a_stale_carve_plan_is_refused() {
    let mut store = face_store();
    let first_batch = vec![up([1000, 1000], 200)];
    let second_batch = vec![up([2000, 2000], 300)];
    let first = prepare_carve(
        &store,
        &CarveRequest::new(&first_batch, &[]),
        roomy(),
        edit_roomy(),
    )
    .expect("first batch is admissible");
    let second = prepare_carve(
        &store,
        &CarveRequest::new(&second_batch, &[]),
        roomy(),
        edit_roomy(),
    )
    .expect("second batch is admissible");

    let commit = apply_carve(&mut store, first).expect("first plan applies");
    assert_eq!(store.revision(), 1);
    let refused = apply_carve(&mut store, second);
    assert!(matches!(
        refused,
        Err(CarveError::Edit(HeightEditError::StalePlan {
            expected: 0,
            actual: 1
        }))
    ));
    assert_eq!(height_at(&store, 2, 2), base_height(2, 2));

    revert_carve(&mut store, &commit).expect("commit reverts");
    let twice = revert_carve(&mut store, &commit);
    assert!(matches!(
        twice,
        Err(CarveError::Edit(HeightEditError::StaleCommit {
            expected: 1,
            actual: 2
        }))
    ));
}
