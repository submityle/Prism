//! Invariants of the simulation → terrain carve bridge.
//!
//! The fixture is the same integer field the terrain write suite uses: one cube
//! face at level two, four cells per tile edge, one metre of spacing, sample
//! `(gx, gz)` at `100 * (gx + 2 * gz)` millimetres, so every expected number
//! below can be redone by hand. `loaded_store` holds a 2x2 block of tiles
//! (global samples `0..=8`) and `fully_loaded_store` holds all sixteen tiles
//! (global `0..=16`), so both the interior border and the face border are
//! testable.
//!
//! What these tests pin down:
//!
//! * a sample inside one tile writes one sample and one tile;
//! * the cell → lattice mapping round-trips through the terrain lattice's own
//!   `sample_position_mm` for every tile and local index, and a node-aligned
//!   batch produces exactly the write set `river_carve` produces;
//! * a sample on an interior tile border is owned by both tiles and reaches the
//!   seams list, while a sample on the face border lands on the last tile at
//!   local index `side_len` and produces cross-face seams;
//! * several deltas on one sample merge order-independently, and a merge that
//!   cancels to zero writes nothing and is counted;
//! * an out-of-lattice position and an unloaded owner tile are refused by
//!   default and skipped-and-counted under `Skip`, never silently dropped;
//! * all four budgets refuse at one unit short and leave the heightfield and the
//!   report lists bit-for-bit unchanged, and so do the terrain edit limits;
//! * apply is revertible to the exact pre-image and two runs are bit-for-bit
//!   identical in report, heights and invalidation lists;
//! * a tick's voxel mass converts to millimetres through the declared layout,
//!   and a cancelled column is counted rather than invented.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    apply_carve_bridge, carves_from_tick, lattice_sample_index, lattice_sample_owners,
    prepare_carve_bridge, revert_carve_bridge, CarveBridgeConfig, CarveBridgeError,
    CarveBridgeInvalidation, CarveBridgeLimits, CarveBridgePlan, CarveBridgePolicy,
    CarveCellLayout, SurfaceDelta, SurfaceDeltaKind,
};
use prism_world_sim::{CellCoord, SedimentDeposit, SedimentTransport, SimulationDelta, VoxelDelta};
use prism_world_terrain::{
    apply_carve, prepare_carve, CarveLimits, CarveRequest, CarveSample, CarveSampleKind, CubeFace,
    HeightEditError, HeightEditLattice, HeightEditLimits, HeightfieldEditStore, TileEdge, TileKey,
};

/// The cube face every fixture lives on.
const FACE: CubeFace = CubeFace::PositiveX;
/// LOD level of the fixture lattice: `2^2 + 1 == 5` samples per tile edge.
const LEVEL: u8 = 2;
/// Sample spacing in millimetres.
const SPACING_MM: u32 = 1_000;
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

/// The base field in one tile's local indices, `z` outer and `x` inner.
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

/// Loads every tile of the face, so global indices up to `16` are resident.
fn fully_loaded_store() -> HeightfieldEditStore {
    let mut store = store();
    for y in 0..SIDE {
        for x in 0..SIDE {
            store
                .insert_heights(tile(x, y), &tile_base(x, y))
                .expect("fixture tile loads");
        }
    }
    store
}

/// Terrain edit limits that admit the fixture batches.
fn roomy() -> HeightEditLimits {
    HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
}

/// The millimetre position of a global lattice sample.
fn sample_mm(global_x: u32, global_z: u32) -> [i64; 2] {
    [
        i64::from(global_x) * i64::from(SPACING_MM),
        i64::from(global_z) * i64::from(SPACING_MM),
    ]
}

/// A valid erosion sample at a global lattice sample.
fn eroded(global_x: u32, global_z: u32, delta_mm: i32) -> CarveSample {
    CarveSample::erosion(sample_mm(global_x, global_z), delta_mm).expect("sample is valid")
}

/// A valid deposition sample at a global lattice sample.
fn built_up(global_x: u32, global_z: u32, delta_mm: i32) -> CarveSample {
    CarveSample::deposition(sample_mm(global_x, global_z), delta_mm).expect("sample is valid")
}

/// Reads one global lattice sample out of a loaded block.
fn height_at(store: &HeightfieldEditStore, global_x: u32, global_z: u32) -> i64 {
    store
        .height_mm(
            tile(global_x / SIDE, global_z / SIDE),
            [global_x % SIDE, global_z % SIDE],
        )
        .expect("sample is resident")
}

/// Asserts every resident sample of the 2x2 block still carries the base field.
fn assert_block_is_base(store: &HeightfieldEditStore) {
    for tile_y in 0..2u32 {
        for tile_x in 0..2u32 {
            let tile = tile(tile_x, tile_y);
            for z in 0..SPE {
                for x in 0..SPE {
                    assert_eq!(
                        store.height_mm(tile, [x, z]).expect("sample is resident"),
                        base_height(tile_x * SIDE + x, tile_y * SIDE + z),
                        "{tile:?} sample [{x}, {z}] is not the base height"
                    );
                }
            }
        }
    }
}

/// Prepares a batch with the fixture budget.
fn prepare(
    store: &HeightfieldEditStore,
    samples: &[CarveSample],
    config: CarveBridgeConfig,
) -> Result<CarveBridgePlan, CarveBridgeError> {
    prepare_carve_bridge(store, samples, config, CarveBridgeLimits::roomy(), roomy())
}

/// Prepares a batch that must succeed.
fn planned(store: &HeightfieldEditStore, samples: &[CarveSample]) -> CarveBridgePlan {
    prepare(store, samples, CarveBridgeConfig::rejecting()).expect("batch is admissible")
}

/// Whether the invalidation lists name one tile edge as stale.
fn has_seam(invalidation: &CarveBridgeInvalidation, tile: TileKey, edge: TileEdge) -> bool {
    invalidation
        .seams()
        .iter()
        .any(|seam| seam.tile() == tile && seam.edge() == edge)
}

/// A one-to-one cell layout: one-metre cells centred on the face origin.
fn layout() -> CarveCellLayout {
    CarveCellLayout::one_to_one()
}

/// One voxel delta that removed `removed_mass` from a cell.
fn voxel(cell: CellCoord, removed_mass: u32) -> VoxelDelta {
    VoxelDelta {
        coord: cell,
        material: 1,
        hardness: 32,
        before_mass: removed_mass,
        after_mass: 0,
        removed_mass,
    }
}

/// One deposit record of `mass` at a cell.
fn deposit(cell: CellCoord, mass: u32) -> SedimentDeposit {
    SedimentDeposit {
        coord: cell,
        mass,
        nutrient: 0,
    }
}

/// A tick whose only persistent changes are the given voxel deltas.
fn tick(voxels: Vec<VoxelDelta>) -> SimulationDelta {
    let mut delta = SimulationDelta::default();
    delta.tick = 7;
    delta.voxel_deltas = voxels;
    delta
}

/// A transport record whose only content is the given deposits.
fn transport(deposits: Vec<SedimentDeposit>) -> SedimentTransport {
    SedimentTransport {
        deposits,
        ..SedimentTransport::default()
    }
}

/// A sample on one tile writes one sample into that tile and nowhere else.
#[test]
fn a_sample_inside_one_tile_writes_one_tile() {
    let store = loaded_store();
    let plan = planned(&store, &[eroded(1, 1, -30)]);
    let stats = plan.stats();
    assert_eq!(stats.samples(), 1);
    assert_eq!(stats.merged_records(), 1);
    assert_eq!(stats.merged_cells(), 1);
    assert_eq!(stats.written_cells(), 1);
    assert_eq!(stats.written_samples(), 1);
    assert_eq!(stats.skipped(), 0);
    assert_eq!(stats.tiles(), 1);
    assert_eq!(stats.bricks(), 1);
    assert_eq!(stats.seams(), 0);
    assert_eq!(stats.collision_tiles(), 1);
    assert_eq!(stats.nav_tiles(), 1);
    assert!(stats.is_conserved());
    assert_eq!(plan.invalidation().tiles(), &[tile(0, 0)]);
    assert_eq!(plan.invalidation().collision_tiles(), &[tile(0, 0)]);
    assert!(!plan.is_empty());
}

/// The one-tile write lands on the sample the position names, and applying it
/// changes exactly that sample.
#[test]
fn a_single_write_lands_on_the_named_sample() {
    let mut store = loaded_store();
    let plan = planned(&store, &[eroded(1, 1, -30)]);
    let commit = apply_carve_bridge(&mut store, plan).expect("the plan is applicable");
    assert_eq!(commit.revision(), Some(1));
    assert_eq!(height_at(&store, 1, 1), base_height(1, 1) - 30);
    assert_eq!(height_at(&store, 0, 0), base_height(0, 0));
    assert_eq!(height_at(&store, 2, 1), base_height(2, 1));
}

/// Two samples in one tile become two writes into one tile entry.
#[test]
fn two_samples_in_one_tile_share_the_tile_entry() {
    let store = loaded_store();
    let plan = planned(&store, &[eroded(1, 1, -30), built_up(2, 2, 10)]);
    let stats = plan.stats();
    assert_eq!(stats.written_cells(), 2);
    assert_eq!(stats.written_samples(), 2);
    assert_eq!(stats.tiles(), 1);
    assert_eq!(stats.bricks(), 1);
    assert_eq!(stats.seams(), 0);
    assert!(stats.is_conserved());
}

/// A sample on an interior tile border is owned by both tiles, at the shared
/// local index, and both names round-trip to the same millimetre position.
#[test]
fn an_interior_border_sample_is_owned_by_both_tiles() {
    let owners = lattice_sample_owners(lattice(), [4, 1]).expect("index is in the lattice");
    assert_eq!(owners.len(), 2);
    assert_eq!(owners.tile(0), Some(tile(1, 0)));
    assert_eq!(owners.index(0), Some([0, 1]));
    assert_eq!(owners.tile(1), Some(tile(0, 0)));
    assert_eq!(owners.index(1), Some([4, 1]));
    for slot in 0..owners.len() {
        let tile = owners.tile(slot).expect("slot is filled");
        let index = owners.index(slot).expect("slot is filled");
        assert_eq!(
            lattice()
                .sample_position_mm(tile, index)
                .expect("owner sample is valid"),
            sample_mm(4, 1)
        );
    }
}

/// A write across an interior border reaches both tiles and the seam between
/// them, in both directions.
#[test]
fn a_border_write_reaches_both_tiles_and_the_seam() {
    let mut store = loaded_store();
    let plan = planned(&store, &[eroded(4, 1, -30)]);
    let stats = plan.stats();
    assert_eq!(stats.written_cells(), 1);
    assert_eq!(stats.written_samples(), 2);
    assert_eq!(stats.tiles(), 2);
    assert_eq!(stats.bricks(), 2);
    assert_eq!(stats.seams(), 2);
    assert_eq!(stats.collision_tiles(), 2);
    assert_eq!(stats.nav_tiles(), 2);
    assert!(stats.is_conserved());
    let invalidation = plan.invalidation();
    assert_eq!(invalidation.tiles(), &[tile(0, 0), tile(1, 0)]);
    assert!(has_seam(invalidation, tile(0, 0), TileEdge::East));
    assert!(has_seam(invalidation, tile(1, 0), TileEdge::West));
    assert!(!invalidation.crosses_faces());
    assert!(!invalidation.has_unloaded_neighbor());
    let commit = apply_carve_bridge(&mut store, plan).expect("the plan is applicable");
    assert_eq!(commit.stats().seams(), 2);
    assert_eq!(height_at(&store, 4, 1), base_height(4, 1) - 30);
    assert_eq!(
        store
            .height_mm(tile(1, 0), [0, 1])
            .expect("owner is resident"),
        base_height(4, 1) - 30
    );
}

/// A sample on the face border belongs to the last tile inside the face at local
/// index `side_len`, and the face edges it reaches are cross-face seams.
#[test]
fn a_face_border_sample_lands_on_the_last_tile() {
    let store = fully_loaded_store();
    let owners = lattice_sample_owners(lattice(), [16, 16]).expect("index is in the lattice");
    assert_eq!(owners.len(), 1);
    assert_eq!(owners.tile(0), Some(tile(3, 3)));
    assert_eq!(owners.index(0), Some([4, 4]));
    let plan = planned(&store, &[eroded(16, 16, -40)]);
    let invalidation = plan.invalidation();
    assert_eq!(plan.stats().tiles(), 1);
    assert_eq!(invalidation.tiles(), &[tile(3, 3)]);
    assert!(has_seam(invalidation, tile(3, 3), TileEdge::East));
    assert!(has_seam(invalidation, tile(3, 3), TileEdge::North));
    assert!(invalidation.crosses_faces());
    assert!(invalidation.has_unloaded_neighbor());
}

/// Every tile-local index maps to one global sample, snaps back to that same
/// sample, and counts the tile itself among the sample's owners.
///
/// This is the pin against the terrain lattice: if the bridge's rounding or its
/// ownership rule ever drifts from `sample_position_mm`, a pair below disagrees.
#[test]
fn the_cell_to_lattice_mapping_round_trips() {
    let lattice = lattice();
    for tile_y in 0..SIDE {
        for tile_x in 0..SIDE {
            let tile = tile(tile_x, tile_y);
            for z in 0..SPE {
                for x in 0..SPE {
                    let position = lattice
                        .sample_position_mm(tile, [x, z])
                        .expect("fixture sample is valid");
                    let global_x = tile_x * SIDE + x;
                    let global_z = tile_y * SIDE + z;
                    assert_eq!(
                        lattice_sample_index(lattice, position).expect("index resolves"),
                        [i64::from(global_x), i64::from(global_z)],
                        "{tile:?} sample [{x}, {z}] at {position:?}"
                    );
                    let owners =
                        lattice_sample_owners(lattice, [i64::from(global_x), i64::from(global_z)])
                            .expect("index is in the lattice");
                    assert!(
                        (1..=4).contains(&owners.len()),
                        "a sample has one to four owners, got {}",
                        owners.len()
                    );
                    let mut named = false;
                    for slot in 0..owners.len() {
                        if owners.tile(slot) == Some(tile) && owners.index(slot) == Some([x, z]) {
                            named = true;
                        }
                    }
                    assert!(named, "{tile:?} sample [{x}, {z}] is not its own owner");
                }
            }
        }
    }
}

/// A node-aligned batch writes exactly what `river_carve` writes for the same
/// samples: the same heights and the same invalidation lists.
#[test]
fn a_node_aligned_batch_matches_prepare_carve() {
    let mut bridged = fully_loaded_store();
    let mut carved = fully_loaded_store();
    let samples = [eroded(1, 1, -30), built_up(4, 1, 20), eroded(2, 3, -10)];

    let plan = planned(&bridged, &samples);
    let commit = apply_carve_bridge(&mut bridged, plan).expect("the plan is applicable");

    let request = CarveRequest::new(&samples, &[]);
    let limits = CarveLimits::new(16, 1 << 16, 1 << 24, 1 << 30);
    let carve_plan =
        prepare_carve(&carved, &request, limits, roomy()).expect("carve admits the batch");
    let carve_invalidation = CarveBridgeInvalidation::from(
        carve_plan
            .edit()
            .expect("the batch changes something")
            .invalidation(),
    );
    assert_eq!(*commit.invalidation(), carve_invalidation);
    apply_carve(&mut carved, carve_plan).expect("the carve plan applies");
    assert_eq!(bridged.state_fingerprint(), carved.state_fingerprint());
}

/// Several deltas on one sample merge into one net move whatever order they
/// arrive in, and the merged move is what lands.
#[test]
fn merged_deltas_are_order_independent() {
    let forward = [eroded(1, 1, -40), built_up(1, 1, 10), built_up(1, 1, 5)];
    let backward = [built_up(1, 1, 5), built_up(1, 1, 10), eroded(1, 1, -40)];
    let mut first = loaded_store();
    let mut second = loaded_store();
    let first_plan = planned(&first, &forward);
    let second_plan = planned(&second, &backward);
    assert_eq!(first_plan.stats(), second_plan.stats());
    assert_eq!(first_plan.fingerprint(), second_plan.fingerprint());
    assert_eq!(first_plan.invalidation(), second_plan.invalidation());
    assert_eq!(first_plan.stats().merged_cells(), 1);
    assert_eq!(first_plan.stats().written_cells(), 1);
    assert_eq!(first_plan.stats().written_samples(), 1);
    let first_commit = apply_carve_bridge(&mut first, first_plan).expect("plan applies");
    let second_commit = apply_carve_bridge(&mut second, second_plan).expect("plan applies");
    assert_eq!(first_commit.stats(), second_commit.stats());
    assert_eq!(height_at(&first, 1, 1), base_height(1, 1) - 25);
    assert_eq!(first.state_fingerprint(), second.state_fingerprint());
}

/// A merge that cancels to zero writes nothing, is counted, and leaves the store
/// untouched.
#[test]
fn a_cancelled_merge_writes_nothing_and_is_counted() {
    let mut store = loaded_store();
    let before = store.state_fingerprint();
    let plan = planned(&store, &[eroded(1, 1, -10), built_up(1, 1, 10)]);
    assert_eq!(plan.stats().merged_records(), 2);
    assert_eq!(plan.stats().merged_cells(), 1);
    assert_eq!(plan.stats().net_zero_cells(), 1);
    assert_eq!(plan.stats().written_cells(), 0);
    assert_eq!(plan.stats().written_samples(), 0);
    assert!(plan.stats().is_conserved());
    assert!(plan.is_empty());
    assert!(plan.invalidation().is_empty());
    let commit = apply_carve_bridge(&mut store, plan).expect("an empty plan applies");
    assert_eq!(commit.revision(), None);
    assert_eq!(store.state_fingerprint(), before);
}

/// A move under the configured resolution is skipped and counted, not rounded
/// into a write.
#[test]
fn the_resolution_skips_sub_threshold_moves() {
    let store = loaded_store();
    let config = CarveBridgeConfig::new(CarveBridgePolicy::Reject, 10);
    let plan = prepare(&store, &[eroded(1, 1, -9)], config).expect("batch is admissible");
    assert_eq!(plan.stats().skipped_below_resolution(), 1);
    assert_eq!(plan.stats().written_cells(), 0);
    assert!(plan.stats().is_conserved());
    assert!(plan.is_empty());
    let plan = prepare(&store, &[eroded(1, 1, -10)], config).expect("batch is admissible");
    assert_eq!(plan.stats().skipped_below_resolution(), 0);
    assert_eq!(plan.stats().written_cells(), 1);
}

/// A position outside the face is refused by default and named exactly.
#[test]
fn an_out_of_lattice_sample_is_refused_by_default() {
    let store = loaded_store();
    let before = store.state_fingerprint();
    let error = prepare(
        &store,
        &[CarveSample::erosion([17_000, 1_000], -10).expect("sample is valid")],
        CarveBridgeConfig::rejecting(),
    )
    .expect_err("the sample is outside the face");
    assert_eq!(
        error,
        CarveBridgeError::OutOfLattice {
            index: [17, 1],
            face_side: 16,
        }
    );
    assert_eq!(store.state_fingerprint(), before);
}

/// Under `Skip` the same position is counted and the rest of the batch lands.
#[test]
fn an_out_of_lattice_sample_is_skipped_and_counted() {
    let mut store = loaded_store();
    let samples = [
        CarveSample::erosion([17_000, 1_000], -10).expect("sample is valid"),
        eroded(1, 1, -30),
    ];
    let plan = prepare(&store, &samples, CarveBridgeConfig::skipping())
        .expect("the rest of the batch is admissible");
    assert_eq!(plan.stats().skipped_out_of_lattice(), 1);
    assert_eq!(plan.stats().skipped(), 1);
    assert_eq!(plan.stats().written_cells(), 1);
    assert!(plan.stats().is_conserved());
    apply_carve_bridge(&mut store, plan).expect("the plan applies");
    assert_eq!(height_at(&store, 1, 1), base_height(1, 1) - 30);
    assert_eq!(height_at(&store, 2, 1), base_height(2, 1));
}

/// A sample whose owner tile is not resident is refused by default.
#[test]
fn an_unloaded_owner_tile_is_refused_by_default() {
    let store = loaded_store();
    let before = store.state_fingerprint();
    let error = prepare(
        &store,
        &[eroded(10, 1, -10)],
        CarveBridgeConfig::rejecting(),
    )
    .expect_err("tile (2, 0) is not loaded");
    assert_eq!(error, CarveBridgeError::MissingTile { tile: tile(2, 0) });
    assert_eq!(store.state_fingerprint(), before);
}

/// Under `Skip` an unloaded owner is counted, and the resident part of the batch
/// still lands: a partially resident owner set is never written for one side
/// only.
#[test]
fn an_unloaded_owner_tile_is_skipped_and_counted() {
    let mut store = loaded_store();
    let samples = [eroded(10, 1, -10), eroded(1, 1, -30)];
    let plan = prepare(&store, &samples, CarveBridgeConfig::skipping())
        .expect("the resident sample is admissible");
    assert_eq!(plan.stats().skipped_missing_tile(), 1);
    assert_eq!(plan.stats().written_cells(), 1);
    assert_eq!(plan.stats().written_samples(), 1);
    assert_eq!(plan.invalidation().tiles(), &[tile(0, 0)]);
    apply_carve_bridge(&mut store, plan).expect("the plan applies");
    assert_eq!(height_at(&store, 1, 1), base_height(1, 1) - 30);
}

/// The sample budget refuses one sample short and leaves the store unchanged; the
/// exact budget admits.
#[test]
fn the_sample_budget_refuses_one_short() {
    let store = loaded_store();
    let samples = [eroded(1, 1, -30), built_up(4, 1, 20)];
    let needed = planned(&store, &samples).stats().samples();
    assert_eq!(needed, 2);
    let before = store.state_fingerprint();
    let limits =
        CarveBridgeLimits::new(needed - 1, 1 << 16, 1 << 24, 1 << 30).expect("the budget is valid");
    let error = prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect_err("one sample short is refused");
    assert_eq!(
        error,
        CarveBridgeError::SampleLimit {
            samples: needed,
            limit: needed - 1,
        }
    );
    assert_eq!(store.state_fingerprint(), before);
    let limits =
        CarveBridgeLimits::new(needed, 1 << 16, 1 << 24, 1 << 30).expect("the budget is valid");
    prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect("the exact budget admits");
}

/// The write budget refuses one write short: a border sample needs two writes, so
/// this dimension is not the sample count.
#[test]
fn the_write_budget_refuses_one_short() {
    let store = loaded_store();
    let samples = [eroded(4, 1, -30)];
    let needed = planned(&store, &samples).stats().written_samples();
    assert_eq!(needed, 2);
    let before = store.state_fingerprint();
    let limits =
        CarveBridgeLimits::new(1 << 16, needed - 1, 1 << 24, 1 << 30).expect("the budget is valid");
    let error = prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect_err("one write short is refused");
    match error {
        CarveBridgeError::WriteLimit { writes, limit } => {
            assert_eq!(limit, needed - 1);
            assert!(writes > limit, "refusal reports the need, got {writes}");
        }
        other => panic!("expected a write-limit refusal, got {other:?}"),
    }
    assert_eq!(store.state_fingerprint(), before);
    let limits =
        CarveBridgeLimits::new(1 << 16, needed, 1 << 24, 1 << 30).expect("the budget is valid");
    prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect("the exact budget admits");
}

/// The work budget refuses one work unit short.
#[test]
fn the_work_budget_refuses_one_short() {
    let store = loaded_store();
    let samples = [eroded(1, 1, -30), built_up(2, 2, 10)];
    let needed = planned(&store, &samples).stats().work_units();
    let before = store.state_fingerprint();
    let limits =
        CarveBridgeLimits::new(1 << 16, 1 << 16, needed - 1, 1 << 30).expect("the budget is valid");
    let error = prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect_err("one work unit short is refused");
    match error {
        CarveBridgeError::WorkLimit { work_units, limit } => {
            assert_eq!(limit, needed - 1);
            assert!(
                work_units > limit,
                "refusal reports the need, got {work_units}"
            );
        }
        other => panic!("expected a work-limit refusal, got {other:?}"),
    }
    assert_eq!(store.state_fingerprint(), before);
    let limits =
        CarveBridgeLimits::new(1 << 16, 1 << 16, needed, 1 << 30).expect("the budget is valid");
    prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect("the exact budget admits");
}

/// The byte budget refuses one byte short.
#[test]
fn the_byte_budget_refuses_one_short() {
    let store = loaded_store();
    let samples = [eroded(1, 1, -30), built_up(4, 1, 20)];
    let needed = planned(&store, &samples).stats().peak_bytes();
    let before = store.state_fingerprint();
    let limits =
        CarveBridgeLimits::new(1 << 16, 1 << 16, 1 << 24, needed - 1).expect("the budget is valid");
    let error = prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect_err("one byte short is refused");
    match error {
        CarveBridgeError::ByteLimit { bytes, limit } => {
            assert_eq!(limit, needed - 1);
            assert!(bytes > limit, "refusal reports the need, got {bytes}");
        }
        other => panic!("expected a byte-limit refusal, got {other:?}"),
    }
    assert_eq!(store.state_fingerprint(), before);
    let limits =
        CarveBridgeLimits::new(1 << 16, 1 << 16, 1 << 24, needed).expect("the budget is valid");
    prepare_carve_bridge(
        &store,
        &samples,
        CarveBridgeConfig::rejecting(),
        limits,
        roomy(),
    )
    .expect("the exact budget admits");
}

/// The terrain edit limits refuse the batch and leave the store unchanged.
#[test]
fn the_terrain_edit_limits_refuse_before_any_change() {
    let store = loaded_store();
    let before = store.state_fingerprint();
    let tight = HeightEditLimits::new(1, 1, 1, 1);
    let error = prepare_carve_bridge(
        &store,
        &[eroded(1, 1, -30)],
        CarveBridgeConfig::rejecting(),
        CarveBridgeLimits::roomy(),
        tight,
    )
    .expect_err("the edit limits are too tight");
    match error {
        CarveBridgeError::Edit(_) => {}
        other => panic!("expected the edit layer to refuse, got {other:?}"),
    }
    assert_eq!(store.state_fingerprint(), before);
}

/// A plan prepared against an older revision is refused and changes nothing.
#[test]
fn a_stale_plan_changes_nothing() {
    let mut store = loaded_store();
    let samples = [eroded(1, 1, -30)];
    let first = planned(&store, &samples);
    let second = planned(&store, &samples);
    apply_carve_bridge(&mut store, first).expect("the first plan applies");
    let after = store.state_fingerprint();
    let error = apply_carve_bridge(&mut store, second).expect_err("the second plan is stale");
    match error {
        CarveBridgeError::Edit(HeightEditError::StalePlan { .. }) => {}
        other => panic!("expected a stale-plan refusal, got {other:?}"),
    }
    assert_eq!(store.state_fingerprint(), after);
}

/// Reverting a commit restores the exact pre-image.
#[test]
fn apply_then_revert_restores_the_exact_preimage() {
    let mut store = loaded_store();
    let before = store.state_fingerprint();
    let samples = [eroded(4, 1, -30), built_up(2, 2, 15)];
    let plan = planned(&store, &samples);
    let written = plan.stats().written_samples();
    let commit = apply_carve_bridge(&mut store, plan).expect("the plan applies");
    assert_ne!(store.state_fingerprint(), before);
    assert_eq!(commit.revision(), Some(1));
    let revert = revert_carve_bridge(&mut store, &commit).expect("the commit is revertible");
    assert_eq!(revert.restored_samples(), written);
    assert_block_is_base(&store);
    assert_ne!(before, 0);
}

/// Two runs of the same input produce the same report, the same heights and the
/// same lists.
#[test]
fn two_runs_are_bit_for_bit_identical() {
    let samples = [eroded(1, 1, -30), built_up(4, 1, 20), eroded(3, 4, -12)];
    let mut first = fully_loaded_store();
    let mut second = fully_loaded_store();
    let first_plan = planned(&first, &samples);
    let second_plan = planned(&second, &samples);
    assert_eq!(first_plan.stats(), second_plan.stats());
    assert_eq!(first_plan.fingerprint(), second_plan.fingerprint());
    assert_eq!(first_plan.invalidation(), second_plan.invalidation());
    let first_commit = apply_carve_bridge(&mut first, first_plan).expect("plan applies");
    let second_commit = apply_carve_bridge(&mut second, second_plan).expect("plan applies");
    assert_eq!(first_commit.stats(), second_commit.stats());
    assert_eq!(first_commit.invalidation(), second_commit.invalidation());
    assert_eq!(first.state_fingerprint(), second.state_fingerprint());
    assert_eq!(first_commit.revision(), second_commit.revision());
}

/// An empty batch is a clean no-op: no edit, no lists, no revision.
#[test]
fn an_empty_batch_is_a_clean_no_op() {
    let mut store = loaded_store();
    let before = store.state_fingerprint();
    let plan = planned(&store, &[]);
    assert_eq!(plan.stats().samples(), 0);
    assert!(plan.stats().is_conserved());
    assert!(plan.is_empty());
    assert!(plan.invalidation().is_empty());
    assert_eq!(plan.edit(), None);
    let commit = apply_carve_bridge(&mut store, plan).expect("an empty plan applies");
    assert_eq!(commit.edit(), None);
    assert_eq!(commit.revision(), None);
    assert!(commit.invalidation().is_empty());
    assert_eq!(store.state_fingerprint(), before);
}

/// The commit publishes all five lists, and their lengths are the reported ones.
#[test]
fn the_commit_publishes_all_five_lists() {
    let mut store = loaded_store();
    let plan = planned(&store, &[eroded(4, 1, -30)]);
    let stats = plan.stats().clone();
    let commit = apply_carve_bridge(&mut store, plan).expect("the plan applies");
    let invalidation = commit.invalidation();
    assert_eq!(invalidation.tiles().len(), stats.tiles());
    assert_eq!(invalidation.bricks().len(), stats.bricks());
    assert_eq!(invalidation.seams().len(), stats.seams());
    assert_eq!(
        invalidation.collision_tiles().len(),
        stats.collision_tiles()
    );
    assert_eq!(invalidation.nav_tiles().len(), stats.nav_tiles());
    for list in [
        !invalidation.tiles().is_empty(),
        !invalidation.bricks().is_empty(),
        !invalidation.seams().is_empty(),
        !invalidation.collision_tiles().is_empty(),
        !invalidation.nav_tiles().is_empty(),
    ] {
        assert!(list, "a border write must publish every list");
    }
}

/// The tick's voxel mass and deposit mass become millimetres through the declared
/// layout, with same-column records merged first.
#[test]
fn tick_masses_convert_to_millimetres() {
    let delta = tick(vec![
        voxel(CellCoord::new(2, 0, 1), 3),
        voxel(CellCoord::new(2, 7, 1), 2),
    ]);
    let coupling = transport(vec![deposit(CellCoord::new(1, 0, 1), 4)]);
    let batch = carves_from_tick(
        &delta,
        Some(&coupling),
        layout(),
        CarveBridgeLimits::roomy(),
    )
    .expect("the tick converts");
    assert_eq!(batch.sources(), 3);
    assert_eq!(batch.columns(), 2);
    assert_eq!(batch.cells(), 2);
    assert_eq!(batch.zero_cells(), 0);
    assert!(batch.is_conserved());
    let samples = batch.samples();
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0].kind(), CarveSampleKind::Deposition);
    assert_eq!(samples[0].position_mm(), [1_000, 1_000]);
    assert_eq!(samples[0].delta_mm(), 4);
    assert_eq!(samples[1].kind(), CarveSampleKind::Erosion);
    assert_eq!(samples[1].position_mm(), [2_000, 1_000]);
    assert_eq!(samples[1].delta_mm(), -5);
}

/// A column whose erosion and deposition cancel produces no sample and is
/// counted; the batch still reconciles.
#[test]
fn a_cancelled_column_is_counted() {
    let delta = tick(vec![voxel(CellCoord::new(1, 0, 1), 4)]);
    let coupling = transport(vec![deposit(CellCoord::new(1, 0, 1), 4)]);
    let batch = carves_from_tick(
        &delta,
        Some(&coupling),
        layout(),
        CarveBridgeLimits::roomy(),
    )
    .expect("the tick converts");
    assert_eq!(batch.sources(), 2);
    assert_eq!(batch.columns(), 1);
    assert_eq!(batch.cells(), 0);
    assert_eq!(batch.zero_cells(), 1);
    assert!(batch.is_empty());
    assert!(batch.is_conserved());
}

/// The tick conversion refuses a batch over the sample budget before reading it.
#[test]
fn the_tick_conversion_is_budgeted() {
    let delta = tick(vec![
        voxel(CellCoord::new(0, 0, 0), 1),
        voxel(CellCoord::new(1, 0, 0), 1),
    ]);
    let limits = CarveBridgeLimits::new(1, 1 << 16, 1 << 24, 1 << 30).expect("budget is valid");
    let error = carves_from_tick(&delta, None, layout(), limits)
        .expect_err("two records exceed a one-record budget");
    assert_eq!(
        error,
        CarveBridgeError::SampleLimit {
            samples: 2,
            limit: 1,
        }
    );
}

/// A surface delta whose sign contradicts its kind, or that carries nothing, is
/// refused at construction.
#[test]
fn a_surface_delta_with_the_wrong_sign_is_refused() {
    let cell = CellCoord::new(1, 0, 1);
    assert_eq!(
        SurfaceDelta::erosion(cell, 10).expect_err("erosion cannot rise"),
        CarveBridgeError::DeltaSign {
            kind: SurfaceDeltaKind::Erosion,
            delta_mm: 10,
        }
    );
    assert_eq!(
        SurfaceDelta::deposition(cell, -10).expect_err("deposition cannot fall"),
        CarveBridgeError::DeltaSign {
            kind: SurfaceDeltaKind::Deposition,
            delta_mm: -10,
        }
    );
    assert!(SurfaceDelta::erosion(cell, 0).is_err());
    let delta = SurfaceDelta::erosion(cell, -12).expect("a falling delta is valid");
    assert_eq!(delta.kind(), SurfaceDeltaKind::Erosion);
    assert_eq!(delta.cell(), cell);
    assert_eq!(delta.delta_mm(), -12);
}

/// A move the height range cannot hold is clamped, counted, and still lands as
/// the maximum.
#[test]
fn the_height_range_clamps_a_move_and_counts_it() {
    let mut store = loaded_store();
    let plan = planned(&store, &[built_up(1, 1, 20_000)]);
    let stats = plan.stats();
    assert_eq!(stats.written_cells(), 1);
    assert_eq!(stats.clamped_cells(), 1);
    assert_eq!(
        stats.clamped_mm_total(),
        10_000 - (base_height(1, 1) + 20_000)
    );
    assert!(stats.is_conserved());
    apply_carve_bridge(&mut store, plan).expect("the plan applies");
    assert_eq!(height_at(&store, 1, 1), 10_000);
}
