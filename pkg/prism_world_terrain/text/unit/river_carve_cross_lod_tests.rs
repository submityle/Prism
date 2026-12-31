//! Cross-LOD river carve tests: reprojection between lattices of different level.
//!
//! Two fixtures are used throughout and they cover *the same physical face*: level
//! 2 at 1000 mm spacing and level 3 at 250 mm spacing, both `4^level * spacing ==
//! 16_000` millimetres along a face edge. A river authored at one level therefore
//! has a physical meaning at the other, which is the whole point of the feature: a
//! reach baked at the LOD of its author must still carve the store of a different
//! LOD as one continuous river.
//!
//! The base field is a function of *fine* (level 3) cell coordinates, so both
//! fixtures sample the same surface and a bed written at one level is comparable,
//! sample by sample, with the bed written at the other.
//!
//! What this file pins down, in the order the implementation has to answer it:
//!
//! * a representable point lands on the nested rail exactly (both directions),
//! * the equal-level path is the seam weld itself, at both levels,
//! * a round trip through another level is bounded by half a target cell, and the
//!   bound is attained rather than vacuous,
//! * the refinement rule is a deterministic integer walk, not an interpolation,
//! * a finer target subdivides and a coarser target aggregates without losing a
//!   cell, and both carve exactly like the nested equal-level equivalent,
//! * an unsupported LOD gap and an exhausted refinement budget are refused before
//!   anything is projected,
//! * one reach stays one river, a collapsed reach is skipped, and two passes are
//!   bit-identical.

use alloc::vec::Vec;

use crate::face_seam::{face_seam_neighbor, FaceEdge};
use crate::river_carve::{
    lattice_walk, project_seam_index, project_seam_index_at_lod, refined_bound,
    CARVE_CROSS_LOD_MAX_DELTA,
};
use crate::{
    apply_carve, prepare_carve, CarveError, CarveFacePoint, CarveFaceReach, CarveLimits,
    CarveReach, CarveRequest, CubeFace, HeightEditLattice, HeightEditLimits, HeightfieldEditStore,
    TileEdge, TileKey,
};

/// The face every store owns, i.e. the face a carve is prepared on.
const FACE: CubeFace = CubeFace::PositiveX;
/// A face that shares an edge with [`FACE`].
const NEIGHBOR: CubeFace = CubeFace::PositiveZ;
/// Quantization step of the fixture payload, in millimetres.
const SCALE_MM: i64 = 10;
/// Elevation range of both fixtures, in millimetres.
const RANGE_MM: [i64; 2] = [-30_000, 30_000];
/// The seam budget every roomy fixture admits.
const SEAM_POINTS: usize = 256;

/// One fixture LOD: a level, and the spacing that keeps the face edge physical.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Lod {
    /// Lattice level.
    level: u8,
    /// Sample spacing in millimetres.
    spacing_mm: u32,
    /// Tiles along one face edge, `2^level`.
    side: u32,
    /// Samples along one tile edge, `side + 1`.
    spe: u32,
    /// Cells along one face edge, `4^level`.
    face_side: u32,
    /// Level 3 cells per cell of this LOD.
    fine_per_cell: u32,
}

/// The coarse fixture: level 2, one kilometre between samples.
const L2: Lod = Lod {
    level: 2,
    spacing_mm: 1000,
    side: 4,
    spe: 5,
    face_side: 16,
    fine_per_cell: 4,
};

/// The fine fixture: level 3, a quarter kilometre between samples.
const L3: Lod = Lod {
    level: 3,
    spacing_mm: 250,
    side: 8,
    spe: 9,
    face_side: 64,
    fine_per_cell: 1,
};

/// The fixture lattice of one LOD, for either face.
fn lattice_at(lod: Lod, face: CubeFace) -> HeightEditLattice {
    HeightEditLattice::new(face, lod.level, lod.spacing_mm, [0, 0], RANGE_MM)
        .expect("fixture lattice is valid")
}

/// The base field, in millimetres, as a function of *fine* cell coordinates.
///
/// `100 * (fine_x + 2 * fine_z)`: the same surface at both fixtures, with a slope
/// of 400 mm per coarse cell along x and 800 mm along z.
fn base_mm(lod: Lod, global_x: u32, global_z: u32) -> i64 {
    let fine_x = global_x * lod.fine_per_cell;
    let fine_z = global_z * lod.fine_per_cell;
    100 * (i64::from(fine_x) + 2 * i64::from(fine_z))
}

/// The base field of one tile, in that tile's local indices.
fn tile_base(lod: Lod, tile_x: u32, tile_z: u32) -> Vec<i64> {
    let mut heights = Vec::with_capacity((lod.spe * lod.spe) as usize);
    for z in 0..lod.spe {
        for x in 0..lod.spe {
            heights.push(base_mm(lod, tile_x * lod.side + x, tile_z * lod.side + z));
        }
    }
    heights
}

/// A tile of `face` at the level of `lod`.
fn tile_at(lod: Lod, face: CubeFace, x: u32, z: u32) -> TileKey {
    TileKey::new(face, lod.level, x, z).expect("fixture tile is valid")
}

/// A store of `face` with the whole face loaded, so no sample falls on a hole.
fn store_at(lod: Lod, face: CubeFace) -> HeightfieldEditStore {
    let mut store =
        HeightfieldEditStore::new(lattice_at(lod, face), SCALE_MM).expect("fixture store is valid");
    for z in 0..lod.side {
        for x in 0..lod.side {
            store
                .insert_heights(tile_at(lod, face, x, z), &tile_base(lod, x, z))
                .expect("fixture tile loads");
        }
    }
    store
}

/// Elevation of a global lattice sample of [`FACE`], read through its owner tile.
fn height_at(lod: Lod, store: &HeightfieldEditStore, global_x: u32, global_z: u32) -> i64 {
    let tile_x = (global_x / lod.side).min(lod.side - 1);
    let tile_z = (global_z / lod.side).min(lod.side - 1);
    let local_x = if global_x == lod.face_side {
        lod.side
    } else {
        global_x % lod.side
    };
    let local_z = if global_z == lod.face_side {
        lod.side
    } else {
        global_z % lod.side
    };
    store
        .height_mm(tile_at(lod, FACE, tile_x, tile_z), [local_x, local_z])
        .expect("fixture sample is loaded")
}

/// Carve limits that admit the fixture batches, seam projection included.
fn roomy() -> CarveLimits {
    CarveLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
        .with_cross_face_points(SEAM_POINTS)
        .with_cross_lod_points(SEAM_POINTS)
}

/// The same limits, with the cross-LOD budget set to an exact figure.
fn roomy_lod(limit: usize) -> CarveLimits {
    CarveLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
        .with_cross_face_points(SEAM_POINTS)
        .with_cross_lod_points(limit)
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

/// Prepares one face-tagged batch on a store of `lod`.
fn prepare(
    store: &HeightfieldEditStore,
    query: &[CarveReach],
    reaches: &[CarveFaceReach],
    limits: CarveLimits,
) -> Result<crate::CarvePlan, CarveError> {
    prepare_carve(
        store,
        &CarveRequest::new(&[], query).with_face_reaches(reaches),
        limits,
        edit_roomy(),
    )
}

/// Prepares one same-level batch on a store of `lod`.
fn prepare_same_level(
    store: &HeightfieldEditStore,
    reaches: &[CarveReach],
    limits: CarveLimits,
) -> Result<crate::CarvePlan, CarveError> {
    prepare_carve(
        store,
        &CarveRequest::new(&[], reaches),
        limits,
        edit_roomy(),
    )
}

/// A reach authored at `lod` on `face` from lattice indices, width in millimetres.
fn face_reach(lod: Lod, face: CubeFace, indices: &[[u32; 2]], width_mm: u32) -> CarveFaceReach {
    let mut points: Vec<CarveFacePoint> = Vec::with_capacity(indices.len());
    for index in indices {
        points.push(CarveFacePoint::at_level(face, lod.level, *index));
    }
    CarveFaceReach::new(&points, width_mm).expect("fixture reach is valid")
}

/// The millimetre position of a lattice index of a store at `lod`.
fn position_of(lod: Lod, index: [u32; 2]) -> [i64; 2] {
    [
        i64::from(index[0]) * i64::from(lod.spacing_mm),
        i64::from(index[1]) * i64::from(lod.spacing_mm),
    ]
}

/// Both fixtures really describe the same physical face edge.
/// The polyline the shipped projection must produce for `points`, built here from the
/// documented rules alone: project every point, then walk every store cell between
/// consecutive projections.
fn walked_positions(store: Lod, points: &[CarveFacePoint]) -> Vec<[i64; 2]> {
    let mut positions: Vec<[i64; 2]> = Vec::new();
    let mut previous: Option<[u32; 2]> = None;
    for point in points {
        let cell = project_seam_index_at_lod(FACE, store.level, store.face_side, *point)
            .expect("fixture point projects");
        let start = match previous {
            Some(previous) => previous,
            None => {
                positions.push(position_of(store, cell));
                previous = Some(cell);
                continue;
            }
        };
        lattice_walk(start, cell, |walked| {
            positions.push(position_of(store, walked))
        })
        .expect("fixture walk admits");
        previous = Some(cell);
    }
    positions
}

#[test]
fn the_two_fixtures_cover_one_physical_face_edge() {
    assert_eq!(
        L2.face_side * L2.spacing_mm,
        L3.face_side * L3.spacing_mm,
        "the fixtures must agree on the face edge, or a LOD change moves the river"
    );
    assert_eq!(
        L2.face_side,
        L3.face_side / 4,
        "level 3 is four cells per cell"
    );
    assert!(
        CARVE_CROSS_LOD_MAX_DELTA >= 1,
        "the fixture pair must be inside the supported gap"
    );
}

/// A fine point that sits on a coarse rail lands on exactly the coarse cell its
/// coarse-authored twin names — no drift, in either axis, on every directed seam.
#[test]
fn a_finer_point_lands_on_the_nested_coarse_cell() {
    let mut checked = 0usize;
    for edge in TileEdge::ALL {
        let far = face_seam_neighbor(FaceEdge::new(FACE, edge)).face();
        for z in 0..=L2.face_side {
            for x in 0..=L2.face_side {
                let coarse = CarveFacePoint::at_level(far, L2.level, [x, z]);
                let fine = CarveFacePoint::at_level(far, L3.level, [x * 4, z * 4]);
                let from_fine = project_seam_index_at_lod(FACE, L2.level, L2.face_side, fine)
                    .expect("projects");
                let from_coarse = project_seam_index_at_lod(FACE, L2.level, L2.face_side, coarse)
                    .expect("projects");
                assert_eq!(
                    from_fine, from_coarse,
                    "the nested fine point {fine:?} disagrees with {coarse:?}"
                );
                assert_eq!(
                    from_fine,
                    project_seam_index(FACE, L2.face_side, coarse).expect("weld maps"),
                    "a representable fine point must agree with the equal-level weld"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 4 * 17 * 17, "every directed seam was covered");
}

/// A coarse point projected onto a lattice one level finer lands on the ×4 rail in
/// both axes: the finer target inherits the coarse weld, scaled.
#[test]
fn a_coarser_point_lands_on_the_nested_fine_rails() {
    let mut checked = 0usize;
    for edge in TileEdge::ALL {
        let far = face_seam_neighbor(FaceEdge::new(FACE, edge)).face();
        for z in 0..=L2.face_side {
            for x in 0..=L2.face_side {
                let coarse = CarveFacePoint::at_level(far, L2.level, [x, z]);
                let sealess = project_seam_index(FACE, L2.face_side, coarse).expect("weld maps");
                let fine = project_seam_index_at_lod(FACE, L3.level, L3.face_side, coarse)
                    .expect("projects");
                assert_eq!(
                    fine,
                    [sealess[0] * 4, sealess[1] * 4],
                    "coarse point {coarse:?} must land on the nested fine rail"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 4 * 17 * 17, "every directed seam was covered");
}

/// The LOD-aware point map is the equal-level map when the levels match: one
/// implementation, two entry points, no second code path to drift.
#[test]
fn the_equal_level_path_is_the_seam_weld_at_every_level() {
    let mut checked = 0usize;
    for lod in [L2, L3] {
        for edge in TileEdge::ALL {
            let far = face_seam_neighbor(FaceEdge::new(FACE, edge)).face();
            for z in 0..=lod.face_side {
                for x in 0..=lod.face_side {
                    let tagged = CarveFacePoint::at_level(far, lod.level, [x, z]);
                    let untagged = CarveFacePoint::new(far, [x, z]);
                    let explicit =
                        project_seam_index_at_lod(FACE, lod.level, lod.face_side, tagged)
                            .expect("projects");
                    assert_eq!(
                        explicit,
                        project_seam_index(FACE, lod.face_side, untagged).expect("weld maps"),
                        "LOD {level} point {tagged:?} diverges from the weld",
                        level = lod.level
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 4 * 17 * 17 + 4 * 65 * 65, "both levels were swept");
}

/// A round trip through another level is exact towards a finer target and loses at
/// most half a target cell towards a coarser one, on every point of every seam.
///
/// The bound is `face_side / (2 * target)` source cells, i.e. half of one target
/// cell: the only loss is the rounding onto the target's rail, and the rounding is
/// half-up, so it cannot exceed half a cell. The finer direction must be *exactly*
/// zero because a coarse rail is a subset of the fine rails.
#[test]
fn a_cross_lod_round_trip_stays_within_half_a_target_cell() {
    for (source, target) in [(L2, L3), (L3, L2), (L2, L2), (L3, L3)] {
        let allowed = if target.face_side >= source.face_side {
            0
        } else {
            source.face_side / (2 * target.face_side)
        };
        let mut observed = 0u32;
        for edge in TileEdge::ALL {
            let far = face_seam_neighbor(FaceEdge::new(FACE, edge)).face();
            for z in 0..=source.face_side {
                for x in 0..=source.face_side {
                    let start = CarveFacePoint::at_level(far, source.level, [x, z]);
                    let there =
                        project_seam_index_at_lod(FACE, target.level, target.face_side, start)
                            .expect("projects");
                    let back = project_seam_index_at_lod(
                        far,
                        source.level,
                        source.face_side,
                        CarveFacePoint::at_level(FACE, target.level, there),
                    )
                    .expect("projects back");
                    for axis in 0..2 {
                        let error = back[axis].abs_diff([x, z][axis]);
                        assert!(
                            error <= allowed,
                            "LOD {} -> {} round trip of {start:?} drifted {error} on axis \
                             {axis} through {there:?}, bound is {allowed}",
                            source.level,
                            target.level
                        );
                        observed = observed.max(error);
                    }
                }
            }
        }
        assert_eq!(
            observed, allowed,
            "LOD {} -> {} never attains its declared bound, so the bound is untested",
            source.level, target.level
        );
    }
}

/// The refinement rule is a four-connected, monotone, endpoint-exact cover of the
/// projected segment: one cell per step of the longer axis, never a jump.
#[test]
fn the_lattice_walk_is_a_four_connected_monotone_cover() {
    let cases = [
        ([16u32, 16u32], [28u32, 20u32]),
        ([28, 20], [16, 16]),
        ([4, 9], [4, 3]),
        ([7, 7], [13, 7]),
        ([20, 20], [20, 20]),
    ];
    for (from, to) in cases {
        let mut walked: Vec<[u32; 2]> = Vec::new();
        lattice_walk(from, to, |cell| walked.push(cell)).expect("the walk admits");
        let dx = to[0].abs_diff(from[0]) as usize;
        let dz = to[1].abs_diff(from[1]) as usize;
        assert_eq!(
            walked.len(),
            dx.max(dz),
            "the walk emits one cell per step of the longer axis, {from:?} -> {to:?}"
        );
        if dx == 0 && dz == 0 {
            assert!(walked.is_empty(), "a zero-length segment emits nothing");
            continue;
        }
        assert_eq!(
            *walked.last().expect("a non-empty walk has a last cell"),
            to,
            "the walk ends on its target"
        );
        for pair in walked.windows(2) {
            let step_x = pair[1][0].abs_diff(pair[0][0]);
            let step_z = pair[1][1].abs_diff(pair[0][1]);
            assert!(
                (step_x == 1 && step_z <= 1) || (step_z == 1 && step_x <= 1),
                "consecutive walked cells must be four-connected: {:?} then {:?}",
                pair[0],
                pair[1]
            );
        }
        let rising_x = to[0] >= from[0];
        let rising_z = to[1] >= from[1];
        let mut previous = from;
        for cell in &walked {
            for (axis, rising) in [(0usize, rising_x), (1, rising_z)] {
                let held = if rising {
                    cell[axis] >= previous[axis]
                } else {
                    cell[axis] <= previous[axis]
                };
                assert!(
                    held,
                    "the walk is monotone towards its target on axis {axis}: {previous:?} then \
                     {cell:?}"
                );
            }
            assert_ne!(*cell, previous, "the walk never repeats a cell");
            previous = *cell;
        }
    }
}

/// A finer target subdivides a projected segment into every target cell between its
/// ends, and the subdivided polyline carves exactly like a same-level reach authored
/// with those cells: the refinement is the documented lattice walk, not an
/// interpolation the sweep has to guess at.
#[test]
fn a_finer_target_subdivides_every_source_cell() {
    let store = store_at(L3, FACE);
    // One diagonal coarse segment: twelve fine steps in x, four in z.
    let indices = [[4u32, 4u32], [7, 5]];
    let batch = [face_reach(L2, FACE, &indices, 1000)];
    let plan = prepare(&store, &[], &batch, roomy()).expect("the batch is admissible");
    assert_eq!(plan.ledger().cross_face_reaches, 1, "one reach, one river");
    assert_eq!(plan.ledger().cross_lod_points, indices.len());
    assert_eq!(plan.ledger().cross_lod_max_delta, 1);

    let start = project_seam_index_at_lod(
        FACE,
        L3.level,
        L3.face_side,
        CarveFacePoint::at_level(FACE, L2.level, indices[0]),
    )
    .expect("projects");
    let end = project_seam_index_at_lod(
        FACE,
        L3.level,
        L3.face_side,
        CarveFacePoint::at_level(FACE, L2.level, indices[1]),
    )
    .expect("projects");
    let mut walked: Vec<[u32; 2]> = Vec::new();
    lattice_walk(start, end, |cell| walked.push(cell)).expect("the walk admits");
    assert_eq!(walked.len(), 12, "twelve fine cells: {}", walked.len());
    assert_eq!(
        plan.ledger().cross_lod_refined_points,
        1 + walked.len(),
        "the subdivided polyline is its start plus every walked cell"
    );

    // The same cells, authored at the store's own level, carve the same bed.
    let mut cells: Vec<[i64; 2]> = Vec::with_capacity(1 + walked.len());
    cells.push(position_of(L3, start));
    for cell in &walked {
        cells.push(position_of(L3, *cell));
    }
    let nested = CarveReach::new(&cells, 1000).expect("fixture reach is valid");
    let nested_batch = [nested];
    let nested_plan = prepare_same_level(&store, &nested_batch, roomy()).expect("admissible");
    assert_eq!(
        nested_plan.ledger().cross_lod_points,
        0,
        "the nested twin needs no reprojection"
    );
    let mut cross_store = store_at(L3, FACE);
    let mut nested_store = store_at(L3, FACE);
    let cross_plan = prepare(&store, &[], &batch, roomy()).expect("admissible");
    apply_carve(&mut cross_store, cross_plan).expect("applies");
    apply_carve(&mut nested_store, nested_plan).expect("applies");
    assert_eq!(
        dump_samples(&cross_store),
        dump_samples(&nested_store),
        "the subdivision must be exactly the walked lattice cells"
    );

    // And the walk is what makes the difference: the two ends alone, authored at the
    // store's level, carve a different bed than the subdivided polyline.
    let straight = CarveReach::new(&[position_of(L3, start), position_of(L3, end)], 1000)
        .expect("fixture reach is valid");
    let straight_batch = [straight];
    let straight_plan = prepare_same_level(&store, &straight_batch, roomy()).expect("admissible");
    let mut straight_store = store_at(L3, FACE);
    apply_carve(&mut straight_store, straight_plan).expect("applies");
    assert_ne!(
        dump_samples(&straight_store),
        dump_samples(&nested_store),
        "a straight two-point reach must not reproduce the subdivided staircase"
    );
}

/// A coarser target aggregates a source segment onto the target's rails without
/// dropping a cell: the rounded ends are joined by a lattice walk, so a segment that
/// is shorter than one target cell still advances the bed by a whole cell.
#[test]
fn a_coarser_target_aggregates_without_dropping_a_cell() {
    let store = store_at(L2, FACE);
    // Fine cells 4 and 10 round onto coarse cells 1 and 3 (half-up).
    let indices = [[4u32, 4u32], [10, 4]];
    let batch = [face_reach(L3, FACE, &indices, 2000)];
    let plan = prepare(&store, &[], &batch, roomy()).expect("the batch is admissible");
    assert_eq!(plan.ledger().cross_face_reaches, 1, "one reach, one river");
    assert_eq!(plan.ledger().cross_lod_points, indices.len());
    assert_eq!(plan.ledger().cross_lod_max_delta, 1);
    assert_eq!(
        plan.ledger().cross_lod_refined_points,
        3,
        "the aggregated polyline must visit the coarse cell between the ends"
    );

    let start = project_seam_index_at_lod(
        FACE,
        L2.level,
        L2.face_side,
        CarveFacePoint::at_level(FACE, L3.level, indices[0]),
    )
    .expect("projects");
    let end = project_seam_index_at_lod(
        FACE,
        L2.level,
        L2.face_side,
        CarveFacePoint::at_level(FACE, L3.level, indices[1]),
    )
    .expect("projects");
    assert_eq!(start, [1, 1], "half-up rounding puts 4 on cell 1");
    assert_eq!(end, [3, 1], "half-up rounding puts 10 on cell 3");

    let nested = CarveReach::new(
        &[
            position_of(L2, [1, 1]),
            position_of(L2, [2, 1]),
            position_of(L2, [3, 1]),
        ],
        2000,
    )
    .expect("fixture reach is valid");
    let nested_batch = [nested];
    let nested_plan = prepare_same_level(&store, &nested_batch, roomy()).expect("admissible");
    let mut cross_store = store_at(L2, FACE);
    let mut nested_store = store_at(L2, FACE);
    let cross_plan = prepare(&store, &[], &batch, roomy()).expect("admissible");
    apply_carve(&mut cross_store, cross_plan).expect("applies");
    apply_carve(&mut nested_store, nested_plan).expect("applies");
    assert_eq!(
        dump_samples(&cross_store),
        dump_samples(&nested_store),
        "aggregation must keep the cell the two endpoints alone would drop"
    );
}

/// A cross-LOD reach carves exactly like the same-level reach of the polyline the
/// projection produces: reprojecting a level 2 reach onto a level 3 store is not an
/// approximation when every point is representable, and a reach that leaves the face
/// and comes back is still a single river.
#[test]
fn a_cross_lod_reach_carves_like_its_nested_equal_level_twin() {
    let coarse = [
        CarveFacePoint::at_level(NEIGHBOR, L2.level, [2, 6]),
        CarveFacePoint::at_level(NEIGHBOR, L2.level, [6, 6]),
        CarveFacePoint::at_level(FACE, L2.level, [8, 6]),
        CarveFacePoint::at_level(FACE, L2.level, [10, 6]),
        CarveFacePoint::at_level(NEIGHBOR, L2.level, [12, 6]),
    ];
    let cross = CarveFaceReach::new(&coarse, 1000).expect("fixture reach is valid");
    let nested = CarveReach::new(&walked_positions(L3, &coarse), 1000)
        .expect("the walked twin is a valid reach");

    let mut cross_store = store_at(L3, FACE);
    let mut nested_store = store_at(L3, FACE);
    let cross_batch = [cross];
    let nested_batch = [nested];
    let cross_plan = prepare(&store_at(L3, FACE), &[], &cross_batch, roomy())
        .expect("the cross-LOD batch is admissible");
    let nested_plan = prepare_same_level(&store_at(L3, FACE), &nested_batch, roomy())
        .expect("the nested batch is admissible");

    // The reach leaves the face twice and returns: one reach in, one reach out.
    assert_eq!(
        cross_plan.ledger().cross_face_reaches,
        1,
        "a reach that leaves the face and returns is still one river"
    );
    assert_eq!(nested_plan.ledger().cross_face_reaches, 0);
    assert_eq!(cross_plan.ledger().cross_lod_max_delta, 1);
    assert_eq!(
        nested_plan.ledger().cross_lod_points,
        0,
        "the nested twin needs no LOD reprojection"
    );
    assert!(
        cross_plan.ledger().cross_lod_refined_points > coarse.len(),
        "the level 3 projection subdivides the coarse rails"
    );
    assert_eq!(
        cross_plan.ledger().stations,
        nested_plan.ledger().stations,
        "the same polyline must yield the same stations"
    );
    assert_eq!(
        cross_plan.ledger().corridor_points,
        nested_plan.ledger().corridor_points
    );
    assert_eq!(
        cross_plan.ledger().monotone_mm,
        nested_plan.ledger().monotone_mm
    );
    assert_eq!(
        cross_plan.ledger().applied_mm,
        nested_plan.ledger().applied_mm
    );
    assert!(cross_plan.ledger().monotone_mm < 0, "the reach really cuts");

    apply_carve(&mut cross_store, cross_plan).expect("the cross-LOD plan applies");
    apply_carve(&mut nested_store, nested_plan).expect("the nested plan applies");
    assert_eq!(
        dump_samples(&cross_store),
        dump_samples(&nested_store),
        "a representable cross-LOD batch must carve like the walked same-level twin"
    );
}

/// A LOD gap wider than the supported range — and a level the 30-bit seam
/// parameter cannot index at all — is refused, with the store left untouched.
#[test]
fn a_lod_gap_past_the_supported_range_is_refused() {
    let store = store_at(L2, FACE);
    let before = dump_samples(&store);
    let wide = L2.level + CARVE_CROSS_LOD_MAX_DELTA + 1;

    let far = [
        CarveFacePoint::at_level(FACE, wide, [3, 3]),
        CarveFacePoint::at_level(FACE, wide, [6, 3]),
    ];
    let far_batch = [CarveFaceReach::new(&far, 1000).expect("fixture reach is valid")];
    let error = prepare(&store, &[], &far_batch, roomy()).expect_err("the gap must be refused");
    match error {
        CarveError::CrossLodOutOfRange {
            source_level,
            target_level,
        } => {
            assert_eq!(source_level, wide, "the gap names its source level");
            assert_eq!(target_level, L2.level, "the gap names the store level");
        }
        other => panic!("expected a LOD gap refusal, got {other:?}"),
    }

    // Level 15 already exceeds the 30 seam bits squared, so it is unindexable
    // rather than merely too far.
    let beyond = [
        CarveFacePoint::at_level(FACE, 15, [0, 0]),
        CarveFacePoint::at_level(FACE, 15, [1, 0]),
    ];
    let beyond_batch = [CarveFaceReach::new(&beyond, 1000).expect("fixture reach is valid")];
    let error = prepare(&store, &[], &beyond_batch, roomy()).expect_err("level 15 is refused");
    assert!(
        matches!(
            error,
            CarveError::CrossLodOutOfRange {
                source_level: 15,
                target_level: 2
            }
        ),
        "an unindexable level is reported as a LOD refusal, got {error:?}"
    );
    assert_eq!(
        dump_samples(&store),
        before,
        "a refused batch does not touch the store"
    );
}

/// The refinement budget is charged before the first point is projected, so a
/// batch that would explode in size is refused with the store still bit-unchanged
/// — and the refusal wins over a defect later in the same batch.
#[test]
fn the_cross_lod_budget_refuses_the_refinement_before_projecting() {
    let store = store_at(L3, FACE);
    let before = dump_samples(&store);
    let indices = [[4u32, 8u32], [5, 8], [8, 8]];
    let reach = face_reach(L2, FACE, &indices, 1000);
    let bound = refined_bound(&reach, L3.face_side).expect("the bound is computable");
    assert!(
        bound > indices.len(),
        "the fixture must actually refine: {bound} against {} points",
        indices.len()
    );

    let batch = [face_reach(L2, FACE, &indices, 1000)];
    let error = prepare(&store, &[], &batch, roomy_lod(bound - 1)).expect_err("the budget refuses");
    match error {
        CarveError::CrossLodLimit { points, limit } => {
            assert_eq!(points, bound, "the refusal reports the predicted growth");
            assert_eq!(limit, bound - 1);
        }
        other => panic!("expected a cross-LOD budget refusal, got {other:?}"),
    }
    assert_eq!(
        dump_samples(&store),
        before,
        "the refusal happens before anything is projected or written"
    );

    // One point of headroom is enough, and the exact figure is admitted.
    prepare(&store, &[], &batch, roomy_lod(bound)).expect("the exact bound is admissible");

    // The budget check precedes the per-point projection: a batch that is both
    // over budget and holds an out-of-lattice index reports the budget.
    let broken = [
        face_reach(L2, FACE, &indices, 1000),
        face_reach(L2, FACE, &[[L2.face_side, 0], [L2.face_side + 1, 0]], 1000),
    ];
    let error = prepare(&store, &[], &broken, roomy_lod(bound - 1))
        .expect_err("the over-budget batch is refused");
    assert!(
        matches!(error, CarveError::CrossLodLimit { .. }),
        "the budget is charged before any reach is projected, got {error:?}"
    );
}

/// Two passes of the same cross-LOD batch are bit-identical: same fingerprint, same
/// ledger, same bytes on disk.
#[test]
fn two_passes_of_a_cross_lod_batch_are_bit_identical() {
    let indices = [[3u32, 7u32], [7, 9], [11, 9]];
    let first_batch = [face_reach(L2, FACE, &indices, 1000)];
    let second_batch = [face_reach(L2, FACE, &indices, 1000)];
    let store = store_at(L3, FACE);
    let first = prepare(&store, &[], &first_batch, roomy()).expect("the batch is admissible");
    let second = prepare(&store, &[], &second_batch, roomy()).expect("the batch is admissible");
    assert_eq!(
        first.fingerprint(),
        second.fingerprint(),
        "same work, same bits"
    );
    assert_eq!(
        first.ledger().cross_lod_refined_points,
        second.ledger().cross_lod_refined_points
    );
    assert!(
        first.ledger().cross_lod_refined_points > 1,
        "the fixture must refine"
    );

    let mut left = store_at(L3, FACE);
    let mut right = store_at(L3, FACE);
    apply_carve(&mut left, first).expect("the first plan applies");
    apply_carve(&mut right, second).expect("the second plan applies");
    assert_eq!(dump_samples(&left), dump_samples(&right));
}

/// A cross-LOD reach whose points all land in one store cell carries no direction,
/// so it is skipped rather than written as a zero-length river.
#[test]
fn a_cross_lod_reach_that_collapses_to_one_store_cell_is_skipped() {
    let store = store_at(L2, FACE);
    let before = dump_samples(&store);
    // Fine cells 4 and 5 both round onto coarse cell 1.
    let indices = [[4u32, 4u32], [5, 4]];
    let batch = [face_reach(L3, FACE, &indices, 1000)];
    let plan = prepare(&store, &[], &batch, roomy()).expect("the batch is admissible");
    assert_eq!(
        plan.ledger().cross_face_reaches,
        0,
        "a single-point reach is not a river"
    );
    assert_eq!(
        plan.ledger().cross_lod_points,
        indices.len(),
        "the refused points are still accounted for"
    );
    assert!(
        plan.is_empty(),
        "a collapsed reach stages no edit at all: {:?}",
        plan.ledger().applied_mm
    );
    assert_eq!(
        dump_samples(&store),
        before,
        "nothing is written for a collapsed reach"
    );
}

/// Two adjacent LODs leave the same bed. Where the finer author is representable the
/// carve is bit-identical; where it falls between coarse cells, the whole cut line
/// moves to the rounded cell and the bed follows it *exactly* — one coarse cell of the
/// base slope at most, not an accumulated sampling error.
#[test]
fn adjacent_lods_leave_the_bed_within_one_coarse_cell() {
    // One physical reach, authored at level 2, at the level 3 cells that coincide
    // with it, and at the level 3 cells that round one coarse cell to the right.
    let coarse = face_reach(L2, FACE, &[[2, 8], [10, 8]], 2000);
    let representable = face_reach(L3, FACE, &[[8, 32], [40, 32]], 2000);
    let shifted = face_reach(L3, FACE, &[[10, 32], [42, 32]], 2000);

    let mut coarse_store = store_at(L2, FACE);
    let mut representable_store = store_at(L2, FACE);
    let mut shifted_store = store_at(L2, FACE);

    let coarse_plan = prepare(&store_at(L2, FACE), &[], &[coarse], roomy()).expect("admissible");
    let representable_plan =
        prepare(&store_at(L2, FACE), &[], &[representable], roomy()).expect("admissible");
    let shifted_plan = prepare(&store_at(L2, FACE), &[], &[shifted], roomy()).expect("admissible");
    assert_eq!(
        coarse_plan.ledger().cross_lod_points,
        0,
        "the author is native"
    );
    assert_eq!(representable_plan.ledger().cross_lod_max_delta, 1);
    assert_eq!(shifted_plan.ledger().cross_lod_max_delta, 1);
    assert_eq!(
        representable_plan.ledger().applied_mm,
        coarse_plan.ledger().applied_mm,
        "a representable finer author cuts exactly what the coarse author cuts"
    );
    assert!(
        coarse_plan.ledger().monotone_mm < 0,
        "the reach really cuts: {}",
        coarse_plan.ledger().monotone_mm
    );
    // A whole-cell translation of the same reach is a whole-cell translation of the
    // work: the same stations, corridor and pumped millimetres.
    assert_eq!(
        shifted_plan.ledger().stations,
        coarse_plan.ledger().stations
    );
    assert_eq!(
        shifted_plan.ledger().corridor_points,
        coarse_plan.ledger().corridor_points
    );
    assert_eq!(
        shifted_plan.ledger().applied_mm,
        coarse_plan.ledger().applied_mm,
        "shifting the reach by one cell must not change its payload"
    );

    apply_carve(&mut coarse_store, coarse_plan).expect("applies");
    apply_carve(&mut representable_store, representable_plan).expect("applies");
    apply_carve(&mut shifted_store, shifted_plan).expect("applies");
    assert_eq!(
        dump_samples(&coarse_store),
        dump_samples(&representable_store),
        "representable means bit-identical, not merely close"
    );

    // The base field rises by exactly one coarse cell of slope (`100 * 4` mm) per step
    // in `x`, so a bed that moved one cell is the same bed shifted: the difference is
    // exactly the slope, at every sample, and it is not an accumulated error.
    let slope_mm = 100 * i64::from(L2.fine_per_cell);
    let mut carved = 0usize;
    let mut worst = 0i64;
    for z in 0..=L2.face_side {
        for x in 0..=L2.face_side - 1 {
            let here = height_at(L2, &coarse_store, x, z);
            let shifted_here = height_at(L2, &shifted_store, x + 1, z);
            assert_eq!(
                shifted_here,
                here + slope_mm,
                "the bed at [{x}, {z}] must be the shifted bed plus one cell of slope"
            );
            if here != base_mm(L2, x, z) {
                carved += 1;
                worst = worst.max((here - base_mm(L2, x, z)).abs());
            }
        }
    }
    assert!(carved > 0, "the translated bed must really be cut");
    assert!(
        worst > 0,
        "the deepest cut is {worst} mm, so the shift is a real one"
    );
}
