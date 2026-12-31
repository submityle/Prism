//! Cross-face river carve tests: seam reprojection and confluence order.
//!
//! Every fixture is the same integer lattice the same-face suite uses, so the two
//! suites cannot drift apart in spacing, scale, or base field. The store always
//! owns [`FACE`]; points authored on [`NEIGHBOR`] are reprojected onto it through
//! the `face_seam` parameter, which is the single mapping the mesh weld uses.
//!
//! The properties this file pins down are the ones a second, hand-rolled seam
//! mapping would break first: a lattice bijection across the seam, a cross-face
//! reach that carves bit-for-bit like its same-face equivalent, a confluence order
//! that only deepens the bed, and a seam budget that refuses before the store is
//! read.

use alloc::vec::Vec;

use crate::face_seam::{face_seam_neighbor, FaceEdge, FaceSeamError};
use crate::river_carve::{axis_index, project_seam_index, seam_edge_between};
use crate::{
    apply_carve, prepare_carve, CarveError, CarveFacePoint, CarveFaceReach, CarveLimits,
    CarveReach, CarveRequest, CubeFace, HeightEditLattice, HeightEditLimits, HeightfieldEditStore,
    TileEdge, TileKey, CARVE_ORDER_DEPTH_MM, CARVE_ORDER_MAX,
};

/// The face the store owns, i.e. the face every carve is prepared on.
const FACE: CubeFace = CubeFace::PositiveX;
/// A face that shares an edge with [`FACE`] (`FACE`'s west edge, its east edge).
const NEIGHBOR: CubeFace = CubeFace::PositiveZ;
/// A face that shares no edge with [`FACE`]: the two are opposite.
const OPPOSITE: CubeFace = CubeFace::NegativeX;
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
/// Lattice samples along one face edge, i.e. the width of a distance histogram.
const BAND: usize = FACE_SIDE as usize + 1;
/// The seam budget every roomy fixture admits.
const SEAM_POINTS: usize = 64;

/// The fixture lattice, for either face: same level, spacing, origin, and range.
fn lattice(face: CubeFace) -> HeightEditLattice {
    HeightEditLattice::new(face, LEVEL, SPACING_MM, [0, 0], [-10_000, 10_000])
        .expect("fixture lattice is valid")
}

/// The base field: `100 * (global_x + 2 * global_z)` millimetres.
///
/// It is a function of *global* lattice indices only, so the same-face equivalent
/// of a reprojected reach is comparable sample by sample.
fn base_height(global_x: u32, global_z: u32) -> i64 {
    100 * (i64::from(global_x) + 2 * i64::from(global_z))
}

/// The base field of one tile, in that tile's local indices.
fn tile_base(tile_x: u32, tile_z: u32) -> Vec<i64> {
    let mut heights = Vec::with_capacity((SPE * SPE) as usize);
    for z in 0..SPE {
        for x in 0..SPE {
            heights.push(base_height(tile_x * SIDE + x, tile_z * SIDE + z));
        }
    }
    heights
}

/// A tile of `face` at the fixture level.
fn tile(face: CubeFace, x: u32, z: u32) -> TileKey {
    TileKey::new(face, LEVEL, x, z).expect("fixture tile is valid")
}

/// A store of `face` with the whole face loaded, so no sample falls on a hole.
fn store(face: CubeFace) -> HeightfieldEditStore {
    let mut store =
        HeightfieldEditStore::new(lattice(face), SCALE_MM).expect("fixture store is valid");
    for z in 0..SIDE {
        for x in 0..SIDE {
            store
                .insert_heights(tile(face, x, z), &tile_base(x, z))
                .expect("fixture tile loads");
        }
    }
    store
}

/// Elevation of a global lattice sample of [`FACE`], read through its owner tile.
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
        .height_mm(tile(FACE, tile_x, tile_z), [local_x, local_z])
        .expect("fixture sample is loaded")
}

/// Carve limits that admit the fixture batches, seam projection included.
fn roomy() -> CarveLimits {
    CarveLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30).with_cross_face_points(SEAM_POINTS)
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

/// The millimetre position of a global lattice index of [`FACE`].
fn position_of(index: [u32; 2]) -> [i64; 2] {
    [
        i64::from(index[0]) * i64::from(SPACING_MM),
        i64::from(index[1]) * i64::from(SPACING_MM),
    ]
}

/// The point of `face` that projects onto the given [`FACE`] lattice point.
///
/// The projection is a bijection, so this is the exact inverse: reprojecting the
/// result returns the input bit for bit (which the round-trip test proves
/// independently of this helper).
fn preimage_of(face: CubeFace, index: [u32; 2]) -> CarveFacePoint {
    let here = CarveFacePoint::new(FACE, index);
    let projected =
        project_seam_index(face, FACE_SIDE, here).expect("the fixture faces share an edge");
    CarveFacePoint::new(face, projected)
}

/// A face-tagged reach authored entirely on [`NEIGHBOR`] whose projection is the
/// given [`FACE`] polyline.
fn neighbor_reach(indices: &[[u32; 2]], width_mm: u32) -> CarveFaceReach {
    let mut points: Vec<CarveFacePoint> = Vec::with_capacity(indices.len());
    for index in indices {
        points.push(preimage_of(NEIGHBOR, *index));
    }
    CarveFaceReach::new(&points, width_mm).expect("fixture reach is valid")
}

/// Every lattice point of every face adjacent to [`FACE`], projected there and
/// back, returns the exact bits it started from.
#[test]
fn a_seam_projection_round_trips_every_lattice_point() {
    let mut checked = 0usize;
    for edge in TileEdge::ALL {
        let edge = FaceEdge::new(FACE, edge);
        let far = face_seam_neighbor(edge).face();
        for z in 0..=FACE_SIDE {
            for x in 0..=FACE_SIDE {
                let point = CarveFacePoint::new(far, [x, z]);
                let here =
                    project_seam_index(FACE, FACE_SIDE, point).expect("adjacent faces project");
                assert!(
                    here[0] <= FACE_SIDE && here[1] <= FACE_SIDE,
                    "the projection stays on the lattice: {here:?}"
                );
                let back = project_seam_index(far, FACE_SIDE, CarveFacePoint::new(FACE, here))
                    .expect("the reverse projection exists");
                assert_eq!(back, [x, z], "round trip of {point:?} through {here:?}");
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 4 * BAND * BAND, "every directed seam was covered");
}

/// The projection is a mirror about the seam plane: a point keeps its distance
/// from the shared edge, and the along-seam index is a bijection, so the two faces
/// are covered one-to-one rather than folded onto the edge.
#[test]
fn a_seam_projection_mirrors_the_distance_from_the_edge() {
    let edge = seam_edge_between(FACE, NEIGHBOR).expect("the fixture faces share an edge");
    let source_edge = FaceEdge::new(NEIGHBOR, face_seam_neighbor(edge).edge());
    let target_axis = axis_index(edge.axis());
    let source_axis = axis_index(source_edge.axis());
    let target_constant = edge.constant_index(FACE_SIDE);
    let source_constant = source_edge.constant_index(FACE_SIDE);

    let mut source_band = [0usize; BAND];
    let mut target_band = [0usize; BAND];
    for z in 0..=FACE_SIDE {
        for x in 0..=FACE_SIDE {
            let point = CarveFacePoint::new(NEIGHBOR, [x, z]);
            let here = project_seam_index(FACE, FACE_SIDE, point).expect("adjacent faces project");
            let source_distance = point.index()[1 - source_axis].abs_diff(source_constant) as usize;
            let target_distance = here[1 - target_axis].abs_diff(target_constant) as usize;
            assert_eq!(
                target_distance, source_distance,
                "{point:?} keeps its distance from the shared edge"
            );
            source_band[source_distance] += 1;
            target_band[target_distance] += 1;
        }
    }
    assert_eq!(source_band, target_band, "no band loses or gains points");

    // Points on the seam stay on the seam, and the along-seam coordinate is a
    // permutation: each of the 17 indices is visited exactly once.
    let mut visited = [0usize; BAND];
    for z in 0..=FACE_SIDE {
        for x in 0..=FACE_SIDE {
            let point = CarveFacePoint::new(NEIGHBOR, [x, z]);
            if point.index()[1 - source_axis].abs_diff(source_constant) != 0 {
                continue;
            }
            let here = project_seam_index(FACE, FACE_SIDE, point).expect("adjacent faces project");
            assert_eq!(
                here[1 - target_axis].abs_diff(target_constant),
                0,
                "a seam point stays on the seam"
            );
            visited[here[target_axis] as usize] += 1;
        }
    }
    for (index, count) in visited.iter().enumerate() {
        assert_eq!(*count, 1, "along-seam index {index} is hit exactly once");
    }
}

/// A reach authored on the neighbouring face writes the same bits as the
/// same-face reach with the projected polyline: the seam is not a special case for
/// the sweep, the budget, or the ledger.
#[test]
fn a_cross_face_reach_carves_like_its_same_face_equivalent() {
    let indices = [[2u32, 7u32], [6, 7], [12, 7]];
    let cross = neighbor_reach(&indices, 1000);
    let mut local: Vec<[i64; 2]> = Vec::with_capacity(indices.len());
    for index in indices {
        local.push(position_of(index));
    }
    let same = CarveReach::new(&local, 1000).expect("fixture reach is valid");

    let mut cross_store = store(FACE);
    let mut same_store = store(FACE);
    let cross_batch = [cross];
    let cross_request = CarveRequest::new(&[], &[]).with_face_reaches(&cross_batch);
    let cross_plan = prepare_carve(&cross_store, &cross_request, roomy(), edit_roomy())
        .expect("the seam batch is admissible");
    let same_batch = [same];
    let same_request = CarveRequest::new(&[], &same_batch);
    let same_plan = prepare_carve(&same_store, &same_request, roomy(), edit_roomy())
        .expect("the same-face batch is admissible");

    assert_eq!(cross_plan.ledger().cross_face_points, 3);
    assert_eq!(cross_plan.ledger().cross_face_reaches, 1);
    assert_eq!(same_plan.ledger().cross_face_points, 0);
    assert_eq!(cross_plan.ledger().stations, same_plan.ledger().stations);
    assert_eq!(
        cross_plan.ledger().corridor_points,
        same_plan.ledger().corridor_points
    );
    assert_eq!(
        cross_plan.ledger().monotone_adjusted_samples,
        same_plan.ledger().monotone_adjusted_samples
    );
    assert_eq!(
        cross_plan.ledger().monotone_mm,
        same_plan.ledger().monotone_mm
    );
    assert_eq!(
        cross_plan.ledger().applied_mm,
        same_plan.ledger().applied_mm
    );
    assert!(
        cross_plan.ledger().monotone_mm < 0,
        "the fixture reach really cuts"
    );

    apply_carve(&mut cross_store, cross_plan).expect("the seam plan applies");
    apply_carve(&mut same_store, same_plan).expect("the same-face plan applies");
    assert_eq!(dump_samples(&cross_store), dump_samples(&same_store));
}

/// A reach that starts on [`FACE`], leaves over the seam, and returns is
/// reprojected into one continuous polyline — the river does not restart mid-way —
/// and carves exactly like the same-face polyline it projects to.
#[test]
fn a_reach_that_crosses_and_returns_stays_one_polyline() {
    let points = [
        CarveFacePoint::new(FACE, [1, 4]),
        CarveFacePoint::new(FACE, [3, 4]),
        preimage_of(NEIGHBOR, [5, 4]),
        preimage_of(NEIGHBOR, [7, 4]),
        CarveFacePoint::new(FACE, [9, 4]),
        CarveFacePoint::new(FACE, [11, 4]),
    ];
    let crossing = CarveFaceReach::new(&points, 1000).expect("fixture reach is valid");

    let mut local: Vec<[i64; 2]> = Vec::with_capacity(points.len());
    for index in [[1u32, 4u32], [3, 4], [5, 4], [7, 4], [9, 4], [11, 4]] {
        local.push(position_of(index));
    }
    let same = CarveReach::new(&local, 1000).expect("fixture reach is valid");

    let mut cross_store = store(FACE);
    let mut same_store = store(FACE);
    let cross_plan = prepare_carve(
        &cross_store,
        &CarveRequest::new(&[], &[]).with_face_reaches(&[crossing]),
        roomy(),
        edit_roomy(),
    )
    .expect("the seam batch is admissible");
    let same_batch = [same];
    let same_plan = prepare_carve(
        &same_store,
        &CarveRequest::new(&[], &same_batch),
        roomy(),
        edit_roomy(),
    )
    .expect("the same-face batch is admissible");

    assert_eq!(cross_plan.ledger().cross_face_points, 6);
    assert_eq!(
        cross_plan.ledger().cross_face_reaches,
        1,
        "a crossing reach stays one river"
    );
    assert_eq!(cross_plan.ledger().stations, same_plan.ledger().stations);
    assert_eq!(
        cross_plan.ledger().applied_mm,
        same_plan.ledger().applied_mm
    );

    apply_carve(&mut cross_store, cross_plan).expect("the seam plan applies");
    apply_carve(&mut same_store, same_plan).expect("the same-face plan applies");
    assert_eq!(dump_samples(&cross_store), dump_samples(&same_store));
}

/// A reach authored on the opposite face names no shared edge and is refused
/// instead of being approximated by the nearest one.
#[test]
fn a_reach_on_an_opposite_face_is_refused() {
    let store = store(FACE);
    let before = store.state_fingerprint();
    let points = [
        CarveFacePoint::new(OPPOSITE, [3, 3]),
        CarveFacePoint::new(OPPOSITE, [9, 3]),
    ];
    let reach = CarveFaceReach::new(&points, 1000).expect("fixture reach is valid");
    let refused = prepare_carve(
        &store,
        &CarveRequest::new(&[], &[]).with_face_reaches(&[reach]),
        roomy(),
        edit_roomy(),
    );
    assert!(matches!(
        refused,
        Err(CarveError::CrossFaceNotAdjacent {
            from: CubeFace::PositiveX,
            to: CubeFace::NegativeX,
        })
    ));
    assert_eq!(store.state_fingerprint(), before);
    assert_eq!(store.revision(), 0);
}

/// An index past the end of the seam is not a lattice point, so it is refused
/// before the sweep — on the authoring face and on the store face alike.
#[test]
fn an_out_of_range_seam_index_is_refused() {
    let store = store(FACE);
    let before = store.state_fingerprint();
    let batches = [
        [
            CarveFacePoint::new(NEIGHBOR, [1, FACE_SIDE + 1]),
            CarveFacePoint::new(NEIGHBOR, [5, 1]),
        ],
        [
            CarveFacePoint::new(FACE, [1, 1]),
            CarveFacePoint::new(FACE, [FACE_SIDE + 1, 1]),
        ],
    ];
    for points in batches {
        let reach = CarveFaceReach::new(&points, 1000).expect("the shape is valid");
        let refused = prepare_carve(
            &store,
            &CarveRequest::new(&[], &[]).with_face_reaches(&[reach]),
            roomy(),
            edit_roomy(),
        );
        assert!(matches!(
            refused,
            Err(CarveError::Seam(FaceSeamError::ParamNotRepresentable))
        ));
    }
    assert_eq!(store.state_fingerprint(), before);
}

/// The confluence order deepens the bed by a fixed step per level and saturates at
/// [`CARVE_ORDER_MAX`], so an unbounded network numbering cannot keep cutting.
#[test]
fn the_confluence_order_deepens_the_cut_linearly_and_saturates() {
    let points = [[0, 1000], [8000, 1000]];
    let orders = [0u32, 1, 2, CARVE_ORDER_MAX, CARVE_ORDER_MAX + 7];
    let mut beds: Vec<i64> = Vec::with_capacity(orders.len());
    for order in orders {
        let reach = CarveReach::new(&points, 1000)
            .expect("fixture reach is valid")
            .with_order(order);
        let mut store = store(FACE);
        let plan = prepare_carve(
            &store,
            &CarveRequest::new(&[], &[reach]),
            roomy(),
            edit_roomy(),
        )
        .expect("the reach is admissible");
        apply_carve(&mut store, plan).expect("the plan applies");
        beds.push(height_at(&store, 4, 1));
    }

    assert_eq!(beds[0], 200, "the headwater bed of the fixture");
    for (bed, order) in beds.iter().zip(orders) {
        let depth = i64::from(order.min(CARVE_ORDER_MAX)) * CARVE_ORDER_DEPTH_MM;
        assert_eq!(*bed, 200 - depth, "order {order} cuts {depth} mm deeper");
    }
    assert!(
        beds.windows(2).all(|pair| pair[0] >= pair[1]),
        "a deeper order is never shallower"
    );
    assert_eq!(beds[3], beds[4], "an order past the cap stops at the cap");
}

/// The order is subtracted *after* the running upstream minimum, so it deepens the
/// whole channel by one constant instead of compounding down the reach.
#[test]
fn the_confluence_order_is_subtracted_after_the_running_minimum() {
    let reach = CarveReach::new(&[[0, 1000], [8000, 1000]], 1000)
        .expect("fixture reach is valid")
        .with_order(1);
    let mut store = store(FACE);
    let plan = prepare_carve(
        &store,
        &CarveRequest::new(&[], &[reach]),
        roomy(),
        edit_roomy(),
    )
    .expect("the reach is admissible");

    // Eight stations cut by the prefix minimum (`-3600` as in the same-face suite)
    // plus nine corridor samples, the inlet included, each one step deeper.
    let step = CARVE_ORDER_DEPTH_MM;
    assert_eq!(plan.ledger().monotone_mm, i128::from(-3600 - step * 9));
    assert_eq!(plan.ledger().applied_mm, i128::from(-3600 - step * 9));
    assert!(plan.ledger().is_conserved());

    apply_carve(&mut store, plan).expect("the plan applies");
    let mut previous = height_at(&store, 0, 1);
    for x in 0..=8u32 {
        let bed = height_at(&store, x, 1);
        assert_eq!(bed, 200 - step, "station {x} sits one order step lower");
        assert!(bed <= previous, "the bed never rises downstream");
        previous = bed;
    }
    // The bonus is a per-reach constant, so it does not leak outside the corridor.
    assert_eq!(height_at(&store, 9, 1), base_height(9, 1));
    assert_eq!(height_at(&store, 1, 2), base_height(1, 2));
}

/// Two reaches on one bed combine with `min`, so a deeper order always wins: the
/// pair writes exactly what the deeper reach writes alone.
#[test]
fn a_deeper_order_never_leaves_a_shallower_cap() {
    let points = [[2000, 3000], [9000, 3000]];
    let shallow = CarveReach::new(&points, 1000).expect("fixture reach is valid");
    let deep = CarveReach::new(&points, 1000)
        .expect("fixture reach is valid")
        .with_order(4);

    let mut both = store(FACE);
    let plan = prepare_carve(
        &both,
        &CarveRequest::new(&[], &[shallow, deep]),
        roomy(),
        edit_roomy(),
    )
    .expect("the pair is admissible");
    apply_carve(&mut both, plan).expect("the plan applies");

    let alone = CarveReach::new(&points, 1000)
        .expect("fixture reach is valid")
        .with_order(4);
    let mut deep_only = store(FACE);
    let plan = prepare_carve(
        &deep_only,
        &CarveRequest::new(&[], &[alone]),
        roomy(),
        edit_roomy(),
    )
    .expect("the single reach is admissible");
    apply_carve(&mut deep_only, plan).expect("the plan applies");

    assert_eq!(dump_samples(&both), dump_samples(&deep_only));
}

/// Reaches of different orders may be submitted in either order and still produce
/// one result, because caps merge with `min` and every other step is fixed order.
#[test]
fn two_orders_merge_in_any_order() {
    let headwater = CarveReach::new(&[[2000, 3000], [9000, 3000]], 1000).expect("reach is valid");
    let trunk = CarveReach::new(&[[2000, 3000], [9000, 3000]], 3000)
        .expect("reach is valid")
        .with_order(3);

    let mut forward = store(FACE);
    let forward_plan = prepare_carve(
        &forward,
        &CarveRequest::new(&[], &[headwater.clone(), trunk.clone()]),
        roomy(),
        edit_roomy(),
    )
    .expect("the pair is admissible");
    let mut backward = store(FACE);
    let backward_plan = prepare_carve(
        &backward,
        &CarveRequest::new(&[], &[trunk, headwater]),
        roomy(),
        edit_roomy(),
    )
    .expect("the pair is admissible");

    assert_eq!(forward_plan.fingerprint(), backward_plan.fingerprint());
    assert_eq!(forward_plan.ledger(), backward_plan.ledger());
    apply_carve(&mut forward, forward_plan).expect("the plan applies");
    apply_carve(&mut backward, backward_plan).expect("the plan applies");
    assert_eq!(dump_samples(&forward), dump_samples(&backward));
}

/// The seam budget is a separate, opt-in dimension: one point short is refused,
/// an exact fit is admitted, and the default refuses every face-tagged batch.
#[test]
fn the_cross_face_budget_refuses_one_point_short() {
    let points = [
        CarveFacePoint::new(NEIGHBOR, [3, 3]),
        CarveFacePoint::new(NEIGHBOR, [9, 3]),
    ];
    let reach = CarveFaceReach::new(&points, 1000).expect("fixture reach is valid");
    let store = store(FACE);
    let before = store.state_fingerprint();
    let batch = [reach];
    let request = CarveRequest::new(&[], &[]).with_face_reaches(&batch);
    let base = CarveLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30);

    let refused = prepare_carve(&store, &request, base, edit_roomy());
    assert!(matches!(
        refused,
        Err(CarveError::CrossFaceLimit {
            points: 2,
            limit: 0
        })
    ));
    let short = prepare_carve(
        &store,
        &request,
        base.with_cross_face_points(1),
        edit_roomy(),
    );
    assert!(matches!(
        short,
        Err(CarveError::CrossFaceLimit {
            points: 2,
            limit: 1
        })
    ));
    assert_eq!(store.state_fingerprint(), before);
    assert_eq!(store.revision(), 0);

    let plan = prepare_carve(
        &store,
        &request,
        base.with_cross_face_points(2),
        edit_roomy(),
    )
    .expect("an exact fit is admitted");
    assert_eq!(plan.ledger().cross_face_points, 2);
    assert_eq!(plan.ledger().cross_face_reaches, 1);
}

/// A cross-face batch is a pure function of its input: two preparations agree bit
/// for bit, and two stores commit to the same samples.
#[test]
fn two_passes_of_a_cross_face_batch_are_identical() {
    let reach = neighbor_reach(&[[2, 9], [7, 9], [13, 9]], 1000);
    let batch = [reach];
    let request = CarveRequest::new(&[], &[]).with_face_reaches(&batch);
    let first_store = store(FACE);
    let first = prepare_carve(&first_store, &request, roomy(), edit_roomy())
        .expect("the seam batch is admissible");
    let second = prepare_carve(&first_store, &request, roomy(), edit_roomy())
        .expect("the seam batch is admissible again");

    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(first.ledger(), second.ledger());
    assert_eq!(first.is_empty(), second.is_empty());

    let mut left = store(FACE);
    let mut right = store(FACE);
    apply_carve(&mut left, first).expect("the plan applies");
    apply_carve(&mut right, second).expect("the plan applies");
    assert_eq!(left.state_fingerprint(), right.state_fingerprint());
    assert_eq!(dump_samples(&left), dump_samples(&right));
}
