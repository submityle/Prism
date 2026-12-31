//! Pure-`CPU` tests of the integer twin the kernel is validated against.
//!
//! The twin in `terrain_contact::cpu` is a port of
//! `prism_world_physics_bridge::sdf::terrain_contact`, which this crate cannot
//! depend on (the bridge depends on this crate, so a dev-dependency would be a
//! cycle). These tests therefore encode the expected integers **independently**:
//! every scenario below is built so its witnesses and depths can be derived by
//! hand, and the tilted-plane test re-derives depth, the on-plane property, and
//! the box-frame position of each point with its own `i128` arithmetic rather
//! than calling into the module under test.
//!
//! The scenes cover the twin's three decisions:
//!
//! * corner-on-face publishes the projected box corner,
//! * triangle-corner-in-box publishes the exit point along `-normal`, and
//! * the comparator orders equal-depth points by body witness ascending, which
//!   is the tie-break that keeps the kernel's selection identical to the twin's.
//!
//! `div_round` normalises the divisor sign before rounding. `box_exit_um`
//! divides by the exit direction component, which is negative when the exit face
//! lies on the `-axis` side, so the sign cannot be assumed: with a negative
//! divisor the `divisor / 2` correction used to be subtracted instead of added
//! and an exact multiple came back one micrometre short (`6000` became `5999`).
//! The twin and the kernel both round on the magnitude, so an exit through the
//! `-axis` face agrees with the `+axis` face, and the pinned `6_000` below is
//! what a further rounding change has to break deliberately.

use prism_physics_gpu::{
    cpu_terrain_triangle_contacts, TerrainBox, TerrainContactClass, TerrainContactConfig,
    TerrainContactRequest, TerrainPair, TerrainTriangle, TerrainTriangleContact,
    TERRAIN_MAX_POINTS, TERRAIN_ONE_Q16, TERRAIN_ORDINAL_BASE,
};

/// One in `Q16.16`.
const ONE: i32 = TERRAIN_ONE_Q16;

/// The canonical plane triangle: `z = 0`, normal `+z`, one metre legs.
fn plane_triangle() -> TerrainTriangle {
    TerrainTriangle::new(
        [[0, 0, 0], [1_000_000, 0, 0], [0, 1_000_000, 0]],
        [0, 0, ONE],
    )
}

/// A box straddling `z = 0` from below: centre `-1 mm`, half extents
/// `100 mm x 100 mm x 5 mm`. Its `+x +y` bottom corner is `6 mm` below the plane
/// and the triangle vertex at the origin sits `1 mm` below the box's mid-plane,
/// so both contact families fire exactly once.
fn overlapping_box() -> TerrainBox {
    TerrainBox::axis_aligned([0, 0, -1000], [100_000, 100_000, 5_000])
}

/// Runs the twin over one box, one triangle, one pair under `config`.
fn twin_with(
    config: TerrainContactConfig,
    box_shape: TerrainBox,
    triangle: TerrainTriangle,
) -> Vec<TerrainTriangleContact> {
    let boxes = [box_shape];
    let triangles = [triangle];
    let pairs = [TerrainPair::new(0, 0)];
    let request = TerrainContactRequest::with_config(&boxes, &triangles, &pairs, config);
    cpu_terrain_triangle_contacts(&request).expect("the twin accepts these scenes")
}

/// Runs the twin over one box, one triangle, one pair under the default caps.
fn twin(box_shape: TerrainBox, triangle: TerrainTriangle) -> Vec<TerrainTriangleContact> {
    twin_with(TerrainContactConfig::default(), box_shape, triangle)
}

#[test]
fn both_families_fire_once_on_a_plane_crossing_box() {
    let contacts = twin(overlapping_box(), plane_triangle());
    assert_eq!(contacts.len(), 2, "one point per family: {contacts:?}");

    for point in &contacts {
        assert_eq!(point.pair, 0);
        assert_eq!(point.triangle, 0);
        assert_eq!(point.ordinal, TERRAIN_ORDINAL_BASE);
        assert_eq!(point.normal_q16, [0, 0, ONE]);
    }

    // Both families report 6 mm here: the bottom corners sit exactly on the
    // plane's depth and the exit through the `-z` face is an exact multiple. The
    // tie is broken by the body witness ascending, and the `-z` vertex witnesses
    // `[0, 0]` while the projected corner witnesses `[100_000, 100_000]`, so the
    // exit point ranks first. Before the divisor-sign fix the exit came back one
    // micrometre short (5999) and the corner-on-face point won on depth alone.
    let exit = contacts[0];
    assert_eq!(exit.class, TerrainContactClass::TriangleCornerInBox);
    assert_eq!(exit.rank, 0);
    assert_eq!(
        exit.depth_um, 6_000,
        "the exit direction on the -z face is negative; the divisor sign must \
         not change the rounding, and 6000 um is an exact multiple"
    );
    assert_eq!(
        exit.point_a_um,
        [0, 0, 0],
        "the terrain witness is the vertex"
    );
    assert_eq!(
        exit.point_b_um,
        [0, 0, -6000],
        "the body witness is pushed out through the bottom face by the depth"
    );

    // The bottom corners are exactly 6 mm below the plane, so corner-on-face
    // reports 6000 as well and loses the tie on its body witness.
    let project = contacts[1];
    assert_eq!(project.class, TerrainContactClass::BoxCornerOnFace);
    assert_eq!(project.rank, 1);
    assert_eq!(project.depth_um, 6_000, "the box bottom is 6 mm below z=0");
    assert_eq!(
        project.point_a_um,
        [100_000, 100_000, 0],
        "the terrain witness is the corner projected onto the plane"
    );
    assert_eq!(project.point_b_um, [100_000, 100_000, -6000]);

    // Only the `+x +y` corner projects inside the triangle: the other seven
    // have a negative coordinate, which puts them outside its half-planes.

    // The metre accessors agree with the fixed-point fields.
    assert!((project.depth_m() - 0.006).abs() < 1.0e-12);
    let body_m = project.point_b_m();
    let terrain_m = project.point_a_m();
    for axis in 0..2 {
        // `100_000 um * 1e-6` is 0.09999999999999999, not 0.1, so compare the
        // published metres rather than a decimal literal.
        assert!((body_m[axis] - 0.1).abs() < 1.0e-12, "{body_m:?}");
        assert!((terrain_m[axis] - 0.1).abs() < 1.0e-12, "{terrain_m:?}");
        assert_eq!(terrain_m[axis], body_m[axis], "the corner is unprojected");
    }
    assert!((body_m[2] + 0.006).abs() < 1.0e-12, "{body_m:?}");
    assert_eq!(terrain_m[2], 0.0, "the terrain witness is on the plane");
}

#[test]
fn flipping_the_normal_selects_the_opposite_box_face() {
    // The same box under a normal pointing `-z`: the solid is now above the
    // plane, so the top face is the penetrating one.
    let flipped = TerrainTriangle::new(
        [[0, 0, 0], [1_000_000, 0, 0], [0, 1_000_000, 0]],
        [0, 0, -ONE],
    );
    let contacts = twin(overlapping_box(), flipped);
    assert_eq!(contacts.len(), 2, "{contacts:?}");
    for point in &contacts {
        assert_eq!(point.depth_um, 4_000, "the box top is 4 mm above z=0");
        assert_eq!(point.normal_q16, [0, 0, -ONE]);
    }
    // Equal depths, so the comparator decides: the vertex exit point has the
    // smaller body witness and is published first.
    assert_eq!(contacts[0].class, TerrainContactClass::TriangleCornerInBox);
    assert_eq!(contacts[0].point_b_um, [0, 0, 4000]);
    assert_eq!(contacts[1].class, TerrainContactClass::BoxCornerOnFace);
    assert_eq!(contacts[1].point_b_um, [100_000, 100_000, 4000]);
    // Both witnesses are 4 mm from the mid-plane, so the two published depths
    // sum to 8 mm rather than to the box height: each family measures from the
    // plane, not across the box.
    assert_eq!(contacts[0].depth_um + contacts[1].depth_um, 8_000);
}

#[test]
fn a_separated_box_publishes_nothing() {
    // Wholly above the surface: no corner is below the plane and no triangle
    // vertex is inside the box.
    let above = TerrainBox::axis_aligned([0, 0, 10_000], [100_000, 100_000, 5_000]);
    assert!(twin(above, plane_triangle()).is_empty());

    // Below the plane yet beside the triangle: every corner projection misses
    // the triangle and no vertex is inside the box.
    // Below the plane and diagonally past the triangle's hypotenuse, while
    // still within one metre of every corner so the reach check accepts it.
    let beside = TerrainBox::axis_aligned([900_000, 900_000, -1000], [100_000, 100_000, 5_000]);
    assert!(twin(beside, plane_triangle()).is_empty());
}

#[test]
fn tangency_publishes_nothing() {
    // The bottom face lies exactly on the plane: the strict `signed >= 0` skip
    // rejects it, and the box's inside test is strict too, so the vertex is not
    // "inside" either.
    let touching = TerrainBox::axis_aligned([0, 0, 5000], [100_000, 100_000, 5_000]);
    assert!(twin(touching, plane_triangle()).is_empty());
}

#[test]
fn the_per_pair_cap_keeps_the_deepest_points() {
    let capped = TerrainContactConfig::new(1 << 16, 1, 1 << 16);
    let contacts = twin_with(capped, overlapping_box(), plane_triangle());
    assert_eq!(contacts.len(), 1);
    assert_eq!(contacts[0].rank, 0);
    // Both families are exactly 6 mm deep here, so the cap keeps whichever the
    // tie-break puts first: the `-z` vertex witnesses `[0, 0]` and the projected
    // corner witnesses `[100_000, 100_000]`, so the exit point wins. With the
    // pre-fix rounding it read 5.999 mm and the corner won on depth instead.
    assert_eq!(contacts[0].class, TerrainContactClass::TriangleCornerInBox);
    assert_eq!(contacts[0].depth_um, 6_000);
    assert_eq!(contacts[0].point_b_um, [0, 0, -6000]);
}

#[test]
fn the_ordinal_offsets_the_triangle_index() {
    let boxes = [overlapping_box()];
    let triangles: Vec<TerrainTriangle> = (0..6).map(|_| plane_triangle()).collect();
    let pairs = [TerrainPair::new(0, 5)];
    let request = TerrainContactRequest::new(&boxes, &triangles, &pairs);
    let contacts = cpu_terrain_triangle_contacts(&request).expect("index 5 exists");
    assert!(!contacts.is_empty());
    for point in &contacts {
        assert_eq!(point.triangle, 5);
        assert_eq!(point.ordinal, TERRAIN_ORDINAL_BASE + 5);
    }
}

#[test]
fn an_out_of_range_triangle_index_is_rejected() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 5)];
    let request = TerrainContactRequest::new(&boxes, &triangles, &pairs);
    assert!(
        cpu_terrain_triangle_contacts(&request).is_err(),
        "the twin must not read past the triangle table"
    );
}

#[test]
fn a_rotated_box_publishes_points_on_its_own_faces() {
    // A box rotated 45 degrees about z, quantised: each row is a unit axis.
    let c = 46_341_i32; // round(65536 / sqrt(2))
    let shape = TerrainBox::new(
        [0, 0, -1000],
        [300_000, 100_000, 20_000],
        [[c, c, 0], [-c, c, 0], [0, 0, ONE]],
    );
    let contacts = twin(shape, plane_triangle());
    assert_eq!(
        contacts.len(),
        3,
        "two rotated corners hang below the plane inside the triangle and the \
         origin vertex is inside the box: {contacts:?}"
    );
    for point in &contacts {
        assert!(point.depth_um > 0);
        let frame = local(&shape, point.point_b_um);
        for axis in 0..3 {
            // Two micrometres of slack: the rows of a quantised basis are unit
            // length only to about 4e-6, so re-deriving the local frame from
            // the rows drifts by a micrometre or two across 300 mm. The
            // published witness itself is exact; the slack is in this check.
            assert!(
                frame[axis].abs() <= shape.half_extents_um[axis] + 2,
                "the witness must be inside the rotated box: {frame:?} for {point:?}"
            );
        }
    }
}

#[test]
fn the_twin_is_deterministic() {
    assert_eq!(
        twin(overlapping_box(), plane_triangle()),
        twin(overlapping_box(), plane_triangle())
    );
}

#[test]
fn ranks_are_dense_and_bounded_by_the_cap() {
    let contacts = twin(overlapping_box(), plane_triangle());
    for (index, point) in contacts.iter().enumerate() {
        assert_eq!(point.rank as usize, index, "ranks are dense from zero");
        assert!((point.rank as usize) < TERRAIN_MAX_POINTS);
    }
}

/// Rounds `value / divisor` to nearest, halves away from zero, in `i128`.
///
/// Deliberately written from the definition rather than shared with the module
/// under test, so a rounding change in the twin cannot hide behind it.
fn div_round(value: i128, divisor: i128) -> i128 {
    let (value, divisor) = if divisor < 0 {
        (-value, -divisor)
    } else {
        (value, divisor)
    };
    if value >= 0 {
        (value + divisor / 2) / divisor
    } else {
        -((-value + divisor / 2) / divisor)
    }
}

/// The signed distance from `point` to the plane through `triangle`, in um.
fn signed_distance(triangle: &TerrainTriangle, point: [i64; 3]) -> i64 {
    let normal = triangle.normal_q16;
    let mut dot = 0_i128;
    for axis in 0..3 {
        let offset = i128::from(point[axis]) - i128::from(triangle.corners_um[0][axis]);
        dot += i128::from(normal[axis]) * offset;
    }
    div_round(dot, i128::from(ONE)) as i64
}

/// `point` in the box's local frame, in um.
fn local(shape: &TerrainBox, point: [i64; 3]) -> [i64; 3] {
    let mut out = [0_i64; 3];
    for axis in 0..3 {
        let mut dot = 0_i128;
        for column in 0..3 {
            let offset = i128::from(point[column]) - i128::from(shape.center_um[column]);
            dot += i128::from(shape.basis_q16[axis][column]) * offset;
        }
        out[axis] = div_round(dot, i128::from(ONE)) as i64;
    }
    out
}

/// `|normal|^2` in `Q16.32`, i.e. `ONE^2` for a unit normal.
fn squared_normal(triangle: &TerrainTriangle) -> i128 {
    let mut sum = 0_i128;
    for axis in 0..3 {
        let component = i128::from(triangle.normal_q16[axis]);
        sum += component * component;
    }
    sum
}

#[test]
fn a_tilted_plane_is_exact_under_independent_recomputation() {
    // A plane tilted about the x axis: normal (0, -0.6, 0.8) quantised to Q16.
    // The witnesses are then off the integer grid of the plane's own corners,
    // which is what makes this a test of the rounding rather than of algebra.
    let triangle = TerrainTriangle::new(
        [
            [-1_000_000, -800_000, 0],
            [1_000_000, -800_000, 0],
            [0, 800_000, 0],
        ],
        [0, -39_322, 52_429],
    );
    let shape = TerrainBox::axis_aligned([0, 0, -30_000], [200_000, 200_000, 50_000]);
    let contacts = twin(shape, triangle);
    assert!(
        !contacts.is_empty(),
        "the box must straddle the tilted plane"
    );

    for point in &contacts {
        assert!(point.depth_um > 0, "depth is a positive length: {point:?}");
        for earlier in contacts.iter().take(point.rank as usize) {
            assert!(
                earlier.depth_um > point.depth_um
                    || (earlier.depth_um == point.depth_um
                        && earlier.point_b_um <= point.point_b_um),
                "ranks must ascend by depth descending then body witness ascending: {contacts:?}"
            );
        }
        match point.class {
            TerrainContactClass::BoxCornerOnFace => {
                // The depth is exactly the body witness's distance below the
                // plane, recomputed here.
                assert_eq!(
                    point.depth_um,
                    -signed_distance(&triangle, point.point_b_um),
                    "corner-on-face depth must equal the corner's plane distance"
                );
                // The terrain witness is that corner projected onto the plane,
                // so it lies on the plane up to two effects: the per-axis
                // rounding of the projection (at most half a micrometre per
                // axis, scaled by a normal component of at most `ONE`) and the
                // fact that the quantised normal is not exactly unit length, so
                // the plane it defines drifts by `(|n|^2 / ONE^2 - 1)` times the
                // distance. Both terms are derived below rather than guessed.
                let one = i128::from(ONE);
                let defect = (squared_normal(&triangle) - one * one).abs();
                let drift = (defect * i128::from(point.depth_um) / (one * one)) as i64;
                let residue = signed_distance(&triangle, point.point_a_um).abs();
                assert!(
                    residue <= drift + 3,
                    "the projection must land on the plane within {drift} + 3 um, \
                     off by {residue} um: {point:?}"
                );
            }
            TerrainContactClass::TriangleCornerInBox => {
                // The terrain witness is one of the triangle's own corners,
                // which is on the plane by construction.
                assert!(
                    triangle.corners_um.contains(&point.point_a_um),
                    "corner-in-box witness must be a triangle corner: {point:?}"
                );
                // The body witness is that corner pushed out along `-normal` by
                // exactly the published depth.
                let mut expected = [0_i64; 3];
                for axis in 0..3 {
                    let step = div_round(
                        i128::from(triangle.normal_q16[axis]) * i128::from(point.depth_um),
                        i128::from(ONE),
                    ) as i64;
                    expected[axis] = point.point_a_um[axis] - step;
                }
                assert_eq!(
                    point.point_b_um, expected,
                    "the body witness must be the vertex shifted by the depth along -normal"
                );
                // That exit point lands on a box face and stays within the box.
                let frame = local(&shape, point.point_b_um);
                assert!(
                    (0..3).any(|axis| frame[axis].abs() == shape.half_extents_um[axis]),
                    "the exit point must land on a face: {frame:?} for {point:?}"
                );
                for axis in 0..3 {
                    assert!(
                        frame[axis].abs() <= shape.half_extents_um[axis],
                        "the exit point must stay inside the box: {frame:?} for {point:?}"
                    );
                }
            }
        }
    }
}
