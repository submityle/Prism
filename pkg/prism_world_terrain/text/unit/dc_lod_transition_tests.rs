//! Unit tests for the 2:1 mixed-LOD seam stitcher.
//!
//! The invariants under test are the ones a crack-free seam must satisfy, and
//! they are checked from the outside through the public ABI only:
//!
//! * the sheet is a manifold strip: every interior edge belongs to exactly two
//!   triangles traversed in opposite directions, and nothing is shared by three;
//! * the sheet's boundary is *exactly* the two rails (plus the two end
//!   cross-sections of an open seam), matched bitwise on positions, so no rail
//!   segment is missing and none is duplicated;
//! * every triangle has non-zero area and faces the same way as its vertex
//!   normals, including when a rail is listed in the opposite traversal order;
//! * equal inputs produce byte-identical output, every budget fails closed, and
//!   the result appends onto a dual-contoured index stream without rebasing
//!   mistakes.

use super::*;
use alloc::vec::Vec;

/// Cross product in `f64`; independent of the module's private helper so the
/// area and orientation checks do not share code with the code they judge.
fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Dot product in `f64`.
fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn to_f64(a: [f32; 3]) -> [f64; 3] {
    a.map(f64::from)
}

fn subtract64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Corner order of one emitted triangle.
fn triangle_vertices(transition: &DcLodTransition, triangle: usize) -> [usize; 3] {
    let base = triangle * 3;
    [
        transition.indices()[base] as usize,
        transition.indices()[base + 1] as usize,
        transition.indices()[base + 2] as usize,
    ]
}

/// Undirected edge multiset of an index stream, sorted.
fn undirected_edges(indices: &[u32]) -> Vec<(u32, u32)> {
    let mut edges = Vec::with_capacity(indices.len());
    for triangle in indices.chunks_exact(3) {
        for (a, b) in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ] {
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    edges
}

/// Position bit pattern, so rail matching is exact instead of approximate.
fn position_bits(position: [f32; 3]) -> [u32; 3] {
    position.map(f32::to_bits)
}

fn sorted_pair(a: [u32; 3], b: [u32; 3]) -> ([u32; 3], [u32; 3]) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Every boundary edge of the mesh, expressed as a sorted pair of position bit
/// patterns, sorted. Boundary edges are the ones with exactly one incident
/// triangle.
fn mesh_boundary_position_edges(transition: &DcLodTransition) -> Vec<([u32; 3], [u32; 3])> {
    let edges = undirected_edges(transition.indices());
    let mut boundary = Vec::new();
    let mut start = 0;
    while start < edges.len() {
        let key = edges[start];
        let end = edges.partition_point(|candidate| *candidate <= key);
        if end - start == 1 {
            boundary.push(sorted_pair(
                position_bits(transition.positions()[key.0 as usize]),
                position_bits(transition.positions()[key.1 as usize]),
            ));
        }
        start = end;
    }
    boundary.sort_unstable();
    boundary
}

/// The rail segments a correct sheet must expose, expressed the same way as
/// [`mesh_boundary_position_edges`], plus the two end cross-sections of an open
/// seam (where the sheet is cut by the patch border).
fn expected_boundary_position_edges(
    coarse: &DcTransitionRail,
    fine: &DcTransitionRail,
) -> Vec<([u32; 3], [u32; 3])> {
    let mut edges = Vec::new();
    for rail in [coarse, fine] {
        for segment in 0..rail.segments() {
            let next = if segment + 1 < rail.len() {
                segment + 1
            } else {
                0
            };
            edges.push(sorted_pair(
                position_bits(rail.vertices()[segment].position),
                position_bits(rail.vertices()[next].position),
            ));
        }
    }
    if !coarse.is_closed() {
        edges.push(sorted_pair(
            position_bits(coarse.vertices()[0].position),
            position_bits(fine.vertices()[0].position),
        ));
        edges.push(sorted_pair(
            position_bits(coarse.vertices()[coarse.len() - 1].position),
            position_bits(fine.vertices()[fine.len() - 1].position),
        ));
    }
    edges.sort_unstable();
    edges
}

/// Open straight seam: the contour runs along the face's second axis, the
/// coarse side sits at `x = -0.25` and the finer side at `x = +0.25`. Both
/// vertex normals are `+y`, so every triangle of a correct sheet faces `+y`.
fn open_rails(segments: usize) -> (DcTransitionRail, DcTransitionRail) {
    let coarse: Vec<DcTransitionRailVertex> = (0..=segments)
        .map(|k| DcTransitionRailVertex {
            position: [-0.25, 0.0, 0.5 * k as f32],
            normal: [0.0, 1.0, 0.0],
            face_uv: DcFaceParam::new(0, 2 * k as u32),
        })
        .collect();
    let fine: Vec<DcTransitionRailVertex> = (0..=2 * segments)
        .map(|j| DcTransitionRailVertex {
            position: [0.25, 0.0, 0.25 * j as f32],
            normal: [0.0, 1.0, 0.0],
            face_uv: DcFaceParam::new(0, j as u32),
        })
        .collect();
    (
        DcTransitionRail::open(coarse).expect("open coarse rail"),
        DcTransitionRail::open(fine).expect("open fine rail"),
    )
}

/// Lattice walk around a square patch, `step` fine units per step.
///
/// The coarse walk uses `step = 2` and the fine walk `step = 1` over the same
/// square, so the fine walk visits exactly twice as many points per side and
/// passes through every coarse point. That is the 2:1 rule in integer form.
fn perimeter_params(side: u32, step: u32) -> Vec<DcFaceParam> {
    let steps = side / step;
    let mut params = Vec::with_capacity((4 * steps) as usize);
    for i in 0..steps {
        params.push(DcFaceParam::new(i * step, 0));
    }
    for j in 0..steps {
        params.push(DcFaceParam::new(side, j * step));
    }
    for i in 0..steps {
        params.push(DcFaceParam::new(side - i * step, side));
    }
    for j in 0..steps {
        params.push(DcFaceParam::new(0, side - j * step));
    }
    params
}

/// In-plane position of a face parameter, pushed inward by `inset` on every
/// patch border it touches. Both rails lie in the plane `x = 0`; the finer rail
/// uses a non-zero inset so the sheet has area everywhere.
fn ring_position(param: DcFaceParam, side: u32, inset: f32) -> [f32; 3] {
    let mut position = [0.0, 0.5 * param.u() as f32, 0.5 * param.v() as f32];
    if param.u() == 0 {
        position[1] += inset;
    }
    if param.u() == side {
        position[1] -= inset;
    }
    if param.v() == 0 {
        position[2] += inset;
    }
    if param.v() == side {
        position[2] -= inset;
    }
    position
}

/// Closed ring seam: the contour walks the perimeter of a square patch of
/// `cells` coarse cells per side. The finer rail is inset by `0.2`, so the sheet
/// is a picture-frame band facing `+x`, matching the vertex normals.
fn closed_rails(cells: u32) -> (DcTransitionRail, DcTransitionRail) {
    let side = 2 * cells;
    let coarse: Vec<DcTransitionRailVertex> = perimeter_params(side, 2)
        .into_iter()
        .map(|face_uv| DcTransitionRailVertex {
            position: ring_position(face_uv, side, 0.0),
            normal: [1.0, 0.0, 0.0],
            face_uv,
        })
        .collect();
    let fine: Vec<DcTransitionRailVertex> = perimeter_params(side, 1)
        .into_iter()
        .map(|face_uv| DcTransitionRailVertex {
            position: ring_position(face_uv, side, 0.2),
            normal: [1.0, 0.0, 0.0],
            face_uv,
        })
        .collect();
    (
        DcTransitionRail::closed(coarse).expect("closed coarse rail"),
        DcTransitionRail::closed(fine).expect("closed fine rail"),
    )
}

fn adjacent_seam() -> DcTransitionSeam {
    DcTransitionSeam::new(4, 5).expect("adjacent levels")
}

fn generous_limits() -> DcTransitionLimits {
    DcTransitionLimits {
        max_vertices: 4096,
        max_triangles: 4096,
        max_work_units: 1 << 20,
        max_bytes: 1 << 20,
        max_abs_coordinate: 1.0e6,
    }
}

/// Both fixtures, so every topology assertion covers the open and the closed
/// case (the closed one exercises the wrap-around index rule).
fn fixtures() -> [(DcTransitionRail, DcTransitionRail); 2] {
    [open_rails(4), closed_rails(1)]
}

#[test]
fn transition_has_no_boundary_cracks() {
    for (coarse, fine) in fixtures() {
        let transition = DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits())
            .expect("fixture seam stitches");
        let stats = transition.stats();
        assert_eq!(stats.vertices, coarse.len() + fine.len());
        assert_eq!(stats.triangles, coarse.segments() * 3);
        assert_eq!(transition.indices().len(), stats.triangles * 3);

        // Interior edges: exactly two incident triangles. Boundary edges:
        // exactly one. Anything else is a crack or a non-manifold fan.
        let edges = undirected_edges(transition.indices());
        let mut interior = 0usize;
        let mut boundary = 0usize;
        let mut start = 0usize;
        while start < edges.len() {
            let key = edges[start];
            let end = edges.partition_point(|candidate| *candidate <= key);
            match end - start {
                1 => boundary += 1,
                2 => interior += 1,
                other => panic!("edge {key:?} is shared by {other} triangles"),
            }
            start = end;
        }
        assert_eq!(interior, stats.interior_edges, "interior edge count");
        assert_eq!(boundary, stats.boundary_edges, "boundary edge count");
        assert_eq!(
            boundary,
            coarse.segments() + fine.segments() + 2 * usize::from(!coarse.is_closed()),
            "the only boundary may be the two rails plus the open ends"
        );

        // Non-zero area and a facing that agrees with the vertex normals: a
        // triangle whose winding had flipped on input order would have a
        // negative dot product here.
        for triangle in 0..stats.triangles {
            let [a, b, c] = triangle_vertices(&transition, triangle);
            let pa = to_f64(transition.positions()[a]);
            let pb = to_f64(transition.positions()[b]);
            let pc = to_f64(transition.positions()[c]);
            let normal = cross64(subtract64(pb, pa), subtract64(pc, pa));
            assert!(
                dot64(normal, normal) > 1.0e-12,
                "triangle {triangle} collapsed to zero area"
            );
            let average = [0, 1, 2].map(|axis| {
                (f64::from(transition.normals()[a][axis])
                    + f64::from(transition.normals()[b][axis])
                    + f64::from(transition.normals()[c][axis]))
                    / 3.0
            });
            assert!(
                dot64(normal, average) > 0.0,
                "triangle {triangle} faces away from its vertex normals"
            );
            assert!(
                a != b && b != c && a != c,
                "triangle {triangle} repeats a vertex"
            );
        }
    }
}

#[test]
fn boundary_edges_pair_exactly_with_both_rails() {
    for (coarse, fine) in fixtures() {
        let transition = DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits())
            .expect("fixture seam stitches");
        let actual = mesh_boundary_position_edges(&transition);
        let expected = expected_boundary_position_edges(&coarse, &fine);
        // Multiset equality: no rail segment is missing and none is duplicated.
        assert_eq!(
            actual.len(),
            expected.len(),
            "boundary edge count differs from both rails"
        );
        assert_eq!(actual, expected, "boundary edges drifted from the rails");
        assert_eq!(
            transition.stats().boundary_edges,
            coarse.segments() + fine.segments() + 2 * usize::from(!coarse.is_closed())
        );
    }
}

#[test]
fn closed_ring_seam_is_an_annulus() {
    let (coarse, fine) = closed_rails(1);
    let transition =
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits()).expect("ring");
    let stats = transition.stats();
    assert_eq!(stats.segments, 4);
    assert_eq!(stats.vertices, 12);
    assert_eq!(stats.triangles, 12);
    assert_eq!(stats.boundary_edges, 12);
    assert_eq!(stats.interior_edges, 12);
    // A triangulated annulus is closed around the ring: chi = V - E + F = 0.
    let euler = stats.vertices as isize - (stats.interior_edges + stats.boundary_edges) as isize
        + stats.triangles as isize;
    assert_eq!(euler, 0, "annulus Euler characteristic");
}

#[test]
fn orientation_follows_normals_not_traversal_order() {
    let (coarse, fine) = open_rails(4);
    let reversed_coarse: Vec<DcTransitionRailVertex> =
        coarse.vertices().iter().rev().copied().collect();
    let reversed_fine: Vec<DcTransitionRailVertex> =
        fine.vertices().iter().rev().copied().collect();
    let reversed_coarse = DcTransitionRail::open(reversed_coarse).expect("reversed coarse rail");
    let reversed_fine = DcTransitionRail::open(reversed_fine).expect("reversed fine rail");

    let forward = DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits())
        .expect("forward stitch");
    let backward = DcLodTransition::build(
        adjacent_seam(),
        &reversed_coarse,
        &reversed_fine,
        generous_limits(),
    )
    .expect("backward stitch");

    assert_eq!(forward.stats(), backward.stats());
    // The two sheets cover the same geometry: identical boundary multisets.
    assert_eq!(
        mesh_boundary_position_edges(&forward),
        mesh_boundary_position_edges(&backward)
    );
    // Every triangle still faces its normals in both traversal directions, i.e.
    // reversal did not silently flip the sheet inside out.
    for transition in [&forward, &backward] {
        for triangle in 0..transition.stats().triangles {
            let [a, b, c] = triangle_vertices(transition, triangle);
            let pa = to_f64(transition.positions()[a]);
            let pb = to_f64(transition.positions()[b]);
            let pc = to_f64(transition.positions()[c]);
            let normal = cross64(subtract64(pb, pa), subtract64(pc, pa));
            let average = [0, 1, 2].map(|axis| {
                (f64::from(transition.normals()[a][axis])
                    + f64::from(transition.normals()[b][axis])
                    + f64::from(transition.normals()[c][axis]))
                    / 3.0
            });
            assert!(dot64(normal, average) > 0.0, "winding flipped on reversal");
        }
    }
}

#[test]
fn identical_inputs_are_bitwise_stable() {
    let (coarse, fine) = closed_rails(2);
    let first = DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits())
        .expect("first stitch");
    let second = DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits())
        .expect("second stitch");
    assert_eq!(first.stats(), second.stats());
    assert_eq!(first.seam(), second.seam());
    assert_eq!(first.indices(), second.indices());
    for (a, b) in first.positions().iter().zip(second.positions()) {
        assert_eq!(position_bits(*a), position_bits(*b));
    }
    for (a, b) in first.normals().iter().zip(second.normals()) {
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    }
}

#[test]
fn scratch_reuse_preserves_output() {
    let (coarse, fine) = closed_rails(2);
    let mut scratch = DcTransitionScratch::new();
    let first = DcLodTransition::build_with_scratch(
        adjacent_seam(),
        &coarse,
        &fine,
        generous_limits(),
        &mut scratch,
    )
    .expect("first stitch");
    let capacity = scratch.edge_capacity();
    assert!(capacity >= first.stats().triangles * 3);
    let second = DcLodTransition::build_with_scratch(
        adjacent_seam(),
        &coarse,
        &fine,
        generous_limits(),
        &mut scratch,
    )
    .expect("second stitch");
    assert_eq!(first, second, "scratch reuse must not change the sheet");
    assert_eq!(scratch.edge_capacity(), capacity, "capacity is retained");
}

#[test]
fn lod_guard_requires_adjacent_levels() {
    assert_eq!(
        DcTransitionSeam::new(3, 3),
        Err(DcTransitionError::LodDeltaNotAdjacent)
    );
    assert_eq!(
        DcTransitionSeam::new(3, 1),
        Err(DcTransitionError::LodDeltaNotAdjacent)
    );
    assert_eq!(
        DcTransitionSeam::new(0, 2),
        Err(DcTransitionError::LodDeltaNotAdjacent)
    );
    let finer = DcTransitionSeam::new(3, 4).expect("owner coarser");
    assert_eq!(finer.ratio(), DC_TRANSITION_LOD_RATIO);
    assert!(!finer.owner_is_finer());
    assert_eq!((finer.coarse_lod(), finer.fine_lod()), (3, 4));
    let coarser = DcTransitionSeam::new(6, 5).expect("owner finer");
    assert!(coarser.owner_is_finer());
    assert_eq!((coarser.coarse_lod(), coarser.fine_lod()), (5, 6));
}

#[test]
fn non_two_to_one_rails_are_rejected() {
    let (coarse, fine) = open_rails(4);

    // Wrong segment count on the finer side.
    let short: Vec<DcTransitionRailVertex> = fine.vertices()[..fine.len() - 1].to_vec();
    let short = DcTransitionRail::open(short).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &short, generous_limits()),
        Err(DcTransitionError::NotTwoToOne)
    );

    // Correct count, but the midpoint parameter is not the exact midpoint.
    let mut drifted = fine.vertices().to_vec();
    drifted[3].face_uv = DcFaceParam::new(0, 4);
    let drifted = DcTransitionRail::open(drifted).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &drifted, generous_limits()),
        Err(DcTransitionError::NotTwoToOne)
    );

    // Correct count, but the shared cross-section parameter diverged.
    let mut shifted = fine.vertices().to_vec();
    shifted[2].face_uv = DcFaceParam::new(0, 5);
    let shifted = DcTransitionRail::open(shifted).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &shifted, generous_limits()),
        Err(DcTransitionError::NotTwoToOne)
    );

    // A coarse rail that steps diagonally is not a face lattice walk.
    let mut diagonal: Vec<DcTransitionRailVertex> = coarse.vertices().to_vec();
    diagonal[1].face_uv = DcFaceParam::new(2, 2);
    let diagonal = DcTransitionRail::open(diagonal).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &diagonal, &fine, generous_limits()),
        Err(DcTransitionError::NotTwoToOne)
    );

    // A rail whose lattice walk skips a step is not a 2:1 subdivision.
    let mut skipped: Vec<DcTransitionRailVertex> = fine.vertices().to_vec();
    skipped[5].face_uv = DcFaceParam::new(0, 6);
    let skipped = DcTransitionRail::open(skipped).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &skipped, generous_limits()),
        Err(DcTransitionError::NotTwoToOne)
    );
}

#[test]
fn closure_mismatch_is_rejected() {
    let (coarse, _) = open_rails(4);
    let (_, closed_fine) = closed_rails(1);
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &closed_fine, generous_limits()),
        Err(DcTransitionError::RailMismatch)
    );
}

#[test]
fn budgets_fail_closed_before_publication() {
    let (coarse, fine) = closed_rails(1);
    let exact = DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits())
        .expect("reference stitch")
        .stats();

    let mut limits = generous_limits();
    limits.max_vertices = exact.vertices - 1;
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, limits),
        Err(DcTransitionError::VertexLimit)
    );

    let mut limits = generous_limits();
    limits.max_triangles = exact.triangles - 1;
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, limits),
        Err(DcTransitionError::TriangleLimit)
    );

    let mut limits = generous_limits();
    limits.max_work_units = exact.work_units - 1;
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, limits),
        Err(DcTransitionError::WorkLimit)
    );

    let mut limits = generous_limits();
    limits.max_bytes = exact.peak_bytes - 1;
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, limits),
        Err(DcTransitionError::ByteLimit)
    );

    let mut limits = generous_limits();
    limits.max_abs_coordinate = 0.0;
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, limits),
        Err(DcTransitionError::CoordinateRange)
    );

    // The exact budget is inclusive: every limit is admitted, not off by one.
    let mut limits = generous_limits();
    limits.max_vertices = exact.vertices;
    limits.max_triangles = exact.triangles;
    limits.max_work_units = exact.work_units;
    limits.max_bytes = exact.peak_bytes;
    let admitted = DcLodTransition::build(adjacent_seam(), &coarse, &fine, limits)
        .expect("exact budget is admitted");
    assert_eq!(admitted.stats(), exact);
}

#[test]
fn coordinates_and_normals_are_validated() {
    let (coarse, fine) = open_rails(2);

    let mut nan = coarse.vertices().to_vec();
    nan[1].position[0] = f32::NAN;
    let nan = DcTransitionRail::open(nan).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &nan, &fine, generous_limits()),
        Err(DcTransitionError::NonFiniteVertex)
    );

    let mut far = coarse.vertices().to_vec();
    far[1].position[2] = 1.0e12;
    let far = DcTransitionRail::open(far).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &far, &fine, generous_limits()),
        Err(DcTransitionError::CoordinateRange)
    );

    let mut flat = coarse.vertices().to_vec();
    flat[2].normal = [0.0, 0.0, 0.0];
    let flat = DcTransitionRail::open(flat).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &flat, &fine, generous_limits()),
        Err(DcTransitionError::DegenerateNormal)
    );

    let mut infinite = fine.vertices().to_vec();
    infinite[1].normal = [f32::INFINITY, 0.0, 0.0];
    let infinite = DcTransitionRail::open(infinite).expect("still a rail");
    assert_eq!(
        DcLodTransition::build(adjacent_seam(), &coarse, &infinite, generous_limits()),
        Err(DcTransitionError::NonFiniteVertex)
    );
}

#[test]
fn invalid_and_degenerate_rails_are_rejected() {
    assert_eq!(
        DcTransitionRail::open(Vec::new()),
        Err(DcTransitionError::InvalidRail)
    );
    let mut too_short = closed_rails(1).0.vertices().to_vec();
    too_short.truncate(2);
    assert_eq!(
        DcTransitionRail::closed(too_short),
        Err(DcTransitionError::InvalidRail)
    );

    // Rails that coincide collapse every triangle of the sheet.
    let side = 2;
    let coincident_coarse: Vec<DcTransitionRailVertex> = perimeter_params(side, 2)
        .into_iter()
        .map(|face_uv| DcTransitionRailVertex {
            position: ring_position(face_uv, side, 0.0),
            normal: [1.0, 0.0, 0.0],
            face_uv,
        })
        .collect();
    let coincident_fine: Vec<DcTransitionRailVertex> = perimeter_params(side, 1)
        .into_iter()
        .map(|face_uv| DcTransitionRailVertex {
            position: ring_position(face_uv, side, 0.0),
            normal: [1.0, 0.0, 0.0],
            face_uv,
        })
        .collect();
    let coincident_coarse = DcTransitionRail::closed(coincident_coarse).expect("coarse rail");
    let coincident_fine = DcTransitionRail::closed(coincident_fine).expect("fine rail");
    assert_eq!(
        DcLodTransition::build(
            adjacent_seam(),
            &coincident_coarse,
            &coincident_fine,
            generous_limits()
        ),
        Err(DcTransitionError::DegenerateTriangle)
    );
}

#[test]
fn append_offsets_indices_and_rejects_overflow() {
    let (coarse, fine) = open_rails(2);
    let transition =
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits()).expect("stitch");
    let local_indices = transition.indices().to_vec();

    let mut positions = alloc::vec![[9.0f32, 9.0, 9.0]];
    let mut normals = alloc::vec![[0.0f32, 1.0, 0.0]];
    let mut indices = alloc::vec![0u32];
    let base = transition
        .append_to(&mut positions, &mut normals, &mut indices)
        .expect("append with one pre-existing vertex");
    assert_eq!(base, 1);
    assert_eq!(positions.len(), 1 + transition.stats().vertices);
    assert_eq!(normals.len(), positions.len());
    assert_eq!(indices.len(), 1 + local_indices.len());
    for (appended, local) in indices[1..].iter().zip(&local_indices) {
        assert_eq!(*appended, base + local);
    }
    assert!(indices
        .iter()
        .all(|index| (*index as usize) < positions.len()));

    // Index-only append onto vertices that are already resident.
    let mut resident = Vec::new();
    transition
        .append_into(&mut resident, 7)
        .expect("index-only append");
    assert_eq!(resident.len(), local_indices.len());
    assert!(resident.iter().all(|index| *index >= 7));

    // Overflow is detected before any index is pushed.
    let mut overflow = Vec::new();
    assert_eq!(
        transition.append_into(&mut overflow, u32::MAX),
        Err(DcTransitionError::IndexOverflow)
    );
    assert!(overflow.is_empty());

    // Positions and normals must be parallel arrays.
    let mut positions = Vec::new();
    let mut normals = alloc::vec![[0.0f32, 1.0, 0.0]];
    let mut indices = Vec::new();
    assert_eq!(
        transition.append_to(&mut positions, &mut normals, &mut indices),
        Err(DcTransitionError::TargetMismatch)
    );
    assert!(positions.is_empty() && indices.is_empty());
}

#[test]
fn sheet_appends_onto_a_dual_contoured_index_stream() {
    use crate::{DualContouringGeometry, DualContouringLimits, DualContouringMesh};
    use crate::{SdfField, SdfGrid, SdfSpec, VolumeBakeLimits};
    use core::convert::Infallible;

    struct Plane(SdfSpec);
    impl SdfField for Plane {
        type Error = Infallible;
        fn spec(&self) -> SdfSpec {
            self.0
        }
        fn sample_q16(&self, p: [u32; 3]) -> Result<i32, Self::Error> {
            Ok((i64::from(p[0]) - 4) as i32 * 65_536)
        }
    }
    let grid = SdfGrid::bake(
        &Plane(SdfSpec::new([9, 9, 9], 8, 1).expect("spec")),
        VolumeBakeLimits {
            max_dimensions: [9; 3],
            max_samples: 729,
            max_bytes: 729 * 4,
        },
    )
    .expect("bake plane");
    let block = DualContouringMesh::build(
        &grid,
        DualContouringGeometry::new([0; 3], [0; 3], [1000; 3], 1.0).expect("geometry"),
        DualContouringLimits {
            max_cells: 512,
            max_work_units: 8192,
            max_vertices: 512,
            max_triangles: 1024,
            max_bytes: 512 * 4 + 512 * 24 + 1024 * 12,
        },
    )
    .expect("extract plane block");
    assert!(!block.indices().is_empty());

    let (coarse, fine) = open_rails(3);
    let transition =
        DcLodTransition::build(adjacent_seam(), &coarse, &fine, generous_limits()).expect("stitch");

    let block_vertices = block.positions().len();
    let block_indices = block.indices().len();
    let mut positions = block.positions().to_vec();
    let mut normals = block.normals().to_vec();
    let mut indices = block.indices().to_vec();
    let base = transition
        .append_to(&mut positions, &mut normals, &mut indices)
        .expect("append seam to block stream");

    assert_eq!(base as usize, block_vertices);
    assert_eq!(
        positions.len(),
        block_vertices + transition.stats().vertices
    );
    assert_eq!(normals.len(), positions.len());
    assert_eq!(indices.len(), block_indices + transition.indices().len());
    assert_eq!(&indices[..block_indices], block.indices());
    assert!(indices
        .iter()
        .all(|index| (*index as usize) < positions.len()));
}
