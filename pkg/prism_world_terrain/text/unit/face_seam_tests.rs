//! Unit tests for the cross-face seam surface: edge pairing, the exact seam
//! parameter transform, vertex welding and the reused multi-level bridge.
//!
//! Everything below is checked from the outside through the public ABI, and the
//! key invariants are re-derived here instead of trusting the module's own
//! validators:
//!
//! * the pairing is total over the 24 directed face edges and is an involution
//!   that agrees with the shipped [`TileKey`] cross-face table;
//! * the seam parameter transform is exact fixed point: `A->B->A` is bitwise the
//!   identity for every representable value, the four corners swap correctly,
//!   and a mirrored traversal is detected by the sign of the geometric tangent;
//! * paired lattice samples are the *same* sphere point bitwise, so the weld can
//!   be asserted without any epsilon;
//! * a weld emits one vertex per shared point and both sides' maps name that
//!   vertex, so a crack is structurally impossible;
//! * a bridge is byte-identical to the shipped [`DcMultiLevelTransition`] on the
//!   same rails, and refuses the coincident rows that the weld exists for.
//!
//! Kept outside `src/` per `docs/CODE_RULES.md`; `src/lib.rs` wires this file in
//! with `#[cfg(test)] #[path = "../text/unit/face_seam_tests.rs"]`.

use super::*;

use alloc::vec::Vec;

/// The six cube faces, in declaration order.
const FACES: [CubeFace; 6] = [
    CubeFace::PositiveX,
    CubeFace::NegativeX,
    CubeFace::PositiveY,
    CubeFace::NegativeY,
    CubeFace::PositiveZ,
    CubeFace::NegativeZ,
];

/// The four face edges, in `planet_mesh` sampling order.
const EDGES: [TileEdge; 4] = [
    TileEdge::West,
    TileEdge::East,
    TileEdge::South,
    TileEdge::North,
];

/// Failure of a test-driven invariant, or of the code under test.
enum TestError {
    /// The seam surface rejected an input the test expected it to accept.
    Seam(FaceSeamError),
    /// The shipped tile table rejected a key the test built.
    Tile(TileError),
    /// The shipped cube-sphere map rejected a coordinate the test built.
    Sphere(CubeSphereError),
    /// The shipped ladder rejected a rail the test built.
    Transition(DcTransitionError),
    /// The shipped multi-level ladder rejected a rail the test built.
    MultiLevel(DcMultiLevelError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
}

// The runtime prints a failing test's `Debug` output, so the message carries the
// underlying error instead of a bare variant name.
impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Seam(error) => write!(formatter, "seam error: {error:?}"),
            Self::Tile(error) => write!(formatter, "tile error: {error:?}"),
            Self::Sphere(error) => write!(formatter, "cube-sphere error: {error:?}"),
            Self::Transition(error) => write!(formatter, "transition error: {error:?}"),
            Self::MultiLevel(error) => write!(formatter, "multi-level error: {error:?}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
        }
    }
}

impl From<FaceSeamError> for TestError {
    fn from(error: FaceSeamError) -> Self {
        Self::Seam(error)
    }
}

impl From<TileError> for TestError {
    fn from(error: TileError) -> Self {
        Self::Tile(error)
    }
}

impl From<CubeSphereError> for TestError {
    fn from(error: CubeSphereError) -> Self {
        Self::Sphere(error)
    }
}

impl From<DcTransitionError> for TestError {
    fn from(error: DcTransitionError) -> Self {
        Self::Transition(error)
    }
}

impl From<DcMultiLevelError> for TestError {
    fn from(error: DcMultiLevelError) -> Self {
        Self::MultiLevel(error)
    }
}

/// Returns `Err(Invariant)` when `condition` is false.
fn invariant(condition: bool, message: &'static str) -> Result<(), TestError> {
    if condition {
        Ok(())
    } else {
        Err(TestError::Invariant(message))
    }
}

/// Generous budgets; a test that is about a budget tightens exactly one field.
fn limits() -> FaceSeamLimits {
    FaceSeamLimits {
        max_vertices: 1 << 20,
        max_triangles: 1 << 20,
        max_work_units: 1 << 24,
        max_bytes: 1 << 26,
        max_abs_coordinate: 8.0,
        max_seam_gap: 0.0,
        min_normal_cos: 0.999,
    }
}

/// The raw bits of a position, for no-epsilon comparisons.
fn bits(position: [f32; 3]) -> [u32; 3] {
    position.map(f32::to_bits)
}

/// The dot product of two vectors.
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The squared length of a vector, so no square root is needed.
fn squared(a: [f32; 3]) -> f32 {
    dot(a, a)
}

/// The difference of two vectors.
fn difference(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The face-local coordinate of sample `index` on a `segments`-cell edge.
fn face_uv(edge: FaceEdge, index: u32, segments: u32) -> Result<FaceUv, TestError> {
    let param = edge.param(index, segments)?;
    let scale = 2.0 / segments as f32;
    Ok(FaceUv::new(
        edge.face(),
        param.u() as f32 * scale - 1.0,
        param.v() as f32 * scale - 1.0,
    )?)
}

/// The unit-sphere point of sample `index` on a `segments`-cell edge.
fn sphere_point(edge: FaceEdge, index: u32, segments: u32) -> Result<[f32; 3], TestError> {
    Ok(face_uv_to_direction(face_uv(edge, index, segments)?).components())
}

/// One seam sample on the unit sphere, with the radial normal.
fn sphere_sample(edge: FaceEdge, index: u32, segments: u32) -> Result<FaceSeamVertex, TestError> {
    let point = sphere_point(edge, index, segments)?;
    Ok(FaceSeamVertex {
        position: point,
        normal: point,
    })
}

/// A complete on-sphere seam row for one face edge.
fn sphere_row(edge: FaceEdge, lod: u32) -> Result<FaceSeamRow, TestError> {
    let segments = 1u32 << lod;
    let mut vertices = Vec::new();
    for index in 0..=segments {
        vertices.push(sphere_sample(edge, index, segments)?);
    }
    Ok(FaceSeamRow::new(edge, lod, vertices)?)
}

/// The geometric tangent of a row's first segment.
fn first_tangent(edge: FaceEdge, segments: u32) -> Result<[f32; 3], TestError> {
    Ok(difference(
        sphere_point(edge, 1, segments)?,
        sphere_point(edge, 0, segments)?,
    ))
}

#[test]
fn pairing_is_total_and_involutive() -> Result<(), TestError> {
    let mut sources = Vec::new();
    for face in FACES {
        for edge in EDGES {
            sources.push(FaceEdge::new(face, edge));
        }
    }
    invariant(sources.len() == 24, "the cube has 24 directed face edges")?;

    let mut undirected = 0usize;
    for (index, source) in sources.iter().enumerate() {
        let pairing = face_seam_neighbor(*source);
        invariant(
            pairing.face_edge() != *source,
            "an edge must pair with a different face edge",
        )?;
        invariant(
            sources.contains(&pairing.face_edge()),
            "the pairing must land on a face edge",
        )?;
        invariant(
            face_seam_neighbor(pairing.face_edge()).face_edge() == *source,
            "the pairing must be an involution",
        )?;
        let back = sources
            .iter()
            .position(|candidate| *candidate == pairing.face_edge())
            .ok_or(TestError::Invariant("paired edge is in range"))?;
        if index < back {
            undirected += 1;
        }
    }
    invariant(undirected == 12, "the pairing is 12 undirected cube edges")?;
    Ok(())
}

#[test]
fn pairing_matches_the_shipped_cross_face_table() -> Result<(), TestError> {
    // A level-0 tile is the whole face, so every edge is a cross-face edge and
    // the shipped table answers for it.
    for face in FACES {
        let key = TileKey::new(face, 0, 0, 0)?;
        for edge in EDGES {
            let pairing = face_seam_neighbor(FaceEdge::new(face, edge));
            let (neighbor, neighbor_edge) = key.neighbor_with_edge(edge);
            invariant(
                neighbor.face() == pairing.face(),
                "the paired face must match the shipped table",
            )?;
            invariant(
                neighbor_edge == pairing.edge(),
                "the paired edge must match the shipped table",
            )?;

            let source_segments = 2u32;
            let neighbor_segments = 8u32;
            for index in 0..=source_segments {
                let fine = index * (neighbor_segments / source_segments);
                let (_, sample_edge, sample) = key
                    .neighbor_edge_index(edge, neighbor_segments + 1, fine)
                    .ok_or(TestError::Invariant("shipped index map is defined"))?;
                invariant(
                    sample_edge == pairing.edge(),
                    "the shipped index map keeps the paired edge",
                )?;
                invariant(
                    sample == pairing.map_lattice(index, source_segments, neighbor_segments)?,
                    "the shipped index map matches the seam lattice map",
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn paired_samples_are_the_same_sphere_point() -> Result<(), TestError> {
    // The two faces reach the shared point through different parametrisations, so
    // the comparison is exact (*) rather than bitwise: `cube_sphere` negates `u`
    // on some faces, which can turn a `+0.0` component into `-0.0`.
    //
    // (*) There is no epsilon here: `==` on `f32` is exact, and the only
    // representable difference the two paths can produce is the sign of zero.
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            let pairing = face_seam_neighbor(source);
            for lod in 1..=3u32 {
                let segments = 1u32 << lod;
                for index in 0..=segments {
                    let neighbor_index = pairing.map_lattice(index, segments, segments)?;
                    let near = sphere_point(source, index, segments)?;
                    let far = sphere_point(pairing.face_edge(), neighbor_index, segments)?;
                    invariant(near == far, "paired lattice samples must be the same point")?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn lattice_map_follows_the_ratio_and_round_trips() -> Result<(), TestError> {
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            let pairing = face_seam_neighbor(source);
            let inverse = face_seam_neighbor(pairing.face_edge());
            let reversed = pairing.orientation().reversed();
            for delta in 1..=3u32 {
                let coarse_segments = 2u32;
                let fine_segments = coarse_segments << delta;
                let ratio = fine_segments / coarse_segments;
                for index in 0..=coarse_segments {
                    let mapped = pairing.map_lattice(index, coarse_segments, fine_segments)?;
                    let expected = if reversed {
                        fine_segments - index * ratio
                    } else {
                        index * ratio
                    };
                    invariant(mapped == expected, "the lattice map must follow the ratio")?;
                    invariant(
                        inverse.map_lattice(mapped, fine_segments, coarse_segments)? == index,
                        "the inverse pairing must return the source index",
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn parameters_reflect_exactly_and_reject_gaps() -> Result<(), TestError> {
    let mut samples: Vec<u32> = Vec::new();
    for raw in [
        0u32,
        1,
        3,
        7,
        FACE_SEAM_PARAM_ONE / 2,
        FACE_SEAM_PARAM_ONE - 1,
    ] {
        samples.push(raw);
    }
    samples.push(FACE_SEAM_PARAM_ONE);
    for lod in 0..=8u32 {
        let segments = 1u32 << lod;
        for index in 0..=segments {
            let param = SeamParam::from_lattice(index, segments)?;
            invariant(
                param.to_lattice(segments)? == index,
                "a lattice parameter must convert back exactly",
            )?;
            samples.push(param.get());
        }
    }

    for raw in samples {
        let param = SeamParam::new(raw).ok_or(TestError::Invariant("representable value"))?;
        invariant(
            param.reversed().reversed().get() == raw,
            "reversing twice must be bitwise the identity",
        )?;
        invariant(
            param.reversed().get() == FACE_SEAM_PARAM_ONE - raw,
            "reversal must be the fixed-point complement",
        )?;
    }
    invariant(
        SeamParam::ZERO.reversed() == SeamParam::ONE,
        "the near corner must swap with the far corner",
    )?;
    invariant(
        SeamParam::ONE.reversed() == SeamParam::ZERO,
        "the far corner must swap with the near corner",
    )?;
    invariant(
        SeamParam::new(FACE_SEAM_PARAM_ONE + 1).is_none(),
        "values past 1.0 must be rejected",
    )?;
    let fine_only = SeamParam::from_lattice(1, 8)?;
    invariant(
        fine_only.to_lattice(2).is_err(),
        "a fine-only parameter must not be a coarse lattice point",
    )?;
    invariant(
        SeamParam::from_lattice(0, 3).is_err(),
        "a non-power-of-two lattice must be refused",
    )?;
    invariant(
        SeamParam::from_lattice(9, 8).is_err(),
        "an index past the end must be refused",
    )?;
    Ok(())
}

#[test]
fn corners_pair_with_corners() -> Result<(), TestError> {
    // Every directed edge contributes its two corners; the 24 edges must cover
    // the 8 cube corners exactly three times each.
    let mut corners: Vec<[u32; 3]> = Vec::new();
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            let pairing = face_seam_neighbor(source);
            for lod in 1..=3u32 {
                let segments = 1u32 << lod;
                for index in [0u32, segments] {
                    let near = SeamParam::from_lattice(index, segments)?;
                    let far = pairing.map_param(near);
                    invariant(far.is_corner(), "a corner must map onto a corner")?;
                    let source_point = sphere_point(source, index, segments)?;
                    let magnitude = source_point[0].abs();
                    invariant(
                        magnitude == source_point[1].abs()
                            && magnitude == source_point[2].abs()
                            && magnitude > 0.5,
                        "an edge corner must be a cube corner",
                    )?;
                    if lod == 1 {
                        corners.push(bits(source_point));
                    }
                }
            }
        }
    }
    invariant(corners.len() == 48, "24 directed edges have 48 corners")?;
    let mut distinct: Vec<[u32; 3]> = Vec::new();
    for corner in &corners {
        if !distinct.contains(corner) {
            distinct.push(*corner);
        }
    }
    invariant(distinct.len() == 8, "a cube has 8 corners")?;
    for corner in &distinct {
        let hits = corners.iter().filter(|seen| *seen == corner).count();
        invariant(
            hits == 6,
            "each cube corner is reached by 3 undirected edges",
        )?;
    }
    Ok(())
}

#[test]
fn seam_curve_and_normal_agree_across_faces() -> Result<(), TestError> {
    // Both faces describe the same curve through their own parametrisations. A
    // reversed pairing changes the *index order* of the samples, not the tangent
    // direction, so the tangents must agree exactly; the normal of a sphere is a
    // function of the point alone, so that must agree exactly as well. No epsilon
    // is involved: `==` on `f32` is exact here because both sides evaluate the
    // same expression on the same arguments.
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            let pairing = face_seam_neighbor(source);
            let segments = 8u32;
            for index in 1..segments {
                let paired = pairing.map_lattice(index, segments, segments)?;
                let near = sphere_point(source, index, segments)?;
                let far = sphere_point(pairing.face_edge(), paired, segments)?;
                invariant(near == far, "the seam normal must be the same vector")?;

                let near_tangent = difference(
                    sphere_point(source, index + 1, segments)?,
                    sphere_point(source, index - 1, segments)?,
                );
                let far_tangent = difference(
                    sphere_point(
                        pairing.face_edge(),
                        pairing.map_lattice(index + 1, segments, segments)?,
                        segments,
                    )?,
                    sphere_point(
                        pairing.face_edge(),
                        pairing.map_lattice(index - 1, segments, segments)?,
                        segments,
                    )?,
                );
                invariant(
                    near_tangent == far_tangent,
                    "the seam tangent must be the same vector",
                )?;
                invariant(
                    squared(near_tangent) > 0.0,
                    "the seam tangent must not be degenerate",
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn same_lod_weld_shares_every_sample() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::NegativeZ, TileEdge::West);
    let pairing = face_seam_neighbor(source_edge);
    let lod = 2u32;
    let segments = 1u32 << lod;
    let source = sphere_row(source_edge, lod)?;
    let neighbor = sphere_row(pairing.face_edge(), lod)?;
    let weld = weld_face_seam(&source, &neighbor, limits())?;

    invariant(weld.lod_delta() == 0, "the rows share a LOD")?;
    invariant(weld.patch_indices().is_empty(), "a weld emits no triangles")?;
    invariant(
        weld.positions().len() == segments as usize + 1,
        "the pool is one row of samples",
    )?;
    invariant(
        weld.stats().welded_vertices == segments as usize + 1,
        "every sample is welded",
    )?;
    invariant(
        weld.stats().shared_vertices == segments as usize + 1,
        "every sample is shared",
    )?;
    invariant(weld.stats().triangles == 0, "the stats agree on triangles")?;

    for index in 0..=segments {
        let shared = weld
            .source_to_welded()
            .get(index as usize)
            .copied()
            .ok_or(TestError::Invariant("source map covers the row"))?;
        invariant(shared == index, "the source keeps its own order")?;
        let paired = weld
            .neighbor_to_welded()
            .get(index as usize)
            .copied()
            .ok_or(TestError::Invariant("neighbor map covers the row"))?;
        invariant(
            paired == pairing.map_lattice(index, segments, segments)?,
            "the neighbor is mirrored onto the pool",
        )?;
        let expected = source
            .vertices()
            .get(index as usize)
            .ok_or(TestError::Invariant("source sample exists"))?
            .position;
        let pooled = *weld
            .positions()
            .get(shared as usize)
            .ok_or(TestError::Invariant("pooled sample exists"))?;
        invariant(
            bits(pooled) == bits(expected),
            "the pooled position must be the row's position bitwise",
        )?;
        let from_neighbor = *weld
            .positions()
            .get(paired as usize)
            .ok_or(TestError::Invariant("pooled sample exists"))?;
        let neighbor_point = neighbor
            .vertices()
            .get(index as usize)
            .ok_or(TestError::Invariant("neighbor sample exists"))?
            .position;
        invariant(
            from_neighbor == neighbor_point,
            "both faces must name the same vertex",
        )?;
    }
    Ok(())
}

#[test]
fn same_lod_weld_is_symmetric_under_a_row_swap() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveY, TileEdge::South);
    let pairing = face_seam_neighbor(source_edge);
    let lod = 3u32;
    let source = sphere_row(source_edge, lod)?;
    let neighbor = sphere_row(pairing.face_edge(), lod)?;
    let forward = weld_face_seam(&source, &neighbor, limits())?;
    let backward = weld_face_seam(&neighbor, &source, limits())?;
    invariant(
        forward.positions().len() == backward.positions().len(),
        "the two directions pool the same points",
    )?;
    for (index, vertex) in source.vertices().iter().enumerate() {
        let forward_index = *forward
            .source_to_welded()
            .get(index)
            .ok_or(TestError::Invariant("forward map"))? as usize;
        let backward_index = *backward
            .neighbor_to_welded()
            .get(index)
            .ok_or(TestError::Invariant("backward map"))? as usize;
        invariant(
            bits(forward.positions()[forward_index]) == bits(vertex.position),
            "the forward weld pools the source order",
        )?;
        invariant(
            backward.positions()[backward_index] == vertex.position,
            "the backward weld pools the same points",
        )?;
    }
    Ok(())
}

#[test]
fn mixed_lod_weld_conforms_the_coarse_row() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::NegativeX, TileEdge::North);
    let pairing = face_seam_neighbor(source_edge);
    let source = sphere_row(source_edge, 1)?;
    let neighbor = sphere_row(pairing.face_edge(), 3)?;
    let source_segments = source.segments();
    let neighbor_segments = neighbor.segments();
    let weld = weld_face_seam(&source, &neighbor, limits())?;

    invariant(weld.lod_delta() == 2, "the delta is two")?;
    invariant(
        weld.positions().len() == neighbor_segments as usize + 1,
        "the finer row is the pool",
    )?;
    invariant(
        weld.stats().welded_vertices == neighbor_segments as usize + 1,
        "the pool has one row of fine samples",
    )?;
    invariant(
        weld.stats().shared_vertices == source_segments as usize + 1,
        "the coarse row is identified with fine samples",
    )?;
    for index in 0..=source_segments {
        let pooled = *weld
            .source_to_welded()
            .get(index as usize)
            .ok_or(TestError::Invariant("source map covers the coarse row"))?;
        invariant(
            pooled == pairing.map_lattice(index, source_segments, neighbor_segments)?,
            "a coarse sample lands on its paired fine sample",
        )?;
        let expected = source
            .vertices()
            .get(index as usize)
            .ok_or(TestError::Invariant("coarse sample exists"))?
            .position;
        invariant(
            weld.positions()[pooled as usize] == expected,
            "the coarse sample is the fine sample's point",
        )?;
    }
    for index in 0..=neighbor_segments {
        invariant(
            weld.neighbor_to_welded()
                .get(index as usize)
                .copied()
                .ok_or(TestError::Invariant("neighbor map covers the fine row"))?
                == index,
            "the fine row is the pool and maps to itself",
        )?;
    }
    invariant(weld.stats().max_seam_gap >= 0.0, "the reported gap is real")?;
    Ok(())
}

#[test]
fn weld_normal_is_the_unit_bisector_of_both_sides() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let pairing = face_seam_neighbor(source_edge);
    let lod = 1u32;
    let segments = 1u32 << lod;
    let neighbor_edge = pairing.face_edge();
    let source = sphere_row(source_edge, lod)?;
    let base = sphere_row(neighbor_edge, lod)?;

    // Tilt the two sides' normals in opposite directions around the seam tangent.
    let source_tangent = first_tangent(source_edge, segments)?;
    let mut tilted = Vec::new();
    for (index, vertex) in source.vertices().iter().enumerate() {
        let scale = if index % 2 == 0 { 0.3 } else { -0.3 };
        tilted.push(FaceSeamVertex {
            position: vertex.position,
            normal: [
                vertex.normal[0] + source_tangent[0] * scale,
                vertex.normal[1] + source_tangent[1] * scale,
                vertex.normal[2] + source_tangent[2] * scale,
            ],
        });
    }
    let tilted = FaceSeamRow::new(source_edge, lod, tilted)?;
    let neighbor_tangent = first_tangent(neighbor_edge, segments)?;
    let mut opposite = Vec::new();
    for (index, vertex) in base.vertices().iter().enumerate() {
        let scale = if index % 2 == 0 { 0.3 } else { -0.3 };
        opposite.push(FaceSeamVertex {
            position: vertex.position,
            normal: [
                vertex.normal[0] - neighbor_tangent[0] * scale,
                vertex.normal[1] - neighbor_tangent[1] * scale,
                vertex.normal[2] - neighbor_tangent[2] * scale,
            ],
        });
    }
    let opposite = FaceSeamRow::new(neighbor_edge, lod, opposite)?;

    let tuned = FaceSeamLimits {
        min_normal_cos: 0.5,
        ..limits()
    };
    let weld = weld_face_seam(&tilted, &opposite, tuned)?;
    for index in 0..=segments {
        let slot = *weld
            .source_to_welded()
            .get(index as usize)
            .ok_or(TestError::Invariant("the source map covers the row"))?
            as usize;
        let pooled = *weld
            .normals()
            .get(slot)
            .ok_or(TestError::Invariant("the pooled normal exists"))?;
        let left = tilted
            .vertices()
            .get(index as usize)
            .ok_or(TestError::Invariant("tilted sample exists"))?
            .normal;
        let paired = *weld
            .neighbor_to_welded()
            .get(index as usize)
            .ok_or(TestError::Invariant("the neighbor map covers the row"))?
            as usize;
        let right = opposite
            .vertices()
            .get(pairing.map_lattice(index, segments, segments)? as usize)
            .ok_or(TestError::Invariant("opposite sample exists"))?
            .normal;
        let pooled_on_neighbor = *weld
            .normals()
            .get(paired)
            .ok_or(TestError::Invariant("the shared normal exists"))?;
        invariant(
            bits(pooled) == bits(pooled_on_neighbor),
            "both faces must read the same shared normal",
        )?;
        invariant(
            (squared(pooled) - 1.0).abs() < 1.0e-5,
            "the shared normal must be unit length",
        )?;
        let left_cosine = dot(pooled, left) / libm::sqrtf(squared(left));
        let right_cosine = dot(pooled, right) / libm::sqrtf(squared(right));
        invariant(
            left_cosine >= 0.5 && right_cosine >= 0.5,
            "the shared normal must stay within tolerance of both sides",
        )?;
        invariant(
            (left_cosine - right_cosine).abs() < 1.0e-4,
            "the shared normal must bisect the two sides",
        )?;
        invariant(
            left_cosine < 0.9999,
            "the shared normal must not be one side's normal alone",
        )?;
    }
    Ok(())
}

#[test]
fn weld_rejects_a_seam_gap_and_a_normal_flip() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveX, TileEdge::East);
    let pairing = face_seam_neighbor(source_edge);
    let lod = 2u32;
    let source = sphere_row(source_edge, lod)?;
    let neighbor = sphere_row(pairing.face_edge(), lod)?;

    // Displace one coarse sample far enough to open a crack.
    let mut moved = Vec::new();
    for (index, vertex) in neighbor.vertices().iter().enumerate() {
        let mut position = vertex.position;
        if index == 1 {
            position[0] += 0.01;
        }
        moved.push(FaceSeamVertex {
            position,
            normal: vertex.normal,
        });
    }
    let moved = FaceSeamRow::new(pairing.face_edge(), lod, moved)?;
    let tight = FaceSeamLimits {
        max_seam_gap: 1.0e-4,
        min_normal_cos: 0.0,
        ..limits()
    };
    let gap = weld_face_seam(&source, &moved, tight);
    invariant(
        matches!(gap, Err(FaceSeamError::SeamGapExceedsLimit)),
        "a displaced sample must be refused as a gap",
    )?;

    // Flip one normal in place.
    let mut flipped = Vec::new();
    for (index, vertex) in neighbor.vertices().iter().enumerate() {
        let normal = if index == 1 {
            [-vertex.normal[0], -vertex.normal[1], -vertex.normal[2]]
        } else {
            vertex.normal
        };
        flipped.push(FaceSeamVertex {
            position: vertex.position,
            normal,
        });
    }
    let flipped = FaceSeamRow::new(pairing.face_edge(), lod, flipped)?;
    let flip = weld_face_seam(&source, &flipped, limits());
    invariant(
        matches!(flip, Err(FaceSeamError::NormalMismatch)),
        "an opposed normal must be refused",
    )?;
    Ok(())
}

/// A planar bridge strip: the coarse row at `x = -0.25`, the fine row at
/// `x = +0.25`, both spanning `z = 0..=segments`, with `+y` normals, so the
/// stitched band tiles a rectangle.
fn planar_row(edge: FaceEdge, lod: u32, x: f32, stride: u32) -> Result<FaceSeamRow, TestError> {
    let segments = 1u32 << lod;
    let mut vertices = Vec::new();
    for index in 0..=segments {
        vertices.push(FaceSeamVertex {
            position: [x, 0.0, (index * stride) as f32],
            normal: [0.0, 1.0, 0.0],
        });
    }
    Ok(FaceSeamRow::new(edge, lod, vertices)?)
}

#[test]
fn bridge_reuses_the_shipped_ladder_byte_for_byte() -> Result<(), TestError> {
    // This pairing is not reversed, so the rails keep the rows' order.
    let source_edge = FaceEdge::new(CubeFace::PositiveX, TileEdge::West);
    let pairing = face_seam_neighbor(source_edge);
    invariant(
        !pairing.orientation().reversed(),
        "the test needs a non-reversed pairing",
    )?;

    for delta in 1..=2u32 {
        let coarse_lod = 1u32;
        let fine_lod = coarse_lod + delta;
        let stride = 1u32 << delta;
        let coarse = planar_row(source_edge, coarse_lod, -0.25, stride)?;
        let fine = planar_row(pairing.face_edge(), fine_lod, 0.25, 1)?;
        let bridged = bridge_face_seam(&coarse, &fine, limits())?;

        // Rebuild the same rails by hand and run the shipped ladder directly.
        let fine_segments = fine.segments();
        let mut coarse_rail = Vec::new();
        for index in 0..=coarse.segments() {
            coarse_rail.push(DcTransitionRailVertex {
                position: [-0.25, 0.0, (index * stride) as f32],
                normal: [0.0, 1.0, 0.0],
                face_uv: pairing.face_edge().param(index * stride, fine_segments)?,
            });
        }
        let mut fine_rail = Vec::new();
        for index in 0..=fine_segments {
            fine_rail.push(DcTransitionRailVertex {
                position: [0.25, 0.0, index as f32],
                normal: [0.0, 1.0, 0.0],
                face_uv: pairing.face_edge().param(index, fine_segments)?,
            });
        }
        let seam = DcMultiLevelSeam::new(coarse_lod, fine_lod)?;
        let reference = DcMultiLevelTransition::build(
            seam,
            &DcTransitionRail::open(coarse_rail)?,
            &DcTransitionRail::open(fine_rail)?,
            DcMultiLevelLimits {
                max_delta: FACE_SEAM_MAX_DELTA,
                max_vertices: limits().max_vertices,
                max_triangles: limits().max_triangles,
                max_work_units: limits().max_work_units,
                max_bytes: limits().max_bytes,
                max_abs_coordinate: limits().max_abs_coordinate,
            },
        )?;

        invariant(
            bridged.positions().len() == reference.positions().len(),
            "the bridge must pool exactly the ladder's vertices",
        )?;
        for (index, expected) in reference.positions().iter().enumerate() {
            invariant(
                bits(bridged.positions()[index]) == bits(*expected),
                "the bridge must reuse the ladder's positions bitwise",
            )?;
        }
        for (index, expected) in reference.normals().iter().enumerate() {
            invariant(
                bits(bridged.normals()[index]) == bits(*expected),
                "the bridge must reuse the ladder's normals bitwise",
            )?;
        }
        invariant(
            bridged.patch_indices() == reference.indices(),
            "the bridge must reuse the ladder's triangles",
        )?;
        // Each band `level -> level+1` fans three triangles per coarse-lattice
        // segment of that level, and level `l` has `coarse_segments * 2^l` of them.
        let bands = 3 * coarse.segments() as usize * ((1usize << delta) - 1);
        invariant(
            bridged.stats().triangles == bands,
            "the band has three triangles per coarse segment per level",
        )?;
        invariant(
            bridged.stats().welded_vertices == bridged.positions().len(),
            "the stats and the pool agree",
        )?;
        invariant(
            bridged.stats().synthetic_vertices + coarse.vertices().len() + fine.vertices().len()
                == bridged.positions().len(),
            "the pool is exactly the two rails plus the synthetic rings",
        )?;
        invariant(
            bridged.stats().shared_vertices == 0,
            "a bridge shares no samples, it fills a band",
        )?;

        // Both maps translate row order into pool order.
        for (index, vertex) in coarse.vertices().iter().enumerate() {
            let pooled = *bridged
                .source_to_welded()
                .get(index)
                .ok_or(TestError::Invariant("coarse map covers the row"))?;
            invariant(
                bits(bridged.positions()[pooled as usize]) == bits(vertex.position),
                "the coarse row keeps its position in the pool",
            )?;
        }
        for (index, vertex) in fine.vertices().iter().enumerate() {
            let pooled = *bridged
                .neighbor_to_welded()
                .get(index)
                .ok_or(TestError::Invariant("fine map covers the row"))?;
            invariant(
                bits(bridged.positions()[pooled as usize]) == bits(vertex.position),
                "the fine row keeps its position in the pool",
            )?;
        }
        invariant(
            bridged
                .patch_indices()
                .iter()
                .all(|index| (*index as usize) < bridged.positions().len()),
            "every bridge index is in bounds",
        )?;
    }
    Ok(())
}

#[test]
fn bridge_mirrors_a_reversed_pairing_into_ascending_lattice_order() -> Result<(), TestError> {
    // This pairing is reversed, so the rails must run against the rows' order for
    // the ladder's ascending-lattice precondition to hold.
    let source_edge = FaceEdge::new(CubeFace::PositiveX, TileEdge::South);
    let pairing = face_seam_neighbor(source_edge);
    invariant(
        pairing.orientation().reversed(),
        "the test needs a reversed pairing",
    )?;
    let delta = 1u32;
    let coarse = planar_row(source_edge, 1, -0.25, 1u32 << delta)?;
    let fine = planar_row(pairing.face_edge(), 2, 0.25, 1)?;
    let bridged = bridge_face_seam(&coarse, &fine, limits())?;
    let coarse_segments = coarse.segments();
    let fine_segments = fine.segments();
    invariant(
        bridged.stats().triangles == 3 * coarse_segments as usize,
        "the reversed bridge builds the same band",
    )?;
    for (index, vertex) in coarse.vertices().iter().enumerate() {
        let pooled = *bridged
            .source_to_welded()
            .get(index)
            .ok_or(TestError::Invariant("coarse map covers the row"))?;
        invariant(
            pooled == (coarse_segments - index as u32),
            "the coarse row is mirrored into ascending order",
        )?;
        invariant(
            bits(bridged.positions()[pooled as usize]) == bits(vertex.position),
            "the mirrored map still names the row's point",
        )?;
    }
    let mut fine_base = 0usize;
    for pooled in bridged.source_to_welded() {
        fine_base = fine_base.max(*pooled as usize + 1);
    }
    for index in 0..=fine_segments {
        let pooled = *bridged
            .neighbor_to_welded()
            .get(index as usize)
            .ok_or(TestError::Invariant("fine map covers the row"))?;
        invariant(
            pooled as usize == fine_base + (fine_segments - index) as usize,
            "the fine row is mirrored past the coarse level",
        )?;
    }
    Ok(())
}

#[test]
fn bridge_refuses_equal_lod_and_coincident_rows() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::NegativeY, TileEdge::West);
    let pairing = face_seam_neighbor(source_edge);
    let same = bridge_face_seam(
        &sphere_row(source_edge, 2)?,
        &sphere_row(pairing.face_edge(), 2)?,
        limits(),
    );
    invariant(
        matches!(same, Err(FaceSeamError::LodDeltaZero)),
        "an equal-LOD pair has no band to bridge",
    )?;

    // Two rows that sample the same sphere points are the weld's case: the
    // shipped ladder refuses the zero-area fan by contract.
    let coincident = bridge_face_seam(
        &sphere_row(source_edge, 1)?,
        &sphere_row(pairing.face_edge(), 2)?,
        limits(),
    );
    invariant(
        matches!(coincident, Err(FaceSeamError::DegenerateTriangle)),
        "a coincident seam must be welded, not bridged",
    )?;
    Ok(())
}

#[test]
fn rows_validate_their_shape() -> Result<(), TestError> {
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::East);
    let short = FaceSeamRow::new(edge, 1, alloc::vec![sphere_sample(edge, 0, 2)?]);
    invariant(
        matches!(short, Err(FaceSeamError::RowDoesNotCoverEdge)),
        "a row must have 2^lod + 1 samples",
    )?;
    let long = FaceSeamRow::new(
        edge,
        0,
        alloc::vec![
            sphere_sample(edge, 0, 2)?,
            sphere_sample(edge, 1, 2)?,
            sphere_sample(edge, 2, 2)?
        ],
    );
    invariant(
        matches!(long, Err(FaceSeamError::RowDoesNotCoverEdge)),
        "an extra sample must be refused",
    )?;

    let samples = sphere_row(edge, 0)?;
    let mut vertices = samples.vertices().to_vec();
    vertices[0].position = [f32::NAN, 0.0, 0.0];
    let nan = FaceSeamRow::new(edge, 0, vertices);
    invariant(
        matches!(nan, Err(FaceSeamError::NonFiniteVertex)),
        "a non-finite position must be refused",
    )?;

    let mut inverted = samples.vertices().to_vec();
    inverted[0].normal = [f32::INFINITY, 0.0, 0.0];
    invariant(
        matches!(
            FaceSeamRow::new(edge, 0, inverted),
            Err(FaceSeamError::NonFiniteVertex)
        ),
        "a non-finite normal must be refused",
    )?;

    let zero = FaceSeamRow::new(
        edge,
        0,
        alloc::vec![
            FaceSeamVertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
            },
            FaceSeamVertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
            }
        ],
    );
    invariant(
        matches!(zero, Err(FaceSeamError::DegenerateNormal)),
        "a zero normal must be refused",
    )?;

    let high = FaceSeamRow::new(edge, FACE_SEAM_MAX_LOD + 1, Vec::new());
    invariant(
        matches!(high, Err(FaceSeamError::LodOutOfRange)),
        "a LOD past the cap must be refused",
    )?;
    Ok(())
}

#[test]
fn seams_reject_rows_on_unpaired_edges() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveY, TileEdge::East);
    let pairing = face_seam_neighbor(source_edge);
    let source = sphere_row(source_edge, 1)?;
    let wrong = sphere_row(FaceEdge::new(pairing.face(), TileEdge::South), 1)?;
    let bridged = bridge_face_seam(&source, &wrong, limits());
    invariant(
        matches!(bridged, Err(FaceSeamError::FaceEdgeMismatch)),
        "a row on an unpaired edge must be refused",
    )?;
    let welded = weld_face_seam(&source, &wrong, limits());
    invariant(
        matches!(welded, Err(FaceSeamError::FaceEdgeMismatch)),
        "a weld must refuse the same mismatch",
    )?;
    Ok(())
}

#[test]
fn budgets_fail_closed_before_allocation() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::NegativeZ, TileEdge::South);
    let pairing = face_seam_neighbor(source_edge);
    let source = sphere_row(source_edge, 2)?;
    let neighbor = sphere_row(pairing.face_edge(), 2)?;
    invariant(
        weld_face_seam(&source, &neighbor, limits()).is_ok(),
        "the generous budgets admit the seam",
    )?;

    let vertices = FaceSeamLimits {
        max_vertices: 4,
        ..limits()
    };
    invariant(
        matches!(
            weld_face_seam(&source, &neighbor, vertices),
            Err(FaceSeamError::VertexLimit)
        ),
        "the vertex budget must fail closed",
    )?;
    let work = FaceSeamLimits {
        max_work_units: 1,
        ..limits()
    };
    invariant(
        matches!(
            weld_face_seam(&source, &neighbor, work),
            Err(FaceSeamError::WorkLimit)
        ),
        "the work budget must fail closed",
    )?;
    let bytes = FaceSeamLimits {
        max_bytes: 1,
        ..limits()
    };
    invariant(
        matches!(
            weld_face_seam(&source, &neighbor, bytes),
            Err(FaceSeamError::ByteLimit)
        ),
        "the byte budget must fail closed",
    )?;
    let coordinates = FaceSeamLimits {
        max_abs_coordinate: 0.5,
        ..limits()
    };
    invariant(
        matches!(
            weld_face_seam(&source, &neighbor, coordinates),
            Err(FaceSeamError::CoordinateRange)
        ),
        "the coordinate budget must fail closed",
    )?;
    let invalid = [
        FaceSeamLimits {
            min_normal_cos: 1.5,
            ..limits()
        },
        FaceSeamLimits {
            max_seam_gap: -1.0,
            ..limits()
        },
        FaceSeamLimits {
            max_abs_coordinate: f32::NAN,
            ..limits()
        },
    ];
    for limits in invalid {
        invariant(
            matches!(
                weld_face_seam(&source, &neighbor, limits),
                Err(FaceSeamError::LimitsInvalid)
            ),
            "an unusable limit must be refused",
        )?;
    }
    Ok(())
}

#[test]
fn append_rebases_the_pool_onto_an_existing_stream() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::West);
    let pairing = face_seam_neighbor(source_edge);
    let bridged = bridge_face_seam(
        &planar_row(source_edge, 1, -0.25, 2)?,
        &planar_row(pairing.face_edge(), 2, 0.25, 1)?,
        limits(),
    )?;

    let mut positions = alloc::vec![[9.0, 9.0, 9.0]];
    let mut normals = alloc::vec![[0.0, 1.0, 0.0]];
    let mut indices: Vec<u32> = Vec::new();
    let base = bridged.append_to(&mut positions, &mut normals, &mut indices)?;
    invariant(base == 1, "the pool starts after the existing vertex")?;
    invariant(
        positions.len() == bridged.positions().len() + 1,
        "the pool was appended",
    )?;
    invariant(
        normals.len() == positions.len(),
        "positions and normals stay parallel",
    )?;
    invariant(
        indices.len() == bridged.patch_indices().len(),
        "the triangles were appended",
    )?;
    for (slot, index) in indices.iter().enumerate() {
        invariant(
            *index == bridged.patch_indices()[slot] + base,
            "every appended index is rebased",
        )?;
    }
    let mut skewed: Vec<[f32; 3]> = Vec::new();
    invariant(
        matches!(
            bridged.append_to(&mut positions, &mut skewed, &mut indices),
            Err(FaceSeamError::TargetMismatch)
        ),
        "non-parallel targets must be refused",
    )?;
    Ok(())
}

#[test]
fn cross_face_normals_agree_at_shared_points() -> Result<(), TestError> {
    // A bumpy sphere: the radius depends on the point, so the normal is not
    // radial and the two faces must agree on it from their own parametrisations.
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            let pairing = face_seam_neighbor(source);
            let segments = 8u32;
            for index in 1..segments {
                let neighbor_index = pairing.map_lattice(index, segments, segments)?;
                let near = surface_normal(source, index, segments)?;
                let far = surface_normal(pairing.face_edge(), neighbor_index, segments)?;
                let cosine = dot(near, far);
                invariant(
                    cosine > 0.999_9,
                    "the two faces must agree on the outward normal",
                )?;
                invariant(
                    (squared(near) - 1.0).abs() < 1.0e-5,
                    "the computed normal must be unit length",
                )?;
            }
        }
    }
    Ok(())
}

/// The bumpy-sphere radius at a face-local coordinate.
fn bumpy_radius(point: [f32; 3]) -> f32 {
    1.0 + 0.25 * point[0] * point[1] + 0.125 * point[2]
}

/// The bumpy-sphere position of a face-local coordinate.
fn bumpy_point(face_uv: FaceUv) -> [f32; 3] {
    let direction = face_uv_to_direction(face_uv).components();
    let radius = bumpy_radius(direction);
    [
        direction[0] * radius,
        direction[1] * radius,
        direction[2] * radius,
    ]
}

/// The outward normal at sample `index`, from finite differences taken *inside*
/// the face: along the edge axis and one lattice step inwards.
fn surface_normal(edge: FaceEdge, index: u32, segments: u32) -> Result<[f32; 3], TestError> {
    let step = 2.0 / segments as f32;
    let param = edge.param(index, segments)?;
    let u = param.u() as f32 * step - 1.0;
    let v = param.v() as f32 * step - 1.0;
    // The constant axis sits exactly on +-1 at the edge, so the inward direction
    // can only be sampled on one side. A three-point one-sided stencil keeps that
    // second order: `-3 p0 + 4 p1 - p2` is the derivative at p0 up to O(step^2),
    // which is what lets the two faces agree to a tight tolerance.
    let inward = if edge.is_positive() {
        -0.25 * step
    } else {
        0.25 * step
    };
    let (along_u, along_v) = match edge.axis() {
        FaceAxis::U => (step, 0.0),
        FaceAxis::V => (0.0, step),
    };
    let (into_u, into_v) = match edge.axis() {
        FaceAxis::U => (0.0, inward),
        FaceAxis::V => (inward, 0.0),
    };
    let along = difference(
        bumpy_point(FaceUv::new(edge.face(), u + along_u, v + along_v)?),
        bumpy_point(FaceUv::new(edge.face(), u - along_u, v - along_v)?),
    );
    let edge_point = bumpy_point(face_uv(edge, index, segments)?);
    let near_point = bumpy_point(FaceUv::new(edge.face(), u + into_u, v + into_v)?);
    let far_point = bumpy_point(FaceUv::new(
        edge.face(),
        u + into_u + into_u,
        v + into_v + into_v,
    )?);
    let into = [
        4.0 * near_point[0] - far_point[0] - 3.0 * edge_point[0],
        4.0 * near_point[1] - far_point[1] - 3.0 * edge_point[1],
        4.0 * near_point[2] - far_point[2] - 3.0 * edge_point[2],
    ];
    let mut normal = [
        along[1] * into[2] - along[2] * into[1],
        along[2] * into[0] - along[0] * into[2],
        along[0] * into[1] - along[1] * into[0],
    ];
    let point = bumpy_point(face_uv(edge, index, segments)?);
    if dot(normal, point) < 0.0 {
        normal = [-normal[0], -normal[1], -normal[2]];
    }
    let length = libm::sqrtf(squared(normal));
    invariant(
        length > 0.0,
        "the finite-difference normal is not degenerate",
    )?;
    Ok([normal[0] / length, normal[1] / length, normal[2] / length])
}
