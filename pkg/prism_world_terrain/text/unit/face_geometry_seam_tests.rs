//! Executable evidence for [`crate::face_geometry_seam`]: exact cross-face
//! resampling, the direct seam band, and attribute continuity across the seam.
//!
//! Everything is checked from the outside through the public ABI, and each
//! invariant is re-derived here instead of trusting the module's own validators:
//!
//! * the lattice correspondence is exact: `ring == 0` reproduces the shipped
//!   [`FaceEdge::param`] bit for bit, and the along map is an involutive
//!   fixed-point transform that agrees with the shipped
//!   [`FaceSeamNeighbor::map_lattice`];
//! * a cross-face sample and the same sample *unfolded* into the source's
//!   parameter domain are the same sphere point, compared with `f32`'s `==`
//!   rather than with `to_bits`, because `-u` legitimately produces `-0.0`;
//! * the band's pool, shared-vertex count and triangle count are the closed forms
//!   `2^s + 2^n + 2`, `2^min + 1` and `2 * 2^min` / `3 * 2^min`, and each is
//!   checked independently of the module's own closed-form helpers;
//! * the seam normals are the unit bisector of the two sides, written to both
//!   pool vertices, so the two sides cannot shade the seam differently;
//! * the seam-atlas `u` coordinate is the identical `u32` on both sides, which is
//!   the only way to promise zero bilinear error across a face change;
//! * a three-face corner collapses to exactly one pooled vertex;
//! * the degenerate inputs of the seam - the poles, a reversed winding, inverted
//!   normals, a LOD distance above one, coincident rows - each have their own
//!   explicit verdict, and the four budgets fail closed one unit early.
//!
//! Kept outside `src/` per `docs/CODE_RULES.md`; `src/lib.rs` wires this file in
//! with `#[cfg(test)] #[path = "../text/unit/face_geometry_seam_tests.rs"]`.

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
    /// The seam geometry rejected an input the test expected it to accept.
    Geometry(FaceGeometrySeamError),
    /// The shipped seam surface rejected an input the test built.
    Seam(FaceSeamError),
    /// The shipped cube-sphere map rejected a coordinate the test built.
    Sphere(CubeSphereError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
}

// The runtime prints a failing test's `Debug` output, so the message carries the
// underlying error instead of a bare variant name.
impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Geometry(error) => write!(formatter, "seam geometry error: {error:?}"),
            Self::Seam(error) => write!(formatter, "seam error: {error:?}"),
            Self::Sphere(error) => write!(formatter, "cube-sphere error: {error:?}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
        }
    }
}

impl From<FaceGeometrySeamError> for TestError {
    fn from(error: FaceGeometrySeamError) -> Self {
        Self::Geometry(error)
    }
}

impl From<FaceSeamError> for TestError {
    fn from(error: FaceSeamError) -> Self {
        Self::Seam(error)
    }
}

impl From<CubeSphereError> for TestError {
    fn from(error: CubeSphereError) -> Self {
        Self::Sphere(error)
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

/// Reports whether a stitch was refused with exactly `expected`.
///
/// The welds carry no `PartialEq` (they own vertex pools), so a refused stitch is
/// inspected through the error it carries instead of compared whole.
fn failed_with<T>(
    result: Result<T, FaceGeometrySeamError>,
    expected: FaceGeometrySeamError,
) -> bool {
    match result {
        Err(error) => error == expected,
        Ok(_) => false,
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
        // Wider than the crack these rows leave (about 9e-4), so an honest stitch
        // is admitted and a mis-paired row, which is about a seam wide, is not.
        max_seam_gap: 0.01,
        min_normal_cos: 0.999,
    }
}

/// The dot product of two vectors.
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The difference of two vectors.
fn difference(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The cross product of two vectors.
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The squared length of a vector.
fn squared(vector: [f32; 3]) -> f32 {
    dot(vector, vector)
}

/// The distance between two points.
fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    libm::sqrtf(squared(difference(a, b)))
}

/// The unit vector along `vector`.
fn normalize(vector: [f32; 3]) -> Result<[f32; 3], TestError> {
    let length = libm::sqrtf(squared(vector));
    if !length.is_finite() || length <= 0.0 {
        return Err(TestError::Invariant("degenerate vector"));
    }
    Ok([vector[0] / length, vector[1] / length, vector[2] / length])
}

/// The angle between two unit vectors, in radians.
fn angle(a: [f32; 3], b: [f32; 3]) -> f32 {
    libm::acosf(dot(a, b).clamp(-1.0, 1.0))
}

/// A unit tangent at `direction`, used to tilt a normal symmetrically.
fn tangent(direction: [f32; 3]) -> Result<[f32; 3], TestError> {
    let axis = normalize(cross(direction, [1.0, 0.0, 0.0]))?;
    Ok(axis)
}

/// The unit-sphere point of one lattice sample, through the shipped edge mapping.
///
/// This is the *unfolded* reference path: it uses [`FaceEdge::param`] and the
/// cube-sphere map of the edge's own face, and nothing from the module under
/// test.
fn sphere_point(edge: FaceEdge, along: u32, segments: u32) -> Result<[f32; 3], TestError> {
    let param = edge.param(along, segments)?;
    let scale = 2.0 / segments as f32;
    let u = param.u() as f32 * scale - 1.0;
    let v = param.v() as f32 * scale - 1.0;
    let face_uv = FaceUv::new(edge.face(), u, v)?;
    Ok(face_uv_to_direction(face_uv).components())
}

/// Builds a seam row from a sample function.
///
/// A row is by definition the seam line itself, so the samples are the ring-`0`
/// lattice points.
fn row_from<F>(edge: FaceEdge, lod: u32, sample: F) -> Result<FaceSeamRow, TestError>
where
    F: Fn(u32) -> Result<([f32; 3], [f32; 3]), TestError>,
{
    let segments = 1u32 << lod;
    let mut vertices: Vec<FaceSeamVertex> = Vec::new();
    for along in 0..=segments {
        let (position, normal) = sample(along)?;
        vertices.push(FaceSeamVertex { position, normal });
    }
    Ok(FaceSeamRow::new(edge, lod, vertices)?)
}

/// The position and normal of one radial sample.
fn radial(direction: [f32; 3], radius: f32, tilt: f32) -> Result<([f32; 3], [f32; 3]), TestError> {
    let position = [
        direction[0] * radius,
        direction[1] * radius,
        direction[2] * radius,
    ];
    let offset = tangent(direction)?;
    let normal = normalize([
        direction[0] + tilt * offset[0],
        direction[1] + tilt * offset[1],
        direction[2] + tilt * offset[2],
    ])?;
    Ok((position, normal))
}

/// A row of the seam line of `edge`, displaced radially by `radius`.
fn sphere_row(edge: FaceEdge, lod: u32, radius: f32, tilt: f32) -> Result<FaceSeamRow, TestError> {
    let segments = 1u32 << lod;
    row_from(edge, lod, |along| {
        radial(sphere_point(edge, along, segments)?, radius, tilt)
    })
}

/// The same row, with every sample's normal negated.
fn sphere_row_inverted(edge: FaceEdge, lod: u32, radius: f32) -> Result<FaceSeamRow, TestError> {
    let segments = 1u32 << lod;
    row_from(edge, lod, |along| {
        let (position, normal) = radial(sphere_point(edge, along, segments)?, radius, 0.0)?;
        Ok((position, [-normal[0], -normal[1], -normal[2]]))
    })
}

/// The same row, walked in the opposite direction.
fn sphere_row_reversed(edge: FaceEdge, lod: u32, radius: f32) -> Result<FaceSeamRow, TestError> {
    let segments = 1u32 << lod;
    row_from(edge, lod, |along| {
        radial(sphere_point(edge, segments - along, segments)?, radius, 0.0)
    })
}

/// The first edge whose cube pairing is not reversed, which makes a cross-face
/// weld directly comparable with an interior one.
fn forward_pairing_edge() -> Result<FaceEdge, TestError> {
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            if !face_seam_neighbor(source).orientation().reversed() {
                return Ok(source);
            }
        }
    }
    Err(TestError::Invariant("no forward pairing"))
}

#[test]
fn seam_lattice_reproduces_the_shipped_edge_param() -> Result<(), TestError> {
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let face_edge = FaceEdge::new(face, edge);
            for lod in 0..=3u32 {
                let segments = 1u32 << lod;
                for along in 0..=segments {
                    let shipped = face_edge.param(along, segments)?;
                    let lattice = seam_lattice(face_edge, along, 0, segments)?;
                    invariant(
                        lattice.u() == shipped.u() && lattice.v() == shipped.v(),
                        "ring 0 must be the shipped edge parameter",
                    )?;
                    // The ring walks inward: one cell in is one edge further in
                    // the face's own axis, so the point stays in the face.
                    let inward = seam_lattice(face_edge, along, 1, segments)?;
                    invariant(
                        inward.u() <= segments && inward.v() <= segments,
                        "ring 1 must stay inside the face",
                    )?;
                    checked += 1;
                }
            }
        }
    }
    invariant(checked == 6 * 4 * (2 + 3 + 5 + 9), "seam lattice coverage")?;
    Ok(())
}

#[test]
fn map_along_is_exact_and_involutive() -> Result<(), TestError> {
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            let pairing = face_seam_neighbor(source);
            for lod in 0..=3u32 {
                for gap in 0..=1u32 {
                    let coarse = 1u32 << lod;
                    let fine = 1u32 << (lod + gap);
                    for (source_segments, neighbor_segments) in
                        [(fine, fine), (coarse, fine), (fine, coarse)]
                    {
                        let alignment = SeamAlignment::from_edges(
                            SeamLink::CubeEdge,
                            source,
                            source_segments,
                            neighbor_segments,
                        )?;
                        invariant(
                            alignment.fine_segments() == neighbor_segments.max(source_segments),
                            "fine lattice",
                        )?;
                        invariant(
                            alignment.coarse_segments() == neighbor_segments.min(source_segments),
                            "coarse lattice",
                        )?;
                        // Only the shared (coarser) lattice exists on both sides,
                        // so that is the lattice the pairing has to map exactly.
                        let shared_segments = source_segments.min(neighbor_segments);
                        let source_stride = source_segments / shared_segments;
                        let neighbor_stride = neighbor_segments / shared_segments;
                        for shared in 0..=shared_segments {
                            let along = shared * source_stride;
                            let mapped = alignment.map_along(along)?;
                            // The shipped map is the same transform, so a drift
                            // between the two would show up here.
                            let shipped =
                                pairing.map_lattice(along, source_segments, neighbor_segments)?;
                            invariant(mapped == shipped, "map_along must match map_lattice")?;
                            let expected = if alignment.reversed() {
                                neighbor_segments - shared * neighbor_stride
                            } else {
                                shared * neighbor_stride
                            };
                            invariant(
                                mapped == expected,
                                "the along map must be the fixed-point transform of the pairing",
                            )?;
                            let back = alignment.map_along_back(mapped)?;
                            invariant(back == along, "the along map must be involutive")?;
                            // Fixed point round trip: the paired parameters are
                            // the same raw `u32`, not merely the same `f32`.
                            let forward = alignment.param(SeamSide::Source, along)?;
                            let backward = alignment.param(SeamSide::Neighbor, mapped)?;
                            invariant(
                                pairing.map_param(backward).get() == forward.get(),
                                "paired parameters must be bitwise equal",
                            )?;
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    invariant(checked > 0, "map coverage")?;
    Ok(())
}

#[test]
fn cross_face_resampling_is_the_unfolded_reference() -> Result<(), TestError> {
    let mut compared = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source = FaceEdge::new(face, edge);
            let neighbor = face_seam_neighbor(source).face_edge();
            for lod in 0..=3u32 {
                let segments = 1u32 << lod;
                let alignment =
                    SeamAlignment::from_edges(SeamLink::CubeEdge, source, segments, segments)?;
                invariant(
                    alignment.neighbor() == neighbor,
                    "the alignment derives the neighbor edge from the shipped table",
                )?;
                for along in 0..=segments {
                    // The neighbour's own sampling path: its face, its lattice.
                    let mirrored = alignment.map_along(along)?;
                    let cross = alignment.direction(SeamSide::Neighbor, mirrored, 0)?;
                    // The unfolded reference: the *source* face's mapping at the
                    // source lattice index, i.e. the second face placed into the
                    // same parameter domain.
                    let unfolded = sphere_point(source, along, segments)?;
                    invariant(
                        cross == unfolded,
                        "a cross-face sample must equal the unfolded reference bitwise",
                    )?;
                    // `f32` equality, not `to_bits`: `-u` may produce `-0.0`, and
                    // both spellings are the same point.
                    invariant(
                        dot(cross, unfolded) > 0.0,
                        "the paired samples must not be antipodal",
                    )?;
                    compared += 1;
                }
            }
        }
    }
    invariant(compared == 6 * 4 * (2 + 3 + 5 + 9), "resampling coverage")?;
    Ok(())
}

#[test]
fn a_cross_face_stitch_equals_the_unfolded_stitch() -> Result<(), TestError> {
    let mut compared = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source_edge = FaceEdge::new(face, edge);
            let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
            for lod in 0..=2u32 {
                let segments = 1u32 << lod;
                let alignment =
                    SeamAlignment::from_edges(SeamLink::CubeEdge, source_edge, segments, segments)?;
                let source = sphere_row(source_edge, lod, 1.0, 0.0)?;
                // Built by walking the second face's own lattice.
                let cross = sphere_row(neighbor_edge, lod, 1.0009, 0.0)?;
                // Built by unfolding the second face into the source's domain:
                // the same sphere points through the *source* face's mapping.
                let unfolded = row_from(neighbor_edge, lod, |along| {
                    radial(
                        sphere_point(source_edge, alignment.map_along_back(along)?, segments)?,
                        1.0009,
                        0.0,
                    )
                })?;
                for (left, right) in cross.vertices().iter().zip(unfolded.vertices()) {
                    invariant(
                        left.position == right.position,
                        "unfolded samples must be bitwise the cross-face samples",
                    )?;
                    invariant(
                        left.normal == right.normal,
                        "unfolded normals must be bitwise the cross-face normals",
                    )?;
                }
                let cross_weld = stitch_face_seam(&source, &cross, SeamLink::CubeEdge, limits())?;
                let unfolded_weld =
                    stitch_face_seam(&source, &unfolded, SeamLink::CubeEdge, limits())?;
                invariant(
                    cross_weld.positions() == unfolded_weld.positions(),
                    "the two stitches must pool the same positions",
                )?;
                invariant(
                    cross_weld.normals() == unfolded_weld.normals(),
                    "the two stitches must pool the same normals",
                )?;
                invariant(
                    cross_weld.patch_indices() == unfolded_weld.patch_indices(),
                    "the two stitches must emit the same wiring",
                )?;
                compared += 1;
            }
        }
    }
    invariant(compared == 6 * 4 * 3, "stitch comparison coverage")?;
    Ok(())
}

#[test]
fn an_interior_link_is_the_identity_frame() -> Result<(), TestError> {
    let face = CubeFace::PositiveZ;
    for lod in 0..=2u32 {
        let segments = 1u32 << lod;
        // An intra-face seam frames its shared line once, so both sides say the
        // same thing about it and no parameter transform is needed at all.
        for edge in EDGES {
            let shared = FaceEdge::new(face, edge);
            let alignment =
                SeamAlignment::from_edges(SeamLink::FaceInterior, shared, segments, segments)?;
            invariant(!alignment.reversed(), "interior seams are not reversed")?;
            invariant(
                alignment.pairing().is_none(),
                "interior seams have no pairing",
            )?;
            for along in 0..=segments {
                invariant(
                    alignment.map_along(along)? == along,
                    "an interior along map is the identity",
                )?;
                invariant(
                    alignment.direction(SeamSide::Neighbor, along, 0)?
                        == alignment.direction(SeamSide::Source, along, 0)?,
                    "an interior seam's two sides sample the same point",
                )?;
            }
            // The rows carry positions, so two tiles of one face are free to
            // disagree in radius; only the frame is shared.
            let source = sphere_row(shared, lod, 1.0, 0.0)?;
            let neighbor = sphere_row(shared, lod, 1.0009, 0.0)?;
            let interior = stitch_face_seam(&source, &neighbor, SeamLink::FaceInterior, limits())?;
            invariant(
                interior.stats().triangles == 2 * segments as usize,
                "interior band is two triangles per cell",
            )?;
            invariant(
                interior.stats().welded_vertices == 2 * segments as usize + 2,
                "interior pool",
            )?;
            invariant(
                interior.stats().shared_vertices == segments as usize + 1,
                "interior shared row",
            )?;
            invariant(
                interior.source_to_welded() == (0..=segments).collect::<Vec<u32>>(),
                "interior source map is the identity",
            )?;
        }
        // The interior stitch must reuse the cross-face wiring verbatim, so a
        // caller can swap the link without touching a draw stream.
        let forward = forward_pairing_edge()?;
        let cross_neighbor = face_seam_neighbor(forward).face_edge();
        let cross_source_row = sphere_row(forward, lod, 1.0, 0.0)?;
        let cross_neighbor_row = sphere_row(cross_neighbor, lod, 1.0009, 0.0)?;
        let cross = stitch_face_seam(
            &cross_source_row,
            &cross_neighbor_row,
            SeamLink::CubeEdge,
            limits(),
        )?;
        let same_face_row = sphere_row(forward, lod, 1.0009, 0.0)?;
        let same_face = stitch_face_seam(
            &cross_source_row,
            &same_face_row,
            SeamLink::FaceInterior,
            limits(),
        )?;
        invariant(
            cross.patch_indices() == same_face.patch_indices(),
            "a forward cross-face band and an interior band wire identically",
        )?;
    }
    Ok(())
}

#[test]
fn equal_lod_band_matches_the_closed_form() -> Result<(), TestError> {
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source_edge = FaceEdge::new(face, edge);
            let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
            for lod in 0..=3u32 {
                let segments = 1usize << lod;
                let source = sphere_row(source_edge, lod, 1.0, 0.0)?;
                let neighbor = sphere_row(neighbor_edge, lod, 1.0009, 0.0)?;
                let weld = stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, limits())?;
                let pool = 2 * segments + 2;
                let shared = segments + 1;
                let triangles = 2 * segments;
                invariant(weld.positions().len() == pool, "equal-LOD pool")?;
                invariant(weld.normals().len() == pool, "equal-LOD normals")?;
                invariant(weld.stats().welded_vertices == pool, "equal-LOD stats pool")?;
                invariant(weld.stats().shared_vertices == shared, "equal-LOD shared")?;
                invariant(weld.stats().triangles == triangles, "equal-LOD triangles")?;
                invariant(weld.stats().lod_delta == 0, "equal-LOD distance")?;
                invariant(
                    weld.patch_indices().len() == triangles * 3,
                    "equal-LOD index count",
                )?;
                invariant(
                    seam_band_vertices(lod, lod)? == pool,
                    "equal-LOD vertex closed form",
                )?;
                invariant(
                    seam_band_shared_vertices(lod, lod)? == shared,
                    "equal-LOD shared closed form",
                )?;
                invariant(
                    seam_band_triangles(lod, lod)? == triangles,
                    "equal-LOD triangle closed form",
                )?;
                invariant(
                    seam_band_triangles_per_cell(lod, lod)? == 2,
                    "equal-LOD triangles per cell",
                )?;
                // The two rows are apart, so the measured gap must be the real
                // displacement rather than a nominal zero.
                invariant(weld.stats().max_seam_gap > 0.0, "equal-LOD gap is measured")?;
                invariant(weld.stats().max_seam_gap < 0.01, "equal-LOD gap is small")?;
                checked += 1;
            }
        }
    }
    invariant(checked == 6 * 4 * 4, "equal-LOD coverage")?;
    Ok(())
}

#[test]
fn lod_gap_one_band_matches_the_closed_form() -> Result<(), TestError> {
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source_edge = FaceEdge::new(face, edge);
            let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
            for lod in 0..=3u32 {
                for coarse_is_source in [true, false] {
                    let (source_lod, neighbor_lod) = if coarse_is_source {
                        (lod, lod + 1)
                    } else {
                        (lod + 1, lod)
                    };
                    let source = sphere_row(source_edge, source_lod, 1.0, 0.0)?;
                    let neighbor = sphere_row(neighbor_edge, neighbor_lod, 1.0009, 0.0)?;
                    let weld = stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, limits())?;
                    let coarse = 1usize << lod;
                    let pool = (1usize << source_lod) + (1usize << neighbor_lod) + 2;
                    let shared = coarse + 1;
                    let triangles = 3 * coarse;
                    invariant(weld.positions().len() == pool, "gap-one pool")?;
                    invariant(weld.stats().welded_vertices == pool, "gap-one stats pool")?;
                    invariant(weld.stats().shared_vertices == shared, "gap-one shared")?;
                    invariant(weld.stats().triangles == triangles, "gap-one triangles")?;
                    invariant(weld.stats().lod_delta == 1, "gap-one distance")?;
                    invariant(weld.stats().synthetic_vertices == 0, "no synthetic vertex")?;
                    invariant(
                        weld.patch_indices().len() == triangles * 3,
                        "gap-one index count",
                    )?;
                    invariant(
                        seam_band_vertices(source_lod, neighbor_lod)? == pool,
                        "gap-one vertex closed form",
                    )?;
                    invariant(
                        seam_band_shared_vertices(source_lod, neighbor_lod)? == shared,
                        "gap-one shared closed form",
                    )?;
                    invariant(
                        seam_band_triangles(source_lod, neighbor_lod)? == triangles,
                        "gap-one triangle closed form",
                    )?;
                    invariant(
                        seam_band_triangles_per_cell(source_lod, neighbor_lod)? == 3,
                        "gap-one triangles per cell",
                    )?;
                    checked += 1;
                }
            }
        }
    }
    invariant(checked == 6 * 4 * 4 * 2, "gap-one coverage")?;
    Ok(())
}

#[test]
fn a_lod_gap_of_two_needs_the_ladder() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    let source = sphere_row(source_edge, 0, 1.0, 0.0)?;
    let neighbor = sphere_row(neighbor_edge, 2, 1.0009, 0.0)?;
    let error = stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, limits());
    invariant(
        failed_with(error, FaceGeometrySeamError::LodDeltaNotAdjacent),
        "a LOD gap of two must be refused by the band",
    )?;
    invariant(
        seam_band_triangles(0, 2) == Err(FaceGeometrySeamError::LodDeltaNotAdjacent),
        "the triangle closed form refuses a LOD gap of two",
    )?;
    invariant(
        seam_band_triangles_per_cell(2, 0) == Err(FaceGeometrySeamError::LodDeltaNotAdjacent),
        "the per-cell closed form refuses a LOD gap of two",
    )?;
    invariant(
        seam_band_vertices(0, 3) == Err(FaceGeometrySeamError::LodDeltaNotAdjacent),
        "the vertex closed form refuses a LOD gap of three",
    )?;
    Ok(())
}

#[test]
fn seam_normals_are_the_unit_bisector_on_both_sides() -> Result<(), TestError> {
    let tilt = 0.05f32;
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source_edge = FaceEdge::new(face, edge);
            let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
            for lod in 0..=2u32 {
                let segments = 1u32 << lod;
                // The two sides lean by the same angle in opposite directions, so
                // their bisector is the axis itself and any deviation from it is
                // pure `f32` rounding.
                let source = sphere_row(source_edge, lod, 1.0, tilt)?;
                let neighbor = sphere_row(neighbor_edge, lod, 1.0009, -tilt)?;
                let alignment =
                    SeamAlignment::from_edges(SeamLink::CubeEdge, source_edge, segments, segments)?;
                let mut limits_local = limits();
                limits_local.min_normal_cos = 0.99;
                let weld = stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, limits_local)?;
                for along in 0..=segments {
                    let mirrored = alignment.map_along(along)?;
                    let near = weld.source_to_welded()[along as usize] as usize;
                    let far = weld.neighbor_to_welded()[mirrored as usize] as usize;
                    let left = weld.normals()[near];
                    invariant(
                        left == weld.normals()[far],
                        "both sides of a shared point must carry one normal",
                    )?;
                    let source_normal = source.vertices()[along as usize].normal;
                    let neighbor_normal = neighbor.vertices()[mirrored as usize].normal;
                    // Equidistant from both inputs, which is what "bisector" means
                    // without relying on the arithmetic order.
                    let left_angle = angle(left, source_normal);
                    let right_angle = angle(left, neighbor_normal);
                    invariant(
                        (left_angle - right_angle).abs() < 1e-6,
                        "the pooled normal must bisect the two sides",
                    )?;
                    // And the input normals really are apart, so the bisector is
                    // not simply one of the inputs.
                    invariant(
                        angle(source_normal, neighbor_normal) > 0.05,
                        "the two sides must lean in opposite directions",
                    )?;
                    // Symmetry puts the bisector back on the radial axis.
                    invariant(
                        distance(left, normalize(weld.positions()[near])?) < 1e-6,
                        "a symmetric tilt must bisect onto the radial axis",
                    )?;
                    checked += 1;
                }
            }
        }
    }
    invariant(checked > 0, "normal coverage")?;
    Ok(())
}

#[test]
fn cross_face_normals_agree_across_the_seam() -> Result<(), TestError> {
    let mut worst_input = 0.0f32;
    let mut worst_output = 0.0f32;
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source_edge = FaceEdge::new(face, edge);
            let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
            for lod in 0..=3u32 {
                let segments = 1u32 << lod;
                let source = sphere_row(source_edge, lod, 1.0, 0.0)?;
                let neighbor = sphere_row(neighbor_edge, lod, 1.0009, 0.0)?;
                let alignment =
                    SeamAlignment::from_edges(SeamLink::CubeEdge, source_edge, segments, segments)?;
                let weld = stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, limits())?;
                for along in 0..=segments {
                    let mirrored = alignment.map_along(along)?;
                    let input_source = source.vertices()[along as usize].normal;
                    let input_neighbor = neighbor.vertices()[mirrored as usize].normal;
                    worst_input = worst_input.max(angle(input_source, input_neighbor));
                    let near = weld.source_to_welded()[along as usize] as usize;
                    let far = weld.neighbor_to_welded()[mirrored as usize] as usize;
                    worst_output =
                        worst_output.max(angle(weld.normals()[near], weld.normals()[far]));
                    checked += 1;
                }
            }
        }
    }
    invariant(checked > 0, "seam normal coverage")?;
    // The task's threshold; the measured value is reported in the design note.
    invariant(worst_input < 1e-4, "cross-seam input normals must agree")?;
    invariant(
        worst_input == 0.0,
        "the two sides' input normals must agree bitwise",
    )?;
    invariant(
        worst_output == 0.0,
        "a stitched seam must share the normal bitwise",
    )?;
    Ok(())
}

#[test]
fn atlas_uv_is_seamless_across_the_faces() -> Result<(), TestError> {
    let mut worst_u = 0.0f32;
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source_edge = FaceEdge::new(face, edge);
            let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
            for lod in 0..=3u32 {
                for gap in 0..=1u32 {
                    let source_segments = 1u32 << lod;
                    let neighbor_segments = 1u32 << (lod + gap);
                    let alignment = SeamAlignment::from_edges(
                        SeamLink::CubeEdge,
                        source_edge,
                        source_segments,
                        neighbor_segments,
                    )?;
                    invariant(
                        alignment.neighbor() == neighbor_edge,
                        "the atlas pairs the edge the shipped table names",
                    )?;
                    // Sample the seam itself: `2^min + 1` points, both sides.
                    for along in 0..=source_segments {
                        let mirrored = alignment.map_along(along)?;
                        let left = alignment.atlas_uv(SeamSide::Source, along, 0)?;
                        let right = alignment.atlas_uv(SeamSide::Neighbor, mirrored, 0)?;
                        invariant(
                            left.u_raw() == right.u_raw(),
                            "the atlas u must be the same u32 on both sides",
                        )?;
                        invariant(left.v_raw() == 0, "the seam itself has v == 0")?;
                        invariant(
                            right.v_raw() == 0,
                            "the seam itself has v == 0 on both sides",
                        )?;
                        worst_u = worst_u.max((left.u() - right.u()).abs());
                        checked += 1;
                    }
                    // Off the seam, equal physical distances must give equal
                    // across coordinates, otherwise a LOD change tears the atlas.
                    let ratio = neighbor_segments / source_segments;
                    for along in 0..=source_segments {
                        let mirrored = alignment.map_along(along)?;
                        let left = alignment.atlas_uv(SeamSide::Source, along, 1)?;
                        let right = alignment.atlas_uv(SeamSide::Neighbor, mirrored, ratio)?;
                        invariant(
                            left.v_raw().unsigned_abs() == right.v_raw().unsigned_abs(),
                            "equal ring distances must give equal atlas v",
                        )?;
                        invariant(
                            left.v_raw() < 0 && right.v_raw() > 0,
                            "the atlas must put the two sides on opposite sides",
                        )?;
                        invariant(
                            left.u_raw() == right.u_raw(),
                            "off-seam samples keep the paired u",
                        )?;
                    }
                }
            }
        }
    }
    invariant(checked > 0, "atlas coverage")?;
    // The atlas `u` is one `u32` derived once and shared by both sides, so the
    // difference is not merely small: it is exactly nothing.
    invariant(
        worst_u < 1e-6,
        "the measured atlas u difference must be zero",
    )?;
    invariant(worst_u == 0.0, "the atlas u must agree bitwise")?;
    Ok(())
}

#[test]
fn a_cube_corner_merges_into_one_vertex() -> Result<(), TestError> {
    let lod = 2u32;
    let segments = (1u32 << lod) as usize;
    // The three faces that meet at (1, 1, 1), each on an edge that touches it.
    let sides = [
        sphere_row(
            FaceEdge::new(CubeFace::PositiveZ, TileEdge::North),
            lod,
            1.0,
            0.0,
        )?,
        sphere_row(
            FaceEdge::new(CubeFace::PositiveX, TileEdge::West),
            lod,
            1.0,
            0.0,
        )?,
        sphere_row(
            FaceEdge::new(CubeFace::PositiveY, TileEdge::East),
            lod,
            1.0,
            0.0,
        )?,
    ];
    let references: [&FaceSeamRow; 3] = [&sides[0], &sides[1], &sides[2]];
    let weld = stitch_face_corner(references, limits())?;
    let pool = 3 * (segments + 1) - 2;
    invariant(weld.positions().len() == pool, "corner pool")?;
    invariant(weld.stats().welded_vertices == pool, "corner stats pool")?;
    invariant(
        weld.stats().shared_vertices == 3,
        "three sides share the corner",
    )?;
    invariant(weld.stats().triangles == 0, "a corner emits no triangle")?;
    let corner = normalize([1.0, 1.0, 1.0])?;
    let corner_index = weld.corner_index() as usize;
    // Exactly one pooled vertex is the corner, and all three sides name it.
    let mut at_corner = 0usize;
    for position in weld.positions() {
        if distance(*position, corner) < 1e-6 {
            at_corner += 1;
        }
    }
    invariant(at_corner == 1, "the corner must be a single pooled vertex")?;
    invariant(
        distance(weld.positions()[corner_index], corner) < 1e-6,
        "the corner index must be the corner",
    )?;
    invariant(
        distance(weld.normals()[corner_index], corner) < 1e-6,
        "the corner normal must be the three-way bisector",
    )?;
    let mut named = 0usize;
    for (side, map) in weld.side_maps().iter().enumerate() {
        invariant(map.len() == segments + 1, "every side keeps its samples")?;
        // Which end of a row the corner sits on follows from the edge's own
        // direction, so it is read off the geometry instead of assumed.
        let row = references[side];
        let near_end = distance(row.vertices()[0].position, corner) < 1e-6;
        let far_end = distance(row.vertices()[row.vertices().len() - 1].position, corner) < 1e-6;
        invariant(near_end || far_end, "the corner is one of the row's ends")?;
        invariant(near_end != far_end, "the corner is exactly one end")?;
        let corner_row = if near_end {
            0
        } else {
            row.vertices().len() - 1
        };
        invariant(
            map[corner_row] as usize == corner_index,
            "the corner end is mapped to the shared vertex",
        )?;
        let mut found = false;
        for pooled in map.iter() {
            if *pooled as usize == corner_index {
                found = true;
                named += 1;
            }
        }
        invariant(found, "every side must name the shared corner")?;
    }
    invariant(named == 3, "all three sides participate")?;
    // The pool is exactly covered: no orphan vertex, and the corner is the only
    // vertex three sides may name (every other sample sits on exactly one side).
    let mut seen: Vec<bool> = alloc::vec![false; pool];
    for map in weld.side_maps() {
        for pooled in map.iter() {
            let index = *pooled as usize;
            invariant(index < pool, "corner map stays in the pool")?;
            if seen[index] {
                invariant(index == corner_index, "only the corner may be shared")?;
            }
            seen[index] = true;
        }
    }
    invariant(
        seen.iter().all(|value| *value),
        "every pooled vertex is used",
    )?;
    // Two rows on one face cannot be three faces meeting at a point.
    let duplicate = stitch_face_corner([&sides[0], &sides[0], &sides[2]], limits());
    invariant(
        failed_with(duplicate, FaceGeometrySeamError::FaceEdgeMismatch),
        "two rows on one face are refused",
    )?;
    // A row that does not reach the corner cannot contribute to it.
    let off_corner = sphere_row(
        FaceEdge::new(CubeFace::NegativeZ, TileEdge::South),
        lod,
        1.0,
        0.0,
    )?;
    let missing = stitch_face_corner([&sides[0], &sides[1], &off_corner], limits());
    invariant(
        failed_with(missing, FaceGeometrySeamError::CornerNotShared),
        "a row away from the corner is refused",
    )?;
    Ok(())
}

#[test]
fn pole_samples_are_refused_and_real_seams_never_hit_one() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    let segments = 4u32;
    // A row whose middle sample sits on the +Y pole axis has no atlas direction.
    let poled = row_from(source_edge, 2, |along| {
        if along == 2 {
            Ok(([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]))
        } else {
            radial(sphere_point(source_edge, along, segments)?, 1.0, 0.0)
        }
    })?;
    let neighbor = sphere_row(neighbor_edge, 2, 1.0009, 0.0)?;
    let refused = stitch_face_seam(&poled, &neighbor, SeamLink::CubeEdge, limits());
    invariant(
        failed_with(refused, FaceGeometrySeamError::PoleOnSeam),
        "a sample on the pole axis is refused",
    )?;
    let corner_refused = stitch_face_corner([&poled, &neighbor, &neighbor], limits());
    invariant(
        failed_with(corner_refused, FaceGeometrySeamError::PoleOnSeam),
        "the corner merge refuses a pole too",
    )?;
    // The poles are face centres, so no real seam sample can be one.
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let face_edge = FaceEdge::new(face, edge);
            for lod in 0..=3u32 {
                let row = sphere_row(face_edge, lod, 1.0, 0.0)?;
                for vertex in row.vertices() {
                    invariant(
                        vertex.position[0] != 0.0 || vertex.position[2] != 0.0,
                        "a cube edge never reaches a pole",
                    )?;
                    checked += 1;
                }
            }
        }
    }
    invariant(checked > 0, "pole coverage")?;
    Ok(())
}

#[test]
fn a_reversed_neighbor_row_is_a_winding_conflict() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::East);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    let source = sphere_row(source_edge, 2, 1.0, 0.0)?;
    let reversed = sphere_row_reversed(neighbor_edge, 2, 1.0009)?;
    let refused = stitch_face_seam(&source, &reversed, SeamLink::CubeEdge, limits());
    invariant(
        failed_with(refused, FaceGeometrySeamError::WindingMismatch),
        "a reversed neighbor row must be a winding conflict",
    )?;
    Ok(())
}

#[test]
fn inverted_neighbor_normals_are_a_normal_mismatch() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::East);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    let source = sphere_row(source_edge, 2, 1.0, 0.0)?;
    let inverted = sphere_row_inverted(neighbor_edge, 2, 1.0009)?;
    let refused = stitch_face_seam(&source, &inverted, SeamLink::CubeEdge, limits());
    invariant(
        failed_with(refused, FaceGeometrySeamError::NormalMismatch),
        "inverted neighbor normals must be refused",
    )?;
    // Antipodal normals never reach the bisector: the cosine rule is checked
    // first, and `min_normal_cos` is admitted only in `[0, 1]`, so a cosine of
    // -1 is refused whether the budget is strict or as loose as it can be. The
    // `DegenerateNormal` arm of the bisector stays defensive for that reason.
    let mut relaxed = limits();
    relaxed.min_normal_cos = 0.0;
    let still_refused = stitch_face_seam(&source, &inverted, SeamLink::CubeEdge, relaxed);
    invariant(
        failed_with(still_refused, FaceGeometrySeamError::NormalMismatch),
        "the loosest admitted cosine still refuses opposite normals",
    )?;
    Ok(())
}

#[test]
fn coincident_rows_are_a_weld_not_a_band() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::East);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    let source = sphere_row(source_edge, 2, 1.0, 0.0)?;
    let neighbor = sphere_row(neighbor_edge, 2, 1.0, 0.0)?;
    let refused = stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, limits());
    invariant(
        failed_with(refused, FaceGeometrySeamError::DegenerateTriangle),
        "coincident rows carry no band area, so they are a weld",
    )?;
    Ok(())
}

#[test]
fn budgets_fail_closed_one_unit_early() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::East);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    // Coarse 2 / fine 3, so the hand-computed closed forms are:
    //   pool = 4 + 8 + 2 = 14, shared = 5, triangles = 3 * 4 = 12,
    //   work = 14 * 8 + 5 * 8 + 12 * 4 = 200,
    //   peak = 14 * 24 + 14 * 8 + 36 * 4 = 592.
    let source = sphere_row(source_edge, 2, 1.0, 0.0)?;
    let neighbor = sphere_row(neighbor_edge, 3, 1.0009, 0.0)?;
    let mut exact = limits();
    exact.max_vertices = 14;
    exact.max_triangles = 12;
    exact.max_work_units = 200;
    exact.max_bytes = 592;
    let weld = stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, exact)?;
    invariant(weld.stats().welded_vertices == 14, "exact pool")?;
    invariant(weld.stats().triangles == 12, "exact triangles")?;
    invariant(weld.stats().work_units == 200, "exact work")?;
    invariant(weld.stats().peak_bytes == 592, "exact peak bytes")?;

    let mut vertices = exact;
    vertices.max_vertices = 13;
    invariant(
        failed_with(
            stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, vertices),
            FaceGeometrySeamError::VertexLimit,
        ),
        "one vertex short is refused",
    )?;
    let mut triangles = exact;
    triangles.max_triangles = 11;
    invariant(
        failed_with(
            stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, triangles),
            FaceGeometrySeamError::TriangleLimit,
        ),
        "one triangle short is refused",
    )?;
    let mut work = exact;
    work.max_work_units = 199;
    invariant(
        failed_with(
            stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, work),
            FaceGeometrySeamError::WorkLimit,
        ),
        "one work unit short is refused",
    )?;
    let mut bytes = exact;
    bytes.max_bytes = 591;
    invariant(
        failed_with(
            stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, bytes),
            FaceGeometrySeamError::ByteLimit,
        ),
        "one byte short is refused",
    )?;
    // The corner merge has its own pool and its own budget check.
    let sides = [
        sphere_row(
            FaceEdge::new(CubeFace::PositiveZ, TileEdge::North),
            2,
            1.0,
            0.0,
        )?,
        sphere_row(
            FaceEdge::new(CubeFace::PositiveX, TileEdge::West),
            2,
            1.0,
            0.0,
        )?,
        sphere_row(
            FaceEdge::new(CubeFace::PositiveY, TileEdge::East),
            2,
            1.0,
            0.0,
        )?,
    ];
    let references: [&FaceSeamRow; 3] = [&sides[0], &sides[1], &sides[2]];
    let corner = stitch_face_corner(references, limits())?;
    invariant(
        corner.stats().welded_vertices == 13,
        "corner pool of three rows",
    )?;
    let mut corner_limits = limits();
    corner_limits.max_vertices = 12;
    invariant(
        failed_with(
            stitch_face_corner(references, corner_limits),
            FaceGeometrySeamError::VertexLimit,
        ),
        "the corner merge fails closed one vertex early",
    )?;
    Ok(())
}

#[test]
fn an_invalid_budget_is_refused_before_any_work() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::East);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    let source = sphere_row(source_edge, 2, 1.0, 0.0)?;
    let neighbor = sphere_row(neighbor_edge, 2, 1.0009, 0.0)?;
    let mut bad = limits();
    bad.max_abs_coordinate = f32::NAN;
    invariant(
        failed_with(
            stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, bad),
            FaceGeometrySeamError::LimitsInvalid,
        ),
        "a non-finite coordinate limit is refused",
    )?;
    let mut bad = limits();
    bad.min_normal_cos = 1.5;
    invariant(
        failed_with(
            stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, bad),
            FaceGeometrySeamError::LimitsInvalid,
        ),
        "a cosine limit above one is refused",
    )?;
    let mut bad = limits();
    bad.max_abs_coordinate = 0.5;
    invariant(
        failed_with(
            stitch_face_seam(&source, &neighbor, SeamLink::CubeEdge, bad),
            FaceGeometrySeamError::CoordinateRange,
        ),
        "a coordinate beyond the limit is refused",
    )?;
    Ok(())
}

#[test]
fn mismatched_rows_are_refused() -> Result<(), TestError> {
    let source_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::East);
    let neighbor_edge = face_seam_neighbor(source_edge).face_edge();
    let source = sphere_row(source_edge, 2, 1.0, 0.0)?;
    let neighbor = sphere_row(neighbor_edge, 2, 1.0009, 0.0)?;
    // Declaring the link with the wrong edge is a contract violation, not a seam.
    let wrong = stitch_face_seam(&source, &source, SeamLink::CubeEdge, limits());
    invariant(
        failed_with(wrong, FaceGeometrySeamError::FaceEdgeMismatch),
        "a row paired with itself is refused",
    )?;
    // An interior link needs two edges of one face on one axis.
    let cross_axis = stitch_face_seam(&source, &neighbor, SeamLink::FaceInterior, limits());
    invariant(
        failed_with(cross_axis, FaceGeometrySeamError::FaceEdgeMismatch),
        "an interior link needs one face",
    )?;
    Ok(())
}
