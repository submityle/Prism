//! Unit tests for the cross-face seam normal smoothing band.
//!
//! Everything is checked through the public ABI, and the load-bearing numbers are
//! re-derived here instead of being read back out of the module:
//!
//! * band width `0` is *bitwise* the shipped [`weld_face_seam`] output on all 24
//!   directed face edges, which is what makes "reuses the bisector rule" a
//!   falsifiable claim rather than a comment;
//! * a blended ring is bitwise the documented integer weight applied to the
//!   welded normal, with the weight re-implemented here from the docs;
//! * widening the band monotonically shrinks the cross-seam angle, and the
//!   measurement is compared against the closed form `2*atan2(sin, cos + b)`;
//! * permuting or reversing the input vertices is bitwise neutral, because a
//!   sample carries its own lattice coordinate;
//! * every budget narrowed by exactly one is refused, and the caller's output
//!   buffers are left bit-for-bit untouched by the refusal.
//!
//! The seam geometry is a synthetic mirror pair: the two sides share ring `0`
//! bitwise (positions and the sphere point), and each side's normal leans into
//! its own face by a fixed angle at every ring. That is the pessimistic shape of
//! the defect this module removes — a lean that never decays, so the single-ring
//! rule cannot hide it — and it makes the per-index frame exactly orthonormal, so
//! the expected angle is available in closed form.
//!
//! Kept outside `src/` per `docs/CODE_RULES.md`; `src/lib.rs` wires this file in
//! with `#[cfg(test)] #[path = "../text/unit/face_seam_normal_band_tests.rs"]`.

use super::*;

use alloc::vec::Vec;

/// `sin(theta)` of the per-side lean used by the synthetic seam; exactly `0.5`.
const SIN_THETA: f32 = 0.5;

/// `cos(theta)` of the per-side lean: `sqrt(3)/2` to the nearest `f32`.
const COS_THETA: f32 = 0.866_025_4;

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
    /// The band rejected an input the test expected it to accept.
    Band(FaceSeamNormalBandError),
    /// The shipped seam surface rejected an input the test expected it to accept.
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
            Self::Band(error) => write!(formatter, "band error: {error:?}"),
            Self::Seam(error) => write!(formatter, "seam error: {error:?}"),
            Self::Sphere(error) => write!(formatter, "cube-sphere error: {error:?}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
        }
    }
}

impl From<FaceSeamNormalBandError> for TestError {
    fn from(error: FaceSeamNormalBandError) -> Self {
        Self::Band(error)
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

/// Returns `Ok` when the checked invariant holds.
fn invariant(condition: bool, message: &'static str) -> Result<(), TestError> {
    if condition {
        Ok(())
    } else {
        Err(TestError::Invariant(message))
    }
}

/// The band budgets used unless a test narrows one field.
fn limits() -> FaceSeamNormalBandLimits {
    FaceSeamNormalBandLimits {
        max_vertices: 1 << 16,
        max_edges: 1 << 16,
        max_work_units: 1 << 24,
        max_bytes: 1 << 26,
        max_band_width: FACE_SEAM_NORMAL_BAND_MAX_WIDTH,
        max_abs_coordinate: 8.0,
        max_seam_gap: 1e-6,
        max_normal_length_error: 1e-3,
    }
}

/// The weld budgets the band is documented to hand through.
fn weld_limits() -> FaceSeamLimits {
    FaceSeamLimits {
        max_vertices: 1 << 16,
        max_triangles: 0,
        max_work_units: 1 << 24,
        max_bytes: 1 << 26,
        max_abs_coordinate: 8.0,
        max_seam_gap: 1e-6,
        min_normal_cos: FACE_SEAM_NORMAL_BAND_MIN_SEAM_COS,
    }
}

/// The bits of one vector, for bitwise assertions.
fn bits(vector: [f32; 3]) -> [u32; 3] {
    [
        vector[0].to_bits(),
        vector[1].to_bits(),
        vector[2].to_bits(),
    ]
}

/// The bits of a whole normal stream.
fn stream_bits(normals: &[[f32; 3]]) -> Vec<[u32; 3]> {
    normals.iter().map(|normal| bits(*normal)).collect()
}

/// The dot product of two vectors.
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a - b`.
fn difference(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `a x b`.
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The unit vector along `vector`.
fn unit3(vector: [f32; 3]) -> Result<[f32; 3], TestError> {
    let length = libm::sqrtf(dot3(vector, vector));
    invariant(length.is_finite() && length > 0.0, "unit of a live vector")?;
    Ok([vector[0] / length, vector[1] / length, vector[2] / length])
}

/// The angle between two vectors, in radians.
fn angle(a: [f32; 3], b: [f32; 3]) -> f32 {
    libm::acosf(dot3(a, b).clamp(-1.0, 1.0))
}

/// The documented integer weight, re-implemented from the module's docs.
///
/// The operation order is copied verbatim from that documentation so the result
/// is comparable bitwise: same products, same division by the denominator, same
/// final normalisation.
fn weighted(
    own: [f32; 3],
    seam: [f32; 3],
    band_width: u32,
    ring: u32,
) -> Result<[f32; 3], TestError> {
    let denominator = band_width + 1;
    let numerator = denominator - ring;
    let keep = (denominator - numerator) as f32;
    let take = numerator as f32;
    let scale = denominator as f32;
    unit3([
        (own[0] * keep + seam[0] * take) / scale,
        (own[1] * keep + seam[1] * take) / scale,
        (own[2] * keep + seam[2] * take) / scale,
    ])
}

/// The pole of sample `index` on a `segments`-cell edge, in face-`uv` space.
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

/// The outward normal and the in-face tangent at source along-index `along`.
///
/// The tangent runs from the previous sample to the next one, so the frame is
/// orthonormal on a sphere to rounding error only.
fn frame(edge: FaceEdge, along: u32, segments: u32) -> Result<([f32; 3], [f32; 3]), TestError> {
    let point = sphere_point(edge, along, segments)?;
    let step = if along < segments {
        difference(sphere_point(edge, along + 1, segments)?, point)
    } else {
        difference(point, sphere_point(edge, along - 1, segments)?)
    };
    let tangent = unit3(step)?;
    let inward = unit3(cross3(point, tangent))?;
    Ok((point, inward))
}

/// The lattice coordinate of `(along, ring)` on one side of its own seam edge.
fn lattice_of(edge: FaceEdge, along: u32, ring: u32, segments: u32) -> [u32; 2] {
    let constant = if edge.is_positive() {
        segments - ring
    } else {
        ring
    };
    match edge.axis() {
        FaceAxis::U => [along, constant],
        FaceAxis::V => [constant, along],
    }
}

/// One side's vertices: ring `r` at lattice distance `r`, leaning by the sign of
/// `sin_theta` (the two sides are mirror images, so one call per sign is enough).
fn side_vertices(
    edge: FaceEdge,
    segments: u32,
    rings: u32,
    sin_theta: f32,
    cos_theta: f32,
) -> Result<Vec<FaceSeamBandVertex>, TestError> {
    let mut vertices = Vec::new();
    for ring in 0..=rings {
        for along in 0..=segments {
            let (normal, inward) = frame(edge, along, segments)?;
            vertices.push(FaceSeamBandVertex {
                // Only ring `0` positions are consumed (by the reused weld); the
                // inner rings keep the same point because this test is about the
                // normals, not about the surface.
                position: normal,
                normal: unit3([
                    normal[0] * cos_theta + inward[0] * sin_theta,
                    normal[1] * cos_theta + inward[1] * sin_theta,
                    normal[2] * cos_theta + inward[2] * sin_theta,
                ])?,
                lattice: lattice_of(edge, along, ring, segments),
            });
        }
    }
    Ok(vertices)
}

/// The source side of a synthetic seam.
fn source_side(
    edge: FaceEdge,
    segments: u32,
    rings: u32,
) -> Result<Vec<FaceSeamBandVertex>, TestError> {
    side_vertices(edge, segments, rings, SIN_THETA, COS_THETA)
}

/// The neighbor side of a synthetic seam: same points, mirrored lean, and lattice
/// coordinates on its *own* face edge.
fn neighbor_side(
    source: FaceEdge,
    segments: u32,
    rings: u32,
) -> Result<Vec<FaceSeamBandVertex>, TestError> {
    let pairing = face_seam_neighbor(source);
    let target = pairing.face_edge();
    let mut vertices = Vec::new();
    for ring in 0..=rings {
        for along in 0..=segments {
            let mapped = pairing.map_lattice(along, segments, segments)?;
            let (normal, inward) = frame(source, mapped, segments)?;
            vertices.push(FaceSeamBandVertex {
                position: normal,
                normal: unit3([
                    normal[0] * COS_THETA - inward[0] * SIN_THETA,
                    normal[1] * COS_THETA - inward[1] * SIN_THETA,
                    normal[2] * COS_THETA - inward[2] * SIN_THETA,
                ])?,
                lattice: lattice_of(target, along, ring, segments),
            });
        }
    }
    Ok(vertices)
}

/// A pair of validated sides with a common lattice.
fn pair(
    edge: FaceEdge,
    segments: u32,
    rings: u32,
) -> Result<(FaceSeamBandSide, FaceSeamBandSide), TestError> {
    let source = FaceSeamBandSide::new(edge, segments, source_side(edge, segments, rings)?)?;
    let neighbor = FaceSeamBandSide::new(
        face_seam_neighbor(edge).face_edge(),
        segments,
        neighbor_side(edge, segments, rings)?,
    )?;
    Ok((source, neighbor))
}

/// The seam row of one side, rebuilt from the public samples.
fn row(side: &FaceSeamBandSide) -> Result<FaceSeamRow, TestError> {
    let mut vertices = Vec::new();
    for along in 0..=side.segments() {
        let sample = side
            .sample(0, along)
            .ok_or(TestError::Invariant("seam ring sample exists"))?;
        vertices.push(FaceSeamVertex {
            position: sample.position,
            normal: sample.normal,
        });
    }
    Ok(FaceSeamRow::new(
        side.edge(),
        side.segments().trailing_zeros(),
        vertices,
    )?)
}

/// The shipped weld of the two sides' seam rings.
fn weld(source: &FaceSeamBandSide, neighbor: &FaceSeamBandSide) -> Result<FaceSeamWeld, TestError> {
    Ok(weld_face_seam(
        &row(source)?,
        &row(neighbor)?,
        weld_limits(),
    )?)
}

// ---------------------------------------------------------------------------
// Evidence 1: band width 0 is the shipped weld, bitwise, on every directed edge.
// ---------------------------------------------------------------------------

#[test]
fn band_width_zero_reproduces_the_weld_bitwise() -> Result<(), TestError> {
    let segments = 8u32;
    let mut checked = 0usize;
    for face in FACES {
        for edge in EDGES {
            let source_edge = FaceEdge::new(face, edge);
            let (source, neighbor) = pair(source_edge, segments, 0)?;
            let band = smooth_face_seam_normals(&source, &neighbor, 0, limits())?;
            let welded = weld(&source, &neighbor)?;

            invariant(
                welded.normals().len() == segments as usize + 1,
                "the weld pools one vertex per shared point",
            )?;
            for along in 0..=segments {
                let pooled = welded.source_to_welded()[along as usize] as usize;
                let reference = welded.normals()[pooled];
                let output = band
                    .source_normal(0, along)
                    .ok_or(TestError::Invariant("source seam normal exists"))?;
                invariant(
                    bits(output) == bits(reference),
                    "a zero-width band is bitwise the welded source normal",
                )?;
                let pooled = welded.neighbor_to_welded()[along as usize] as usize;
                let reference = welded.normals()[pooled];
                let output = band
                    .neighbor_normal(0, along)
                    .ok_or(TestError::Invariant("neighbor seam normal exists"))?;
                invariant(
                    bits(output) == bits(reference),
                    "a zero-width band is bitwise the welded neighbor normal",
                )?;
            }
            invariant(
                band.stats().pinned_vertices == 2 * (segments as usize + 1),
                "both seam rings are pinned",
            )?;
            invariant(band.stats().smoothed_vertices == 0, "nothing is smoothed")?;
            invariant(
                band.stats().untouched_vertices == 0,
                "nothing is out of band",
            )?;
            checked += 1;
        }
    }
    invariant(checked == 24, "all directed face edges were welded")
}

// ---------------------------------------------------------------------------
// Evidence 2: the integer weight is the documented one, and it monotonically
// shrinks the cross-seam angle.
// ---------------------------------------------------------------------------

#[test]
fn blended_rings_match_the_documented_weight_bitwise() -> Result<(), TestError> {
    let segments = 8u32;
    let rings = FACE_SEAM_NORMAL_BAND_MAX_WIDTH;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, segments, rings)?;
    let welded = weld(&source, &neighbor)?;
    let pairing = face_seam_neighbor(edge);
    let mut checked = 0usize;
    for band_width in 1..=rings {
        let band = smooth_face_seam_normals(&source, &neighbor, band_width, limits())?;
        for ring in 1..=band_width {
            for along in 0..=segments {
                let own = source
                    .sample(ring, along)
                    .ok_or(TestError::Invariant("source ring sample exists"))?
                    .normal;
                let pooled = welded.source_to_welded()[along as usize] as usize;
                let seam = welded.normals()[pooled];
                let expected = weighted(own, seam, band_width, ring)?;
                let output = band
                    .source_normal(ring, along)
                    .ok_or(TestError::Invariant("smoothed source normal exists"))?;
                invariant(
                    bits(output) == bits(expected),
                    "the source blend is bitwise the documented weight",
                )?;

                let mapped = pairing.map_lattice(along, segments, segments)?;
                let own = neighbor
                    .sample(ring, mapped)
                    .ok_or(TestError::Invariant("neighbor ring sample exists"))?
                    .normal;
                let pooled = welded.neighbor_to_welded()[mapped as usize] as usize;
                let seam = welded.normals()[pooled];
                let expected = weighted(own, seam, band_width, ring)?;
                let output = band
                    .neighbor_normal(ring, mapped)
                    .ok_or(TestError::Invariant("smoothed neighbor normal exists"))?;
                invariant(
                    bits(output) == bits(expected),
                    "the neighbor blend is bitwise the documented weight",
                )?;
                checked += 1;
            }
        }
    }
    invariant(
        checked == 36 * 9,
        "every in-band pair of every width was checked",
    )
}

#[test]
fn band_narrows_the_seam_angle_monotonically() -> Result<(), TestError> {
    let segments = 8u32;
    let rings = FACE_SEAM_NORMAL_BAND_MAX_WIDTH;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, segments, rings)?;
    let raw = source
        .sample(0, 0)
        .ok_or(TestError::Invariant("source seam normal exists"))?
        .normal;
    let mirrored = neighbor
        .sample(0, 0)
        .ok_or(TestError::Invariant("neighbor seam normal exists"))?
        .normal;
    let raw_angle = angle(raw, mirrored);
    let mut previous = f32::INFINITY;
    let mut measured = 0usize;
    for band_width in 0..=rings {
        let band = smooth_face_seam_normals(&source, &neighbor, band_width, limits())?;
        let stats = band.stats();
        // The defect the band removes: at lattice distance 1 the two sides still
        // disagree by the full single-ring angle, whatever the band width.
        invariant(
            (stats.seam_angle_before - raw_angle).abs() <= 1e-6,
            "distance 1 disagrees by the raw two-sided angle",
        )?;
        // Closed form for the symmetric mirror model: the welded normal is the
        // exact bisector, so ring 1 lands at atan2(sin, cos + b).
        let expected = 2.0 * libm::atan2f(SIN_THETA, COS_THETA + band_width as f32);
        invariant(
            (stats.seam_angle_after - expected).abs() <= 1e-4,
            "the smoothed angle matches the closed form",
        )?;
        if band_width > 0 {
            invariant(
                stats.seam_angle_after < previous,
                "the angle strictly shrinks as the band widens",
            )?;
        } else {
            invariant(
                (stats.seam_angle_after - raw_angle).abs() <= 1e-6,
                "a zero-width band leaves the angle alone",
            )?;
        }
        invariant(
            stats.seam_angle_after <= stats.seam_angle_before,
            "smoothing never widens the angle",
        )?;
        previous = stats.seam_angle_after;
        measured += 1;
    }
    invariant(measured == 9, "the whole width ladder was measured")?;
    invariant(
        previous * 5.0 <= raw_angle,
        "the widest band removes at least four fifths of the angle",
    )
}

// ---------------------------------------------------------------------------
// Evidence 3: the input order cannot be observed in the output.
// ---------------------------------------------------------------------------

#[test]
fn vertex_permutation_is_bitwise_neutral() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let rings = 3u32;
    let (source, neighbor) = pair(edge, segments, rings)?;
    let reference = smooth_face_seam_normals(&source, &neighbor, 2, limits())?;

    let mut reversed = source.samples().to_vec();
    reversed.reverse();
    let mut odd_first = Vec::new();
    for (index, vertex) in source.samples().iter().enumerate() {
        if index % 2 == 1 {
            odd_first.push(*vertex);
        }
    }
    for (index, vertex) in source.samples().iter().enumerate() {
        if index % 2 == 0 {
            odd_first.push(*vertex);
        }
    }
    let mut shuffled_neighbor = neighbor.samples().to_vec();
    shuffled_neighbor.reverse();

    let candidates = [
        (reversed, "a reversed vertex order"),
        (odd_first, "an odd-first vertex order"),
    ];
    for (vertices, message) in candidates {
        let permuted = FaceSeamBandSide::new(edge, segments, vertices)?;
        let output = smooth_face_seam_normals(&permuted, &neighbor, 2, limits())?;
        invariant(
            stream_bits(output.source_normals()) == stream_bits(reference.source_normals()),
            message,
        )?;
        invariant(output.stats() == reference.stats(), message)?;
    }

    let permuted_neighbor = FaceSeamBandSide::new(
        face_seam_neighbor(edge).face_edge(),
        segments,
        shuffled_neighbor,
    )?;
    let output = smooth_face_seam_normals(&source, &permuted_neighbor, 2, limits())?;
    invariant(
        stream_bits(output.neighbor_normals()) == stream_bits(reference.neighbor_normals()),
        "a reversed neighbor vertex order",
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Evidence 4: one unit under a budget is refused, and the buffers are untouched.
// ---------------------------------------------------------------------------

#[test]
fn budget_minus_one_is_rejected_and_leaves_the_buffers_alone() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, segments, 2)?;
    let stats = smooth_face_seam_normals_into(
        &source,
        &neighbor,
        1,
        limits(),
        &mut Vec::new(),
        &mut Vec::new(),
    )?;
    // The admitted pass wrote exactly the closed-form counts, so the narrowed
    // budgets below are one unit under real numbers, not under a guess.
    invariant(
        stats.source_vertices == 15 && stats.band_edges == 16,
        "the admitted counts are the closed forms",
    )?;

    let mut narrowed_vertices = limits();
    narrowed_vertices.max_vertices = stats.source_vertices - 1;
    let mut narrowed_edges = limits();
    narrowed_edges.max_edges = stats.band_edges - 1;
    let mut narrowed_work = limits();
    narrowed_work.max_work_units = stats.work_units - 1;
    let mut narrowed_bytes = limits();
    narrowed_bytes.max_bytes = stats.peak_bytes - 1;
    let mut narrowed_width = limits();
    narrowed_width.max_band_width = 0;

    let cases = [
        (
            narrowed_vertices,
            FaceSeamNormalBandError::VertexLimit,
            "one vertex short",
        ),
        (
            narrowed_edges,
            FaceSeamNormalBandError::EdgeLimit,
            "one band edge short",
        ),
        (
            narrowed_work,
            FaceSeamNormalBandError::WorkLimit,
            "one work unit short",
        ),
        (
            narrowed_bytes,
            FaceSeamNormalBandError::ByteLimit,
            "one byte short",
        ),
        (
            narrowed_width,
            FaceSeamNormalBandError::BandWidthExceedsLimit,
            "one ring of width short",
        ),
    ];
    let source_sentinel = [1.0f32, 2.0, 3.0];
    let neighbor_sentinel = [-1.0f32, 0.5, 7.0];
    let mut exercised = 0usize;
    for (narrowed, expected, message) in cases {
        let mut source_normals = Vec::new();
        source_normals.push(source_sentinel);
        let mut neighbor_normals = Vec::new();
        neighbor_normals.push(neighbor_sentinel);
        let result = smooth_face_seam_normals_into(
            &source,
            &neighbor,
            1,
            narrowed,
            &mut source_normals,
            &mut neighbor_normals,
        );
        invariant(result == Err(expected), message)?;
        invariant(
            stream_bits(&source_normals) == stream_bits(&[source_sentinel]),
            "a refusal leaves the source buffer untouched",
        )?;
        invariant(
            stream_bits(&neighbor_normals) == stream_bits(&[neighbor_sentinel]),
            "a refusal leaves the neighbor buffer untouched",
        )?;
        exercised += 1;
    }
    invariant(exercised == 5, "every budget was narrowed by exactly one")
}

// ---------------------------------------------------------------------------
// Ring rules: outside the band is verbatim, inside it is unit length.
// ---------------------------------------------------------------------------

#[test]
fn outside_the_band_is_returned_verbatim() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::NegativeX, TileEdge::South);
    let rings = 3u32;
    let (source, neighbor) = pair(edge, segments, rings)?;
    let band = smooth_face_seam_normals(&source, &neighbor, 1, limits())?;
    let mut checked = 0usize;
    for ring in 2..=rings {
        for along in 0..=segments {
            let input = source
                .sample(ring, along)
                .ok_or(TestError::Invariant("source ring sample exists"))?
                .normal;
            let output = band
                .source_normal(ring, along)
                .ok_or(TestError::Invariant("verbatim source normal exists"))?;
            invariant(bits(output) == bits(input), "past the band is verbatim")?;
            let input = neighbor
                .sample(ring, along)
                .ok_or(TestError::Invariant("neighbor ring sample exists"))?
                .normal;
            let output = band
                .neighbor_normal(ring, along)
                .ok_or(TestError::Invariant("verbatim neighbor normal exists"))?;
            invariant(bits(output) == bits(input), "past the band is verbatim")?;
            checked += 1;
        }
    }
    invariant(checked == 2 * 5, "both sides' outer rings were checked")?;
    invariant(
        band.stats().untouched_vertices == 2 * 2 * (segments as usize + 1),
        "the untouched count covers both outer rings of both sides",
    )
}

#[test]
fn non_unit_normals_are_normalised_inside_the_tolerance() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveY, TileEdge::East);
    let mut vertices = source_side(edge, segments, 1)?;
    for vertex in &mut vertices {
        // Inside the 1e-3 tolerance, but not unit: the blend must still emit unit.
        vertex.normal = [
            vertex.normal[0] * 1.0005,
            vertex.normal[1] * 1.0005,
            vertex.normal[2] * 1.0005,
        ];
    }
    let source = FaceSeamBandSide::new(edge, segments, vertices)?;
    let neighbor = FaceSeamBandSide::new(
        face_seam_neighbor(edge).face_edge(),
        segments,
        neighbor_side(edge, segments, 1)?,
    )?;
    let band = smooth_face_seam_normals(&source, &neighbor, 1, limits())?;
    let mut checked = 0usize;
    for normal in band.source_normals() {
        let length = libm::sqrtf(dot3(*normal, *normal));
        invariant((length - 1.0).abs() <= 1e-6, "output normals are unit")?;
        checked += 1;
    }
    invariant(checked == 10, "both source rings were checked")
}

#[test]
fn normals_outside_the_tolerance_are_refused() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveY, TileEdge::East);
    let mut vertices = source_side(edge, segments, 1)?;
    let target = vertices
        .get_mut(1)
        .ok_or(TestError::Invariant("second ring-0 vertex exists"))?;
    target.normal = [0.0, 0.0, 1.5];
    let source = FaceSeamBandSide::new(edge, segments, vertices)?;
    let neighbor = FaceSeamBandSide::new(
        face_seam_neighbor(edge).face_edge(),
        segments,
        neighbor_side(edge, segments, 1)?,
    )?;
    let mut buffer: Vec<[f32; 3]> = Vec::new();
    buffer.push([4.0, 5.0, 6.0]);
    let result = smooth_face_seam_normals_into(
        &source,
        &neighbor,
        1,
        limits(),
        &mut buffer,
        &mut Vec::new(),
    );
    invariant(
        result == Err(FaceSeamNormalBandError::NormalNotUnit),
        "a normal 50% off unit length is refused",
    )?;
    invariant(
        stream_bits(&buffer) == stream_bits(&[[4.0, 5.0, 6.0]]),
        "the refusal happened before the first write",
    )
}

#[test]
fn non_finite_and_out_of_range_inputs_are_refused() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);

    let mut non_finite = source_side(edge, segments, 1)?;
    if let Some(vertex) = non_finite.get_mut(2) {
        vertex.normal = [f32::NAN, 0.0, 1.0];
    }
    invariant(
        FaceSeamBandSide::new(edge, segments, non_finite).is_err(),
        "a NaN normal is refused at ingestion",
    )?;

    let mut out_of_range = source_side(edge, segments, 1)?;
    if let Some(vertex) = out_of_range.get_mut(2) {
        vertex.position = [2.0, 0.0, 0.0];
    }
    let far = FaceSeamBandSide::new(edge, segments, out_of_range)?;
    let (source, neighbor) = pair(edge, segments, 1)?;
    let mut narrowed = limits();
    narrowed.max_abs_coordinate = 1.5;
    let result = smooth_face_seam_normals_into(
        &far,
        &neighbor,
        1,
        narrowed,
        &mut Vec::new(),
        &mut Vec::new(),
    );
    invariant(
        result == Err(FaceSeamNormalBandError::CoordinateRange),
        "a position past the coordinate budget is refused",
    )?;

    let mut lattice = source_side(edge, segments, 1)?;
    if let Some(vertex) = lattice.get_mut(2) {
        vertex.lattice = [segments + 1, 0];
    }
    invariant(
        FaceSeamBandSide::new(edge, segments, lattice).is_err(),
        "a lattice coordinate past the lattice is refused at ingestion",
    )?;
    invariant(
        neighbor.rings() == 1 && source.rings() == 1,
        "the pair is one ring deep",
    )
}

#[test]
fn mismatched_lattices_and_edges_are_refused() -> Result<(), TestError> {
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, 4, 1)?;
    let (coarse, _) = pair(edge, 8, 1)?;
    let result = smooth_face_seam_normals(&source, &coarse, 1, limits());
    invariant(
        result == Err(FaceSeamNormalBandError::LatticeMismatch),
        "two different lattice spacings are refused",
    )?;
    let wrong = FaceEdge::new(CubeFace::PositiveZ, TileEdge::South);
    let (stranger, _) = pair(wrong, 4, 1)?;
    let result = smooth_face_seam_normals(&source, &stranger, 1, limits());
    invariant(
        result == Err(FaceSeamNormalBandError::FaceEdgeMismatch),
        "an unpaired face edge is refused",
    )?;
    invariant(neighbor.rings() == 1, "the pair is one ring deep")
}

#[test]
fn band_width_caps_are_refused() -> Result<(), TestError> {
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, 8, FACE_SEAM_NORMAL_BAND_MAX_WIDTH)?;
    let result = smooth_face_seam_normals(
        &source,
        &neighbor,
        FACE_SEAM_NORMAL_BAND_MAX_WIDTH + 1,
        limits(),
    );
    invariant(
        result == Err(FaceSeamNormalBandError::BandWidthOutOfRange),
        "a band past the hard cap is refused",
    )?;
    let mut narrow = limits();
    narrow.max_band_width = 2;
    let result = smooth_face_seam_normals(&source, &neighbor, 3, narrow);
    invariant(
        result == Err(FaceSeamNormalBandError::BandWidthExceedsLimit),
        "a band past the caller's cap is refused",
    )?;
    Ok(())
}

#[test]
fn a_band_deeper_than_the_side_is_refused() -> Result<(), TestError> {
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, 4, 1)?;
    let result = smooth_face_seam_normals(&source, &neighbor, 2, limits());
    invariant(
        result == Err(FaceSeamNormalBandError::BandWidthNotCovered),
        "a band deeper than the side declares is refused",
    )
}

#[test]
fn an_incomplete_or_too_deep_side_is_refused() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);

    let mut holed = source_side(edge, segments, 2)?;
    holed.pop();
    invariant(
        FaceSeamBandSide::new(edge, segments, holed).is_err(),
        "a missing sample is refused",
    )?;

    let mut duplicated = source_side(edge, segments, 2)?;
    let first = *duplicated
        .first()
        .ok_or(TestError::Invariant("a first vertex"))?;
    if let Some(slot) = duplicated.get_mut(1) {
        *slot = first;
    }
    invariant(
        FaceSeamBandSide::new(edge, segments, duplicated).is_err(),
        "a duplicated sample is refused",
    )?;

    let deep_edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let mut deep = source_side(deep_edge, 16, 8)?;
    if let Some(vertex) = deep.get_mut(9) {
        // Ring `16 - 7 = 9`, one past the hard cap.
        vertex.lattice = [0, 7];
    }
    invariant(
        FaceSeamBandSide::new(deep_edge, 16, deep).is_err(),
        "a sample more than eight rings deep is refused",
    )?;

    let mut wrong_lattice = source_side(edge, 3, 1)?;
    if let Some(vertex) = wrong_lattice.get_mut(0) {
        vertex.lattice = [0, 0];
    }
    invariant(
        FaceSeamBandSide::new(edge, 3, wrong_lattice).is_err(),
        "a non power-of-two lattice is refused",
    )
}

#[test]
fn a_collapsed_blend_is_refused_before_the_write() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    // Seam normals agree exactly on `+Z`, so the welded normal is exactly `+Z`
    // and a ring-1 normal of exactly `-Z` blends to the zero vector at width 1.
    let mut source_vertices = Vec::new();
    for ring in 0..=1u32 {
        for along in 0..=segments {
            let point = sphere_point(edge, along, segments)?;
            source_vertices.push(FaceSeamBandVertex {
                position: point,
                normal: if ring == 0 {
                    [0.0, 0.0, 1.0]
                } else {
                    [0.0, 0.0, -1.0]
                },
                lattice: lattice_of(edge, along, ring, segments),
            });
        }
    }
    let mut neighbor_vertices = Vec::new();
    let target = face_seam_neighbor(edge).face_edge();
    for ring in 0..=1u32 {
        for along in 0..=segments {
            let point = sphere_point(edge, along, segments)?;
            neighbor_vertices.push(FaceSeamBandVertex {
                position: point,
                normal: [0.0, 0.0, 1.0],
                lattice: lattice_of(target, along, ring, segments),
            });
        }
    }
    let source = FaceSeamBandSide::new(edge, segments, source_vertices)?;
    let neighbor = FaceSeamBandSide::new(target, segments, neighbor_vertices)?;
    let mut buffer: Vec<[f32; 3]> = Vec::new();
    buffer.push([9.0, 8.0, 7.0]);
    let result = smooth_face_seam_normals_into(
        &source,
        &neighbor,
        1,
        limits(),
        &mut buffer,
        &mut Vec::new(),
    );
    invariant(
        result == Err(FaceSeamNormalBandError::BandNormalDegenerate),
        "an exactly opposed blend is refused",
    )?;
    invariant(
        stream_bits(&buffer) == stream_bits(&[[9.0, 8.0, 7.0]]),
        "the collapse was found before the first write",
    )
}

#[test]
fn an_unusable_budget_shape_is_refused() -> Result<(), TestError> {
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, 4, 1)?;
    let mut shapes = Vec::new();
    let mut nan_coordinate = limits();
    nan_coordinate.max_abs_coordinate = f32::NAN;
    shapes.push(nan_coordinate);
    let mut negative_gap = limits();
    negative_gap.max_seam_gap = -1.0;
    shapes.push(negative_gap);
    let mut loose_normal = limits();
    loose_normal.max_normal_length_error = 1.0;
    shapes.push(loose_normal);
    for shape in shapes {
        let result = smooth_face_seam_normals(&source, &neighbor, 1, shape);
        invariant(
            result == Err(FaceSeamNormalBandError::LimitsInvalid),
            "an unusable budget shape is refused",
        )?;
    }
    Ok(())
}

#[test]
fn a_seam_gap_past_the_budget_is_refused_by_the_reused_weld() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, _) = pair(edge, segments, 1)?;
    // The neighbor's seam ring is shifted off the shared sphere points.
    let mut moved = neighbor_side(edge, segments, 1)?;
    for vertex in &mut moved {
        vertex.position = [
            vertex.position[0] + 0.5,
            vertex.position[1],
            vertex.position[2],
        ];
    }
    let neighbor = FaceSeamBandSide::new(face_seam_neighbor(edge).face_edge(), segments, moved)?;
    let result = smooth_face_seam_normals(&source, &neighbor, 1, limits());
    invariant(
        result
            == Err(FaceSeamNormalBandError::Seam(
                FaceSeamError::SeamGapExceedsLimit,
            )),
        "a seam gap is the shipped weld's verdict, carried verbatim",
    )
}

// ---------------------------------------------------------------------------
// Bookkeeping: the closed forms, the append layout, and rerun determinism.
// ---------------------------------------------------------------------------

#[test]
fn stats_match_the_closed_forms() -> Result<(), TestError> {
    let segments = 8u32;
    let rings = 3u32;
    let edge = FaceEdge::new(CubeFace::NegativeZ, TileEdge::West);
    let (source, neighbor) = pair(edge, segments, rings)?;
    let band_width = 2u32;
    let band = smooth_face_seam_normals(&source, &neighbor, band_width, limits())?;
    let stats = band.stats();
    let stride = segments as usize + 1;
    let samples = 2 * (rings as usize + 1) * stride;
    invariant(stats.segments == segments, "segments")?;
    invariant(stats.band_width == band_width, "band width")?;
    invariant(
        stats.source_vertices == (rings as usize + 1) * stride,
        "source count",
    )?;
    invariant(
        stats.neighbor_vertices == (rings as usize + 1) * stride,
        "neighbor count",
    )?;
    invariant(stats.shared_seam_vertices == stride, "shared count")?;
    invariant(stats.pinned_vertices == 2 * stride, "pinned count")?;
    invariant(
        stats.smoothed_vertices == 2 * band_width as usize * stride,
        "smoothed count",
    )?;
    invariant(
        stats.untouched_vertices == 2 * (rings - band_width) as usize * stride,
        "untouched count",
    )?;
    invariant(
        stats.pinned_vertices + stats.smoothed_vertices + stats.untouched_vertices == samples,
        "the three groups partition the samples",
    )?;
    invariant(
        stats.band_edges == 2 * segments as usize * (band_width as usize + 1),
        "band edge count",
    )?;
    invariant(stats.work_units == samples * 8, "work units")?;
    invariant(
        stats.peak_bytes == stride * 104 + samples * 24,
        "peak bytes",
    )?;
    invariant(
        band.source_normals().len() == (rings as usize + 1) * stride,
        "layout",
    )?;
    invariant(
        band.neighbor_normals().len() == (rings as usize + 1) * stride,
        "layout",
    )?;
    invariant(band.segments() == segments, "the band reports its lattice")?;
    invariant(
        band.source_normal(rings, segments).is_some() && band.source_normal(rings + 1, 0).is_none(),
        "the accessor is closed over the band",
    )
}

#[test]
fn appending_keeps_the_existing_normals_in_front() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::South);
    let (source, neighbor) = pair(edge, segments, 1)?;
    let mut source_normals = Vec::new();
    source_normals.push([0.0f32, 0.0, 1.0]);
    source_normals.push([0.0f32, 1.0, 0.0]);
    let mut neighbor_normals = Vec::new();
    neighbor_normals.push([1.0f32, 0.0, 0.0]);
    let stats = smooth_face_seam_normals_into(
        &source,
        &neighbor,
        1,
        limits(),
        &mut source_normals,
        &mut neighbor_normals,
    )?;
    invariant(
        stats.source_base == 2,
        "the source block starts after the prefix",
    )?;
    invariant(
        stats.neighbor_base == 1,
        "the neighbor block starts after the prefix",
    )?;
    invariant(
        stream_bits(&source_normals[..2]) == stream_bits(&[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        "the source prefix is untouched",
    )?;
    invariant(
        stream_bits(&neighbor_normals[..1]) == stream_bits(&[[1.0, 0.0, 0.0]]),
        "the neighbor prefix is untouched",
    )?;
    invariant(
        source_normals.len() == 2 + 10,
        "the source block is 2 rings deep",
    )?;
    invariant(
        neighbor_normals.len() == 1 + 10,
        "the neighbor block is 2 rings deep",
    )?;
    let standalone = smooth_face_seam_normals(&source, &neighbor, 1, limits())?;
    invariant(
        stream_bits(&source_normals[stats.source_base..])
            == stream_bits(standalone.source_normals()),
        "appending and owning produce the same source block",
    )
}

#[test]
fn a_rerun_is_bitwise_identical() -> Result<(), TestError> {
    let segments = 8u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, segments, 4)?;
    let first = smooth_face_seam_normals(&source, &neighbor, 3, limits())?;
    let second = smooth_face_seam_normals(&source, &neighbor, 3, limits())?;
    invariant(
        stream_bits(first.source_normals()) == stream_bits(second.source_normals()),
        "a rerun reproduces the source block",
    )?;
    invariant(
        stream_bits(first.neighbor_normals()) == stream_bits(second.neighbor_normals()),
        "a rerun reproduces the neighbor block",
    )?;
    invariant(
        first.stats() == second.stats(),
        "a rerun reproduces the stats",
    )
}

#[test]
fn a_single_ring_side_has_no_angle_to_measure() -> Result<(), TestError> {
    let segments = 4u32;
    let edge = FaceEdge::new(CubeFace::PositiveZ, TileEdge::North);
    let (source, neighbor) = pair(edge, segments, 0)?;
    let band = smooth_face_seam_normals(&source, &neighbor, 0, limits())?;
    invariant(band.stats().band_width == 0, "no band is admitted")?;
    invariant(band.stats().smoothed_vertices == 0, "nothing is smoothed")?;
    invariant(
        band.stats().untouched_vertices == 0,
        "nothing is out of band",
    )?;
    invariant(
        band.stats().seam_angle_before == 0.0 && band.stats().seam_angle_after == 0.0,
        "a single-ring side reports no distance-1 angle",
    )
}
