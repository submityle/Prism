//! Real-device parity: the terrain-triangle contact kernel must reproduce the
//! integer twin's contacts **field for field**, not within a tolerance.
//!
//! Both families are integer-exact by construction. The kernel re-runs every
//! decision of the twin — the `Q16.16` dot products, the rounding of the
//! projections, the half-plane orientation test, the box-frame exit distance,
//! and the `(depth descending, body witness ascending)` comparator — on two-limb
//! integers, so any difference is a bug rather than rounding. This test
//! therefore compares every published field with `assert_eq!`: the pair index,
//! the triangle index, the ordinal, the family, the rank, the normal, both
//! witnesses, and the depth.
//!
//! The corpus is deliberately larger than one workgroup: 24 boxes against 25
//! tiled triangles plus a tilted region of six more boxes against five ramp
//! triangles, i.e. 640 pairs and ten workgroups of 64, so the grid-stride and
//! the per-invocation candidate arrays are both exercised. The tiling puts box
//! footprints over shared triangle vertices so both families fire, and the
//! corpus self-check below fails loudly if a future edit makes one of them
//! disappear — otherwise a "parity" test could quietly pass while only testing
//! half the kernel.
//!
//! Every region keeps the box centres within [`TERRAIN_MAX_REACH_UM`] of the
//! triangles they are paired with, and pairs are emitted in strictly ascending
//! `(box, triangle)` order, because the request validator is fail-closed on both.
//!
//! On a headless host with no `wgpu` adapter these tests skip, unless
//! `PRISM_REQUIRE_GPU=1` is set, in which case the absence of an adapter is a
//! failure so a `GPU`-less machine cannot report a green run.

use prism_physics_gpu::{
    cpu_terrain_triangle_contacts, GpuContext, TerrainBackendPolicy, TerrainBox,
    TerrainContactClass, TerrainContactConfig, TerrainContactReport, TerrainContactRequest,
    TerrainContactRuntime, TerrainPair, TerrainRoute, TerrainTriangle, TerrainTriangleContact,
    TERRAIN_ONE_Q16,
};

/// Triangle leg length in um: 200 mm.
const SPAN: i64 = 200_000;

/// Tiled triangles per axis in the flat region.
const TILES: i64 = 5;

/// Half extents of the boxes that sit on the flat region: wide enough that a
/// shared triangle vertex falls strictly inside the footprint, which is what
/// makes the `triangle-corner-in-box` family fire.
const HALF: [i64; 3] = [120_000, 120_000, 6_000];

/// The tilted region's origin on the x axis, far from the flat tiles.
const RAMP_X: i64 = 1_400_000;

/// Pairs the corpus carries: 24 boxes x 25 tiles + 6 boxes x 5 ramps.
const PAIRS: usize = 24 * (TILES * TILES * 2) as usize + 6 * 5;

/// The flat tiles plus the tilted ramps, in ascending index order.
fn triangles() -> Vec<TerrainTriangle> {
    let mut out = Vec::with_capacity((TILES * TILES) as usize + 5);
    for row in 0..TILES {
        for column in 0..TILES {
            let x = column * SPAN;
            let y = row * SPAN;
            // Both diagonals of the quad, so the half-plane test sees both
            // windings of the same area.
            out.push(TerrainTriangle::new(
                [[x, y, 0], [x + SPAN, y, 0], [x, y + SPAN, 0]],
                [0, 0, TERRAIN_ONE_Q16],
            ));
            out.push(TerrainTriangle::new(
                [[x + SPAN, y, 0], [x + SPAN, y + SPAN, 0], [x, y + SPAN, 0]],
                [0, 0, TERRAIN_ONE_Q16],
            ));
        }
    }
    // A ramp about the x axis: 100 mm rise over a 1 mm run is far too steep,
    // so use 200 mm of rise across the 400 mm of a quad's diagonal, giving a
    // normal that is *not* axis aligned and therefore exercises the projection
    // rounding instead of the trivial case.
    for index in 0..5 {
        let z = index * 20_000;
        let corners = [
            [RAMP_X, 0, z],
            [RAMP_X + SPAN, 0, z + 40_000],
            [RAMP_X, SPAN, z],
        ];
        out.push(TerrainTriangle::new(
            corners,
            TerrainTriangle::geometric_normal_q16(corners),
        ));
    }
    out
}

/// 24 boxes over the flat tiles, then 6 boxes over the ramps.
///
/// The flat boxes cycle through three depths: two straddle the plane and one is
/// wholly above it, so the corpus contains both contact and no-contact pairs.
fn boxes() -> Vec<TerrainBox> {
    let mut out = Vec::with_capacity(30);
    let depths = [-2_000_i64, -1_000, 3_000];
    for row in 0..6 {
        for column in 0..4 {
            let centre = [
                100_000 + column * 200_000,
                100_000 + row * 120_000,
                depths[(row + column) as usize % 3],
            ];
            out.push(TerrainBox::axis_aligned(centre, HALF));
        }
    }
    // One rotated box per ramp, so the tilted region also exercises the basis.
    let diagonal = 46_341_i32; // round(65536 / sqrt(2))
    for index in 0..6 {
        out.push(TerrainBox::new(
            [RAMP_X + SPAN / 2, SPAN / 2, index * 20_000 + 20_000 + 6_000],
            HALF,
            [
                [diagonal, diagonal, 0],
                [-diagonal, diagonal, 0],
                [0, 0, TERRAIN_ONE_Q16],
            ],
        ));
    }
    out
}

/// Ascending `(box, triangle)` pairs within each region.
///
/// Region membership matters: a flat box paired with a ramp triangle would put
/// the triangle's corners outside [`TERRAIN_MAX_REACH_UM`] and the request would
/// be rejected rather than dispatched.
fn pairs() -> Vec<TerrainPair> {
    let tiles = (TILES * TILES * 2) as u32;
    let mut out = Vec::with_capacity(PAIRS);
    for box_index in 0..24_u32 {
        for triangle in 0..tiles {
            out.push(TerrainPair::new(box_index, triangle));
        }
    }
    for box_index in 24..30_u32 {
        for triangle in tiles..tiles + 5 {
            out.push(TerrainPair::new(box_index, triangle));
        }
    }
    out
}

/// The device, or `None` when this host has none and none was required.
#[expect(
    clippy::print_stderr,
    reason = "tell the operator the batch was skipped"
)]
fn context() -> Option<GpuContext> {
    if let Some(ctx) = GpuContext::try_headless() {
        return Some(ctx);
    }
    assert!(
        std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
        "PRISM_REQUIRE_GPU is set but no compute adapter is available"
    );
    eprintln!("skipping the terrain-contact parity batch: no wgpu adapter");
    None
}

/// The box table, the triangle table, and the pair table, all freshly built.
fn corpus() -> (Vec<TerrainBox>, Vec<TerrainTriangle>, Vec<TerrainPair>) {
    (boxes(), triangles(), pairs())
}

/// Asserts that the corpus still makes both families fire.
#[expect(
    clippy::print_stderr,
    reason = "report which family went missing from the corpus"
)]
fn assert_corpus_covers_both_families(contacts: &[TerrainTriangleContact]) {
    let mut corner_on_face = 0_usize;
    let mut corner_in_box = 0_usize;
    for point in contacts {
        match point.class {
            TerrainContactClass::BoxCornerOnFace => corner_on_face += 1,
            TerrainContactClass::TriangleCornerInBox => corner_in_box += 1,
        }
    }
    assert!(
        corner_on_face > 0,
        "the corpus lost its corner-on-face cases"
    );
    assert!(
        corner_in_box > 0,
        "the corpus lost its triangle-corner-in-box cases"
    );
    eprintln!(
        "terrain-contact parity corpus: {corner_on_face} corner-on-face, \
         {corner_in_box} corner-in-box"
    );
}

/// Compares two contact lists field for field.
fn assert_identical(want: &[TerrainTriangleContact], got: &[TerrainTriangleContact]) {
    assert_eq!(
        want.len(),
        got.len(),
        "the kernel must publish exactly as many contacts as the twin"
    );
    for (index, (want, got)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(want.pair, got.pair, "contact {index}: pair index");
        assert_eq!(
            want.triangle, got.triangle,
            "contact {index}: triangle index"
        );
        assert_eq!(want.ordinal, got.ordinal, "contact {index}: ordinal");
        assert_eq!(want.class, got.class, "contact {index}: family");
        assert_eq!(want.rank, got.rank, "contact {index}: rank");
        assert_eq!(
            want.normal_q16, got.normal_q16,
            "contact {index}: normal must be bit-identical"
        );
        assert_eq!(
            want.point_a_um, got.point_a_um,
            "contact {index}: terrain witness must be bit-identical"
        );
        assert_eq!(
            want.point_b_um, got.point_b_um,
            "contact {index}: body witness must be bit-identical"
        );
        assert_eq!(
            want.depth_um, got.depth_um,
            "contact {index}: depth must be bit-identical"
        );
    }
}

/// Builds a runtime, dispatches the corpus, and compares against the twin.
fn parity_batch(policy: TerrainBackendPolicy) -> Option<()> {
    let ctx = context()?;
    let (boxes, triangles, pairs) = corpus();
    let config = TerrainContactConfig::default();
    let request = TerrainContactRequest::with_config(&boxes, &triangles, &pairs, config);

    let want = cpu_terrain_triangle_contacts(&request).expect("the corpus is valid");
    assert_corpus_covers_both_families(&want);

    let mut runtime = TerrainContactRuntime::new(policy);
    let mut got = Vec::new();
    let report: TerrainContactReport = runtime
        .generate(Some(&ctx), &request, &mut got)
        .expect("the corpus dispatches");

    assert_eq!(report.route, TerrainRoute::Gpu);
    assert_eq!(report.fallback, None);
    assert_eq!(report.fallbacks_total, 0);
    assert_eq!(report.pairs, pairs.len());
    assert_eq!(report.contacts, got.len());
    assert!(!report.fell_back());
    assert!(runtime.has_pipeline());

    assert_identical(&want, &got);
    assert_eq!(got.len(), report.contacts);

    // A second batch must reuse the pipeline, not rebuild it, and stay exact.
    let mut again = Vec::new();
    let second = runtime
        .generate(Some(&ctx), &request, &mut again)
        .expect("the second batch dispatches");
    assert_eq!(second.route, TerrainRoute::Gpu);
    assert_eq!(second.fallbacks_total, 0);
    assert_identical(&want, &again);
    Some(())
}

#[test]
fn the_kernel_matches_the_twin_under_prefer_gpu() {
    let _ = parity_batch(TerrainBackendPolicy::PreferGpu);
}

#[test]
fn the_kernel_matches_the_twin_under_require_gpu() {
    let _ = parity_batch(TerrainBackendPolicy::RequireGpu);
}

#[test]
fn the_corpus_spans_more_than_one_workgroup() {
    let plan = TerrainContactRequest::new(&boxes(), &triangles(), &pairs())
        .plan()
        .expect("the corpus is valid");
    assert_eq!(plan.pairs(), PAIRS);
    assert!(
        plan.groups() >= 8,
        "the corpus must exceed one workgroup, got {} groups",
        plan.groups()
    );
    assert_eq!(
        plan.points_per_pair(),
        TerrainContactConfig::default().max_points_per_pair
    );
}

#[test]
fn the_cpu_policy_never_touches_the_device() {
    let (boxes, triangles, pairs) = corpus();
    let request = TerrainContactRequest::new(&boxes, &triangles, &pairs);
    let want = cpu_terrain_triangle_contacts(&request).expect("the corpus is valid");
    // `None` for the context, so this path cannot dispatch even if a device
    // existed: the policy alone must select the twin.
    let mut runtime = TerrainContactRuntime::new(TerrainBackendPolicy::Cpu);
    let mut got = Vec::new();
    let report = runtime
        .generate(None, &request, &mut got)
        .expect("the twin accepts the corpus");
    assert_eq!(report.route, TerrainRoute::Cpu);
    assert_eq!(report.fallbacks_total, 1);
    assert!(!runtime.has_pipeline());
    assert_identical(&want, &got);
}
