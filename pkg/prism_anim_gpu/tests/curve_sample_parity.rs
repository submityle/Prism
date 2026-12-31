//! Real-device parity for the Hermite key-segment sampling twin:
//! [`GpuCurveSample`] must reproduce
//! [`reference_curve_sample`](prism_anim_gpu::curve_sample::reference_curve_sample)
//! — and, through it,
//! [`prism_anim_core::curve::HermiteCurve`]'s own
//! `h00`/`h10`/`h01`/`h11` basis — on a batch of segments that spans the whole
//! `u` range from `0` to `1`.
//!
//! # What the suite covers
//!
//! * Five segments with the same endpoints but different spans and local `u`,
//!   including both endpoints exactly (`h00 = 1` at `u = 0`, `h01 = 1` at
//!   `u = 1`), where a wrong basis weight shows up as a pure error in `p0` or
//!   `p1` rather than being diluted across the sum.
//! * A cross-check against a *real* `prism_anim_core::curve::Vec3Curve`: a
//!   two-key curve on a `250_000`-tick span is sampled on the `CPU` by the engine
//!   sampler and on the `GPU` by this kernel at the same local parameter, so the
//!   mirror is pinned to the authority it claims to mirror and not only to
//!   itself. That span also exercises tangents scaled by six figures, the
//!   magnitude real retimed clips produce.
//! * The 80-byte `CurveSegment` stride and every field offset, through `bytemuck`
//!   as well as `size_of`, because the shader reads `array<Segment>` and a
//!   stride mismatch would silently stride into the next record.
//! * The empty batch, which must return without dispatching.
//! * Negative controls: a wrong span on the device side, and a golden whose
//!   `h00` weight drifts by `1%`, must both fail the tolerance — proving the
//!   check detects a wrong constant rather than passing everything.
//!
//! The tests skip (with a printed notice) when the host has no `wgpu` adapter, so
//! the suite stays green everywhere while still exercising the full
//! dispatch-and-readback on any real device. The kernel is portable core-WGSL,
//! so it needs no optional device feature.
//!
//! # Parity criterion
//!
//! One Hermite segment is four fused multiply-adds that a `GPU` may reassociate
//! while the scalar reference spells them out in the engine's order, so every
//! component is asserted within `abs_diff < 1e-4` or `rel_diff < 1e-3`, the
//! workspace's `GPU`-twin tolerance. All inputs are explicit decimal literals;
//! no `sin`, `cos` or generated key data appears anywhere.
//!
//! Provenance: cubic Hermite interpolation plus `wgpu` compute dispatch; no
//! Unreal Engine source or derived code.

use core::mem::{offset_of, size_of};

use prism_anim_core::{Key, Tick, Vec3Curve};
use prism_anim_gpu::curve_sample::{CurveSegment, GpuCurveSample, SEGMENT_BYTES};
use prism_anim_gpu::{reference_curve_sample, GpuContext};
use prism_math::Vec3;

/// Acquires a headless context, or `None` (with a skip notice) when the host has
/// no `wgpu` adapter so the suite stays green off-device.
#[expect(
    clippy::print_stderr,
    reason = "the skip notice must reach the test log on hosts without a wgpu adapter"
)]
fn context_or_skip(label: &str) -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            eprintln!("skipping {label}: no wgpu adapter on this host");
            None
        }
    }
}

/// Asserts two scalars agree within the documented fma tolerance.
fn assert_close(got: f32, want: f32, what: &str) {
    let abs = (got - want).abs();
    let rel = abs / want.abs().max(1.0);
    assert!(
        abs < 1e-4 || rel < 1e-3,
        "{what}: got {got}, want {want} (abs {abs}, rel {rel})"
    );
}

/// Returns `true` when `got` is within the documented fma tolerance of `want`.
fn within_tolerance(got: f32, want: f32) -> bool {
    let abs = (got - want).abs();
    let rel = abs / want.abs().max(1.0);
    abs < 1e-4 || rel < 1e-3
}

/// One segment per interesting local parameter, all with explicit literals.
///
/// The endpoints are shared so each row isolates the basis weights: at `u = 0`
/// the result is exactly `p0`, at `u = 1` exactly `p1`, and the interior rows
/// spread the difference across the four weights.
fn segments() -> Vec<CurveSegment> {
    let p0 = [0.0, 1.0, -0.5, 1.0];
    let p1 = [2.0, 0.0, 1.5, 1.0];
    let m0 = [1.0, -2.0, 0.5, 0.0];
    let m1 = [-0.5, 1.0, 2.0, 0.0];
    vec![
        CurveSegment::new(p0, m0, p1, m1, 8.0, 0.0),
        CurveSegment::new(p0, m0, p1, m1, 8.0, 0.25),
        CurveSegment::new(p0, m0, p1, m1, 16.0, 0.5),
        CurveSegment::new(p0, m0, p1, m1, 4.0, 0.75),
        CurveSegment::new(p0, m0, p1, m1, 2.5, 1.0),
    ]
}

/// Largest absolute component error for a batch of segments, comparing the
/// device result against the scalar reference.
fn max_error(
    kernel: &GpuCurveSample,
    ctx: &GpuContext,
    device_segments: &[CurveSegment],
    golden_segments: &[CurveSegment],
) -> f32 {
    let gpu = kernel.eval(ctx, device_segments);
    assert_eq!(gpu.len(), golden_segments.len(), "one vec4 per segment");
    let mut max = 0.0f32;
    for (got, want) in gpu.iter().zip(golden_segments.iter()) {
        let want = reference_curve_sample(want.p0, want.m0, want.p1, want.m1, want.span, want.u);
        for lane in 0..4 {
            max = max.max((got[lane] - want[lane]).abs());
        }
    }
    max
}

/// The batch must match the scalar reference on every lane.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured adapter and error bound belong in the test log"
)]
fn curve_sample_matches_reference() {
    let Some(ctx) = context_or_skip("curve_sample parity") else {
        return;
    };
    let kernel = GpuCurveSample::new(&ctx);
    let segments = segments();
    let gpu = kernel.eval(&ctx, &segments);
    assert_eq!(gpu.len(), segments.len(), "one vec4 per segment");

    let mut max_abs = 0.0f32;
    for (i, (got, segment)) in gpu.iter().zip(segments.iter()).enumerate() {
        let want = reference_curve_sample(
            segment.p0,
            segment.m0,
            segment.p1,
            segment.m1,
            segment.span,
            segment.u,
        );
        for lane in 0..4 {
            max_abs = max_abs.max((got[lane] - want[lane]).abs());
            assert_close(
                got[lane],
                want[lane],
                &format!("segment {i} (u = {}) lane {lane}", segment.u),
            );
        }
    }

    // The endpoint rows must reproduce the authored values exactly enough to
    // call them that: at u = 0 the basis leaves p0 alone, at u = 1 it leaves p1.
    let first = &segments[0];
    for lane in 0..4 {
        assert_close(
            reference_curve_sample(first.p0, first.m0, first.p1, first.m1, first.span, 0.0)[lane],
            first.p0[lane],
            &format!("u = 0 leaves p0 lane {lane} alone"),
        );
    }
    assert_close(gpu[4][0], 2.0, "u = 1 leaves p1.x alone");
    assert_close(gpu[4][1], 0.0, "u = 1 leaves p1.y alone");
    assert_close(gpu[4][2], 1.5, "u = 1 leaves p1.z alone");

    eprintln!(
        "curve_sample_parity: {} segments on {} — max abs error {max_abs:.3e}",
        gpu.len(),
        ctx.adapter_info(),
    );
}

/// The mirror must agree with the engine's own sampler, not only with itself.
///
/// A two-key `Vec3Curve` on a `250_000`-tick span (a quarter second at
/// `TICKS_PER_SECOND`) is sampled at a quarter of the way in, and the same
/// segment is handed to the device kernel. If the crate's `h00`/`h10`/`h01`/`h11`
/// formulas, its `span`-scaled tangent convention or its `u` normalisation ever
/// drift from `prism_anim_core`, this test fails while the self-comparison above
/// would not.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured relative error belongs in the test log"
)]
fn curve_sample_matches_core_hermite_curve() {
    let Some(ctx) = context_or_skip("curve_sample core cross-check") else {
        return;
    };
    let kernel = GpuCurveSample::new(&ctx);

    let t0 = Tick::new(0);
    let t1 = Tick::new(250_000);
    let p0 = Vec3::new(0.0, 1.0, -0.5);
    let p1 = Vec3::new(2.0, 0.0, 1.5);
    let m0 = Vec3::new(1.0, -2.0, 0.5);
    let m1 = Vec3::new(-0.5, 1.0, 2.0);
    let curve = Vec3Curve::new(vec![
        Key::with_tangents(t0, p0, m0, m0),
        Key::with_tangents(t1, p1, m1, m1),
    ])
    .expect("two strictly increasing keys form a valid curve");

    let span_ticks = t1.raw() - t0.raw();
    let sample_tick = Tick::new(t0.raw() + span_ticks / 4);
    let u = ((sample_tick.raw() - t0.raw()) as f64 / span_ticks as f64) as f32;
    assert_eq!(
        u, 0.25,
        "a quarter of the span is a quarter of the parameter"
    );

    let want = curve.sample(sample_tick);
    let segment = CurveSegment::new(
        [p0.x, p0.y, p0.z, 1.0],
        [m0.x, m0.y, m0.z, 0.0],
        [p1.x, p1.y, p1.z, 1.0],
        [m1.x, m1.y, m1.z, 0.0],
        span_ticks as f32,
        u,
    );
    let gpu = kernel.eval(&ctx, &[segment]);
    assert_eq!(gpu.len(), 1, "one vec4 per segment");

    let wanted = [want.x, want.y, want.z];
    let mut max_rel = 0.0f32;
    for (lane, wanted) in wanted.iter().enumerate() {
        let got = gpu[0][lane];
        max_rel = max_rel.max((got - wanted).abs() / wanted.abs().max(1.0));
        assert_close(got, *wanted, &format!("core cross-check lane {lane}"));
    }
    // The scalar reference must agree with the engine sampler too, so a failure
    // above can be localised to the device or to the mirror.
    let reference = reference_curve_sample(
        segment.p0,
        segment.m0,
        segment.p1,
        segment.m1,
        segment.span,
        segment.u,
    );
    for (lane, wanted) in wanted.iter().enumerate() {
        assert_close(
            reference[lane],
            *wanted,
            &format!("reference vs core lane {lane}"),
        );
    }

    eprintln!(
        "curve_sample core cross-check: span {span_ticks} ticks, u = {u} on {} — max relative error {max_rel:.3e}",
        ctx.adapter_info(),
    );
}

/// The batch layout must be the 80-byte stride the shader's
/// `array<Segment>` assumes.
#[test]
fn curve_segment_layout_is_80_bytes() {
    assert_eq!(
        size_of::<CurveSegment>(),
        SEGMENT_BYTES,
        "the declared stride and the measured size must agree",
    );
    assert_eq!(SEGMENT_BYTES, 80, "four vec4 lanes plus four scalars");
    assert_eq!(offset_of!(CurveSegment, p0), 0, "p0 first");
    assert_eq!(offset_of!(CurveSegment, m0), 16, "m0 at vec4 offset");
    assert_eq!(offset_of!(CurveSegment, p1), 32, "p1 at vec4 offset");
    assert_eq!(offset_of!(CurveSegment, m1), 48, "m1 at vec4 offset");
    assert_eq!(offset_of!(CurveSegment, span), 64, "span after the lanes");
    assert_eq!(offset_of!(CurveSegment, u), 68, "u after the span");
    assert_eq!(offset_of!(CurveSegment, pad0), 72, "padding to 16 bytes");
    assert_eq!(offset_of!(CurveSegment, pad1), 76, "second padding word");

    let batch = segments();
    let bytes: &[u8] = bytemuck::cast_slice(&batch);
    assert_eq!(bytes.len(), batch.len() * 80, "80 bytes per segment");
    let back: &[CurveSegment] = bytemuck::cast_slice(bytes);
    assert_eq!(back, batch.as_slice(), "the Pod cast round-trips");

    // The constructor must leave the padding zeroed, or a stride readback would
    // compare uninitialised bytes.
    for segment in &batch {
        assert_eq!(segment.pad0, 0.0, "pad0 is zeroed");
        assert_eq!(segment.pad1, 0.0, "pad1 is zeroed");
    }
}

/// An empty batch must return without touching the device, because a storage
/// buffer cannot be zero-sized.
#[test]
fn empty_batch_returns_empty_without_dispatch() {
    let Some(ctx) = context_or_skip("curve_sample empty batch") else {
        return;
    };
    let kernel = GpuCurveSample::new(&ctx);
    assert!(
        kernel.eval(&ctx, &[]).is_empty(),
        "an empty batch yields no segments"
    );
}

/// Negative control: a device-side span that is one tick too long must fail the
/// comparison against the authored span.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured baseline and drift magnitudes belong in the test log"
)]
fn negative_control_wrong_span_fails_parity() {
    let Some(ctx) = context_or_skip("curve_sample negative control") else {
        return;
    };
    let kernel = GpuCurveSample::new(&ctx);
    let authored = segments();

    // Baseline: the same span on both sides must agree.
    let baseline = max_error(&kernel, &ctx, &authored, &authored);
    assert!(
        baseline < 1e-4,
        "baseline curve sampling must match the reference, got max abs error {baseline}",
    );

    // The device evaluates `span + 1.0` while the golden keeps the authored span:
    // a plausible off-by-one in the tick-to-span conversion, and at `u = 0.25`
    // with a span of 8 it lands far outside the tolerance.
    let drifted: Vec<CurveSegment> = authored
        .iter()
        .map(|s| CurveSegment::new(s.p0, s.m0, s.p1, s.m1, s.span + 1.0, s.u))
        .collect();
    let error = max_error(&kernel, &ctx, &drifted, &authored);
    assert!(
        error > 1e-4,
        "a one-tick span drift must fail the tolerance, got max abs error {error}",
    );
    eprintln!(
        "curve_sample negative control: baseline {baseline:.3e}, drifted span {error:.3e} — drift detected",
    );

    // The component predicate the main test uses must reject it too.
    let gpu = kernel.eval(&ctx, &[drifted[1]]);
    let want = reference_curve_sample(
        authored[1].p0,
        authored[1].m0,
        authored[1].p1,
        authored[1].m1,
        authored[1].span,
        authored[1].u,
    );
    assert!(
        !within_tolerance(gpu[0][0], want[0]),
        "the component predicate must reject the drifted span: got {}, want {}",
        gpu[0][0],
        want[0],
    );
}

/// Negative control on the *golden* side: a `1%` drift in the `h00` weight must
/// trip the same tolerance, so the check is sensitive to a basis constant rather
/// than only to a grossly wrong span.
#[test]
fn one_percent_basis_drift_fails_tolerance() {
    let segment = segments()[0];
    let want = reference_curve_sample(
        segment.p0,
        segment.m0,
        segment.p1,
        segment.m1,
        segment.span,
        segment.u,
    );
    // At u = 0 the result is p0 * h00 with h00 = 1, so a 1.01 weight drifts the
    // result by 1% of p0 — the smallest perturbation a hand-typed constant makes.
    let drifted = [
        segment.p0[0] * 1.01,
        segment.p0[1] * 1.01,
        segment.p0[2] * 1.01,
        segment.p0[3] * 1.01,
    ];
    assert!(
        within_tolerance(want[0], segment.p0[0]),
        "the true h00 = 1 must be within tolerance of p0",
    );
    let mut rejected = 0usize;
    for lane in 0..4 {
        if !within_tolerance(drifted[lane], want[lane]) {
            rejected += 1;
        }
    }
    assert!(
        rejected > 0,
        "a 1% h00 drift must be rejected on at least one lane, but all {rejected} lanes passed",
    );
}
