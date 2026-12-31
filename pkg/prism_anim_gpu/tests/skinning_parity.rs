//! Real-device parity for the four-influence linear blend skinning twin:
//! [`GpuSkinning`] must reproduce a scalar `LBS` golden, and the golden is
//! written out here in the test — term for term, with the matrix columns
//! indexed explicitly — so the device side cannot inherit a bug from a shared
//! helper. That is the workspace's golden-versus-twin rule: the reference is
//! the independent authority, the kernel is the thing under test.
//!
//! # What the suite covers
//!
//! * A five-vertex batch against a three-joint palette, with mixed weights
//!   (one vertex blending all four influences), a shear/rotation row and two
//!   translations, so no accidental symmetry can hide a wrong column order.
//! * A rigid vertex (weight `1` on one joint) checked a second time against
//!   `prism_math`'s own `Mat4 * Vec4`, which is an authority independent of both
//!   the shader and the scalar golden.
//! * A joint index at or beyond the palette length, which the kernel clamps to
//!   the last joint; the golden mirrors that clamp, so the test pins the
//!   documented degradation instead of the out-of-bounds read it replaced.
//! * The renormalised normal: the blend shrinks every normal, and the kernel
//!   restores unit length, which is asserted directly rather than only through
//!   the golden comparison.
//! * The empty batch, which must return without dispatching (storage buffers
//!   cannot be zero-sized).
//! * The 32-byte interleaved `SkinnedVertex` layout, the eight-byte authored
//!   `u16x4` joint tuple, and the 64-byte palette row, all through `bytemuck`
//!   `Pod` casts rather than `size_of` alone.
//! * A negative control: a palette whose translation drifts by `0.05` must push
//!   the very same comparison past the tolerance, proving the check can detect
//!   drift and is not vacuously passing.
//!
//! The tests skip (with a printed notice) when the host has no `wgpu` adapter, so
//! the suite stays green everywhere while still exercising the full
//! dispatch-and-readback on any real device. The kernel is portable core-WGSL,
//! so it needs no optional device feature.
//!
//! # Parity criterion
//!
//! Skinning is a weighted sum of matrix-vector products that a `GPU` may fuse
//! while the scalar golden spells out each multiply and add separately, so every
//! component is asserted within `abs_diff < 1e-4` or `rel_diff < 1e-3`, the
//! workspace's `GPU`-twin tolerance. All inputs are explicit decimal literals;
//! no `sin`, `cos` or generated data appears anywhere.
//!
//! Provenance: standard four-influence linear blend skinning plus `wgpu` compute
//! dispatch; no Unreal Engine source or derived code.

use core::mem::{offset_of, size_of};

use prism_anim_gpu::skinning::{GpuSkinning, SkinnedVertex, SkinningInput};
use prism_anim_gpu::{pack_u16x4, palette_columns, unpack_u16x4, GpuContext};
use prism_math::{Mat4, Vec4};

/// Bind-pose positions, `vec4` with `w = 1`.
const POSITIONS: [[f32; 4]; 5] = [
    [0.0, 0.0, 0.0, 1.0],
    [1.0, 0.25, -0.5, 1.0],
    [-0.75, 1.5, 0.25, 1.0],
    [0.125, -2.0, 3.0, 1.0],
    [2.5, 0.5, -1.25, 1.0],
];

/// Bind-pose normals, `vec4` with `w = 0`; each is already unit length.
const NORMALS: [[f32; 4]; 5] = [
    [0.0, 0.0, 1.0, 0.0],
    [0.6, 0.8, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.8, -0.6, 0.0, 0.0],
    [0.36, 0.48, 0.8, 0.0],
];

/// Four joint indices per vertex. The last vertex names joint `3` in a
/// three-joint palette, which the kernel clamps to joint `2`.
const JOINTS: [[u16; 4]; 5] = [
    [0, 1, 2, 0],
    [1, 1, 1, 1],
    [2, 0, 2, 2],
    [0, 1, 2, 3],
    [1, 2, 0, 1],
];

/// Four blend weights per vertex, each row summing to `1`.
const WEIGHTS: [[f32; 4]; 5] = [
    [0.5, 0.25, 0.25, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.25, 0.75, 0.0, 0.0],
    [0.25, 0.25, 0.25, 0.25],
    [0.4, 0.3, 0.2, 0.1],
];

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

/// A three-joint palette: a translation, a uniform scale plus translation, and a
/// quarter-turn about `z` plus translation.
///
/// Every entry is an explicit literal — the quarter turn is written as the
/// matrix it is, not generated by `sin`/`cos` — so the golden and the device read
/// identical bits and a mismatch cannot come from the trigonometry.
fn palette() -> Vec<Mat4> {
    vec![
        // Identity linear part, translate (0.5, 0.25, 0.0).
        Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.5, 0.25, 0.0, 1.0,
        ]),
        // Uniform scale 1.5, translate (-0.25, 0.75, 1.0).
        Mat4::from_cols_array(&[
            1.5, 0.0, 0.0, 0.0, //
            0.0, 1.5, 0.0, 0.0, //
            0.0, 0.0, 1.5, 0.0, //
            -0.25, 0.75, 1.0, 1.0,
        ]),
        // Quarter turn about z (x -> y), translate (2.0, 0.0, -1.5).
        Mat4::from_cols_array(&[
            0.0, 1.0, 0.0, 0.0, //
            -1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            2.0, 0.0, -1.5, 1.0,
        ]),
    ]
}

/// The scalar `LBS` golden for one vertex: the weighted sum of the four joints'
/// transformed copies, then a renormalised normal.
///
/// Written out in full, with the matrix columns indexed explicitly (`m[0..4]` is
/// the x column in `Mat4`'s column-major order), so this is an independent
/// mirror rather than a second call into the kernel's own arithmetic. A joint
/// index at or beyond the palette is clamped to the last joint, matching the
/// shader's documented degradation.
fn scalar_lbs(
    position: [f32; 4],
    normal: [f32; 4],
    joints: [u16; 4],
    weights: [f32; 4],
    palette: &[Mat4],
) -> ([f32; 4], [f32; 4]) {
    let last = palette.len().saturating_sub(1);
    let mut acc_p = [0.0f32; 3];
    let mut acc_n = [0.0f32; 3];
    for slot in 0..4 {
        let index = (joints[slot] as usize).min(last);
        let m = palette[index].to_cols_array();
        let w = weights[slot];
        // Full affine transform of the bind position: `m * vec4(p, 1)`.
        acc_p[0] += w * (m[0] * position[0] + m[4] * position[1] + m[8] * position[2] + m[12]);
        acc_p[1] += w * (m[1] * position[0] + m[5] * position[1] + m[9] * position[2] + m[13]);
        acc_p[2] += w * (m[2] * position[0] + m[6] * position[1] + m[10] * position[2] + m[14]);
        // Linear 3x3 part of the same matrix on the normal: no translation.
        acc_n[0] += w * (m[0] * normal[0] + m[4] * normal[1] + m[8] * normal[2]);
        acc_n[1] += w * (m[1] * normal[0] + m[5] * normal[1] + m[9] * normal[2]);
        acc_n[2] += w * (m[2] * normal[0] + m[6] * normal[1] + m[10] * normal[2]);
    }
    // Renormalise: the blend shortens the normal, and a zero-length blend stays
    // zero instead of becoming NaN.
    let len2 = acc_n[0] * acc_n[0] + acc_n[1] * acc_n[1] + acc_n[2] * acc_n[2];
    if len2 > 0.0 {
        let inv = 1.0 / len2.sqrt();
        acc_n = [acc_n[0] * inv, acc_n[1] * inv, acc_n[2] * inv];
    }
    (
        [acc_p[0], acc_p[1], acc_p[2], 1.0],
        [acc_n[0], acc_n[1], acc_n[2], 0.0],
    )
}

/// Largest absolute component error between the device palette and the golden
/// palette for the whole batch above.
fn max_error(
    kernel: &GpuSkinning,
    ctx: &GpuContext,
    device_palette: &[Mat4],
    golden_palette: &[Mat4],
) -> f32 {
    let input = SkinningInput {
        positions: &POSITIONS,
        normals: &NORMALS,
        joints: &JOINTS,
        weights: &WEIGHTS,
        palette: device_palette,
    };
    let gpu = kernel.eval(ctx, &input);
    assert_eq!(gpu.len(), POSITIONS.len(), "one skinned vertex per input");
    let mut max = 0.0f32;
    for (i, got) in gpu.iter().enumerate() {
        let (want_p, want_n) = scalar_lbs(
            POSITIONS[i],
            NORMALS[i],
            JOINTS[i],
            WEIGHTS[i],
            golden_palette,
        );
        for lane in 0..4 {
            max = max.max((got.position[lane] - want_p[lane]).abs());
            max = max.max((got.normal[lane] - want_n[lane]).abs());
        }
    }
    max
}

/// The whole batch must match the scalar `LBS` golden component by component,
/// and every skinned normal must come back unit length.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured adapter and error bound belong in the test log"
)]
fn skinning_matches_scalar_lbs() {
    let Some(ctx) = context_or_skip("skinning parity") else {
        return;
    };
    let kernel = GpuSkinning::new(&ctx);
    let palette = palette();
    let input = SkinningInput {
        positions: &POSITIONS,
        normals: &NORMALS,
        joints: &JOINTS,
        weights: &WEIGHTS,
        palette: &palette,
    };
    let gpu = kernel.eval(&ctx, &input);
    assert_eq!(gpu.len(), POSITIONS.len(), "one skinned vertex per input");

    let mut max_abs = 0.0f32;
    for (i, got) in gpu.iter().enumerate() {
        let (want_p, want_n) =
            scalar_lbs(POSITIONS[i], NORMALS[i], JOINTS[i], WEIGHTS[i], &palette);
        for lane in 0..4 {
            max_abs = max_abs.max((got.position[lane] - want_p[lane]).abs());
            max_abs = max_abs.max((got.normal[lane] - want_n[lane]).abs());
            assert_close(
                got.position[lane],
                want_p[lane],
                &format!("vertex {i} position lane {lane}"),
            );
            assert_close(
                got.normal[lane],
                want_n[lane],
                &format!("vertex {i} normal lane {lane}"),
            );
        }
        let len2 = got.normal[0] * got.normal[0]
            + got.normal[1] * got.normal[1]
            + got.normal[2] * got.normal[2];
        assert!(
            (len2 - 1.0).abs() < 1e-3,
            "vertex {i} skinned normal must be unit length, got {len2}"
        );
    }

    eprintln!(
        "skinning_parity: {} vertices / {} joints on {} — max abs error {max_abs:.3e}",
        gpu.len(),
        palette.len(),
        ctx.adapter_info(),
    );
}

/// A vertex bound entirely to one joint must equal that joint's palette row,
/// checked against `prism_math`'s own matrix-vector product so the comparison
/// does not reuse the scalar golden above.
#[test]
fn rigid_vertex_equals_its_palette_row() {
    let Some(ctx) = context_or_skip("skinning rigid vertex") else {
        return;
    };
    let kernel = GpuSkinning::new(&ctx);
    let palette = palette();
    let positions = [[0.25, -0.5, 1.5, 1.0]];
    let normals = [[0.6, 0.8, 0.0, 0.0]];
    let joints = [[1u16, 1, 1, 1]];
    let weights = [[1.0f32, 0.0, 0.0, 0.0]];
    let input = SkinningInput {
        positions: &positions,
        normals: &normals,
        joints: &joints,
        weights: &weights,
        palette: &palette,
    };
    let gpu = kernel.eval(&ctx, &input);
    assert_eq!(gpu.len(), 1, "one skinned vertex");

    let want_p = palette[1].mul_vec4(Vec4::new(0.25, -0.5, 1.5, 1.0));
    assert_close(gpu[0].position[0], want_p.x, "rigid position.x");
    assert_close(gpu[0].position[1], want_p.y, "rigid position.y");
    assert_close(gpu[0].position[2], want_p.z, "rigid position.z");
    assert_close(gpu[0].position[3], 1.0, "rigid position.w");

    // The normal takes the linear part only (`w = 0` drops the translation), then
    // is renormalised — the scale-1.5 row makes that a real step.
    let raw_n = palette[1].mul_vec4(Vec4::new(0.6, 0.8, 0.0, 0.0));
    let inv = 1.0 / (raw_n.x * raw_n.x + raw_n.y * raw_n.y + raw_n.z * raw_n.z).sqrt();
    assert_close(gpu[0].normal[0], raw_n.x * inv, "rigid normal.x");
    assert_close(gpu[0].normal[1], raw_n.y * inv, "rigid normal.y");
    assert_close(gpu[0].normal[2], raw_n.z * inv, "rigid normal.z");
    assert_close(gpu[0].normal[3], 0.0, "rigid normal.w");
}

/// The readback layout must be the 32-byte interleaved record the shader
/// declares, and the authored index tuple must stay eight bytes on the wire.
#[test]
fn skinned_vertex_layout_is_32_bytes() {
    assert_eq!(size_of::<SkinnedVertex>(), 32, "two vec4 lanes per vertex");
    assert_eq!(offset_of!(SkinnedVertex, position), 0, "position first");
    assert_eq!(
        offset_of!(SkinnedVertex, normal),
        16,
        "normal at vec4 offset"
    );

    let one = [SkinnedVertex {
        position: [1.0, 2.0, 3.0, 1.0],
        normal: [0.0, 1.0, 0.0, 0.0],
    }];
    let bytes: &[u8] = bytemuck::cast_slice(&one);
    assert_eq!(bytes.len(), 32, "one vertex is 32 bytes");
    let back: &[SkinnedVertex] = bytemuck::cast_slice(bytes);
    assert_eq!(back[0], one[0], "the Pod cast round-trips");

    // The authored u16x4 joint tuple stays eight bytes, and packing to u32 words
    // does not change the total (two words per tuple).
    assert_eq!(size_of::<[u16; 4]>(), 8, "u16x4 is eight bytes");
    let authored = bytemuck::cast_slice::<[u16; 4], u8>(&JOINTS);
    assert_eq!(authored.len(), JOINTS.len() * 8, "8 bytes per joint tuple");
    let words = pack_u16x4(&JOINTS);
    assert_eq!(
        words.len() * size_of::<u32>(),
        authored.len(),
        "packing preserves the byte count",
    );
    assert_eq!(
        unpack_u16x4(&words, 3),
        Some(JOINTS[3]),
        "lane order survives"
    );
    assert_eq!(unpack_u16x4(&words, JOINTS.len()), None, "past the end");

    // One palette row is four vec4 columns, 64 bytes, matching mat4x4<f32>.
    assert_eq!(size_of::<Mat4>(), 64, "Mat4 is a 64-byte matrix");
    let columns = palette_columns(&palette());
    assert_eq!(columns.len(), 3, "one row per joint");
    assert_eq!(
        bytemuck::cast_slice::<[[f32; 4]; 4], u8>(&columns).len(),
        3 * 64,
        "64 bytes per palette row",
    );
}

/// An empty batch must return without touching the device, because a storage
/// buffer cannot be zero-sized.
#[test]
fn empty_batch_returns_empty_without_dispatch() {
    let Some(ctx) = context_or_skip("skinning empty batch") else {
        return;
    };
    let kernel = GpuSkinning::new(&ctx);
    let palette = palette();
    let input = SkinningInput {
        positions: &[],
        normals: &[],
        joints: &[],
        weights: &[],
        palette: &palette,
    };
    assert!(
        kernel.eval(&ctx, &input).is_empty(),
        "an empty batch yields no vertices"
    );
}

/// Negative control: the same comparison must reject a device-side palette that
/// drifted, so a passing parity run is evidence the check works rather than
/// evidence it is vacuous.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured baseline and drift magnitudes belong in the test log"
)]
fn negative_control_perturbed_palette_fails_parity() {
    let Some(ctx) = context_or_skip("skinning negative control") else {
        return;
    };
    let kernel = GpuSkinning::new(&ctx);
    let clean = palette();

    // The unperturbed comparison must pass, otherwise the control proves nothing.
    let baseline = max_error(&kernel, &ctx, &clean, &clean);
    assert!(
        baseline < 1e-4,
        "baseline skinning must match the golden, got max abs error {baseline}",
    );

    // Perturb one palette translation by 0.05 — the kind of wrong constant a
    // hand-edited shader would bake in — and hold the device result to the
    // *unperturbed* golden. Vertex 1 is bound rigidly to joint 1, so the whole
    // drift lands in its position.
    let mut cols = clean[1].to_cols_array();
    cols[12] += 0.05;
    let mut drifted = clean.clone();
    drifted[1] = Mat4::from_cols_array(&cols);

    let error = max_error(&kernel, &ctx, &drifted, &clean);
    assert!(
        error > 1e-4,
        "a 0.05 palette drift must fail the tolerance, got max abs error {error}",
    );
    eprintln!(
        "skinning negative control: baseline {baseline:.3e}, drifted palette {error:.3e} — drift detected",
    );

    // And the drift is caught by the same per-component predicate the main test
    // uses, not only by the aggregate.
    let input = SkinningInput {
        positions: &POSITIONS,
        normals: &NORMALS,
        joints: &JOINTS,
        weights: &WEIGHTS,
        palette: &drifted,
    };
    let gpu = kernel.eval(&ctx, &input);
    let (want_p, _) = scalar_lbs(POSITIONS[1], NORMALS[1], JOINTS[1], WEIGHTS[1], &clean);
    assert!(
        !within_tolerance(gpu[1].position[0], want_p[0]),
        "the component predicate must reject the drifted palette: got {}, want {}",
        gpu[1].position[0],
        want_p[0],
    );
}
