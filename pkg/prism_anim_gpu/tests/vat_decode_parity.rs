//! Real-device parity for the quantized `VAT` frame decode twin:
//! [`GpuVatDecode`] must reproduce
//! [`reference_vat_decode`](prism_anim_gpu::vat_decode::reference_vat_decode) —
//! `min + range * code / 65535` per channel, then the joint-palette compose — on
//! a batch of vertices whose codes reach both ends of the 16-bit range.
//!
//! # What the suite covers
//!
//! * A bare decode against an identity palette, which isolates the
//!   quantization arithmetic: the composed result must equal
//!   `VatChannel::decode` of each code, channel by channel.
//! * The full decode-and-compose against a three-joint palette with a quarter
//!   turn, a uniform scale and two translations, so a wrong column order or a
//!   dropped translation cannot pass.
//! * A joint index at or beyond the palette length, which the kernel clamps to
//!   the last joint; the golden mirrors that clamp, pinning the documented
//!   degradation rather than the out-of-bounds read it replaced.
//! * The exact endpoints: code `0` must decode to `min` and code `65535` to
//!   `min + range` with no rounding, because `code / 65535` is an `IEEE`
//!   division that reaches exactly `0` and exactly `1`. Values chosen here are
//!   binary-exact so the assertion can be an equality, not a tolerance.
//! * The packed layout: eight bytes per authored `u16x4` code tuple, sixteen per
//!   output `vec4`, sixty-four per palette row, all through `bytemuck` `Pod`
//!   casts rather than `size_of` alone.
//! * The empty batch, which must return without dispatching.
//! * A negative control: a device-side quantization range of `0.5` against a
//!   golden `0.55` must fail the tolerance, proving the check detects a drifted
//!   baking constant instead of passing everything.
//!
//! The tests skip (with a printed notice) when the host has no `wgpu` adapter, so
//! the suite stays green everywhere while still exercising the full
//! dispatch-and-readback on any real device. The kernel is portable core-WGSL,
//! so it needs no optional device feature.
//!
//! # Parity criterion
//!
//! Decode is one division, one multiply-add and one matrix-vector product per
//! channel, any of which a `GPU` may fuse while the scalar golden leaves them
//! separate, so every component is asserted within `abs_diff < 1e-4` or
//! `rel_diff < 1e-3`, the workspace's `GPU`-twin tolerance. All inputs are
//! explicit decimal literals and integer codes; no `sin`, `cos` or generated
//! frame data appears anywhere.
//!
//! Provenance: standard `u16` per-channel quantization decode plus `wgpu` compute
//! dispatch; no Unreal Engine source or derived code.

use core::mem::size_of;

use prism_anim_gpu::vat_decode::{reference_vat_decode, GpuVatDecode, VatChannel, VatFrame};
use prism_anim_gpu::{pack_u16x4, palette_columns, unpack_u16x4, GpuContext, VAT_CODE_MAX};
use prism_math::Mat4;

/// Per-channel quantization boxes: `x` spans `[-1.5, 1.5]`, `y` spans
/// `[0.25, 0.75]` and `z` counts *down* from `10.0` to `8.0`, so a sign error in
/// the range term cannot hide behind a positive-only batch.
const CHANNELS: [VatChannel; 3] = [
    VatChannel {
        min: -1.5,
        range: 3.0,
    },
    VatChannel {
        min: 0.25,
        range: 0.5,
    },
    VatChannel {
        min: 10.0,
        range: -2.0,
    },
];

/// Quantized codes per vertex; the fourth lane is unused padding.
const CODES: [[u16; 4]; 5] = [
    [0, 0, 0, 0],
    [65535, 65535, 65535, 0],
    [32768, 32767, 16384, 0],
    [1, 65534, 49152, 0],
    [16384, 32768, 65535, 0],
];

/// Joint index per vertex. The fourth vertex names joint `5` in a three-joint
/// palette, which the kernel clamps to joint `2`.
const JOINTS: [u32; 5] = [0, 1, 2, 5, 1];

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

/// A three-joint palette with explicit literals: a translation, a uniform scale
/// plus translation, and a quarter turn about `z` plus translation.
fn palette() -> Vec<Mat4> {
    vec![
        Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.5, 0.25, 0.0, 1.0,
        ]),
        Mat4::from_cols_array(&[
            1.5, 0.0, 0.0, 0.0, //
            0.0, 1.5, 0.0, 0.0, //
            0.0, 0.0, 1.5, 0.0, //
            -0.25, 0.75, 1.0, 1.0,
        ]),
        Mat4::from_cols_array(&[
            0.0, 1.0, 0.0, 0.0, //
            -1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            2.0, 0.0, -1.5, 1.0,
        ]),
    ]
}

/// Largest absolute component error for the whole batch, with the device reading
/// `device_channels` and the golden `golden_channels`.
fn max_error(
    kernel: &GpuVatDecode,
    ctx: &GpuContext,
    palette: &[Mat4],
    device_channels: [VatChannel; 3],
    golden_channels: [VatChannel; 3],
) -> f32 {
    let frame = VatFrame {
        codes: &CODES,
        channels: device_channels,
        joints: &JOINTS,
        palette,
    };
    let gpu = kernel.eval(ctx, &frame);
    assert_eq!(gpu.len(), CODES.len(), "one position per vertex");
    let mut max = 0.0f32;
    for (i, got) in gpu.iter().enumerate() {
        let want = reference_vat_decode(CODES[i], golden_channels, JOINTS[i], palette);
        for lane in 0..4 {
            max = max.max((got[lane] - want[lane]).abs());
        }
    }
    max
}

/// With an identity palette and every vertex bound to joint `0`, the composed
/// result must be the bare decode: one `min + range * code / 65535` per channel.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured adapter and error bound belong in the test log"
)]
fn vat_decode_identity_palette_matches_bare_decode() {
    let Some(ctx) = context_or_skip("vat_decode bare decode") else {
        return;
    };
    let kernel = GpuVatDecode::new(&ctx);
    let identity = vec![Mat4::IDENTITY];
    let joints = [0u32; 5];
    let frame = VatFrame {
        codes: &CODES,
        channels: CHANNELS,
        joints: &joints,
        palette: &identity,
    };
    let gpu = kernel.eval(&ctx, &frame);
    assert_eq!(gpu.len(), CODES.len(), "one position per vertex");

    let mut max_abs = 0.0f32;
    for (i, got) in gpu.iter().enumerate() {
        for (channel, box_) in CHANNELS.iter().enumerate() {
            let want = box_.decode(CODES[i][channel]);
            max_abs = max_abs.max((got[channel] - want).abs());
            assert_close(
                got[channel],
                want,
                &format!("vertex {i} channel {channel} bare decode"),
            );
        }
        assert_close(got[3], 1.0, &format!("vertex {i} w"));
        // The reference must reduce to the same bare decode, so the golden is not
        // hiding a compose it should not apply here.
        let want = reference_vat_decode(CODES[i], CHANNELS, 0, &identity);
        for channel in 0..3 {
            assert_close(
                want[channel],
                CHANNELS[channel].decode(CODES[i][channel]),
                &format!("vertex {i} channel {channel} reference decode"),
            );
        }
    }

    eprintln!(
        "vat_decode bare decode: {} vertices on {} — max abs error {max_abs:.3e}",
        gpu.len(),
        ctx.adapter_info(),
    );
}

/// The full decode-and-compose must match the scalar reference, including the
/// clamped joint index.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured adapter and error bound belong in the test log"
)]
fn vat_decode_matches_reference_with_palette() {
    let Some(ctx) = context_or_skip("vat_decode parity") else {
        return;
    };
    let kernel = GpuVatDecode::new(&ctx);
    let palette = palette();
    let frame = VatFrame {
        codes: &CODES,
        channels: CHANNELS,
        joints: &JOINTS,
        palette: &palette,
    };
    let gpu = kernel.eval(&ctx, &frame);
    assert_eq!(gpu.len(), CODES.len(), "one position per vertex");

    let mut max_abs = 0.0f32;
    for (i, got) in gpu.iter().enumerate() {
        let want = reference_vat_decode(CODES[i], CHANNELS, JOINTS[i], &palette);
        for lane in 0..4 {
            max_abs = max_abs.max((got[lane] - want[lane]).abs());
            assert_close(
                got[lane],
                want[lane],
                &format!("vertex {i} joint {} lane {lane}", JOINTS[i]),
            );
        }
    }
    // The out-of-range vertex must have composed with the *last* palette row,
    // which is a distinct assertion from "matches the golden": it pins which
    // joint the clamp picks.
    let clamped = reference_vat_decode(CODES[3], CHANNELS, 2, &palette);
    for lane in 0..4 {
        assert_close(
            gpu[3][lane],
            clamped[lane],
            &format!("vertex 3 clamps joint 5 to 2, lane {lane}"),
        );
    }

    eprintln!(
        "vat_decode parity: {} vertices / {} joints on {} — max abs error {max_abs:.3e}",
        gpu.len(),
        palette.len(),
        ctx.adapter_info(),
    );
}

/// Code `0` must decode to `min` and code `65535` to `min + range` exactly.
///
/// `code / 65535` is a correctly rounded `IEEE` division, so `0 / 65535` is `0`
/// and `65535 / 65535` is `1`; every value below then goes through multiply-by-
/// zero, multiply-by-one and additions of exact zeros, all of which are exact
/// regardless of how the device orders or fuses them.
#[test]
fn vat_decode_endpoints_are_exact() {
    let Some(ctx) = context_or_skip("vat_decode endpoints") else {
        return;
    };
    let kernel = GpuVatDecode::new(&ctx);
    let identity = vec![Mat4::IDENTITY];
    let codes = [[0u16, 0, 0, 0], [65535, 65535, 65535, 0]];
    let joints = [0u32, 0];
    let frame = VatFrame {
        codes: &codes,
        channels: CHANNELS,
        joints: &joints,
        palette: &identity,
    };
    let gpu = kernel.eval(&ctx, &frame);
    assert_eq!(gpu.len(), 2, "two vertices");

    assert_eq!(gpu[0][0], -1.5, "code 0 is min of x");
    assert_eq!(gpu[0][1], 0.25, "code 0 is min of y");
    assert_eq!(gpu[0][2], 10.0, "code 0 is min of z");
    assert_eq!(gpu[1][0], 1.5, "code 65535 is min + range of x");
    assert_eq!(gpu[1][1], 0.75, "code 65535 is min + range of y");
    assert_eq!(gpu[1][2], 8.0, "code 65535 is min + range of z");

    // And the same endpoints through the golden's own decode.
    assert_eq!(CHANNELS[0].decode(0), -1.5, "golden code 0");
    assert_eq!(CHANNELS[0].decode(u16::MAX), 1.5, "golden code 65535");
    assert_eq!(VAT_CODE_MAX, 65535.0, "the 16-bit full scale");
}

/// The packed layout must be eight bytes per authored code tuple, sixteen per
/// output `vec4` and sixty-four per palette row.
#[test]
fn vat_frame_layout_is_packed() {
    assert_eq!(size_of::<[u16; 4]>(), 8, "u16x4 is eight bytes");
    let authored = bytemuck::cast_slice::<[u16; 4], u8>(&CODES);
    assert_eq!(authored.len(), CODES.len() * 8, "8 bytes per code tuple");

    // Packing to u32 words preserves the byte count and the lane order.
    let words = pack_u16x4(&CODES);
    assert_eq!(
        words.len() * size_of::<u32>(),
        authored.len(),
        "packing preserves the byte count",
    );
    for (i, tuple) in CODES.iter().enumerate() {
        assert_eq!(
            unpack_u16x4(&words, i),
            Some(*tuple),
            "lane order, tuple {i}"
        );
    }
    assert_eq!(unpack_u16x4(&words, CODES.len()), None, "past the end");

    // One output position and one palette row.
    assert_eq!(size_of::<[f32; 4]>(), 16, "one decoded position");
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
    let Some(ctx) = context_or_skip("vat_decode empty batch") else {
        return;
    };
    let kernel = GpuVatDecode::new(&ctx);
    let palette = palette();
    let frame = VatFrame {
        codes: &[],
        channels: CHANNELS,
        joints: &[],
        palette: &palette,
    };
    assert!(
        kernel.eval(&ctx, &frame).is_empty(),
        "an empty frame yields no vertices"
    );
}

/// Negative control: a device-side quantization range that drifted from `0.5` to
/// `0.55` must fail the comparison against the authored range.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the measured baseline and drift magnitudes belong in the test log"
)]
fn negative_control_wrong_range_fails_parity() {
    let Some(ctx) = context_or_skip("vat_decode negative control") else {
        return;
    };
    let kernel = GpuVatDecode::new(&ctx);
    let palette = palette();

    // Baseline: the authored boxes on both sides must agree.
    let baseline = max_error(&kernel, &ctx, &palette, CHANNELS, CHANNELS);
    assert!(
        baseline < 1e-4,
        "baseline VAT decode must match the reference, got max abs error {baseline}",
    );

    // The device decodes `y` with a range of 0.55 while the golden keeps 0.5:
    // the kind of drifted baking constant a re-baked action set would silently
    // introduce.
    let drifted = [
        CHANNELS[0],
        VatChannel {
            min: 0.25,
            range: 0.55,
        },
        CHANNELS[2],
    ];
    let error = max_error(&kernel, &ctx, &palette, drifted, CHANNELS);
    assert!(
        error > 1e-4,
        "a 0.05 range drift must fail the tolerance, got max abs error {error}",
    );
    eprintln!(
        "vat_decode negative control: baseline {baseline:.3e}, drifted range {error:.3e} — drift detected",
    );

    // The component predicate the main test uses must reject it too.
    let frame = VatFrame {
        codes: &CODES,
        channels: drifted,
        joints: &JOINTS,
        palette: &palette,
    };
    let gpu = kernel.eval(&ctx, &frame);
    let want = reference_vat_decode(CODES[1], CHANNELS, JOINTS[1], &palette);
    assert!(
        !within_tolerance(gpu[1][1], want[1]),
        "the component predicate must reject the drifted range: got {}, want {}",
        gpu[1][1],
        want[1],
    );
}
