//! Golden twin for `scatter_wind_placement.wgsl`.
//!
//! This is the CPU mirror of the GPU pose application. Per `docs/CODE_RULES.md`
//! §8.1/§8.2 it exists only for parity checks, headless determinism tests and
//! quantisation-error measurement; the GPU kernel stays the production path and
//! nothing in `src/` depends on this file outside `cfg(test)`.
//!
//! The twin repeats the shader step by step, in `f32`, with the same constant
//! values, so a divergence means either the shader or the packer changed
//! semantics. It is *not* bit-exact: the CPU `sin`/`cos` come from libm while
//! Metal uses its own implementation a few ULP away, so parity is asserted with
//! an absolute tolerance (see `text/integration/scatter_wind_placement_gpu.rs`).

// Each test target uses a different subset of the twin.
#![allow(dead_code)]

/// `Q1.15` scale of the stored lean axis; identical to the WGSL constant.
pub const AXIS_Q15_SCALE: f32 = 1.0 / 32767.0;

/// Milli-degrees to radians; identical to the WGSL constant.
pub const MILLI_DEGREE_TO_RADIAN: f32 = 1.745_329_2e-5;

/// Radians to milli-degrees, for direction-error reporting.
pub const RADIAN_TO_MILLI_DEGREE: f64 = 57_295.779_513_082_32;

/// Decodes the lean axis of one side-band entry exactly as the shader does.
pub fn lean_axis(pose: [u32; 4]) -> [f32; 2] {
    [
        (pose[0] as i32) as f32 * AXIS_Q15_SCALE,
        (pose[1] as i32) as f32 * AXIS_Q15_SCALE,
    ]
}

// The twin mirrors the shader, which uses WGSL `sin`/`cos`; the workspace
// `disallowed_methods` rule points at `bevy_math::ops`, but this crate has no
// such dependency and the twin is test-only and tolerance-compared, not a
// determinism primitive.
#[allow(clippy::disallowed_methods)]
/// Applies one side-band entry to a base normal.
///
/// Returns the normal the kernel writes to record words `18..21` and the lean
/// magnitude it writes to word `28` (`0` when the kernel applies no lean).
pub fn tilted_normal(pose: [u32; 4], normal: [f32; 3]) -> ([f32; 3], u32) {
    let request = pose[2];
    if request == 0 {
        return (normal, 0);
    }
    let normal_sq = dot3(normal, normal);
    if normal_sq <= 0.0 {
        return (normal, 0);
    }
    let inverse_length = 1.0 / normal_sq.sqrt();
    let unit = [
        normal[0] * inverse_length,
        normal[1] * inverse_length,
        normal[2] * inverse_length,
    ];
    let axis = [lean_axis(pose)[0], 0.0f32, lean_axis(pose)[1]];
    let along = dot3(unit, axis);
    let perpendicular = [
        axis[0] - unit[0] * along,
        axis[1] - unit[1] * along,
        axis[2] - unit[2] * along,
    ];
    let perpendicular_sq = dot3(perpendicular, perpendicular);
    if perpendicular_sq <= 0.0 {
        return (normal, 0);
    }
    let inverse_perpendicular = 1.0 / perpendicular_sq.sqrt();
    let angle = request as f32 * MILLI_DEGREE_TO_RADIAN;
    let sine = angle.sin();
    let cosine = angle.cos();
    let tilted = [
        unit[0] * cosine + perpendicular[0] * inverse_perpendicular * sine,
        unit[1] * cosine + perpendicular[1] * inverse_perpendicular * sine,
        unit[2] * cosine + perpendicular[2] * inverse_perpendicular * sine,
    ];
    (tilted, request)
}

/// Angle between the exact lean direction and the quantised `Q1.15` axis, in
/// milli-degrees, measured in `f64` so the measurement is far below one ULP of
/// the quantities it judges.
pub fn axis_error_milli_deg(exact: [i64; 2], quantised: [i32; 2]) -> f64 {
    let exact_norm = ((exact[0] * exact[0] + exact[1] * exact[1]) as f64).sqrt();
    let quantised_norm =
        ((i64::from(quantised[0]).pow(2) + i64::from(quantised[1]).pow(2)) as f64).sqrt();
    if exact_norm == 0.0 || quantised_norm == 0.0 {
        return 0.0;
    }
    let ex = exact[0] as f64 / exact_norm;
    let ez = exact[1] as f64 / exact_norm;
    let qx = f64::from(quantised[0]) / quantised_norm;
    let qz = f64::from(quantised[1]) / quantised_norm;
    let cross = ex * qz - ez * qx;
    let dot = ex * qx + ez * qz;
    cross.atan2(dot).abs() * RADIAN_TO_MILLI_DEGREE
}

/// Dot product of two three-component vectors.
fn dot3(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}
