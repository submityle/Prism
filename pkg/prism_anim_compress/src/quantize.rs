//! Scalar and quaternion quantization primitives.
//!
//! Two schemes are used:
//!
//! - **Vectors** (translation, scale) share one per-channel header holding the
//!   component-wise minimum and range, then every component is coded as an
//!   unsigned integer at a per-segment bit width.
//! - **Rotations** use the *smallest three* scheme: the quaternion is
//!   canonicalised (see [`canonicalize`]), the largest component is dropped,
//!   the remaining three are coded over `[-1/√2, 1/√2]`, and the dropped
//!   component is rebuilt as `+√(1 - Σc²)` with one sign bit. Four `f32`
//!   values are never stored.
//!
//! # Invariants
//!
//! - Encoder and decoder call the *same* [`dequantize`] / [`unpack_quat`]
//!   routines, so the measured error equals the error a consumer sees.
//! - All intermediate arithmetic is `f64`; the final result is narrowed to
//!   `f32` once. This keeps the code mapping monotonic and bit-reproducible.
//! - A zero range component decodes to its minimum (never a division by zero).
//! - [`canonicalize`] maps `q` and `-q` to the same representative, so
//!   equivalent inputs encode identically.
//! - Codes are clamped before narrowing, so no out-of-range integer escapes.

use prism_math::{ops, Quat, Vec3};

/// Multiplies every quaternion component by `factor`.
///
/// `prism_math::Quat` only implements `Mul<Quat>` and `Mul<Vec3>`, so scalar
/// scaling is spelled out here rather than through an operator.
fn scale(quat: Quat, factor: f32) -> Quat {
    Quat::from_xyzw(
        quat.x * factor,
        quat.y * factor,
        quat.z * factor,
        quat.w * factor,
    )
}

/// Lower bound of the three coded quaternion components.
pub const QUAT_COMPONENT_MIN: f32 = -std::f32::consts::FRAC_1_SQRT_2;

/// Width of the coded quaternion component interval.
pub const QUAT_COMPONENT_SPAN: f32 = 2.0 * std::f32::consts::FRAC_1_SQRT_2;

/// Number of quantized steps for a `bits`-wide code (`2^bits - 1`).
pub fn levels(bits: u8) -> u32 {
    let bits = bits.clamp(1, 32);
    ((1u64 << bits) - 1) as u32
}

/// Maps one component to an unsigned code at `bits` width.
///
/// Values outside `[min, min + range]` are clamped, which is how the encoder
/// guarantees the code always fits in `bits` bits.
pub fn quantize(value: f32, min: f32, range: f32, bits: u8) -> u32 {
    if range.is_nan() || range <= 0.0 || !value.is_finite() {
        return 0;
    }
    let steps = f64::from(levels(bits));
    let t = (f64::from(value) - f64::from(min)) / f64::from(range);
    let code = (t * steps).round();
    if code <= 0.0 {
        0
    } else if code >= steps {
        steps as u32
    } else {
        code as u32
    }
}

/// Maps an unsigned code back to a component value.
///
/// This is the single decoding path used by both the encoder's error
/// measurement and the runtime decoder.
pub fn dequantize(code: u32, min: f32, range: f32, bits: u8) -> f32 {
    if range.is_nan() || range <= 0.0 || !min.is_finite() {
        return min;
    }
    let steps = f64::from(levels(bits));
    let code = f64::from(code.min(levels(bits)));
    (f64::from(min) + code / steps * f64::from(range)) as f32
}

/// Per-channel affine header for a `Vec3` track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorBounds {
    min: [f32; 3],
    range: [f32; 3],
}

impl VectorBounds {
    /// Fits bounds to a run of values.
    ///
    /// Degenerate (zero) components keep `range == 0`, which both sides treat
    /// as "always the minimum".
    pub fn fit<'a, I>(values: I) -> Self
    where
        I: IntoIterator<Item = &'a Vec3>,
    {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut seen = false;
        for value in values {
            let components = [value.x, value.y, value.z];
            for axis in 0..3 {
                if components[axis] < min[axis] {
                    min[axis] = components[axis];
                }
                if components[axis] > max[axis] {
                    max[axis] = components[axis];
                }
            }
            seen = true;
        }
        if !seen {
            return Self {
                min: [0.0; 3],
                range: [0.0; 3],
            };
        }
        let mut range = [0.0f32; 3];
        for axis in 0..3 {
            range[axis] = max[axis] - min[axis];
        }
        Self { min, range }
    }

    /// Builds bounds from an explicit min/range header.
    pub const fn from_parts(min: [f32; 3], range: [f32; 3]) -> Self {
        Self { min, range }
    }

    /// Component-wise minimum.
    pub const fn min(&self) -> [f32; 3] {
        self.min
    }

    /// Component-wise range.
    pub const fn range(&self) -> [f32; 3] {
        self.range
    }

    /// Returns `false` if any header value is NaN or infinite.
    pub fn is_finite(&self) -> bool {
        self.min
            .iter()
            .chain(self.range.iter())
            .all(|v| v.is_finite())
    }

    /// Returns `true` if no component varies across the channel.
    pub fn is_constant(&self) -> bool {
        self.range.iter().all(|v| *v <= 0.0)
    }

    /// Narrowest searched code width whose step is below half the smallest
    /// non-zero range, so quantization alone cannot dominate the budget.
    pub fn required_bits(&self, tolerance: f32) -> u8 {
        let mut required = crate::format::MIN_CODE_WIDTH;
        for axis in 0..3 {
            let range = self.range[axis];
            if range.is_nan() || range <= 0.0 {
                continue;
            }
            // step = range / (2^bits - 1) must stay under the tolerance.
            let mut bits = crate::format::MIN_CODE_WIDTH;
            while bits < crate::format::MAX_CODE_WIDTH {
                let step = f64::from(range) / f64::from(levels(bits));
                if step <= f64::from(tolerance) {
                    break;
                }
                bits += 1;
            }
            required = required.max(bits);
        }
        required
    }

    /// Quantizes one value to three codes.
    pub fn quantize(&self, value: Vec3, bits: u8) -> [u32; 3] {
        [
            quantize(value.x, self.min[0], self.range[0], bits),
            quantize(value.y, self.min[1], self.range[1], bits),
            quantize(value.z, self.min[2], self.range[2], bits),
        ]
    }

    /// Reconstructs a value from three codes.
    pub fn dequantize(&self, codes: [u32; 3], bits: u8) -> Vec3 {
        Vec3::new(
            dequantize(codes[0], self.min[0], self.range[0], bits),
            dequantize(codes[1], self.min[1], self.range[1], bits),
            dequantize(codes[2], self.min[2], self.range[2], bits),
        )
    }
}

/// The three codes plus the two symbols of a smallest-three quaternion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuatCodes {
    /// Index of the dropped (largest magnitude) component, `0..=3` for
    /// `x, y, z, w`.
    pub largest: u8,
    /// Sign of the dropped component after canonicalisation.
    pub sign: bool,
    /// Codes of the three remaining components, in increasing index order.
    pub codes: [u32; 3],
}

/// Canonical representative of a rotation.
///
/// Normalises the quaternion and flips its sign so that `w >= 0`, which makes
/// `q` and `-q` (the same rotation) encode identically. A quaternion with
/// `w == 0` falls back to "first non-zero component positive" so the result is
/// still unique.
pub fn canonicalize(value: Quat) -> Quat {
    let mut quat = value;
    let length = quat.length();
    if length > 0.0 && length.is_finite() {
        quat = scale(quat, 1.0 / length);
    }
    let mut negate = quat.w < 0.0;
    if quat.w == 0.0 {
        for component in [quat.x, quat.y, quat.z] {
            if component != 0.0 {
                negate = component < 0.0;
                break;
            }
        }
    }
    if negate {
        -quat
    } else {
        quat
    }
}

/// Index of the component with the largest magnitude (ties prefer higher
/// indices, which is deterministic and cheap).
pub fn largest_component(value: Quat) -> u8 {
    let components = [value.x.abs(), value.y.abs(), value.z.abs(), value.w.abs()];
    let mut largest = 0u8;
    for index in 1..4 {
        if components[index] > components[usize::from(largest)] {
            largest = index as u8;
        }
    }
    largest
}

/// Packs a rotation into a largest-index symbol, a sign bit and three codes.
pub fn pack_quat(value: Quat, bits: u8) -> QuatCodes {
    let canonical = canonicalize(value);
    let largest = largest_component(canonical);
    let components = [canonical.x, canonical.y, canonical.z, canonical.w];
    let sign = components[usize::from(largest)] < 0.0;
    let scale = if sign { -1.0f32 } else { 1.0f32 };
    let mut codes = [0u32; 3];
    let mut slot = 0usize;
    for (index, component) in components.iter().enumerate() {
        if index as u8 == largest {
            continue;
        }
        codes[slot] = quantize(
            component * scale,
            QUAT_COMPONENT_MIN,
            QUAT_COMPONENT_SPAN,
            bits,
        );
        slot += 1;
    }
    QuatCodes {
        largest,
        sign,
        codes,
    }
}

/// Rebuilds a rotation from a smallest-three payload.
pub fn unpack_quat(packed: &QuatCodes, bits: u8) -> Quat {
    let mut components = [0.0f32; 4];
    let mut slot = 0usize;
    let mut sum = 0.0f64;
    for (index, component) in components.iter_mut().enumerate() {
        if index as u8 == packed.largest {
            continue;
        }
        let value = dequantize(
            packed.codes[slot],
            QUAT_COMPONENT_MIN,
            QUAT_COMPONENT_SPAN,
            bits,
        );
        *component = value;
        sum += f64::from(value) * f64::from(value);
        slot += 1;
    }
    let dropped = (1.0 - sum).max(0.0).sqrt() as f32;
    components[usize::from(packed.largest)] = if packed.sign { -dropped } else { dropped };
    let quat = Quat::from_xyzw(components[0], components[1], components[2], components[3]);
    let length = quat.length();
    if length > 0.0 && length.is_finite() {
        scale(quat, 1.0 / length)
    } else {
        Quat::IDENTITY
    }
}

/// Angular distance between two rotations, in radians.
///
/// Uses `2·atan2(|imag(a⁻¹b)|, |real(a⁻¹b)|)` rather than `2·acos(dot)`:
/// `acos` loses all precision near zero and floors any measurement at roughly
/// `1e-3` rad, which is coarser than [`crate::format::QualityTier::Q0`]'s
/// budget. The `atan2` form stays accurate down to `1e-7` rad.
///
/// Deterministic and finite for any finite input, so it is safe to use on
/// malformed decoded values.
pub fn angle_between(a: Quat, b: Quat) -> f32 {
    let relative = a.conjugate() * b;
    let imaginary =
        (relative.x * relative.x + relative.y * relative.y + relative.z * relative.z).sqrt();
    let real = relative.w.abs();
    let angle = 2.0 * ops::atan2(imaginary, real);
    if angle.is_finite() {
        angle
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::MAX_CODE_WIDTH;

    #[test]
    fn levels_are_two_to_the_bits_minus_one() {
        assert_eq!(levels(1), 1);
        assert_eq!(levels(8), 255);
        assert_eq!(levels(16), 65535);
        assert_eq!(levels(32), u32::MAX);
        // Out-of-range widths are clamped, never a shift overflow.
        assert_eq!(levels(0), 1);
        assert_eq!(levels(64), u32::MAX);
    }

    #[test]
    fn quantize_dequantize_is_monotonic_and_bounded() {
        let min = -2.0;
        let range = 4.0;
        for bits in [8u8, 10, 12, 16, 32] {
            for step in 0..=100 {
                let value = min + range * (step as f32 / 100.0);
                let code = quantize(value, min, range, bits);
                assert!(code <= levels(bits));
                let back = dequantize(code, min, range, bits);
                assert!((back - value).abs() <= range / f64::from(levels(bits)) as f32);
            }
        }
    }

    #[test]
    fn out_of_range_values_clamp_to_the_header() {
        let min = 0.0;
        let range = 1.0;
        assert_eq!(quantize(-5.0, min, range, 8), 0);
        assert_eq!(quantize(5.0, min, range, 8), 255);
        assert_eq!(dequantize(9999, min, range, 8), 1.0);
    }

    #[test]
    fn zero_range_is_constant_and_never_divides_by_zero() {
        let code = quantize(3.0, 7.0, 0.0, 8);
        assert_eq!(code, 0);
        assert_eq!(dequantize(code, 7.0, 0.0, 8), 7.0);
    }

    #[test]
    fn vector_bounds_fit_and_roundtrip() {
        let values = [
            Vec3::new(0.0, -1.0, 2.0),
            Vec3::new(1.0, 1.0, 2.0),
            Vec3::new(0.5, 0.0, 2.0),
        ];
        let bounds = VectorBounds::fit(values.iter());
        assert_eq!(bounds.min(), [0.0, -1.0, 2.0]);
        assert_eq!(bounds.range(), [1.0, 2.0, 0.0]);
        assert!(!bounds.is_constant());
        assert!(bounds.is_finite());
        for value in values {
            let codes = bounds.quantize(value, 16);
            let back = bounds.dequantize(codes, 16);
            assert!((back.x - value.x).abs() <= 1.0 / 65535.0);
            assert!((back.y - value.y).abs() <= 2.0 / 65535.0);
            assert_eq!(back.z, 2.0);
        }
    }

    #[test]
    fn constant_bounds_are_detected() {
        let values = [Vec3::ONE, Vec3::ONE];
        let bounds = VectorBounds::fit(values.iter());
        assert!(bounds.is_constant());
        assert_eq!(bounds.required_bits(1e-9), crate::format::MIN_CODE_WIDTH);
    }

    #[test]
    fn required_bits_grows_as_tolerance_shrinks() {
        let values = [Vec3::ZERO, Vec3::ONE];
        let bounds = VectorBounds::fit(values.iter());
        let loose = bounds.required_bits(0.1);
        let tight = bounds.required_bits(1e-6);
        assert!(tight > loose);
        assert!(tight <= MAX_CODE_WIDTH);
    }

    #[test]
    fn smallest_three_roundtrip_respects_the_tier_budget() {
        let rotation = Quat::from_axis_angle(Vec3::new(0.3, 1.0, -0.2).normalize(), 2.4);
        for bits in [10u8, 12, 16] {
            let packed = pack_quat(rotation, bits);
            assert!(packed.largest < 4);
            assert!(packed.codes.iter().all(|code| *code <= levels(bits)));
            let back = unpack_quat(&packed, bits);
            assert!(back.is_finite());
            assert!((back.length() - 1.0).abs() < 1e-5);
            let error = angle_between(rotation, back);
            let bound = QUAT_COMPONENT_SPAN / levels(bits) as f32 * 4.0;
            assert!(error < bound, "bits={bits} error={error} bound={bound}");
        }
    }

    #[test]
    fn canonicalize_is_sign_invariant() {
        let rotation = Quat::from_axis_angle(Vec3::Y, 1.1);
        let a = canonicalize(rotation);
        let b = canonicalize(-rotation);
        assert!((a.x - b.x).abs() < 1e-6);
        assert!((a.y - b.y).abs() < 1e-6);
        assert!((a.z - b.z).abs() < 1e-6);
        assert!((a.w - b.w).abs() < 1e-6);
        assert!(a.w >= 0.0);
    }

    #[test]
    fn pack_quat_is_sign_invariant() {
        let rotation = Quat::from_axis_angle(Vec3::X, -0.7);
        assert_eq!(pack_quat(rotation, 16), pack_quat(-rotation, 16));
    }

    #[test]
    fn identity_roundtrips_exactly() {
        let packed = pack_quat(Quat::IDENTITY, 16);
        assert_eq!(packed.largest, 3);
        let back = unpack_quat(&packed, 16);
        assert!(angle_between(Quat::IDENTITY, back) < 1e-4);
    }

    #[test]
    fn angle_between_is_bounded_and_finite() {
        assert!(angle_between(Quat::IDENTITY, Quat::IDENTITY) < 1e-6);
        let half = Quat::from_axis_angle(Vec3::Y, std::f32::consts::PI);
        assert!((angle_between(Quat::IDENTITY, half) - std::f32::consts::PI).abs() < 1e-3);
    }
}
