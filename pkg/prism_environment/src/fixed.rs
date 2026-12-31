//! Integer helpers shared by the truth, the frame codec and point resolution.
//!
//! There is no float anywhere in this crate: the "no float" CI gate greps for
//! `f32`/`f64` and must stay empty. Every conversion saturates instead of
//! wrapping, because a wrap in the truth turns into a replayed divergence that
//! is very hard to localise later.

/// A 16-bit unsigned fraction in Q0.16 (`0..=65535` maps to `0.0..=1.0`).
pub type Q16 = u16;

/// `1.0` in Q8.8, used as the neutral weight for [`lerp_u16`].
pub const Q8_ONE: u16 = 256;

/// Saturating `i32` to `u16`.
#[must_use]
pub const fn sat_u16(v: i32) -> u16 {
    if v <= 0 {
        0
    } else if v > u16::MAX as i32 {
        u16::MAX
    } else {
        v as u16
    }
}

/// Saturating `i32` to `i16`.
#[must_use]
pub const fn sat_i16(v: i32) -> i16 {
    if v < i16::MIN as i32 {
        i16::MIN
    } else if v > i16::MAX as i32 {
        i16::MAX
    } else {
        v as i16
    }
}

/// Saturating `i64` to `u32`.
#[must_use]
pub const fn sat_u32(v: i64) -> u32 {
    if v <= 0 {
        0
    } else if v > u32::MAX as i64 {
        u32::MAX
    } else {
        v as u32
    }
}

/// Linear blend from `a` to `b` with weight `w_q8` in `0..=256`.
///
/// At `w_q8 == 0` the result is exactly `a` and at `w_q8 == 256` exactly `b`,
/// which is what region blending and transition easing rely on.
#[must_use]
pub const fn lerp_u16(a: u16, b: u16, w_q8: u16) -> u16 {
    let a = a as i32;
    let b = b as i32;
    let w = if w_q8 > Q8_ONE {
        Q8_ONE as i32
    } else {
        w_q8 as i32
    };
    sat_u16(a + (((b - a) * w) >> 8))
}

/// Multiply two Q8.8 values, rounding down.
#[must_use]
pub const fn mul_q8(a: u16, b: u16) -> u16 {
    sat_u16(((a as u32 * b as u32) >> 8) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lerp_endpoints_are_exact() {
        assert_eq!(lerp_u16(100, 900, 0), 100);
        assert_eq!(lerp_u16(100, 900, 256), 900);
        assert_eq!(lerp_u16(100, 900, 128), 500);
    }

    #[test]
    fn weights_above_one_clamp() {
        assert_eq!(lerp_u16(10, 20, 65_535), 20);
        assert_eq!(mul_q8(256, 65_535), 65_535);
    }

    #[test]
    fn conversions_saturate() {
        assert_eq!(sat_u16(-5), 0);
        assert_eq!(sat_u16(i32::MAX), u16::MAX);
        assert_eq!(sat_i16(i32::MIN), i16::MIN);
        assert_eq!(sat_u32(i64::MAX), u32::MAX);
    }
}
