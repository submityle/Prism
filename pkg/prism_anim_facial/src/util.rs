//! Small numeric helpers shared by the facial drivers.
//!
//! Everything here is `pub(crate)`: the public surface of the crate is made of
//! rigs, solvers and value types, not scalar helpers. Keeping the helpers in
//! one place guarantees that the blink, gaze, lip-sync and corrective code all
//! use the same smoothstep definition, so a documented continuity bound in one
//! module also holds in the others.

/// Smoothstep of an already-normalised `x` in `[0, 1]`.
///
/// `x` is clamped first, so callers may pass an unnormalised ratio. The curve
/// has zero first derivative at both ends, which is what keeps channel attacks
/// and releases free of visible velocity steps.
pub(crate) fn smoothstep(x: f32) -> f32 {
    let t = clamp_unit(x);
    t * t * (3.0 - 2.0 * t)
}

/// Smoothstep ramp from `edge0` to `edge1`.
///
/// Returns `0` at or below `edge0` and `1` at or above `edge1`. A degenerate
/// range (`edge1 <= edge0`) becomes a hard step so authoring mistakes degrade
/// to a threshold instead of dividing by zero.
pub(crate) fn smoothstep_edge(edge0: f32, edge1: f32, x: f32) -> f32 {
    let width = edge1 - edge0;
    if !width.is_finite() || width <= 0.0 {
        return if x >= edge0 { 1.0 } else { 0.0 };
    }
    smoothstep((x - edge0) / width)
}

/// Clamps to `[0, 1]`, mapping `NaN` to `0`.
///
/// Written as a comparison chain rather than `f32::clamp` because `clamp`
/// panics on `NaN` bounds in debug builds and propagates `NaN` values, and
/// the facial path must never panic on artist or audio input.
pub(crate) fn clamp_unit(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        x
    }
}

/// `SplitMix64` finaliser: a strong, platform-independent integer mixer.
///
/// Used to derive deterministic pseudo-random schedules (blinks, saccades)
/// from a caller-supplied seed and tick. No `RNG` state and no floating point,
/// so the same seed always yields the same sequence on every target.
pub(crate) fn mix64(state: u64) -> u64 {
    let mut z = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Combines two integers into one mixed value.
pub(crate) fn hash2(a: u64, b: u64) -> u64 {
    mix64(mix64(a) ^ b.rotate_left(32))
}

/// Maps a hash to `[0, 1)` with 24 bits of resolution.
pub(crate) fn unit_from_hash(hash: u64) -> f32 {
    let mantissa = (hash >> 40) as u32;
    (mantissa as f32) * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothstep_is_monotone_and_bounded() {
        assert_eq!(smoothstep(-1.0), 0.0);
        assert_eq!(smoothstep(0.0), 0.0);
        assert_eq!(smoothstep(1.0), 1.0);
        assert_eq!(smoothstep(2.0), 1.0);
        assert!((smoothstep(0.5) - 0.5).abs() < 1.0e-6);
        let mut previous = 0.0;
        for step in 0..=100 {
            let value = smoothstep(step as f32 / 100.0);
            assert!(value >= previous);
            previous = value;
        }
        assert_eq!(smoothstep(f32::NAN), 0.0);
    }

    #[test]
    fn smoothstep_edge_handles_degenerate_ranges() {
        assert_eq!(smoothstep_edge(0.2, 0.2, 0.1), 0.0);
        assert_eq!(smoothstep_edge(0.2, 0.2, 0.2), 1.0);
        assert_eq!(smoothstep_edge(0.0, 1.0, 0.5), 0.5);
    }

    #[test]
    fn hash_is_deterministic_and_well_distributed() {
        assert_eq!(hash2(7, 11), hash2(7, 11));
        assert_ne!(hash2(7, 11), hash2(7, 12));
        assert_ne!(hash2(7, 11), hash2(8, 11));
        let mut bucket = [0u32; 8];
        for index in 0..4096u64 {
            let value = unit_from_hash(hash2(42, index));
            assert!((0.0..1.0).contains(&value));
            bucket[(value * 8.0) as usize] += 1;
        }
        for count in bucket {
            assert!(count > 400, "uneven bucket: {bucket:?}");
        }
    }
}
