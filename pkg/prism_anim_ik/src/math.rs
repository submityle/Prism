//! NaN-free rotation primitives shared by every solver.
//!
//! [`prism_math::Vec3::normalize`] follows the legacy broadcast convention and
//! returns `NaN` for a zero-length vector, which is unacceptable on a path that
//! feeds a skinning palette: one `NaN` quaternion poisons every descendant bone
//! for the whole frame. This module therefore owns the only normalization entry
//! points the solvers are allowed to use.
//!
//! # Invariants
//!
//! - For finite input, no public function here returns a non-finite value.
//! - Degenerate input resolves to a documented, deterministic fallback:
//!   a zero vector normalizes to [`None`], `rotation_between` of a zero-length
//!   side is the identity, and the antiparallel case rotates by `pi` about
//!   [`any_perpendicular`], which depends only on the input direction.
//! - Results are bit-deterministic: the arithmetic is plain scalar code in a
//!   fixed order, with no reductions whose association order the compiler may
//!   choose, and every transcendental call routed through [`prism_math::ops`]
//!   (libm-backed) instead of `f32`'s platform intrinsics.

use prism_math::{Quat, Vec3, ops};

/// Largest cosine still treated as "parallel" (about `0.08` degrees).
pub const PARALLEL_EPS: f32 = 1.0e-6;

/// Smallest length accepted as a usable direction (metres).
pub const MIN_LENGTH: f32 = 1.0e-20;

/// Normalises `v`, or returns [`None`] when it is zero-length or non-finite.
///
/// Uses max-component pre-scaling so that very large and very small magnitudes
/// neither overflow nor underflow before the square root.
pub fn safe_normalize(v: Vec3) -> Option<Vec3> {
    let scale = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let scaled = v / scale;
    let length = scaled.length();
    if !length.is_finite() || length <= MIN_LENGTH {
        return None;
    }
    Some(scaled / length)
}

/// Normalises `v`, or returns `fallback` (itself normalized) when `v` is
/// degenerate.
pub fn normalize_or(v: Vec3, fallback: Vec3) -> Vec3 {
    match safe_normalize(v) {
        Some(unit) => unit,
        None => safe_normalize(fallback).unwrap_or(Vec3::Y),
    }
}

/// Any unit vector perpendicular to `v`, chosen deterministically.
///
/// The choice follows the smallest-magnitude axis, so the result is continuous
/// in `v` except exactly at the axis ties.
pub fn any_perpendicular(v: Vec3) -> Vec3 {
    match safe_normalize(v) {
        Some(unit) => unit.any_orthonormal(),
        None => Vec3::X,
    }
}

/// The shortest-arc rotation taking direction `from` onto direction `to`.
///
/// - Zero-length or non-finite input yields [`Quat::IDENTITY`].
/// - Parallel input yields [`Quat::IDENTITY`] (bit-exact).
/// - Antiparallel input yields a `pi` rotation about [`any_perpendicular`] of
///   `from`; a half turn has no unique axis, so this picks one deterministically
///   instead of returning `NaN`.
pub fn rotation_between(from: Vec3, to: Vec3) -> Quat {
    let Some(from) = safe_normalize(from) else {
        return Quat::IDENTITY;
    };
    let Some(to) = safe_normalize(to) else {
        return Quat::IDENTITY;
    };
    let cosine = from.dot(to).clamp(-1.0, 1.0);
    if cosine >= 1.0 - PARALLEL_EPS {
        return Quat::IDENTITY;
    }
    if cosine <= -1.0 + PARALLEL_EPS {
        return Quat::from_axis_angle(any_perpendicular(from), core::f32::consts::PI);
    }
    match safe_normalize(from.cross(to)) {
        Some(axis) => Quat::from_axis_angle(axis, ops::acos(cosine)),
        None => Quat::IDENTITY,
    }
}

/// Angle between two directions, in `[0, pi]`; zero when either is degenerate.
pub fn angle_between(a: Vec3, b: Vec3) -> f32 {
    let (Some(a), Some(b)) = (safe_normalize(a), safe_normalize(b)) else {
        return 0.0;
    };
    ops::acos(a.dot(b).clamp(-1.0, 1.0))
}

/// Signed angle from `from` to `to` measured about `axis`, in `(-pi, pi]`.
///
/// Zero when any argument is degenerate: a signed angle is only meaningful once
/// all three directions exist.
pub fn signed_angle(from: Vec3, to: Vec3, axis: Vec3) -> f32 {
    let (Some(from), Some(to), Some(axis)) = (
        safe_normalize(from),
        safe_normalize(to),
        safe_normalize(axis),
    ) else {
        return 0.0;
    };
    ops::atan2(
        axis.dot(from.cross(to)),
        from.dot(to).clamp(-1.0, 1.0),
    )
}

/// Returns `true` when every component of `v` is finite.
pub fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Clamps a vector length into `[min, max]`, preserving its direction.
///
/// Returns `fallback` (normalized) when `v` is zero-length or non-finite, so
/// the caller always receives a point on the requested shell.
pub fn clamp_length(v: Vec3, min: f32, max: f32, fallback: Vec3) -> Vec3 {
    let direction = normalize_or(v, fallback);
    let length = v.length();
    let length = if length.is_finite() { length } else { 0.0 };
    direction * length.clamp(min, max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_math::Quat;

    fn assert_unit(q: Quat) {
        assert!((q.length() - 1.0).abs() < 1.0e-5, "not unit: {q:?}");
    }

    #[test]
    fn safe_normalize_rejects_degenerate_input() {
        assert!(safe_normalize(Vec3::ZERO).is_none());
        assert!(safe_normalize(Vec3::new(f32::NAN, 0.0, 0.0)).is_none());
        assert!(safe_normalize(Vec3::new(0.0, f32::INFINITY, 0.0)).is_none());
        let unit = safe_normalize(Vec3::new(0.0, 0.0, 4.0)).unwrap();
        assert!((unit.z - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn safe_normalize_survives_extreme_magnitudes() {
        for value in [1.0e-30_f32, 1.0e-12, 1.0, 1.0e12, 1.0e30] {
            let unit = safe_normalize(Vec3::new(value, 0.0, 0.0)).unwrap();
            assert!(unit.is_finite());
            assert!((unit.length() - 1.0).abs() < 1.0e-4, "bad length at {value:e}");
        }
    }

    #[test]
    fn rotation_between_parallel_is_identity() {
        let q = rotation_between(Vec3::X, Vec3::X * 3.0);
        assert_eq!(q.to_array(), Quat::IDENTITY.to_array());
    }

    #[test]
    fn rotation_between_maps_direction_exactly() {
        let from = Vec3::new(0.0, 1.0, 0.0);
        for to in [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.3, 0.5, -0.8),
        ] {
            let q = rotation_between(from, to);
            assert_unit(q);
            let mapped = q.mul_vec3(from);
            let target = to.normalize();
            assert!(
                (mapped - target).length() < 1.0e-5,
                "mapped {mapped:?} vs {target:?}"
            );
        }
    }

    #[test]
    fn rotation_between_antiparallel_turns_half_way() {
        let q = rotation_between(Vec3::X, -Vec3::X);
        assert_unit(q);
        let mapped = q.mul_vec3(Vec3::X);
        assert!((mapped + Vec3::X).length() < 1.0e-5, "mapped {mapped:?}");
        // The half turn is also expressible as w == 0.
        assert!(q.w.abs() < 1.0e-5);
    }

    #[test]
    fn rotation_between_zero_length_is_identity_without_nan() {
        let q = rotation_between(Vec3::ZERO, Vec3::X);
        assert_eq!(q.to_array(), Quat::IDENTITY.to_array());
        let q = rotation_between(Vec3::X, Vec3::ZERO);
        assert_eq!(q.to_array(), Quat::IDENTITY.to_array());
        let q = rotation_between(Vec3::ZERO, Vec3::ZERO);
        assert_eq!(q.to_array(), Quat::IDENTITY.to_array());
        let q = rotation_between(
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(0.0, f32::INFINITY, 0.0),
        );
        assert!(q.is_finite());
        assert_eq!(q.to_array(), Quat::IDENTITY.to_array());
    }

    #[test]
    fn signed_angle_follows_the_axis_handedness() {
        let up = Vec3::Y;
        let a = Vec3::Z;
        let b = Vec3::X;
        let angle = signed_angle(a, b, up);
        assert!((angle - core::f32::consts::FRAC_PI_2).abs() < 1.0e-5);
        let reversed = signed_angle(b, a, up);
        assert!((reversed + core::f32::consts::FRAC_PI_2).abs() < 1.0e-5);
        assert_eq!(signed_angle(Vec3::ZERO, b, up), 0.0);
    }

    #[test]
    fn clamp_length_lands_on_the_shell() {
        let clamped = clamp_length(Vec3::new(0.0, 5.0, 0.0), 0.1, 1.0, Vec3::X);
        assert!((clamped.length() - 1.0).abs() < 1.0e-6);
        let inside = clamp_length(Vec3::new(0.0, 0.4, 0.0), 0.1, 1.0, Vec3::X);
        assert!((inside.length() - 0.4).abs() < 1.0e-6);
    }
}
