//! Allocation-free pose kernels: weighted blend, additive apply, mask override
//! and the 1D blend space.
//!
//! Every function here takes the destination pose by `&mut` and never allocates:
//! the slices are already sized, so the kernels are pure per-joint loops over
//! `Pose`'s structure-of-arrays layout. That is what makes the evaluation path
//! allocation free (`PERF-01`) and what keeps it deterministic, since a fixed
//! loop order over a fixed layout has a fixed rounding order.
//!
//! # Blend semantics
//!
//! Weights are normalized by the running sum, so callers may pass unnormalized
//! weights (`[1, 1]` blends at 50%). The normalization is a running lerp:
//!
//! ```text
//! out = p0;  for k in 1..n { acc += w_k; out = lerp(out, p_k, w_k / acc) }
//! ```
//!
//! which produces exactly the same value as the closed form `Σ wᵢpᵢ / Σ wᵢ`
//! while needing no scratch buffer and no division per joint. Negative weights
//! are clamped to zero, and the all-zero case falls back to the first input, so
//! a weight ramp never blows the pose up.
//!
//! # Additive semantics
//!
//! Design §6.5 defines the composition of an additive delta onto a base as
//!
//! ```text
//! T = T_base + (T_add − T_ref)
//! q = q_base · (q_ref⁻¹ · q_add)
//! S = S_base · (S_add / S_ref)
//! ```
//!
//! [`apply_additive`] consumes a delta pose in the representation that
//! [`Pose::delta_from`](prism_anim_core::Pose::delta_from) produces — the same
//! one [`Pose::add_assign_weighted`](prism_anim_core::Pose::add_assign_weighted)
//! consumes, so a delta built by core is valid here and vice versa:
//!
//! ```text
//! dT = T_add − T_ref          (additive, in metres)
//! dq = q_ref⁻¹ · q_add        (relative rotation)
//! dS = S_add / S_ref − 1      (ratios expressed as an offset from one)
//! ```
//!
//! A weight scales them, so a weight of zero reproduces the base bit-exactly
//! while scales stay multiplicative (`S_base · (1 + w·dS)`), which is the
//! property that keeps a scale delta from folding a mirrored joint through
//! zero.

use prism_anim_core::{JointIndex, JointMask, Pose};
use prism_math::{Quat, Vec3};

/// Which two blend-space samples a parameter selects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSpacePick {
    /// Index of the lower sample.
    pub lower: usize,
    /// Index of the upper sample.
    pub upper: usize,
    /// Weight of `upper` in `[0, 1]`.
    pub weight: f32,
}

impl BlendSpacePick {
    /// The pick of a single sample.
    #[must_use]
    pub const fn single(index: usize) -> Self {
        Self {
            lower: index,
            upper: index,
            weight: 0.0,
        }
    }
}

/// Blends `b` into `out` by `weight`, in place.
///
/// `weight` is clamped to `[0, 1]`; `0` leaves `out` untouched and `1` copies
/// `b`. Joints beyond the shorter of the two poses are left untouched.
pub fn blend_toward(out: &mut Pose, b: &Pose, weight: f32, joint_count: usize) {
    let t = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if t <= 0.0 {
        return;
    }
    let count = joint_count.min(out.len()).min(b.len());
    if count == 0 {
        return;
    }
    let (out_t, out_r, out_s) = out.as_soa_mut();
    let (b_t, b_r, b_s) = b.as_soa();
    for index in 0..count {
        if let (Some(dst), Some(src)) = (out_t.get_mut(index), b_t.get(index)) {
            *dst = dst.lerp(*src, t);
        }
        if let (Some(dst), Some(src)) = (out_r.get_mut(index), b_r.get(index)) {
            *dst = dst.slerp(*src, t);
        }
        if let (Some(dst), Some(src)) = (out_s.get_mut(index), b_s.get(index)) {
            *dst = dst.lerp(*src, t);
        }
    }
}

/// Blends `a` and `b` by `weight` into `out`.
pub fn blend_two(out: &mut Pose, a: &Pose, b: &Pose, weight: f32, joint_count: usize) {
    out.copy_from(a);
    blend_toward(out, b, weight, joint_count);
}

/// Blends an iterator of `(pose, weight)` pairs into `out`.
///
/// Returns the total weight consumed. When the iterator is empty `out` is reset
/// to the neutral pose; when every weight is zero `out` holds the first input.
pub fn blend_iter<'a, F>(out: &mut Pose, joint_count: usize, mut next: F) -> f32
where
    F: FnMut() -> Option<(&'a Pose, f32)>,
{
    let Some((first, first_weight)) = next() else {
        out.reset();
        return 0.0;
    };
    out.copy_from(first);
    let mut accumulated = sanitize_weight(first_weight);
    let mut total = accumulated;
    while let Some((pose, weight)) = next() {
        let weight = sanitize_weight(weight);
        total += weight;
        if weight <= 0.0 {
            continue;
        }
        accumulated += weight;
        let step = if accumulated > 0.0 {
            weight / accumulated
        } else {
            1.0
        };
        blend_toward(out, pose, step, joint_count);
    }
    total
}

/// Blends a slice of `(pose, weight)` pairs into `out`.
///
/// Returns the total weight consumed.
pub fn blend_weighted(out: &mut Pose, inputs: &[(&Pose, f32)], joint_count: usize) -> f32 {
    let mut index = 0usize;
    blend_iter(out, joint_count, move || {
        let entry = inputs.get(index)?;
        index += 1;
        Some((entry.0, entry.1))
    })
}

fn sanitize_weight(weight: f32) -> f32 {
    if weight.is_finite() && weight > 0.0 {
        weight
    } else {
        0.0
    }
}

/// Selects the two samples of a 1D blend space that a parameter falls between.
///
/// `thresholds` must be strictly ascending (the plan builder enforces this).
/// Out-of-range parameters clamp to the first or last sample. A cyclic space
/// wraps past the last threshold back to the first across `thresholds[0] + 1`,
/// which is how a locomotion blend space with no neutral centre handles a
/// parameter that runs off the end.
///
/// Returns `None` when there are no samples.
#[must_use]
pub fn blend_space_weights(
    parameter: f32,
    thresholds: &[f32],
    cyclic: bool,
) -> Option<BlendSpacePick> {
    let len = thresholds.len();
    if len == 0 {
        return None;
    }
    if len == 1 {
        return Some(BlendSpacePick::single(0));
    }
    let start = thresholds[0];
    let end = thresholds[len - 1];
    let parameter = if parameter.is_finite() {
        parameter
    } else {
        start
    };

    if !cyclic {
        if parameter <= start {
            return Some(BlendSpacePick::single(0));
        }
        if parameter >= end {
            return Some(BlendSpacePick::single(len - 1));
        }
        return Some(segment_pick(thresholds, parameter));
    }

    // Wrap the parameter into `[start, start + 1)`. Everything past the last
    // threshold belongs to the wrap-around segment that ends at `start + 1`.
    let wrapped = start + (parameter - start).rem_euclid(1.0);
    if wrapped >= end {
        let width = (start + 1.0) - end;
        let weight = if width > 0.0 {
            ((wrapped - end) / width).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return Some(BlendSpacePick {
            lower: len - 1,
            upper: 0,
            weight,
        });
    }
    Some(segment_pick(thresholds, wrapped))
}

/// Picks the segment of a parameter that is known to lie inside `[start, end)`.
fn segment_pick(thresholds: &[f32], parameter: f32) -> BlendSpacePick {
    let len = thresholds.len();
    let upper = thresholds.partition_point(|threshold| *threshold <= parameter);
    if upper == 0 {
        return BlendSpacePick::single(0);
    }
    if upper >= len {
        return BlendSpacePick::single(len - 1);
    }
    let lower = upper - 1;
    let from = thresholds[lower];
    let to = thresholds[upper];
    let weight = if to > from {
        ((parameter - from) / (to - from)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    BlendSpacePick {
        lower,
        upper,
        weight,
    }
}

/// Applies an additive delta onto `base` and writes the result to `out`.
///
/// `delta` stores the three relative quantities of design §6.5 in the
/// representation produced by
/// [`Pose::delta_from`](prism_anim_core::Pose::delta_from). `weight` scales
/// them; `mask`
/// restricts the application to the masked joints (`None` means every joint).
/// Joints outside the mask, and joints beyond the shortest input, keep the base
/// value.
pub fn apply_additive(
    out: &mut Pose,
    base: &Pose,
    delta: &Pose,
    weight: f32,
    mask: Option<&JointMask>,
    joint_count: usize,
) {
    out.copy_from(base);
    let w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if w <= 0.0 {
        return;
    }
    let count = joint_count.min(out.len()).min(base.len()).min(delta.len());
    let (base_t, base_r, base_s) = base.as_soa();
    let (delta_t, delta_r, delta_s) = delta.as_soa();
    let (out_t, out_r, out_s) = out.as_soa_mut();
    for index in 0..count {
        let joint = JointIndex::new(u16::try_from(index).unwrap_or(u16::MAX));
        if let Some(mask) = mask
            && !mask.get(joint) {
                continue;
            }
        if let (Some(dst), Some(base), Some(delta)) =
            (out_t.get_mut(index), base_t.get(index), delta_t.get(index))
        {
            *dst = *base + *delta * w;
        }
        if let (Some(dst), Some(base), Some(delta)) =
            (out_r.get_mut(index), base_r.get(index), delta_r.get(index))
        {
            *dst = *base * Quat::slerp(Quat::IDENTITY, *delta, w);
        }
        if let (Some(dst), Some(base), Some(delta)) =
            (out_s.get_mut(index), base_s.get(index), delta_s.get(index))
        {
            *dst = *base * (Vec3::ONE + *delta * w);
        }
    }
}

/// Overrides the masked joints of `base` with the matching joints of `overlay`.
///
/// A joint outside the mask keeps `base`; a joint inside the mask takes all
/// three channels from `overlay`. This is the legal-force / upper-body overlay
/// kernel: the mask is the only thing that decides who wins.
pub fn apply_mask(
    out: &mut Pose,
    base: &Pose,
    overlay: &Pose,
    mask: &JointMask,
    joint_count: usize,
) {
    out.copy_from(base);
    let count = joint_count.min(out.len()).min(overlay.len());
    let (overlay_t, overlay_r, overlay_s) = overlay.as_soa();
    let (out_t, out_r, out_s) = out.as_soa_mut();
    for index in 0..count {
        let joint = JointIndex::new(u16::try_from(index).unwrap_or(u16::MAX));
        if !mask.get(joint) {
            continue;
        }
        if let (Some(dst), Some(src)) = (out_t.get_mut(index), overlay_t.get(index)) {
            *dst = *src;
        }
        if let (Some(dst), Some(src)) = (out_r.get_mut(index), overlay_r.get(index)) {
            *dst = *src;
        }
        if let (Some(dst), Some(src)) = (out_s.get_mut(index), overlay_s.get(index)) {
            *dst = *src;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::JointTransform;

    fn pose(joints: usize, translation: Vec3) -> Pose {
        let mut pose = Pose::new(joints);
        for index in 0..joints {
            pose.set(
                JointIndex::new(u16::try_from(index).unwrap_or(0)),
                JointTransform::from_parts(translation, Quat::IDENTITY, Vec3::ONE),
            );
        }
        pose
    }

    fn max_translation(a: &Pose, b: &Pose) -> f32 {
        a.max_translation_delta(b)
    }

    fn max_rotation(a: &Pose, b: &Pose) -> f32 {
        a.max_rotation_delta(b)
    }

    #[test]
    fn weighted_blend_sums_to_one() {
        let a = pose(2, Vec3::ZERO);
        let b = pose(2, Vec3::new(2.0, 0.0, 0.0));
        let c = pose(2, Vec3::new(4.0, 0.0, 0.0));
        let inputs = [(&a, 1.0_f32), (&b, 2.0), (&c, 1.0)];
        let total: f32 = inputs.iter().map(|(_, weight)| *weight).sum();
        assert!((total - 4.0).abs() < 1.0e-6);

        let mut out = Pose::new(2);
        let consumed = blend_weighted(&mut out, &inputs, 2);
        assert!((consumed - 4.0).abs() < 1.0e-6);

        let expected = (0.0 * 1.0 + 2.0 * 2.0 + 4.0 * 1.0) / 4.0;
        let joint = out.get(JointIndex::new(0)).expect("joint");
        assert!(
            (joint.translation.x - expected).abs() < 1.0e-5,
            "x = {}",
            joint.translation.x
        );
        assert!((joint.translation.y).abs() < 1.0e-6);
    }

    #[test]
    fn equal_weights_are_the_average() {
        let a = pose(1, Vec3::ZERO);
        let b = pose(1, Vec3::new(1.0, 0.0, 0.0));
        let c = pose(1, Vec3::new(3.0, 0.0, 0.0));
        let mut out = Pose::new(1);
        blend_weighted(&mut out, &[(&a, 1.0), (&b, 1.0), (&c, 2.0)], 1);
        let joint = out.get(JointIndex::new(0)).expect("joint");
        assert!((joint.translation.x - 1.75).abs() < 1.0e-5, "{joint:?}");
    }

    #[test]
    fn zero_weights_fall_back_to_first() {
        let a = pose(1, Vec3::new(1.0, 2.0, 3.0));
        let b = pose(1, Vec3::new(9.0, 9.0, 9.0));
        let mut out = Pose::new(1);
        blend_weighted(&mut out, &[(&a, 0.0), (&b, 0.0)], 1);
        let joint = out.get(JointIndex::new(0)).expect("joint");
        assert_eq!(joint.translation, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn second_input_at_full_weight_is_exact() {
        let a = pose(1, Vec3::ZERO);
        let b = pose(1, Vec3::new(5.0, 0.0, 0.0));
        let mut out = Pose::new(1);
        blend_weighted(&mut out, &[(&a, 0.0), (&b, 1.0)], 1);
        assert!(max_translation(&out, &b) < 1.0e-6);
    }

    #[test]
    fn blend_two_is_deterministic_under_repetition() {
        let a = pose(3, Vec3::ZERO);
        let b = pose(3, Vec3::new(1.5, -2.0, 0.5));
        let mut first = Pose::new(3);
        let mut second = Pose::new(3);
        blend_two(&mut first, &a, &b, 0.375, 3);
        for _ in 0..7 {
            blend_two(&mut second, &a, &b, 0.375, 3);
        }
        assert!(max_translation(&first, &second) == 0.0);
    }

    fn delta(joints: usize, translation: Vec3, rotation: Quat, scale: Vec3) -> Pose {
        let mut pose = Pose::new(joints);
        for index in 0..joints {
            pose.set(
                JointIndex::new(u16::try_from(index).unwrap_or(0)),
                JointTransform::from_parts(translation, rotation, scale),
            );
        }
        pose
    }

    #[test]
    fn additive_weight_zero_is_the_base() {
        let base = pose(2, Vec3::new(1.0, 2.0, 3.0));
        let d = delta(2, Vec3::new(0.5, 0.0, 0.0), Quat::IDENTITY, Vec3::ZERO);
        let mut out = Pose::new(2);
        apply_additive(&mut out, &base, &d, 0.0, None, 2);
        assert!(max_translation(&out, &base) == 0.0);
        assert!(max_rotation(&out, &base) == 0.0);
    }

    #[test]
    fn additive_full_weight_adds_translation() {
        let base = pose(2, Vec3::new(1.0, 2.0, 3.0));
        let d = delta(2, Vec3::new(0.5, 0.0, 0.0), Quat::IDENTITY, Vec3::ZERO);
        let mut out = Pose::new(2);
        apply_additive(&mut out, &base, &d, 1.0, None, 2);
        let joint = out.get(JointIndex::new(0)).expect("joint");
        assert!((joint.translation.x - 1.5).abs() < 1.0e-6, "{joint:?}");
        assert!((joint.translation.y - 2.0).abs() < 1.0e-6);
    }

    #[test]
    fn additive_scale_is_multiplicative() {
        let base = pose(1, Vec3::ZERO);
        let d = delta(1, Vec3::ZERO, Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0));
        let mut out = Pose::new(1);
        apply_additive(&mut out, &base, &d, 1.0, None, 1);
        let joint = out.get(JointIndex::new(0)).expect("joint");
        assert!((joint.scale.x - 2.0).abs() < 1.0e-6, "{joint:?}");
    }

    #[test]
    fn additive_order_is_commutative_for_small_deltas() {
        let base = pose(2, Vec3::ZERO);
        let first = delta(
            2,
            Vec3::new(1.0e-3, 0.0, 0.0),
            Quat::from_axis_angle(Vec3::Z, 1.0e-3),
            Vec3::ZERO,
        );
        let second = delta(
            2,
            Vec3::new(0.0, 1.0e-3, 0.0),
            Quat::from_axis_angle(Vec3::X, 1.0e-3),
            Vec3::ZERO,
        );
        let mut left = Pose::new(2);
        let mut right = Pose::new(2);
        let mut scratch = Pose::new(2);
        apply_additive(&mut scratch, &base, &first, 1.0, None, 2);
        apply_additive(&mut left, &scratch, &second, 1.0, None, 2);
        apply_additive(&mut scratch, &base, &second, 1.0, None, 2);
        apply_additive(&mut right, &scratch, &first, 1.0, None, 2);

        assert!(max_translation(&left, &right) <= 1.0e-4, "{left:?} vs {right:?}");
        assert!(max_rotation(&left, &right) <= 1.0e-4, "{left:?} vs {right:?}");
    }

    #[test]
    fn mask_isolates_joints() {
        let base = pose(3, Vec3::ZERO);
        let overlay = pose(3, Vec3::new(5.0, 5.0, 5.0));
        let mut mask = JointMask::new(3);
        mask.set(JointIndex::new(1), true);

        let mut out = Pose::new(3);
        apply_mask(&mut out, &base, &overlay, &mask, 3);
        let untouched = out.get(JointIndex::new(0)).expect("joint0");
        let overridden = out.get(JointIndex::new(1)).expect("joint1");
        let other = out.get(JointIndex::new(2)).expect("joint2");
        assert_eq!(untouched.translation, Vec3::ZERO);
        assert_eq!(overridden.translation, Vec3::new(5.0, 5.0, 5.0));
        assert_eq!(other.translation, Vec3::ZERO);
        assert_eq!(mask.count_ones(), 1);
    }

    #[test]
    fn additive_honours_mask() {
        let base = pose(2, Vec3::ZERO);
        let d = delta(2, Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ZERO);
        let mut mask = JointMask::new(2);
        mask.set(JointIndex::new(1), true);
        let mut out = Pose::new(2);
        apply_additive(&mut out, &base, &d, 1.0, Some(&mask), 2);
        let first = out.get(JointIndex::new(0)).expect("joint0");
        let second = out.get(JointIndex::new(1)).expect("joint1");
        assert_eq!(first.translation, Vec3::ZERO);
        assert!((second.translation.x - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn blend_space_clamps_outside_range() {
        let thresholds = [0.0_f32, 1.0, 2.0];
        assert_eq!(
            blend_space_weights(-5.0, &thresholds, false),
            Some(BlendSpacePick::single(0))
        );
        assert_eq!(
            blend_space_weights(9.0, &thresholds, false),
            Some(BlendSpacePick::single(2))
        );
        assert_eq!(blend_space_weights(0.0, &[], false), None);
    }

    #[test]
    fn blend_space_picks_midpoint() {
        let thresholds = [0.0_f32, 1.0, 2.0];
        let pick = blend_space_weights(0.5, &thresholds, false).expect("pick");
        assert_eq!(pick.lower, 0);
        assert_eq!(pick.upper, 1);
        assert!((pick.weight - 0.5).abs() < 1.0e-6);

        let pick = blend_space_weights(1.75, &thresholds, false).expect("pick");
        assert_eq!(pick.lower, 1);
        assert_eq!(pick.upper, 2);
        assert!((pick.weight - 0.75).abs() < 1.0e-6);
    }

    #[test]
    fn blend_space_wraps_when_cyclic() {
        let thresholds = [0.0_f32, 0.5];
        let pick = blend_space_weights(0.75, &thresholds, true).expect("pick");
        assert_eq!(pick.lower, 1);
        assert_eq!(pick.upper, 0);
        assert!((pick.weight - 0.5).abs() < 1.0e-6, "{pick:?}");

        let pick = blend_space_weights(1.25, &thresholds, true).expect("pick");
        assert_eq!(pick.lower, 0);
        assert_eq!(pick.upper, 1);
        assert!((pick.weight - 0.5).abs() < 1.0e-6, "{pick:?}");

        let pick = blend_space_weights(0.25, &thresholds, true).expect("pick");
        assert_eq!(pick.lower, 0);
        assert_eq!(pick.upper, 1);
        assert!((pick.weight - 0.5).abs() < 1.0e-6, "{pick:?}");

        let pick = blend_space_weights(-0.25, &thresholds, true).expect("pick");
        assert_eq!(pick.lower, 1);
        assert_eq!(pick.upper, 0);
        assert!((pick.weight - 0.5).abs() < 1.0e-6, "{pick:?}");
    }

    #[test]
    fn blend_space_cyclic_tail_reaches_first_sample() {
        let thresholds = [0.0_f32, 0.5];
        let pick = blend_space_weights(0.999, &thresholds, true).expect("pick");
        assert_eq!(pick.lower, 1);
        assert_eq!(pick.upper, 0);
        assert!(pick.weight > 0.99, "{pick:?}");
    }

    #[test]
    fn blend_space_single_threshold_is_a_constant() {
        let thresholds = [3.0_f32];
        assert_eq!(
            blend_space_weights(100.0, &thresholds, true),
            Some(BlendSpacePick::single(0))
        );
    }
}
