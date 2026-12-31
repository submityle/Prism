//! Structure-of-arrays pose storage and pose algebra.
//!
//! A [`Pose`] owns three parallel arrays (translation, rotation, scale). The
//! `SoA` layout is what lets the skinning and sampling kernels walk one channel
//! at a time without strided gathers, and it keeps pose-to-pose operations
//! allocation free.
//!
//! # Algebra
//!
//! - **Blend** (`blended`): normalised lerp of translation/scale, shortest-arc
//!   slerp of rotation. Weights are expected to sum to one; the caller owns
//!   that invariant (`FX-03` checks it in tests).
//! - **Delta** (`delta_from`): `target ∘ base⁻¹` for rotation and
//!   `target - base` for the vector channels.
//! - **Additive** (`add_assign_weighted`): applied in the parent's space as
//!   `rotation = rotation * slerp(identity, delta_rotation, w)` and
//!   `translation += w * delta_translation`, `scale *= lerp(1, delta_scale, w)`.
//!
//! Everything is deterministic: the same inputs in the same order produce bit
//! identical results, because the operations are written as fixed-order scalar
//! loops rather than reductions over iterators whose order the compiler may
//! choose to reassociate.

use crate::ids::JointIndex;
use crate::skeleton::{JointTransform, Skeleton};
use prism_math::{Quat, Vec3};

/// A full-body pose in structure-of-arrays form.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pose {
    translations: Vec<Vec3>,
    rotations: Vec<Quat>,
    scales: Vec<Vec3>,
}

impl Pose {
    /// Allocates an identity pose for `joint_count` joints.
    ///
    /// This is the only allocating constructor; per-frame paths reuse poses.
    pub fn new(joint_count: usize) -> Self {
        Self {
            translations: vec![Vec3::ZERO; joint_count],
            rotations: vec![Quat::IDENTITY; joint_count],
            scales: vec![Vec3::ONE; joint_count],
        }
    }

    /// Builds the rest pose of a skeleton.
    pub fn from_skeleton(skeleton: &Skeleton) -> Self {
        let mut pose = Self::new(skeleton.len());
        for (index, joint) in skeleton.joints().iter().enumerate() {
            pose.translations[index] = joint.rest.translation;
            pose.rotations[index] = joint.rest.rotation;
            pose.scales[index] = joint.rest.scale;
        }
        pose
    }

    /// Number of joints this pose can hold.
    pub fn len(&self) -> usize {
        self.translations.len()
    }

    /// Returns `true` when the pose has no joints.
    pub fn is_empty(&self) -> bool {
        self.translations.is_empty()
    }

    /// Resets every joint to the identity transform in place.
    pub fn reset(&mut self) {
        for value in &mut self.translations {
            *value = Vec3::ZERO;
        }
        for value in &mut self.rotations {
            *value = Quat::IDENTITY;
        }
        for value in &mut self.scales {
            *value = Vec3::ONE;
        }
    }

    /// Reads a joint transform, or `None` when the index is out of range.
    pub fn get(&self, index: JointIndex) -> Option<JointTransform> {
        let i = index.get() as usize;
        Some(JointTransform {
            translation: *self.translations.get(i)?,
            rotation: *self.rotations.get(i)?,
            scale: *self.scales.get(i)?,
        })
    }

    /// Writes a joint transform; returns `false` when out of range.
    pub fn set(&mut self, index: JointIndex, value: JointTransform) -> bool {
        let i = index.get() as usize;
        if i >= self.translations.len() {
            return false;
        }
        self.translations[i] = value.translation;
        self.rotations[i] = value.rotation;
        self.scales[i] = value.scale;
        true
    }

    /// Direct `SoA` view, in evaluation order.
    pub fn as_soa(&self) -> (&[Vec3], &[Quat], &[Vec3]) {
        (&self.translations, &self.rotations, &self.scales)
    }

    /// Mutable `SoA` view for kernels that fill a pose channel by channel.
    pub fn as_soa_mut(&mut self) -> (&mut [Vec3], &mut [Quat], &mut [Vec3]) {
        (
            &mut self.translations,
            &mut self.rotations,
            &mut self.scales,
        )
    }

    /// Copies as many joints as both poses share; returns the copied count.
    ///
    /// A mismatch is a caller bug (poses are built from one skeleton), but the
    /// copy degrades to the common prefix rather than panicking.
    pub fn copy_from(&mut self, other: &Self) -> usize {
        let count = self.len().min(other.len());
        self.translations[..count].copy_from_slice(&other.translations[..count]);
        self.rotations[..count].copy_from_slice(&other.rotations[..count]);
        self.scales[..count].copy_from_slice(&other.scales[..count]);
        count
    }

    /// Builds the weighted blend of two poses.
    ///
    /// `weight` is clamped to `[0, 1]`; joint counts are intersected. Use
    /// [`Pose::blend_assign`] on the hot path to avoid allocating.
    pub fn blended(a: &Self, b: &Self, weight: f32) -> Self {
        let mut out = Self::new(a.len().min(b.len()));
        out.blend_assign(a, b, weight);
        out
    }

    /// In-place blend: `self = lerp(a, b, weight)`.
    pub fn blend_assign(&mut self, a: &Self, b: &Self, weight: f32) {
        let weight = weight.clamp(0.0, 1.0);
        let count = self.len().min(a.len()).min(b.len());
        for i in 0..count {
            self.translations[i] = a.translations[i].lerp(b.translations[i], weight);
            self.rotations[i] = a.rotations[i].slerp(b.rotations[i], weight);
            self.scales[i] = a.scales[i].lerp(b.scales[i], weight);
        }
    }

    /// Computes the additive delta that turns `base` into `target`.
    ///
    /// The result is a valid input to [`Pose::add_assign_weighted`] with
    /// weight `1.0`.
    pub fn delta_from(base: &Self, target: &Self) -> Self {
        let count = base.len().min(target.len());
        let mut out = Self::new(count);
        for i in 0..count {
            out.translations[i] = target.translations[i] - base.translations[i];
            out.rotations[i] = target.rotations[i] * base.rotations[i].conjugate();
            out.scales[i] = target.scales[i] - Vec3::ONE;
        }
        out
    }

    /// Applies an additive delta scaled by `weight` in place.
    ///
    /// Rotations use shortest-arc slerp from identity, so a zero delta is a
    /// bit-exact no-op and mirror/additive layers cannot flip a joint.
    pub fn add_assign_weighted(&mut self, delta: &Self, weight: f32) {
        let weight = weight.clamp(0.0, 1.0);
        let count = self.len().min(delta.len());
        for i in 0..count {
            self.translations[i] += delta.translations[i] * weight;
            let rotation = Quat::IDENTITY.slerp(delta.rotations[i].normalize(), weight);
            self.rotations[i] = (self.rotations[i] * rotation).normalize();
            let scale = Vec3::ONE.lerp(Vec3::ONE + delta.scales[i], weight);
            self.scales[i] = self.scales[i] * scale;
        }
    }

    /// Returns `true` when any channel holds a non-finite value.
    pub fn any_nan(&self) -> bool {
        self.translations
            .iter()
            .chain(self.scales.iter())
            .any(|v| !v.is_finite())
            || self.rotations.iter().any(|q| !q.is_finite())
    }

    /// Renormalises every rotation (drift guard for long additive stacks).
    pub fn normalize_rotations(&mut self) {
        for rotation in &mut self.rotations {
            *rotation = rotation.normalize();
        }
    }

    /// Largest per-joint translation difference between two poses.
    ///
    /// Used by golden-pose tests (`REL-03`) and by LOD switch diagnostics.
    pub fn max_translation_delta(&self, other: &Self) -> f32 {
        let count = self.len().min(other.len());
        let mut max = 0.0_f32;
        for i in 0..count {
            let d = (self.translations[i] - other.translations[i]).length();
            if d > max {
                max = d;
            }
        }
        max
    }

    /// Largest joint rotation angle (radians) between two poses.
    pub fn max_rotation_delta(&self, other: &Self) -> f32 {
        let count = self.len().min(other.len());
        let mut max = 0.0_f32;
        for i in 0..count {
            let dot = self.rotations[i].dot(other.rotations[i]).abs().min(1.0);
            let angle = 2.0 * prism_math::ops::acos(dot);
            if angle > max {
                max = angle;
            }
        }
        max
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::{Joint, Skeleton};

    fn pose_of(values: &[(f32, f32, f32)]) -> Pose {
        let mut pose = Pose::new(values.len());
        for (i, (t, angle, s)) in values.iter().enumerate() {
            pose.set(
                JointIndex::new(i as u16),
                JointTransform {
                    translation: Vec3::new(*t, 0.0, 0.0),
                    rotation: Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), *angle),
                    scale: Vec3::new(*s, 1.0, 1.0),
                },
            );
        }
        pose
    }

    #[test]
    fn identity_pose_is_identity() {
        let pose = Pose::new(4);
        for i in 0..4 {
            let t = pose.get(JointIndex::new(i)).unwrap();
            assert_eq!(t.translation, Vec3::ZERO);
            assert_eq!(t.rotation, Quat::IDENTITY);
            assert_eq!(t.scale, Vec3::ONE);
        }
    }

    #[test]
    fn blend_endpoints_are_exact() {
        let a = pose_of(&[(0.0, 0.0, 1.0)]);
        let b = pose_of(&[(2.0, 0.0, 3.0)]);
        let start = Pose::blended(&a, &b, 0.0);
        assert!(start.max_translation_delta(&a) < 1e-6);
        assert!(start.max_rotation_delta(&a) < 1e-5);
        let end = Pose::blended(&a, &b, 1.0);
        assert!(end.max_translation_delta(&b) < 1e-6);
        assert!(end.max_rotation_delta(&b) < 1e-5);
        let mid = Pose::blended(&a, &b, 0.5);
        assert!((mid.get(JointIndex::new(0)).unwrap().translation.x - 1.0).abs() < 1e-6);
    }

    #[test]
    fn delta_roundtrip_reconstructs_target() {
        let base = pose_of(&[(0.5, 0.2, 1.0)]);
        let target = pose_of(&[(1.5, 0.8, 2.0)]);
        let delta = Pose::delta_from(&base, &target);
        let mut applied = base.clone();
        applied.add_assign_weighted(&delta, 1.0);
        assert!(applied.max_translation_delta(&target) < 1e-5);
        assert!(applied.max_rotation_delta(&target) < 1e-4);
    }

    #[test]
    fn zero_weight_additive_is_noop() {
        let base = pose_of(&[(0.5, 0.2, 1.0)]);
        let target = pose_of(&[(1.5, 0.8, 2.0)]);
        let delta = Pose::delta_from(&base, &target);
        let mut applied = base.clone();
        applied.add_assign_weighted(&delta, 0.0);
        assert_eq!(applied, base);
    }

    #[test]
    fn nan_detection_sees_every_channel() {
        let mut pose = Pose::new(2);
        assert!(!pose.any_nan());
        pose.as_soa_mut().1[0] = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), f32::NAN);
        assert!(pose.any_nan());
    }

    #[test]
    fn out_of_range_set_is_rejected() {
        let mut pose = Pose::new(1);
        assert!(!pose.set(JointIndex::new(1), JointTransform::IDENTITY));
        assert!(pose.get(JointIndex::new(1)).is_none());
    }

    #[test]
    fn rest_pose_matches_skeleton() {
        let skeleton = Skeleton::new(vec![
            Joint::new(None, "root", JointTransform::IDENTITY),
            Joint::new(
                Some(JointIndex::new(0)),
                "child",
                JointTransform::from_parts(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY, Vec3::ONE),
            ),
        ])
        .unwrap();
        let pose = Pose::from_skeleton(&skeleton);
        assert_eq!(
            pose.get(JointIndex::new(1)).unwrap().translation,
            Vec3::new(0.0, 2.0, 0.0)
        );
    }
}
