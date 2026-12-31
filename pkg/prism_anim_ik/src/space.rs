//! Model-space evaluation of a [`Pose`], the frame every solver works in.
//!
//! A [`Pose`] stores parent-relative *local* transforms; solvers need joint
//! origins and orientations in one common space. [`ModelSpace`] flattens the
//! hierarchy once per solve (one forward pass, because the skeleton guarantees
//! `parent < child`), and [`local_delta_to_parent_space`] converts a solved
//! model-space rotation back into the local rotation the pose stores.
//!
//! # Invariants
//!
//! - `position(i)`, `rotation(i)` and `scale(i)` describe joint `i` for the same
//!   pose snapshot; rotations are unit length.
//! - A pose shorter than the skeleton, or holding a non-finite transform, is a
//!   typed error: a partially evaluated model space would silently place a limb
//!   at the origin.
//! - Evaluation never allocates more than two `Vec`s and never mutates the pose.

use prism_anim_core::{JointIndex, JointTransform, Pose, Skeleton};
use prism_math::{Quat, Vec3};

use crate::error::{IkError, IkResult};

/// Model-space (skeleton-space) transforms of one pose snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpace {
    positions: Vec<Vec3>,
    rotations: Vec<Quat>,
    scales: Vec<Vec3>,
}

impl ModelSpace {
    /// Flattens `pose` against `skeleton` into model space.
    ///
    /// # Errors
    ///
    /// [`IkError::PoseTooSmall`] when the pose holds fewer joints than the
    /// skeleton, [`IkError::NonFinite`] when a local or accumulated transform is
    /// not finite, and [`IkError::TooManyJoints`] when the skeleton cannot be
    /// addressed by a [`JointIndex`].
    pub fn from_pose(skeleton: &Skeleton, pose: &Pose) -> IkResult<Self> {
        let count = skeleton.len();
        if pose.len() < count {
            return Err(IkError::PoseTooSmall {
                pose: pose.len(),
                skeleton: count,
            });
        }
        let mut positions: Vec<Vec3> = Vec::with_capacity(count);
        let mut rotations: Vec<Quat> = Vec::with_capacity(count);
        let mut scales: Vec<Vec3> = Vec::with_capacity(count);
        for index in 0..count {
            let raw = u16::try_from(index).map_err(|_| IkError::TooManyJoints { count })?;
            let joint = JointIndex::new(raw);
            let local = pose.get(joint).ok_or(IkError::JointOutOfRange { joint })?;
            if !local.is_finite() {
                return Err(IkError::non_finite("pose transform"));
            }
            let accumulated = match skeleton.parent(joint) {
                None => local,
                Some(parent) => {
                    let parent = parent.get() as usize;
                    let parent_position = positions[parent];
                    let parent_rotation = rotations[parent];
                    let parent_scale = scales[parent];
                    JointTransform {
                        translation: parent_position
                            + parent_rotation.mul_vec3(parent_scale * local.translation),
                        rotation: (parent_rotation * local.rotation).normalize(),
                        scale: parent_scale * local.scale,
                    }
                }
            };
            if !accumulated.is_finite() {
                return Err(IkError::non_finite("model transform"));
            }
            positions.push(accumulated.translation);
            rotations.push(accumulated.rotation);
            scales.push(accumulated.scale);
        }
        Ok(Self {
            positions,
            rotations,
            scales,
        })
    }

    /// Number of joints in the snapshot.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns `true` when the snapshot holds no joints.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Model-space position of `joint`.
    ///
    /// # Errors
    ///
    /// [`IkError::JointOutOfRange`] when the index is outside the snapshot.
    pub fn position(&self, joint: JointIndex) -> IkResult<Vec3> {
        self.positions
            .get(joint.get() as usize)
            .copied()
            .ok_or(IkError::JointOutOfRange { joint })
    }

    /// Model-space rotation of `joint`.
    ///
    /// # Errors
    ///
    /// [`IkError::JointOutOfRange`] when the index is outside the snapshot.
    pub fn rotation(&self, joint: JointIndex) -> IkResult<Quat> {
        self.rotations
            .get(joint.get() as usize)
            .copied()
            .ok_or(IkError::JointOutOfRange { joint })
    }

    /// Model-space scale of `joint`.
    ///
    /// # Errors
    ///
    /// [`IkError::JointOutOfRange`] when the index is outside the snapshot.
    pub fn scale(&self, joint: JointIndex) -> IkResult<Vec3> {
        self.scales
            .get(joint.get() as usize)
            .copied()
            .ok_or(IkError::JointOutOfRange { joint })
    }
}

/// Converts a model-space rotation delta into the local rotation of a joint.
///
/// A delta `d` means "rotate this bone by `d` in model space". Because the pose
/// stores `parent_rotation * local`, the equivalent local update is
/// `local' = parent_rotation⁻¹ * d * parent_rotation * local`.
pub fn local_delta_to_parent_space(parent_rotation: Quat, delta: Quat, local: Quat) -> Quat {
    (parent_rotation.inverse() * delta * parent_rotation * local).normalize()
}

/// Converts a model-space translation delta into a joint-local translation.
///
/// `scale` is the parent's model-space scale, which the local translation is
/// multiplied by during evaluation. Non-finite or near-zero scale components
/// fall back to `1.0` so a broken scale cannot turn a correction into an
/// infinity.
pub fn model_delta_to_local(parent_rotation: Quat, parent_scale: Vec3, delta: Vec3) -> Vec3 {
    let unrotated = parent_rotation.inverse().mul_vec3(delta);
    let divisor = |scale: f32| {
        if scale.is_finite() && scale.abs() > 1.0e-6 {
            scale
        } else {
            1.0
        }
    };
    Vec3::new(
        unrotated.x / divisor(parent_scale.x),
        unrotated.y / divisor(parent_scale.y),
        unrotated.z / divisor(parent_scale.z),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::Joint;

    fn chain() -> Skeleton {
        let root = Joint::new(None, "root", JointTransform::IDENTITY);
        let mid = Joint::new(
            Some(JointIndex::new(0)),
            "mid",
            JointTransform::from_parts(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        let end = Joint::new(
            Some(JointIndex::new(1)),
            "end",
            JointTransform::from_parts(Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY, Vec3::ONE),
        );
        match Skeleton::new(vec![root, mid, end]) {
            Ok(skeleton) => skeleton,
            Err(error) => panic!("test skeleton rejected: {error:?}"),
        }
    }

    #[test]
    fn chain_flattens_to_expected_positions() {
        let skeleton = chain();
        let pose = Pose::from_skeleton(&skeleton);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        assert_eq!(model.len(), 3);
        assert!((model.position(JointIndex::new(1)).unwrap().y - 1.0).abs() < 1.0e-6);
        assert!((model.position(JointIndex::new(2)).unwrap().y - 1.5).abs() < 1.0e-6);
    }

    #[test]
    fn rotation_of_parent_moves_the_child() {
        let skeleton = chain();
        let mut pose = Pose::from_skeleton(&skeleton);
        // Rotate the root a quarter turn about +Z: the chain now points along -X.
        let rotation = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
        let mut local = pose.get(JointIndex::new(0)).unwrap();
        local.rotation = rotation;
        pose.set(JointIndex::new(0), local);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let end = model.position(JointIndex::new(2)).unwrap();
        assert!((end.x + 1.5).abs() < 1.0e-5, "end {end:?}");
        assert!(end.y.abs() < 1.0e-5, "end {end:?}");
    }

    #[test]
    fn short_pose_is_rejected() {
        let skeleton = chain();
        let pose = Pose::new(1);
        assert_eq!(
            ModelSpace::from_pose(&skeleton, &pose).unwrap_err(),
            IkError::PoseTooSmall {
                pose: 1,
                skeleton: 3
            }
        );
    }

    #[test]
    fn non_finite_pose_is_rejected() {
        let skeleton = chain();
        let mut pose = Pose::from_skeleton(&skeleton);
        let mut local = pose.get(JointIndex::new(1)).unwrap();
        local.translation = Vec3::new(0.0, f32::NAN, 0.0);
        pose.set(JointIndex::new(1), local);
        assert!(matches!(
            ModelSpace::from_pose(&skeleton, &pose),
            Err(IkError::NonFinite { .. })
        ));
    }

    #[test]
    fn local_delta_round_trips_to_model_space() {
        let skeleton = chain();
        let pose = Pose::from_skeleton(&skeleton);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let delta = Quat::from_axis_angle(Vec3::Z, 0.4);
        let local = pose.get(JointIndex::new(1)).unwrap().rotation;
        let parent = model.rotation(JointIndex::new(0)).unwrap();
        let updated = local_delta_to_parent_space(parent, delta, local);
        let applied = (parent * updated).normalize();
        let expected = (delta * model.rotation(JointIndex::new(1)).unwrap()).normalize();
        assert!((applied.dot(expected).abs() - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn model_delta_divides_by_parent_scale() {
        let delta = Vec3::new(0.0, 0.5, 0.0);
        let local = model_delta_to_local(Quat::IDENTITY, Vec3::new(2.0, 2.0, 2.0), delta);
        assert!((local.y - 0.25).abs() < 1.0e-6);
        let safe = model_delta_to_local(Quat::IDENTITY, Vec3::ZERO, delta);
        assert!((safe.y - 0.5).abs() < 1.0e-6);
    }

    #[test]
    fn out_of_range_joint_is_rejected() {
        let skeleton = chain();
        let pose = Pose::from_skeleton(&skeleton);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        assert_eq!(
            model.position(JointIndex::new(9)).unwrap_err(),
            IkError::JointOutOfRange {
                joint: JointIndex::new(9)
            }
        );
        assert_eq!(
            model.rotation(JointIndex::new(9)).unwrap_err(),
            IkError::JointOutOfRange {
                joint: JointIndex::new(9)
            }
        );
        assert_eq!(
            model.scale(JointIndex::new(9)).unwrap_err(),
            IkError::JointOutOfRange {
                joint: JointIndex::new(9)
            }
        );
    }
}
