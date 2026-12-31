//! Cone-clamped aim: yaw/pitch limited `LookAt` / `AimOffset` for the post chain.
//!
//! The solver rotates a bone so its forward axis points at a target, but only
//! within `max_yaw` / `max_pitch` of the bone's reference frame. That is the
//! difference between a *look-at* (which may break the neck) and an
//! *aim offset* (which a humanoid can actually reach).
//!
//! # Invariants
//!
//! - The reference frame is the one the limits are authored against: `forward`
//!   is the yaw origin and `up` the pitch axis. The solver never emits a
//!   direction further than `max_yaw` from `forward` or further than
//!   `max_pitch` out of the plane spanned by `forward` and `right`.
//! - The applied rotation is the shortest arc from the bone's current forward
//!   axis to the clamped aim direction; twist about the forward axis is
//!   preserved from the input rotation, never invented.
//! - `error` measures the angle the solver could *not* close, so an in-cone
//!   target reports `0` and a clamped target reports the residual in radians.
//! - No `NaN` leaves the module: a target on the bone is a
//!   [`IkError::DegenerateDirection`], not an aim at an arbitrary direction.

use prism_anim_core::{JointIndex, Pose, Skeleton};
use prism_math::{Quat, Vec3, ops};

use crate::error::{IkError, IkResult};
use crate::math::{angle_between, finite_vec3, rotation_between, safe_normalize};
use crate::space::{ModelSpace, local_delta_to_parent_space};

/// Result of a cone-clamped aim solve, in model space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AimSolution {
    /// New model-space rotation of the bone (the input rotation, re-aimed).
    pub rotation: Quat,
    /// Model-space delta `rotation * input.inverse()`.
    pub delta: Quat,
    /// Achieved forward axis (unit length) after clamping.
    pub achieved: Vec3,
    /// Signed yaw applied, in radians, within `[-max_yaw, max_yaw]`.
    pub yaw: f32,
    /// Signed pitch applied, in radians, within `[-max_pitch, max_pitch]`.
    pub pitch: f32,
    /// Angle between the achieved forward axis and the requested direction.
    pub error: f32,
    /// `true` when either limit cut the requested direction.
    pub clamped: bool,
}

/// Yaw/pitch limited aim solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aim {
    max_yaw: f32,
    max_pitch: f32,
    forward: Vec3,
    up: Vec3,
}

impl Aim {
    /// Creates a solver with the default frame: forward `+Z`, up `+Y`.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for non-finite limits, [`IkError::InvalidLimit`]
    /// when a limit is negative, `max_yaw > pi` or `max_pitch > pi/2`.
    pub fn new(max_yaw: f32, max_pitch: f32) -> IkResult<Self> {
        if !max_yaw.is_finite() || !max_pitch.is_finite() {
            return Err(IkError::non_finite("aim limit"));
        }
        if max_yaw < 0.0
            || max_pitch < 0.0
            || max_yaw > core::f32::consts::PI
            || max_pitch > core::f32::consts::FRAC_PI_2
        {
            return Err(IkError::InvalidLimit { what: "aim cone" });
        }
        Ok(Self {
            max_yaw,
            max_pitch,
            forward: Vec3::Z,
            up: Vec3::Y,
        })
    }

    /// Replaces the reference frame (builder). `forward` is normalized and `up`
    /// is orthogonalized against it, so slight authoring skew is tolerated.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for non-finite axes, [`IkError::InvalidLimit`]
    /// when the axes are parallel or zero-length.
    pub fn with_axes(mut self, forward: Vec3, up: Vec3) -> IkResult<Self> {
        if !finite_vec3(forward) || !finite_vec3(up) {
            return Err(IkError::non_finite("aim axis"));
        }
        let forward = safe_normalize(forward).ok_or(IkError::InvalidLimit { what: "aim axes" })?;
        let orthogonal = up - forward * forward.dot(up);
        let up = safe_normalize(orthogonal).ok_or(IkError::InvalidLimit { what: "aim axes" })?;
        self.forward = forward;
        self.up = up;
        Ok(self)
    }

    /// Maximum absolute yaw, in radians.
    pub const fn max_yaw(&self) -> f32 {
        self.max_yaw
    }

    /// Maximum absolute pitch, in radians.
    pub const fn max_pitch(&self) -> f32 {
        self.max_pitch
    }

    /// Reference forward axis (unit length).
    pub const fn forward(&self) -> Vec3 {
        self.forward
    }

    /// Reference up axis (unit length, orthogonal to [`Self::forward`]).
    pub const fn up(&self) -> Vec3 {
        self.up
    }

    /// Right axis of the reference frame, `up x forward`.
    pub fn right(&self) -> Vec3 {
        self.up.cross(self.forward)
    }

    /// Solves for a model-space direction, given the bone's current rotation.
    ///
    /// `direction` need not be normalized; `current` is the bone's model-space
    /// rotation (not its local rotation).
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for non-finite input and
    /// [`IkError::DegenerateDirection`] when `direction` has zero length.
    pub fn solve(&self, current: Quat, direction: Vec3) -> IkResult<AimSolution> {
        if !current.is_finite() {
            return Err(IkError::non_finite("aim rotation"));
        }
        if !finite_vec3(direction) {
            return Err(IkError::non_finite("aim target"));
        }
        let desired =
            safe_normalize(direction).ok_or(IkError::DegenerateDirection { field: "aim target" })?;
        let right = self.right();

        let local_x = right.dot(desired);
        let local_y = self.up.dot(desired);
        let local_z = self.forward.dot(desired);
        let requested_yaw = ops::atan2(local_x, local_z);
        let requested_pitch = ops::asin(local_y.clamp(-1.0, 1.0));

        let yaw = requested_yaw.clamp(-self.max_yaw, self.max_yaw);
        let pitch = requested_pitch.clamp(-self.max_pitch, self.max_pitch);
        let clamped = yaw.to_bits() != requested_yaw.to_bits()
            || pitch.to_bits() != requested_pitch.to_bits();

        let (yaw_sin, yaw_cos) = ops::sin_cos(yaw);
        let (pitch_sin, pitch_cos) = ops::sin_cos(pitch);
        let achieved =
            right * (yaw_sin * pitch_cos) + self.up * pitch_sin + self.forward * (yaw_cos * pitch_cos);
        let achieved = safe_normalize(achieved).unwrap_or(self.forward);

        let current_forward = safe_normalize(current.mul_vec3(self.forward)).unwrap_or(self.forward);
        let delta = rotation_between(current_forward, achieved);
        let rotation = (delta * current).normalize();

        Ok(AimSolution {
            rotation,
            delta,
            achieved,
            yaw,
            pitch,
            error: angle_between(achieved, desired),
            clamped,
        })
    }

    /// Aims `joint` at a model-space **position** and writes its local rotation.
    ///
    /// The direction is `target - joint_position`, measured in model space, so a
    /// bone head at the target itself has no direction and is rejected.
    ///
    /// # Errors
    ///
    /// [`IkError::JointOutOfRange`], [`IkError::PoseTooSmall`],
    /// [`IkError::NonFinite`] and [`IkError::DegenerateDirection`] as applicable.
    pub fn solve_pose(
        &self,
        pose: &mut Pose,
        skeleton: &Skeleton,
        joint: JointIndex,
        target: Vec3,
    ) -> IkResult<AimSolution> {
        let model = ModelSpace::from_pose(skeleton, pose)?;
        self.solve_pose_with(&model, pose, skeleton, joint, target)
    }

    /// Like [`Self::solve_pose`] but reuses an already evaluated [`ModelSpace`].
    ///
    /// Callers that aim several bones after one pose evaluation should use this
    /// to avoid re-walking the skeleton per bone.
    ///
    /// # Errors
    ///
    /// As [`Self::solve_pose`].
    pub fn solve_pose_with(
        &self,
        model: &ModelSpace,
        pose: &mut Pose,
        skeleton: &Skeleton,
        joint: JointIndex,
        target: Vec3,
    ) -> IkResult<AimSolution> {
        if skeleton.joint(joint).is_none() {
            return Err(IkError::JointOutOfRange { joint });
        }
        let origin = model.position(joint)?;
        let current = model.rotation(joint)?;
        let parent = match skeleton.parent(joint) {
            Some(parent) => model.rotation(parent)?,
            None => Quat::IDENTITY,
        };
        let solution = self.solve(current, target - origin)?;
        let local = pose
            .get(joint)
            .ok_or(IkError::JointOutOfRange { joint })?;
        let rotation = local_delta_to_parent_space(parent, solution.delta, local.rotation);
        if !pose.set(
            joint,
            prism_anim_core::JointTransform {
                rotation,
                ..local
            },
        ) {
            return Err(IkError::JointOutOfRange { joint });
        }
        Ok(solution)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1.0e-4;

    fn solver() -> Aim {
        match Aim::new(core::f32::consts::FRAC_PI_4, core::f32::consts::FRAC_PI_6) {
            Ok(solver) => solver,
            Err(error) => panic!("valid limits rejected: {error:?}"),
        }
    }

    #[test]
    fn target_inside_the_cone_is_exact() {
        let aim = solver();
        let direction = Vec3::new(0.2, 0.1, 1.0);
        let solution = aim.solve(Quat::IDENTITY, direction).unwrap();
        assert!(!solution.clamped);
        assert!(solution.error < EPS, "error {}", solution.error);
        let expected = direction.normalize_or_zero();
        assert!((solution.achieved - expected).length() < EPS, "achieved {:?}", solution.achieved);
    }

    #[test]
    fn yaw_is_clamped_at_the_limit() {
        let aim = solver();
        let direction = Vec3::new(1.0, 0.0, 0.0); // 90 deg yaw, limit is 45
        let solution = aim.solve(Quat::IDENTITY, direction).unwrap();
        assert!(solution.clamped);
        assert!((solution.yaw - aim.max_yaw()).abs() < EPS, "yaw {}", solution.yaw);
        assert!((solution.pitch).abs() < EPS);
        let residual = core::f32::consts::FRAC_PI_2 - aim.max_yaw();
        assert!((solution.error - residual).abs() < EPS, "error {}", solution.error);
        assert!(solution.achieved.is_finite());
    }

    #[test]
    fn pitch_is_clamped_at_the_limit() {
        let aim = solver();
        let direction = Vec3::new(0.0, 1.0, 0.0); // 90 deg pitch, limit is 30
        let solution = aim.solve(Quat::IDENTITY, direction).unwrap();
        assert!(solution.clamped);
        assert!((solution.pitch - aim.max_pitch()).abs() < EPS, "pitch {}", solution.pitch);
        assert!(solution.yaw.abs() < EPS);
        let residual = core::f32::consts::FRAC_PI_2 - aim.max_pitch();
        assert!((solution.error - residual).abs() < EPS, "error {}", solution.error);
    }

    #[test]
    fn target_behind_is_clamped_instead_of_flipping() {
        let aim = solver();
        let solution = aim.solve(Quat::IDENTITY, Vec3::new(0.0, 0.0, -1.0)).unwrap();
        assert!(solution.clamped);
        assert!(solution.achieved.is_finite());
        assert!(solution.rotation.is_finite());
        assert!((solution.error - (core::f32::consts::PI - aim.max_yaw())).abs() < 1.0e-3);
    }

    #[test]
    fn rotation_tracks_a_rotated_bone() {
        let aim = solver();
        // Bone already yawed 45 degrees about +Y; aiming at +Z must stay within
        // the cone measured in the reference frame, and the achieved axis must
        // be exactly what the solver reports it applied.
        let current = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_4);
        let solution = aim.solve(current, Vec3::Z).unwrap();
        let applied = solution.rotation.mul_vec3(aim.forward());
        assert!((applied - solution.achieved).length() < EPS, "applied {applied:?}");
        let expected = (solution.delta * current).normalize();
        assert!(expected.abs_diff_eq(solution.rotation, 1.0e-6));
    }

    #[test]
    fn custom_axes_change_the_frame() {
        let aim = Aim::new(0.0, 0.0)
            .unwrap()
            .with_axes(Vec3::X, Vec3::Z)
            .unwrap();
        let solution = aim.solve(Quat::IDENTITY, Vec3::X).unwrap();
        assert!(!solution.clamped);
        assert!((solution.achieved - Vec3::X).length() < EPS);
        let right = aim.right();
        assert!((right.length() - 1.0).abs() < EPS);
        assert!(right.dot(aim.forward()).abs() < EPS);
    }

    #[test]
    fn axes_validation_rejects_parallel_input() {
        assert!(Aim::new(0.0, 0.0).unwrap().with_axes(Vec3::Z, Vec3::Z).is_err());
        assert!(Aim::new(0.0, 0.0).unwrap().with_axes(Vec3::ZERO, Vec3::Y).is_err());
        assert!(Aim::new(-1.0, 0.0).is_err());
        assert!(Aim::new(0.0, 2.0).is_err());
        assert!(Aim::new(f32::NAN, 0.0).is_err());
    }

    #[test]
    fn non_finite_and_degenerate_targets_are_rejected() {
        let aim = solver();
        assert!(matches!(
            aim.solve(Quat::IDENTITY, Vec3::new(f32::NAN, 0.0, 0.0)),
            Err(IkError::NonFinite { field: "aim target" })
        ));
        assert!(matches!(
            aim.solve(Quat::IDENTITY, Vec3::ZERO),
            Err(IkError::DegenerateDirection { field: "aim target" })
        ));
        assert!(matches!(
            aim.solve(Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0), Vec3::Z),
            Err(IkError::NonFinite { field: "aim rotation" })
        ));
    }

    #[test]
    fn solve_is_bit_deterministic() {
        let aim = solver();
        let current = Quat::from_axis_angle(Vec3::new(0.2, 1.0, 0.1), 0.7);
        let first = aim.solve(current, Vec3::new(0.3, 0.4, 0.5)).unwrap();
        for _ in 0..3 {
            let again = aim.solve(current, Vec3::new(0.3, 0.4, 0.5)).unwrap();
            assert_eq!(
                first.rotation.to_array().map(f32::to_bits),
                again.rotation.to_array().map(f32::to_bits)
            );
            assert_eq!(first.yaw.to_bits(), again.yaw.to_bits());
        }
    }

    #[test]
    fn solve_pose_aims_a_bone_at_a_position() {
        use prism_anim_core::{Joint, JointTransform};
        let skeleton = match Skeleton::new(vec![
            Joint::new(None, "neck", JointTransform::IDENTITY),
            Joint::new(
                Some(JointIndex::new(0)),
                "head",
                JointTransform::from_parts(Vec3::new(0.0, 0.1, 0.0), Quat::IDENTITY, Vec3::ONE),
            ),
        ]) {
            Ok(skeleton) => skeleton,
            Err(error) => panic!("skeleton rejected: {error:?}"),
        };
        let mut pose = Pose::from_skeleton(&skeleton);
        let aim = Aim::new(core::f32::consts::PI, core::f32::consts::FRAC_PI_2).unwrap();
        let solution = aim
            .solve_pose(&mut pose, &skeleton, JointIndex::new(0), Vec3::new(0.0, 0.1, 2.0))
            .unwrap();
        assert!(solution.error < EPS, "error {}", solution.error);
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let forward = model.rotation(JointIndex::new(0)).unwrap().mul_vec3(aim.forward());
        // The bone now points *at* the target position, not at +Z.
        let expected = Vec3::new(0.0, 0.1, 2.0).normalize_or_zero();
        assert!((forward - expected).length() < EPS, "forward {forward:?}");
        let local = pose.get(JointIndex::new(0)).unwrap();
        assert_eq!(local.translation.to_array(), Vec3::ZERO.to_array());
        assert_eq!(local.scale.to_array(), Vec3::ONE.to_array());
    }

    #[test]
    fn solve_pose_rejects_a_target_on_the_bone() {
        use prism_anim_core::{Joint, JointTransform};
        let skeleton = match Skeleton::new(vec![Joint::new(
            None,
            "neck",
            JointTransform::IDENTITY,
        )]) {
            Ok(skeleton) => skeleton,
            Err(error) => panic!("skeleton rejected: {error:?}"),
        };
        let mut pose = Pose::from_skeleton(&skeleton);
        let aim = Aim::new(1.0, 1.0).unwrap();
        assert!(matches!(
            aim.solve_pose(&mut pose, &skeleton, JointIndex::new(0), Vec3::ZERO),
            Err(IkError::DegenerateDirection { .. })
        ));
    }
}
