//! Analytic two-bone IK (law of cosines) for a `root -> mid -> end` chain.
//!
//! Used for elbows, knees and every other 2-segment limb where an iterative
//! solver is overkill and non-deterministic. The chain is solved *in the plane*
//! spanned by the aim direction and the pole vector, which makes the result
//! continuous in every input except the documented singularity where the pole
//! is exactly parallel to the aim.
//!
//! # Invariants
//!
//! - No non-finite position or quaternion ever leaves this module: a target
//!   beyond reach lands exactly on the reach sphere, a target inside the limb
//!   lands on the minimum-reach sphere, and a degenerate pole falls back to a
//!   deterministic perpendicular of the aim direction.
//! - [`TwoBoneIk::solve`] is pure geometry; [`TwoBoneIk::solve_pose`] writes
//!   **rotations only**. Translations and scales of the pose are untouched, so
//!   the chain cannot drift off its parent.
//! - `end_error` is measured against the *requested* target, so an unreachable
//!   target reports the residual instead of hiding the clamp.
//! - Two calls with bit-identical input produce bit-identical output: the maths
//!   is a fixed order of scalar operations with no data-dependent reductions.

use prism_anim_core::{JointIndex, Pose, Skeleton};
use prism_math::{Quat, Vec3, ops};

use crate::error::{IkError, IkResult};
use crate::math::{
    finite_vec3, normalize_or, rotation_between, safe_normalize, any_perpendicular,
};
use crate::space::{ModelSpace, local_delta_to_parent_space};

/// Shortest bone length (metres) the solver accepts; below this a bone has no
/// usable direction and the law of cosines divides by ~0.
pub const MIN_BONE_LENGTH: f32 = 1.0e-5;

/// Distance comparison slack (metres) used for the `*_clamped` flags.
const LENGTH_EPS: f32 = 1.0e-6;

/// Smallest root-to-target projection used to keep the cosine solve finite
/// when the target coincides with the root joint.
const MIN_PROJECTION: f32 = 1.0e-5;

/// A hinge band for the mid joint, in radians of flexion.
///
/// Flexion is measured from the straight limb: `0.0` is a fully extended chain
/// and `pi` is fully folded. A knee might use `[0.0, 2.6]`, an elbow
/// `[0.0, 2.62]`, and a mechanism that must never hyper-extend `[0.0, pi]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendLimit {
    min: f32,
    max: f32,
}

impl BendLimit {
    /// Creates a bend band, validating that `0 <= min <= max <= pi`.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for non-finite input and [`IkError::InvalidLimit`]
    /// for a negative, inverted or out-of-domain band.
    pub fn new(min: f32, max: f32) -> IkResult<Self> {
        if !min.is_finite() || !max.is_finite() {
            return Err(IkError::non_finite("bend limit"));
        }
        if min < 0.0 || max > core::f32::consts::PI || min > max {
            return Err(IkError::InvalidLimit { what: "bend" });
        }
        Ok(Self { min, max })
    }

    /// The straightest allowed flexion (the smallest bend).
    pub const fn min(self) -> f32 {
        self.min
    }

    /// The most folded allowed flexion (the largest bend).
    pub const fn max(self) -> f32 {
        self.max
    }
}

/// Bone lengths of a two-bone limb.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimbLengths {
    upper: f32,
    lower: f32,
}

impl LimbLengths {
    /// Creates lengths for the `root -> mid` (`upper`) and `mid -> end`
    /// (`lower`) bones.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for non-finite input, [`IkError::DegenerateLimb`]
    /// when either bone is shorter than [`MIN_BONE_LENGTH`].
    pub fn new(upper: f32, lower: f32) -> IkResult<Self> {
        if !upper.is_finite() || !lower.is_finite() {
            return Err(IkError::non_finite("limb length"));
        }
        if upper < MIN_BONE_LENGTH || lower < MIN_BONE_LENGTH {
            return Err(IkError::DegenerateLimb);
        }
        Ok(Self { upper, lower })
    }

    /// Derives the lengths from the current model-space joint positions.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] for non-finite positions and
    /// [`IkError::DegenerateBone`] naming the head of a collapsed bone.
    pub fn from_positions(root: Vec3, mid: Vec3, end: Vec3) -> IkResult<Self> {
        if !finite_vec3(root) || !finite_vec3(mid) || !finite_vec3(end) {
            return Err(IkError::non_finite("joint position"));
        }
        let upper = (mid - root).length();
        let lower = (end - mid).length();
        if !upper.is_finite() || upper < MIN_BONE_LENGTH {
            return Err(IkError::DegenerateBone {
                joint: JointIndex::new(0),
            });
        }
        if !lower.is_finite() || lower < MIN_BONE_LENGTH {
            return Err(IkError::DegenerateBone {
                joint: JointIndex::new(1),
            });
        }
        Ok(Self { upper, lower })
    }

    /// Length of the `root -> mid` bone.
    pub const fn upper(self) -> f32 {
        self.upper
    }

    /// Length of the `mid -> end` bone.
    pub const fn lower(self) -> f32 {
        self.lower
    }

    /// Closest the end effector can get to the root (`|upper - lower|`).
    pub fn min_reach(self) -> f32 {
        (self.upper - self.lower).abs()
    }

    /// Furthest the end effector can get from the root (`upper + lower`).
    pub fn max_reach(self) -> f32 {
        self.upper + self.lower
    }

    /// Root-to-end distance when the mid joint is flexed by `bend` radians.
    pub fn chord_at_bend(self, bend: f32) -> f32 {
        let interior = core::f32::consts::PI - bend;
        let squared = self.upper * self.upper + self.lower * self.lower
            - 2.0 * self.upper * self.lower * ops::cos(interior);
        squared.max(0.0).sqrt()
    }
}

/// Result of a two-bone solve, in model space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkSolution {
    /// Achieved root joint position (unchanged; the root is the pivot).
    pub root: Vec3,
    /// Achieved mid joint position.
    pub mid: Vec3,
    /// Achieved end joint position.
    pub end: Vec3,
    /// Model-space rotation applied at the root joint, relative to the pose the
    /// solver was given. [`Quat::IDENTITY`] for the pure-geometry [`TwoBoneIk::solve`].
    pub root_delta: Quat,
    /// Additional model-space rotation applied at the mid joint.
    pub mid_delta: Quat,
    /// Distance from the achieved end effector to the requested target.
    pub end_error: f32,
    /// Distance from the root to the requested target.
    pub requested_distance: f32,
    /// Distance from the root to the achieved end effector.
    pub achieved_distance: f32,
    /// Achieved flexion of the mid joint, in radians from straight.
    pub bend_angle: f32,
    /// `true` when the target was clamped onto the reachable sphere.
    pub reach_clamped: bool,
    /// `true` when the bend limit (not the reach geometry) moved the target.
    pub bend_clamped: bool,
}

/// Analytic two-bone solver with an optional mid-joint hinge band.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TwoBoneIk {
    bend: Option<BendLimit>,
}

impl TwoBoneIk {
    /// Creates an unconstrained solver (any bend in `[0, pi]` is allowed).
    pub const fn new() -> Self {
        Self { bend: None }
    }

    /// Configures the mid-joint hinge band (builder).
    pub const fn with_bend_limit(mut self, limit: BendLimit) -> Self {
        self.bend = Some(limit);
        self
    }

    /// The configured hinge band, if any.
    pub const fn bend_limit(&self) -> Option<BendLimit> {
        self.bend
    }

    /// Solves the chain geometrically.
    ///
    /// `pole` is a **direction** (not a position) in the same space as `root` and
    /// `target`; it selects which side of the aim axis the mid joint bends
    /// towards. A zero-length pole falls back to a deterministic perpendicular.
    ///
    /// # Errors
    ///
    /// [`IkError::NonFinite`] when `root`, `target` or `pole` is not finite.
    pub fn solve(
        &self,
        lengths: LimbLengths,
        root: Vec3,
        target: Vec3,
        pole: Vec3,
    ) -> IkResult<IkSolution> {
        if !finite_vec3(root) {
            return Err(IkError::non_finite("root"));
        }
        if !finite_vec3(target) {
            return Err(IkError::non_finite("target"));
        }
        if !finite_vec3(pole) {
            return Err(IkError::non_finite("pole"));
        }
        let offset = target - root;
        let requested_distance = offset.length();
        if !requested_distance.is_finite() {
            return Err(IkError::non_finite("target distance"));
        }
        // A target sitting on the root has no direction of its own; borrow the
        // pole, then the world up, so the result stays deterministic.
        let aim = normalize_or(offset, pole);

        let geometric_lo = lengths.min_reach().max(MIN_PROJECTION);
        let geometric_hi = lengths.max_reach();
        let requested_geometric = requested_distance.clamp(geometric_lo, geometric_hi);
        let reach_clamped = (requested_distance - requested_geometric).abs() > LENGTH_EPS;

        let (mut lo, mut hi) = match self.bend {
            None => (geometric_lo, geometric_hi),
            Some(limit) => (
                lengths.chord_at_bend(limit.max()),
                lengths.chord_at_bend(limit.min()),
            ),
        };
        lo = lo.max(geometric_lo);
        hi = hi.min(geometric_hi);
        if lo > hi {
            // Contradictory band (only possible with a hand-built limit): fold
            // it to a single point instead of producing an inverted range.
            let middle = 0.5 * (lo + hi);
            lo = middle;
            hi = middle;
        }
        let distance = requested_geometric.clamp(lo, hi);
        let bend_clamped = (requested_geometric - distance).abs() > LENGTH_EPS;

        let upper = lengths.upper();
        let lower = lengths.lower();
        let cosine = ((upper * upper + distance * distance - lower * lower)
            / (2.0 * upper * distance))
            .clamp(-1.0, 1.0);
        let alpha = ops::acos(cosine);

        let pole_dir = safe_normalize(pole);
        let perpendicular = pole_dir
            .and_then(|pole_dir| safe_normalize(pole_dir - aim * aim.dot(pole_dir)))
            .unwrap_or_else(|| any_perpendicular(aim));

        let mid_direction = aim * ops::cos(alpha) + perpendicular * ops::sin(alpha);
        let mid = root + mid_direction * upper;
        let end = root + aim * distance;
        let interior = ops::acos(
            ((upper * upper + lower * lower - distance * distance) / (2.0 * upper * lower))
                .clamp(-1.0, 1.0),
        );

        Ok(IkSolution {
            root,
            mid,
            end,
            root_delta: Quat::IDENTITY,
            mid_delta: Quat::IDENTITY,
            end_error: (end - target).length(),
            requested_distance,
            achieved_distance: distance,
            bend_angle: core::f32::consts::PI - interior,
            reach_clamped,
            bend_clamped,
        })
    }

    /// Solves the chain inside `pose` and writes the resulting local rotations.
    ///
    /// The chain must be `[root, mid, end]` with `mid` the child of `root` and
    /// `end` the child of `mid`. Only rotations are written: the translation and
    /// scale of every joint stay bit-identical, which is what keeps the limb
    /// attached to its parent under retargeting and additive layers.
    ///
    /// The `end` joint's own local rotation is left untouched, so its world
    /// orientation inherits the accumulated chain rotation — the standard
    /// behaviour for hands and feet. Callers that need a world-locked end
    /// orientation counter-rotate it afterwards.
    ///
    /// # Errors
    ///
    /// [`IkError::JointOutOfRange`], [`IkError::NotAChain`],
    /// [`IkError::PoseTooSmall`], [`IkError::DegenerateBone`] and
    /// [`IkError::NonFinite`] as applicable.
    pub fn solve_pose(
        &self,
        pose: &mut Pose,
        skeleton: &Skeleton,
        chain: [JointIndex; 3],
        target: Vec3,
        pole: Vec3,
    ) -> IkResult<IkSolution> {
        let [root_joint, mid_joint, end_joint] = chain;
        for joint in chain {
            if skeleton.joint(joint).is_none() {
                return Err(IkError::JointOutOfRange { joint });
            }
        }
        if skeleton.parent(mid_joint) != Some(root_joint) {
            return Err(IkError::NotAChain { joint: mid_joint });
        }
        if skeleton.parent(end_joint) != Some(mid_joint) {
            return Err(IkError::NotAChain { joint: end_joint });
        }

        let model = ModelSpace::from_pose(skeleton, pose)?;
        let root_position = model.position(root_joint)?;
        let mid_position = model.position(mid_joint)?;
        let end_position = model.position(end_joint)?;
        let lengths = LimbLengths::from_positions(root_position, mid_position, end_position)?;
        let mut solution = self.solve(lengths, root_position, target, pole)?;

        let root_parent = match skeleton.parent(root_joint) {
            Some(parent) => model.rotation(parent)?,
            None => Quat::IDENTITY,
        };
        let root_local = pose
            .get(root_joint)
            .ok_or(IkError::JointOutOfRange { joint: root_joint })?;
        let root_delta = rotation_between(mid_position - root_position, solution.mid - root_position);
        let new_root_local =
            local_delta_to_parent_space(root_parent, root_delta, root_local.rotation);
        if !pose.set(
            root_joint,
            prism_anim_core::JointTransform {
                rotation: new_root_local,
                ..root_local
            },
        ) {
            return Err(IkError::JointOutOfRange { joint: root_joint });
        }

        let mid_parent = (root_parent * new_root_local).normalize();
        let mid_local = pose
            .get(mid_joint)
            .ok_or(IkError::JointOutOfRange { joint: mid_joint })?;
        let mid_delta = rotation_between(
            root_delta.mul_vec3(end_position - mid_position),
            solution.end - solution.mid,
        );
        let new_mid_local = local_delta_to_parent_space(mid_parent, mid_delta, mid_local.rotation);
        if !pose.set(
            mid_joint,
            prism_anim_core::JointTransform {
                rotation: new_mid_local,
                ..mid_local
            },
        ) {
            return Err(IkError::JointOutOfRange { joint: mid_joint });
        }

        // Re-evaluate rather than trusting the closed form: the reported error
        // must be the error the pose actually carries.
        let achieved = ModelSpace::from_pose(skeleton, pose)?;
        let achieved_end = achieved.position(end_joint)?;
        solution.root_delta = root_delta;
        solution.mid_delta = mid_delta;
        solution.end = achieved_end;
        solution.end_error = (achieved_end - target).length();
        Ok(solution)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lengths() -> LimbLengths {
        LimbLengths::new(0.5, 0.5).unwrap()
    }

    fn skeleton_chain() -> Skeleton {
        use prism_anim_core::{Joint, JointTransform};
        let root = Joint::new(None, "root", JointTransform::IDENTITY);
        let mid = Joint::new(
            Some(JointIndex::new(0)),
            "mid",
            JointTransform::from_parts(Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY, Vec3::ONE),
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
    fn reachable_target_is_hit_exactly() {
        let target = Vec3::new(0.6, 0.5, 0.0);
        let solution = TwoBoneIk::new()
            .solve(lengths(), Vec3::ZERO, target, Vec3::Z)
            .unwrap();
        assert!(solution.end_error < 1.0e-5, "error {}", solution.end_error);
        assert!(!solution.reach_clamped);
        assert!((solution.achieved_distance - target.length()).abs() < 1.0e-5);
    }

    #[test]
    fn unreachable_target_stays_on_the_reach_sphere() {
        let target = Vec3::new(3.0, 0.0, 0.0);
        let solution = TwoBoneIk::new()
            .solve(lengths(), Vec3::ZERO, target, Vec3::Z)
            .unwrap();
        assert!(solution.reach_clamped);
        let reach = (solution.end - Vec3::ZERO).length();
        assert!((reach - 1.0).abs() < 1.0e-5, "reach {reach}");
        let measured = (solution.end - target).length();
        assert!((measured - 2.0).abs() < 1.0e-5, "error {measured}");
        assert!((solution.end_error - measured).abs() < 1.0e-6);
        assert!(solution.end.is_finite());
        assert!(solution.bend_angle < 1.0e-4, "bend {}", solution.bend_angle);
    }

    #[test]
    fn target_at_the_root_does_not_nan() {
        let solution = TwoBoneIk::new()
            .solve(lengths(), Vec3::ZERO, Vec3::ZERO, Vec3::Z)
            .unwrap();
        assert!(solution.mid.is_finite());
        assert!(solution.end.is_finite());
        assert!(solution.end_error.is_finite());
        let reach = (solution.end - Vec3::ZERO).length();
        assert!(reach <= 2.0e-5, "reach {reach}");
        // Fully folded: the bones are parallel and opposite.
        assert!((solution.bend_angle - core::f32::consts::PI).abs() < 1.0e-3);
    }

    #[test]
    fn target_inside_the_limb_is_reachable() {
        let target = Vec3::new(0.05, 0.02, 0.0);
        let solution = TwoBoneIk::new()
            .solve(lengths(), Vec3::ZERO, target, Vec3::Z)
            .unwrap();
        assert!(solution.end_error < 1.0e-5);
        assert!(solution.mid.is_finite());
        let lower = (solution.end - solution.mid).length();
        assert!((lower - 0.5).abs() < 1.0e-5, "lower bone {lower}");
    }

    #[test]
    fn bend_limit_caps_max_flexion() {
        let limit = BendLimit::new(0.0, core::f32::consts::FRAC_PI_2).unwrap();
        let solver = TwoBoneIk::new().with_bend_limit(limit);
        // 0.2 m from the root needs ~157 deg of bend, well past the 90 deg cap.
        let target = Vec3::new(0.2, 0.0, 0.0);
        let solution = solver.solve(lengths(), Vec3::ZERO, target, Vec3::Z).unwrap();
        assert!(solution.bend_clamped);
        assert!(
            solution.bend_angle <= limit.max() + 1.0e-4,
            "bend {}",
            solution.bend_angle
        );
        assert!(
            (solution.bend_angle - limit.max()).abs() < 1.0e-4,
            "bend {}",
            solution.bend_angle
        );
        let expected = lengths().chord_at_bend(limit.max());
        assert!((solution.achieved_distance - expected).abs() < 1.0e-5);
    }

    #[test]
    fn bend_limit_forces_a_minimum_flexion() {
        let limit = BendLimit::new(0.5, core::f32::consts::PI).unwrap();
        let solver = TwoBoneIk::new().with_bend_limit(limit);
        let target = Vec3::new(0.99, 0.0, 0.0);
        let solution = solver.solve(lengths(), Vec3::ZERO, target, Vec3::Z).unwrap();
        assert!(solution.bend_clamped);
        assert!(
            solution.bend_angle >= limit.min() - 1.0e-4,
            "bend {}",
            solution.bend_angle
        );
        assert!((solution.achieved_distance - lengths().chord_at_bend(limit.min())).abs() < 1.0e-5);
    }

    #[test]
    fn pole_flip_is_continuous_around_the_axis() {
        let solver = TwoBoneIk::new();
        let target = Vec3::new(0.8, 0.0, 0.0);
        let aim = normalize_or(target, Vec3::Z);
        let mut previous_mid = Vec3::ZERO;
        let mut previous_end = Vec3::ZERO;
        let mut checked = 0;
        let steps = 64;
        for step in 0..=steps {
            // The pole picks the bend plane; it is genuinely undefined when it
            // is parallel to the aim axis (documented singularity), so start the
            // sweep off-axis and skip samples that land on the singularity.
            let angle = 0.5 + step as f32 / steps as f32 * core::f32::consts::TAU;
            let pole = Vec3::new(ops::cos(angle), ops::sin(angle), 0.0);
            let solution = solver.solve(lengths(), Vec3::ZERO, target, pole).unwrap();
            assert!(solution.end_error < 1.0e-5, "end error {}", solution.end_error);
            assert!(solution.mid.is_finite());
            let knee = (solution.mid - solution.root).length();
            assert!((knee - 0.5).abs() < 1.0e-5, "knee {knee}");
            if step > 0 && aim.dot(pole).abs() < 0.9 {
                let mid_step = (solution.mid - previous_mid).length();
                let end_step = (solution.end - previous_end).length();
                assert!(mid_step < 0.2, "pole sweep jumped {mid_step} at step {step}");
                assert!(end_step < 1.0e-4, "end effector moved {end_step}");
                checked += 1;
            }
            previous_mid = solution.mid;
            previous_end = solution.end;
        }
        assert!(checked > steps / 2, "continuity not actually exercised");
    }

    #[test]
    fn pole_is_perpendicular_and_inside_the_bone_lengths() {
        let solution = TwoBoneIk::new()
            .solve(
                LimbLengths::new(0.4, 0.3).unwrap(),
                Vec3::new(1.0, 2.0, 3.0),
                Vec3::new(1.6, 2.3, 3.4),
                Vec3::Y,
            )
            .unwrap();
        let upper = (solution.mid - solution.root).length();
        let lower = (solution.end - solution.mid).length();
        assert!((upper - 0.4).abs() < 1.0e-5, "upper {upper}");
        assert!((lower - 0.3).abs() < 1.0e-5, "lower {lower}");
        // The knee must sit on the pole side of the aim axis.
        let aim = normalize_or(solution.end - solution.root, Vec3::Y);
        let knee = normalize_or(solution.mid - solution.root, Vec3::Z);
        let lateral = knee - aim * aim.dot(knee);
        assert!(lateral.y > 0.0, "knee {knee:?} not toward +Y");
    }

    #[test]
    fn solve_is_bit_deterministic() {
        let solver = TwoBoneIk::new();
        let first = solver
            .solve(
                LimbLengths::new(0.31, 0.29).unwrap(),
                Vec3::new(0.1, 0.2, 0.3),
                Vec3::new(0.4, 0.1, 0.9),
                Vec3::new(-0.2, 0.7, 0.1),
            )
            .unwrap();
        for _ in 0..4 {
            let again = solver
                .solve(
                    LimbLengths::new(0.31, 0.29).unwrap(),
                    Vec3::new(0.1, 0.2, 0.3),
                    Vec3::new(0.4, 0.1, 0.9),
                    Vec3::new(-0.2, 0.7, 0.1),
                )
                .unwrap();
            assert_eq!(first.mid.to_array().map(f32::to_bits), again.mid.to_array().map(f32::to_bits));
            assert_eq!(
                first.end.to_array().map(f32::to_bits),
                again.end.to_array().map(f32::to_bits)
            );
        }
    }

    #[test]
    fn non_finite_inputs_are_rejected() {
        let solver = TwoBoneIk::new();
        let nan = Vec3::new(f32::NAN, 0.0, 0.0);
        assert!(matches!(
            solver.solve(lengths(), nan, Vec3::X, Vec3::Y),
            Err(IkError::NonFinite { field: "root" })
        ));
        assert!(matches!(
            solver.solve(lengths(), Vec3::ZERO, nan, Vec3::Y),
            Err(IkError::NonFinite { field: "target" })
        ));
        assert!(matches!(
            solver.solve(lengths(), Vec3::ZERO, Vec3::X, nan),
            Err(IkError::NonFinite { field: "pole" })
        ));
        assert!(LimbLengths::new(f32::INFINITY, 0.5).is_err());
        assert!(LimbLengths::new(0.0, 0.5).is_err());
    }

    #[test]
    fn degenerate_positions_are_rejected() {
        assert!(matches!(
            LimbLengths::from_positions(Vec3::ZERO, Vec3::ZERO, Vec3::X),
            Err(IkError::DegenerateBone { .. })
        ));
        assert!(matches!(
            LimbLengths::from_positions(Vec3::ZERO, Vec3::Y, Vec3::Y),
            Err(IkError::DegenerateBone { .. })
        ));
    }

    #[test]
    fn bend_limit_validates_its_band() {
        assert!(BendLimit::new(-0.1, 1.0).is_err());
        assert!(BendLimit::new(1.0, 0.5).is_err());
        assert!(BendLimit::new(0.0, 4.0).is_err());
        assert!(BendLimit::new(f32::NAN, 1.0).is_err());
        assert!(BendLimit::new(0.0, core::f32::consts::PI).is_ok());
    }

    #[test]
    fn solve_pose_writes_rotations_only() {
        let skeleton = skeleton_chain();
        let mut pose = Pose::from_skeleton(&skeleton);
        let before = pose.clone();
        let chain = [JointIndex::new(0), JointIndex::new(1), JointIndex::new(2)];
        let solution = TwoBoneIk::new()
            .solve_pose(
                &mut pose,
                &skeleton,
                chain,
                Vec3::new(0.4, 0.3, 0.0),
                Vec3::Z,
            )
            .unwrap();
        assert!(solution.end_error < 1.0e-4, "error {}", solution.end_error);
        for index in 0..3 {
            let joint = JointIndex::new(index);
            let old = before.get(joint).unwrap();
            let new = pose.get(joint).unwrap();
            assert_eq!(old.translation.to_array(), new.translation.to_array());
            assert_eq!(old.scale.to_array(), new.scale.to_array());
        }
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let end = model.position(chain[2]).unwrap();
        // The skeleton's chain points along +Y with a 1.0 reach; the target is
        // reachable, so the end effector must land on it.
        assert!((end - Vec3::new(0.4, 0.3, 0.0)).length() < 1.0e-4, "end {end:?}");
    }

    #[test]
    fn solve_pose_rejects_a_broken_chain() {
        let skeleton = skeleton_chain();
        let mut pose = Pose::from_skeleton(&skeleton);
        let bad = [JointIndex::new(0), JointIndex::new(2), JointIndex::new(1)];
        assert!(matches!(
            TwoBoneIk::new().solve_pose(&mut pose, &skeleton, bad, Vec3::X, Vec3::Y),
            Err(IkError::NotAChain { .. })
        ));
        let out_of_range = [JointIndex::new(0), JointIndex::new(1), JointIndex::new(9)];
        assert!(matches!(
            TwoBoneIk::new().solve_pose(&mut pose, &skeleton, out_of_range, Vec3::X, Vec3::Y),
            Err(IkError::JointOutOfRange { .. })
        ));
    }

    #[test]
    fn solve_pose_leaves_an_unreachable_target_on_the_shell() {
        let skeleton = skeleton_chain();
        let mut pose = Pose::from_skeleton(&skeleton);
        let chain = [JointIndex::new(0), JointIndex::new(1), JointIndex::new(2)];
        let solution = TwoBoneIk::new()
            .solve_pose(&mut pose, &skeleton, chain, Vec3::new(0.0, 5.0, 0.0), Vec3::Z)
            .unwrap();
        assert!(solution.root.is_finite());
        let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
        let end = model.position(chain[2]).unwrap();
        assert!((end.length() - 1.0).abs() < 1.0e-4, "reach {end:?}");
        assert!((solution.end_error - 4.0).abs() < 1.0e-3, "error {}", solution.end_error);
    }
}
