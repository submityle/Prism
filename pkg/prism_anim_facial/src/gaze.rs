//! Eyes: gaze targeting, convergence and deterministic micro-saccades.
//!
//! A gaze solve takes the head frame and a world point, and produces one
//! [`EyeAngles`] pair. Each eye aims at the target independently, which is what
//! gives convergence "for free": both eyes rotate toward the point, so their
//! axes intersect at it. The axes are then clamped to the eye's cone
//! ([`EyeLimits`]), so an impossible target saturates the eye instead of
//! rotating it through the skull.
//!
//! [`SaccadeDriver`] adds the small involuntary jitter that keeps a stare from
//! looking dead. It is a pure function of `(seed, tick)`: the schedule is
//! derived by hashing the epoch index, never from an `RNG` object, so a replay
//! or a remote peer reproduces it exactly.

use prism_anim_core::{JointIndex, Tick};
use prism_math::{ops, Quat, Vec3};

use crate::error::FaceError;
use crate::util::{clamp_unit, hash2, smoothstep, unit_from_hash};

/// The head-local frame a gaze solve is expressed in.
///
/// `forward` and `up` are orthonormalised on construction (Gram-Schmidt);
/// [`HeadFrame::right`] is derived as `up × forward`, completing a right-handed
/// basis. A degenerate frame is rejected rather than silently producing a
/// random roll.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadFrame {
    origin: Vec3,
    forward: Vec3,
    up: Vec3,
}

impl HeadFrame {
    /// Builds a sanitised head frame.
    ///
    /// Fails when any input is non-finite, either axis is (near) zero length,
    /// or `up` is (near) parallel to `forward`.
    pub fn new(origin: Vec3, forward: Vec3, up: Vec3) -> Result<Self, FaceError> {
        if !origin.is_finite() || !forward.is_finite() || !up.is_finite() {
            return Err(FaceError::InvalidHeadFrame);
        }
        if forward.length_squared() <= 1.0e-12 {
            return Err(FaceError::InvalidHeadFrame);
        }
        let forward = forward.normalize();
        let projected = up - forward * up.dot(forward);
        if projected.length_squared() <= 1.0e-12 {
            return Err(FaceError::InvalidHeadFrame);
        }
        Ok(Self {
            origin,
            forward,
            up: projected.normalize(),
        })
    }

    /// Head origin in world space (the midpoint between the eyes).
    pub const fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Normalised forward axis.
    pub const fn forward(&self) -> Vec3 {
        self.forward
    }

    /// Normalised up axis, orthogonal to [`HeadFrame::forward`].
    pub const fn up(&self) -> Vec3 {
        self.up
    }

    /// Normalised right axis (`up × forward`).
    pub fn right(&self) -> Vec3 {
        self.up.cross(self.forward)
    }
}

/// Angular limits of one eye, in degrees.
///
/// Yaw is positive toward the head's right, pitch positive upward. Each axis
/// is clamped independently, so the reachable region is the rectangle
/// `[-max_yaw, +max_yaw] × [-max_pitch, +max_pitch]`; the cone that
/// circumscribes it has half-angle `hypot(max_yaw, max_pitch)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeLimits {
    max_yaw_deg: f32,
    max_pitch_deg: f32,
}

impl EyeLimits {
    /// A conservative default for a human eye (`25°` yaw, `15°` pitch).
    pub const DEFAULT: Self = Self {
        max_yaw_deg: 25.0,
        max_pitch_deg: 15.0,
    };

    /// Validates a limit pair; both must be finite and inside `(0, 90]`.
    pub fn new(max_yaw_deg: f32, max_pitch_deg: f32) -> Result<Self, FaceError> {
        let ok = |value: f32| value.is_finite() && value > 0.0 && value <= 90.0;
        if !ok(max_yaw_deg) || !ok(max_pitch_deg) {
            return Err(FaceError::InvalidEyeLimit);
        }
        Ok(Self {
            max_yaw_deg,
            max_pitch_deg,
        })
    }

    /// Yaw limit in degrees.
    pub const fn max_yaw_deg(&self) -> f32 {
        self.max_yaw_deg
    }

    /// Pitch limit in degrees.
    pub const fn max_pitch_deg(&self) -> f32 {
        self.max_pitch_deg
    }

    /// Clamps a requested eye rotation into the cone.
    pub fn clamp(&self, angles: EyeAngles) -> EyeAngles {
        let yaw_limit = self.max_yaw_deg * DEG_TO_RAD;
        let pitch_limit = self.max_pitch_deg * DEG_TO_RAD;
        EyeAngles {
            yaw: angles.yaw.clamp(-yaw_limit, yaw_limit),
            pitch: angles.pitch.clamp(-pitch_limit, pitch_limit),
        }
    }
}

impl Default for EyeLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

const DEG_TO_RAD: f32 = core::f32::consts::PI / 180.0;
const RAD_TO_DEG: f32 = 180.0 / core::f32::consts::PI;

/// One eye's rotation in the head frame, in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeAngles {
    /// Yaw around the head's up axis; positive is toward the head's right.
    pub yaw: f32,
    /// Pitch around the head's right axis; positive looks up.
    pub pitch: f32,
}

impl EyeAngles {
    /// Straight ahead.
    pub const ZERO: Self = Self {
        yaw: 0.0,
        pitch: 0.0,
    };

    /// Builds an angle pair from radians.
    pub const fn new(yaw: f32, pitch: f32) -> Self {
        Self { yaw, pitch }
    }

    /// Yaw in degrees.
    pub fn yaw_deg(&self) -> f32 {
        self.yaw * RAD_TO_DEG
    }

    /// Pitch in degrees.
    pub fn pitch_deg(&self) -> f32 {
        self.pitch * RAD_TO_DEG
    }

    /// Local rotation for this eye: yaw about the head's up axis, then pitch
    /// about its right axis.
    ///
    /// A positive pitch is a look *up*, which is a negative rotation about the
    /// right axis in a right-handed frame.
    pub fn to_quat(&self, frame: &HeadFrame) -> Quat {
        let yaw = Quat::from_axis_angle(frame.up(), self.yaw);
        let pitch = Quat::from_axis_angle(frame.right(), -self.pitch);
        yaw * pitch
    }
}

impl EyeAngles {
    /// `true` when both components are finite.
    pub fn is_finite(&self) -> bool {
        self.yaw.is_finite() && self.pitch.is_finite()
    }
}

/// Which eye a joint handle belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EyeSide {
    /// The character's left eye (negative right axis).
    Left,
    /// The character's right eye (positive right axis).
    Right,
}

impl EyeSide {
    /// Signed offset multiplier along the head's right axis.
    pub const fn offset_sign(self) -> f32 {
        match self {
            Self::Left => -1.0,
            Self::Right => 1.0,
        }
    }

    /// The opposite eye.
    pub const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

/// An eye rig: which joints to drive and how far apart the eyes sit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeRig {
    left: JointIndex,
    right: Option<JointIndex>,
    separation: f32,
    limits: EyeLimits,
}

impl EyeRig {
    /// Builds an eye rig.
    ///
    /// `separation` is the inter-pupil distance in the same units as the head
    /// frame; it may be `0` (a mono camera) but must be finite and
    /// non-negative. `right = None` means the rig is monocular.
    pub fn new(
        left: JointIndex,
        right: Option<JointIndex>,
        separation: f32,
        limits: EyeLimits,
    ) -> Result<Self, FaceError> {
        if !separation.is_finite() || separation < 0.0 {
            return Err(FaceError::InvalidEyeLimit);
        }
        Ok(Self {
            left,
            right,
            separation,
            limits,
        })
    }

    /// Joint of the left eye.
    pub const fn left(&self) -> JointIndex {
        self.left
    }

    /// Joint of the right eye, `None` for a monocular rig.
    pub const fn right(&self) -> Option<JointIndex> {
        self.right
    }

    /// Inter-pupil distance.
    pub const fn separation(&self) -> f32 {
        self.separation
    }

    /// Per-eye angular limits.
    pub const fn limits(&self) -> EyeLimits {
        self.limits
    }

    /// Joint for `side`, mirroring the left joint for a monocular rig.
    pub const fn joint(&self, side: EyeSide) -> JointIndex {
        match (side, self.right) {
            (EyeSide::Right, Some(joint)) => joint,
            _ => self.left,
        }
    }

    /// Eye centre for `side` in head-local space (relative to the head
    /// origin), before any rotation.
    pub fn eye_offset(&self, side: EyeSide) -> Vec3 {
        Vec3::new(side.offset_sign() * self.separation * 0.5, 0.0, 0.0)
    }
}

/// Result of one gaze solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GazeSolution {
    /// Clamped left-eye rotation.
    pub left: EyeAngles,
    /// Clamped right-eye rotation (equal to `left` for a monocular rig).
    pub right: EyeAngles,
    /// Angle between the two eye axes, in degrees (`0` for monocular).
    pub convergence_deg: f32,
    /// Distance from the head origin to the target, in head units.
    pub distance: f32,
}

/// Stateless gaze solver: head frame plus a point, clamped to the eye cone.
#[derive(Clone, Copy, Debug, Default)]
pub struct GazeSolver;

impl GazeSolver {
    /// Solves both eyes toward `target`.
    ///
    /// Fails on a non-finite target. A target at (or within `1e-6` of) an eye
    /// centre yields zero angles for that eye instead of a `NaN` direction.
    pub fn solve(
        eye_rig: &EyeRig,
        head: &HeadFrame,
        target: Vec3,
    ) -> Result<GazeSolution, FaceError> {
        if !target.is_finite() {
            return Err(FaceError::NonFiniteTarget);
        }
        let origin = head.origin();
        let right_axis = head.right();
        let (left_origin, right_origin) = match eye_rig.right {
            Some(_) => (
                origin + right_axis * (eye_rig.separation * -0.5),
                origin + right_axis * (eye_rig.separation * 0.5),
            ),
            None => (origin, origin),
        };

        let (left_requested, _left_distance) = angles_to(head, left_origin, target);
        let (right_requested, _right_distance) = angles_to(head, right_origin, target);
        let left = eye_rig.limits.clamp(left_requested);
        let right = if eye_rig.right.is_some() {
            eye_rig.limits.clamp(right_requested)
        } else {
            left
        };

        let convergence_deg = if eye_rig.right.is_some() {
            let a = (target - left_origin).normalize_or_zero();
            let b = (target - right_origin).normalize_or_zero();
            let cosine = a.dot(b).clamp(-1.0, 1.0);
            ops::acos(cosine) * RAD_TO_DEG
        } else {
            0.0
        };

        Ok(GazeSolution {
            left,
            right,
            convergence_deg,
            distance: (target - origin).length(),
        })
    }
}

/// Direction from `eye_origin` to `target`, expressed as head-local angles.
fn angles_to(head: &HeadFrame, eye_origin: Vec3, target: Vec3) -> (EyeAngles, f32) {
    let to_target = target - eye_origin;
    let distance = to_target.length();
    if !distance.is_finite() || distance <= 1.0e-6 {
        return (EyeAngles::ZERO, 0.0);
    }
    let direction = to_target * (1.0 / distance);
    let yaw = ops::atan2(direction.dot(head.right()), direction.dot(head.forward()));
    let pitch = ops::asin(direction.dot(head.up()).clamp(-1.0, 1.0));
    (
        EyeAngles {
            yaw,
            pitch,
        },
        distance,
    )
}

/// One micro-saccade sample, in degrees relative to the gaze direction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Saccade {
    /// Horizontal offset in degrees.
    pub yaw_deg: f32,
    /// Vertical offset in degrees.
    pub pitch_deg: f32,
    /// Epoch (fixation slot) the sample belongs to.
    pub epoch: i64,
}

/// Deterministic micro-saccade schedule.
///
/// Time is cut into fixed [`SaccadeDriver::hold`] slots. Each slot picks a new
/// offset by hashing `(seed, epoch)`; the first [`SaccadeDriver::blend`] ticks
/// of the slot crossfade from the previous offset with a smoothstep, so the
/// eye glides rather than teleporting. Sampling is pure: calling it with the
/// same tick always returns the same value, and negative ticks work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaccadeDriver {
    seed: u64,
    amplitude_deg: f32,
    hold: Tick,
    blend: Tick,
}

impl SaccadeDriver {
    /// Upper bound on the amplitude, in degrees; anything larger is a
    /// voluntary eye movement, not a micro-saccade.
    pub const MAX_AMPLITUDE_DEG: f32 = 5.0;

    /// Builds a schedule.
    ///
    /// `hold` must be positive and `blend` must satisfy
    /// `0 <= blend <= hold`.
    pub fn new(
        seed: u64,
        amplitude_deg: f32,
        hold: Tick,
        blend: Tick,
    ) -> Result<Self, FaceError> {
        let valid = amplitude_deg.is_finite()
            && (0.0..=Self::MAX_AMPLITUDE_DEG).contains(&amplitude_deg)
            && hold.raw() > 0
            && blend.raw() >= 0
            && blend.raw() <= hold.raw();
        if !valid {
            return Err(FaceError::InvalidEyeLimit);
        }
        Ok(Self {
            seed,
            amplitude_deg,
            hold,
            blend,
        })
    }

    /// Seed the schedule is derived from.
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Maximum offset magnitude in degrees.
    pub const fn amplitude_deg(&self) -> f32 {
        self.amplitude_deg
    }

    /// Length of one fixation slot.
    pub const fn hold(&self) -> Tick {
        self.hold
    }

    /// Crossfade length at the start of a slot.
    pub const fn blend(&self) -> Tick {
        self.blend
    }

    /// Offset for `tick`, in degrees.
    pub fn sample(&self, tick: Tick) -> Saccade {
        let hold = self.hold.raw().max(1);
        let epoch = tick.raw().div_euclid(hold);
        let local = tick.raw().rem_euclid(hold);
        let current = self.offset_at(epoch);
        let previous = self.offset_at(epoch - 1);
        let blend = self.blend.raw();
        let weight = if blend <= 0 {
            1.0
        } else {
            smoothstep(clamp_unit(local as f32 / blend as f32))
        };
        Saccade {
            yaw_deg: previous.0 + (current.0 - previous.0) * weight,
            pitch_deg: previous.1 + (current.1 - previous.1) * weight,
            epoch,
        }
    }

    /// Raw offset for an epoch, before crossfade.
    fn offset_at(&self, epoch: i64) -> (f32, f32) {
        let epoch_bits = epoch as u64;
        let horizontal = unit_from_hash(hash2(self.seed, epoch_bits));
        let vertical = unit_from_hash(hash2(self.seed ^ 0x5DEE_CE66_D1CE_4E5B, epoch_bits));
        let yaw = (horizontal * 2.0 - 1.0) * self.amplitude_deg;
        let pitch = (vertical * 2.0 - 1.0) * self.amplitude_deg * 0.6;
        (yaw, pitch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> HeadFrame {
        HeadFrame::new(Vec3::ZERO, Vec3::Z, Vec3::Y).unwrap()
    }

    fn rig(monocular: bool) -> EyeRig {
        let right = if monocular { None } else { Some(JointIndex::new(1)) };
        EyeRig::new(JointIndex::new(0), right, 0.064, EyeLimits::DEFAULT).unwrap()
    }

    #[test]
    fn degenerate_frames_are_rejected() {
        assert_eq!(
            HeadFrame::new(Vec3::ZERO, Vec3::ZERO, Vec3::Y).unwrap_err(),
            FaceError::InvalidHeadFrame
        );
        assert_eq!(
            HeadFrame::new(Vec3::ZERO, Vec3::Z, Vec3::Z * 2.0).unwrap_err(),
            FaceError::InvalidHeadFrame
        );
        assert_eq!(
            HeadFrame::new(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Z, Vec3::Y).unwrap_err(),
            FaceError::InvalidHeadFrame
        );
        let tilted = HeadFrame::new(Vec3::ZERO, Vec3::Z * 2.0, Vec3::new(0.0, 1.0, 1.0)).unwrap();
        assert!((tilted.forward() - Vec3::Z).length() < 1.0e-6);
        assert!(tilted.up().dot(tilted.forward()).abs() < 1.0e-6);
    }

    #[test]
    fn axes_map_to_angles() {
        let head = frame();
        let eye_rig = rig(false);
        let right = GazeSolver::solve(&eye_rig, &head, Vec3::new(2.0, 0.0, 10.0)).unwrap();
        assert!(right.left.yaw > 0.0);
        assert!(right.left.yaw_deg() < 25.0);
        assert!(right.left.pitch.abs() < 1.0e-6);

        // The left eye sits half a separation to the left of the head origin,
        // so "straight up" is a fraction of a degree to its right, and the two
        // eyes mirror that offset.
        let up = GazeSolver::solve(&eye_rig, &head, Vec3::new(0.0, 2.0, 10.0)).unwrap();
        assert!(up.left.pitch > 0.0);
        assert!(up.left.pitch_deg() <= 15.0);
        assert!(up.left.yaw > 0.0);
        assert!(up.left.yaw < 0.01);
        assert!((up.left.yaw + up.right.yaw).abs() < 1.0e-6);

        let left = GazeSolver::solve(&eye_rig, &head, Vec3::new(-10.0, 0.0, 10.0)).unwrap();
        assert!(left.left.yaw < 0.0);
    }

    #[test]
    fn cone_clamp_limits_extreme_targets() {
        let head = frame();
        let eye_rig = rig(false);
        let extreme = GazeSolver::solve(&eye_rig, &head, Vec3::new(1000.0, 1000.0, 1.0)).unwrap();
        assert!((extreme.left.yaw_deg().abs() - 25.0).abs() < 1.0e-4);
        assert!((extreme.left.pitch_deg().abs() - 15.0).abs() < 1.0e-4);
        assert!(extreme.right.yaw_deg().abs() <= 25.0);
        assert!(extreme.right.pitch_deg().abs() <= 15.0);

        // Behind the head: still clamped, never NaN.
        let behind = GazeSolver::solve(&eye_rig, &head, Vec3::new(0.0, 0.0, -5.0)).unwrap();
        assert!(behind.left.is_finite());
        assert!((behind.left.yaw_deg().abs() - 25.0).abs() < 1.0e-4);
    }

    #[test]
    fn convergence_matches_the_eye_triangle() {
        let head = frame();
        let eye_rig = rig(false);
        let solution = GazeSolver::solve(&eye_rig, &head, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        // 2 · atan((separation / 2) / distance).
        let expected = 2.0 * ops::atan(0.032 / 0.5) * RAD_TO_DEG;
        assert!(
            (solution.convergence_deg - expected).abs() < 0.05,
            "convergence {} vs {expected}",
            solution.convergence_deg
        );
        assert!((solution.distance - 0.5).abs() < 1.0e-5);
        // Both eyes aim inward: left eye looks right, right eye looks left.
        assert!(solution.left.yaw > 0.0);
        assert!(solution.right.yaw < 0.0);

        let mono = GazeSolver::solve(&rig(true), &head, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        assert_eq!(mono.convergence_deg, 0.0);
        assert_eq!(mono.left, mono.right);
    }

    #[test]
    fn quat_points_at_the_target() {
        let head = frame();
        let eye_rig = rig(false);
        let target = Vec3::new(0.3, 0.2, 1.0);
        let solution = GazeSolver::solve(&eye_rig, &head, target).unwrap();
        let left_origin = head.origin() + head.right() * (-eye_rig.separation() * 0.5);
        let expected = (target - left_origin).normalize();
        let rotated = solution.left.to_quat(&head) * Vec3::Z;
        assert!(
            (rotated - expected).length() < 1.0e-5,
            "rotated {rotated:?} vs {expected:?}"
        );
    }

    #[test]
    fn degenerate_targets_do_not_produce_nan() {
        let head = frame();
        let eye_rig = rig(false);
        // A target exactly at the left eye's own centre is degenerate for that
        // eye: zero angles, no NaN, and the other eye still aims at the point.
        let left_origin = head.origin() + head.right() * (-eye_rig.separation() * 0.5);
        let at_eye = GazeSolver::solve(&eye_rig, &head, left_origin).unwrap();
        assert_eq!(at_eye.left, EyeAngles::ZERO);
        assert!((at_eye.distance - 0.032).abs() < 1.0e-6);
        assert!(at_eye.right.yaw < 0.0);
        assert!(at_eye.right.is_finite());
        assert_eq!(
            GazeSolver::solve(&eye_rig, &head, Vec3::new(f32::NAN, 0.0, 1.0)).unwrap_err(),
            FaceError::NonFiniteTarget
        );
    }

    #[test]
    fn limits_validate() {
        assert_eq!(EyeLimits::new(0.0, 10.0).unwrap_err(), FaceError::InvalidEyeLimit);
        assert_eq!(EyeLimits::new(91.0, 10.0).unwrap_err(), FaceError::InvalidEyeLimit);
        assert_eq!(
            EyeRig::new(JointIndex::new(0), None, -1.0, EyeLimits::DEFAULT).unwrap_err(),
            FaceError::InvalidEyeLimit
        );
        let limits = EyeLimits::DEFAULT;
        let clamped = limits.clamp(EyeAngles::new(1.0, 1.0));
        assert!((clamped.yaw_deg() - 25.0).abs() < 1.0e-5);
        assert!((clamped.pitch_deg() - 15.0).abs() < 1.0e-5);
    }

    #[test]
    fn saccades_are_deterministic_and_bounded() {
        let driver =
            SaccadeDriver::new(7, 1.5, Tick::new(400_000), Tick::new(60_000)).unwrap();
        for tick in [-1_000_000i64, 0, 1, 400_000, 8_000_001] {
            let tick = Tick::new(tick);
            let a = driver.sample(tick);
            let b = driver.sample(tick);
            assert_eq!(a, b);
            assert!(a.yaw_deg.abs() <= 1.5 + 1.0e-5);
            assert!(a.pitch_deg.abs() <= 0.9 + 1.0e-5);
        }
        let other = SaccadeDriver::new(8, 1.5, Tick::new(400_000), Tick::new(60_000)).unwrap();
        assert_ne!(driver.sample(Tick::new(400_000)), other.sample(Tick::new(400_000)));

        // Crossfade: no step larger than the amplitude change scaled by a
        // smoothstep sampled at one tick, so the sample is C0 continuous.
        let mut previous = driver.sample(Tick::ZERO);
        let mut max_step = 0.0f32;
        for tick in 1..=800_000i64 {
            let sample = driver.sample(Tick::new(tick));
            max_step = max_step.max((sample.yaw_deg - previous.yaw_deg).abs());
            previous = sample;
        }
        assert!(max_step < 0.02, "max saccade step {max_step}");
    }

    #[test]
    fn saccade_parameters_validate() {
        assert_eq!(
            SaccadeDriver::new(0, 10.0, Tick::new(1), Tick::ZERO).unwrap_err(),
            FaceError::InvalidEyeLimit
        );
        assert_eq!(
            SaccadeDriver::new(0, 1.0, Tick::ZERO, Tick::ZERO).unwrap_err(),
            FaceError::InvalidEyeLimit
        );
        assert_eq!(
            SaccadeDriver::new(0, 1.0, Tick::new(10), Tick::new(11)).unwrap_err(),
            FaceError::InvalidEyeLimit
        );
        let zero =
            SaccadeDriver::new(0, 0.0, Tick::new(10), Tick::ZERO).unwrap();
        assert_eq!(zero.sample(Tick::new(1234)).yaw_deg, 0.0);
    }
}
