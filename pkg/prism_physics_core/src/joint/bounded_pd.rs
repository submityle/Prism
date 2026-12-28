//! Explicit generalized-force actuation, separate from an XPBD position motor.
//!
//! One law, three coordinate charts:
//!
//! * [`ScalarPd`] drives one generalized coordinate (a continuous hinge angle or
//!   a slider offset).
//! * [`AxisPd`] drives three components of a body-frame vector chart (the
//!   rotation vector of a spherical joint, the translation or rotation vector of
//!   a weld).
//! * [`BoundedPd::pose`] pairs two [`AxisPd`] laws into the six-axis pose drive
//!   of a fixed joint.
//!
//! Every chart evaluates the same effort law:
//! `clamp(k * (q_target - q) + c * (v_target - v), -cap, cap)`, applied per
//! component with that component's own cap. Both targets participate in the same
//! sample. This is distinct from [`JointDamping`](crate::joint::JointDamping),
//! which is integrated by a coupled backward-Euler pass. A solver samples this
//! law once before prediction and applies `effort * h` once per accepted
//! substep, independently of its position-iteration count.
//!
//! The charts match the ones the reduced-coordinate articulation uses, so a
//! reduced `JointMotor` on a spherical joint converts without changing the
//! meaning of its targets, gains or caps.

use glam::Vec3;

/// The coordinate chart a bounded-PD law drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundedPdChart {
    /// One continuous generalized coordinate.
    Scalar,
    /// Three body-frame rotation axes of a spherical joint.
    Angular,
    /// Six fixed-joint axes: anchor translation, then anchor rotation.
    Pose,
}

/// The sampled law of one chart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundedPdLaw {
    /// One continuous generalized coordinate.
    Scalar(ScalarPd),
    /// Three body-frame rotation axes.
    Angular(AxisPd),
    /// Anchor translation and rotation vectors of a weld.
    Pose {
        /// Translation law, in the first anchor frame.
        translation: AxisPd,
        /// Rotation-vector law, in the first anchor frame.
        rotation: AxisPd,
    },
}

/// A validated proportional-derivative actuator on one scalar coordinate.
///
/// Hinge coordinates are continuous radians, not principal angles; slider
/// coordinates are metres. Velocity targets are in the corresponding units per
/// second. Hard joint limits are independent constraints: this law never clamps
/// the target to the allowed coordinate interval.
///
/// This is an explicit force law, not an implicit/stable-PD integrator. A force
/// cap bounds actuation but does not guarantee stability for arbitrary gains and
/// timesteps. `INFINITY` explicitly opts out of the finite effort cap.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serialize",
    serde(try_from = "ScalarPdParameters", into = "ScalarPdParameters")
)]
pub struct ScalarPd {
    target_position: f64,
    target_velocity: f64,
    stiffness: f64,
    damping: f64,
    max_effort: f64,
}

impl ScalarPd {
    /// Constructs a policy. Negative caps are canonicalized to their absolute
    /// value, matching reduced-coordinate motor semantics. Zero disables motor
    /// effort; infinite caps are allowed deliberately.
    pub fn new(
        target_position: f64,
        target_velocity: f64,
        stiffness: f64,
        damping: f64,
        max_effort: f64,
    ) -> Result<Self, BoundedPdError> {
        if !target_position.is_finite() || !target_velocity.is_finite() {
            return Err(BoundedPdError::NonFiniteTarget);
        }
        if !stiffness.is_finite() || stiffness < 0.0 || !damping.is_finite() || damping < 0.0 {
            return Err(BoundedPdError::InvalidGain);
        }
        if max_effort.is_nan() {
            return Err(BoundedPdError::InvalidEffortLimit);
        }
        Ok(Self {
            target_position,
            target_velocity,
            stiffness,
            damping,
            max_effort: max_effort.abs(),
        })
    }

    #[must_use]
    pub const fn target_position(self) -> f64 {
        self.target_position
    }

    #[must_use]
    pub const fn target_velocity(self) -> f64 {
        self.target_velocity
    }

    #[must_use]
    pub const fn stiffness(self) -> f64 {
        self.stiffness
    }

    #[must_use]
    pub const fn damping(self) -> f64 {
        self.damping
    }

    #[must_use]
    pub const fn max_effort(self) -> f64 {
        self.max_effort
    }

    /// `clamp(k * (q_target - q) + c * (v_target - v), -cap, cap)`.
    ///
    /// Computing in f64 preserves the continuous hinge branch and avoids
    /// overflow in ordinary f32-authored gains before applying a finite cap.
    /// Invalid samples are errors, not silently converted to zero force.
    pub fn effort(self, coordinate: f64, speed: f64) -> Result<f64, BoundedPdError> {
        if !coordinate.is_finite() || !speed.is_finite() {
            return Err(BoundedPdError::NonFiniteState);
        }
        let motor_effort = if self.max_effort == 0.0 {
            0.0
        } else {
            // Zero gains must not turn an overflowing, unused error into
            // `0 * inf`.
            let position = if self.stiffness == 0.0 {
                0.0
            } else {
                self.stiffness * (self.target_position - coordinate)
            };
            let velocity = if self.damping == 0.0 {
                0.0
            } else {
                self.damping * (self.target_velocity - speed)
            };
            (position + velocity).clamp(-self.max_effort, self.max_effort)
        };
        if motor_effort.is_finite() {
            Ok(motor_effort)
        } else {
            Err(BoundedPdError::NonFiniteEffort)
        }
    }
}

/// A validated proportional-derivative actuator on three chart components.
///
/// Each component has its own target, gain, and effort cap, which is exactly the
/// per-axis law a reduced spherical `JointMotor` applies. A zero cap on one axis
/// leaves that axis inert without touching the other two.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serialize",
    serde(try_from = "AxisPdParameters", into = "AxisPdParameters")
)]
pub struct AxisPd {
    target_position: Vec3,
    target_velocity: Vec3,
    stiffness: f32,
    damping: f32,
    max_effort: Vec3,
}

impl AxisPd {
    /// Constructs a three-axis policy. Caps are canonicalized per component.
    pub fn new(
        target_position: Vec3,
        target_velocity: Vec3,
        stiffness: f32,
        damping: f32,
        max_effort: Vec3,
    ) -> Result<Self, BoundedPdError> {
        if !target_position.is_finite() || !target_velocity.is_finite() {
            return Err(BoundedPdError::NonFiniteTarget);
        }
        if !stiffness.is_finite() || stiffness < 0.0 || !damping.is_finite() || damping < 0.0 {
            return Err(BoundedPdError::InvalidGain);
        }
        if !max_effort.is_finite() {
            // Per-component infinity is the documented opt-out; NaN is not.
            if max_effort.is_nan() {
                return Err(BoundedPdError::InvalidEffortLimit);
            }
        }
        Ok(Self {
            target_position,
            target_velocity,
            stiffness,
            damping,
            max_effort: max_effort.abs(),
        })
    }

    #[must_use]
    pub const fn target_position(self) -> Vec3 {
        self.target_position
    }

    #[must_use]
    pub const fn target_velocity(self) -> Vec3 {
        self.target_velocity
    }

    #[must_use]
    pub const fn stiffness(self) -> f32 {
        self.stiffness
    }

    #[must_use]
    pub const fn damping(self) -> f32 {
        self.damping
    }

    #[must_use]
    pub const fn max_effort(self) -> Vec3 {
        self.max_effort
    }

    /// Returns the same law with a different position target.
    ///
    /// Used to clamp a drive target into its hard limits without dropping the
    /// authored velocity target, gains, or caps. The result is revalidated.
    pub fn retargeted(self, target_position: Vec3) -> Result<Self, BoundedPdError> {
        Self::new(
            target_position,
            self.target_velocity,
            self.stiffness,
            self.damping,
            self.max_effort,
        )
    }

    /// Per-component `clamp(k * (q_target - q) + c * (v_target - v), -cap, cap)`.
    ///
    /// The sample is all-or-nothing: a non-finite component is an error and no
    /// component is applied, so a failed sample can never actuate one axis.
    pub fn effort(self, position: Vec3, velocity: Vec3) -> Result<Vec3, BoundedPdError> {
        if !position.is_finite() || !velocity.is_finite() {
            return Err(BoundedPdError::NonFiniteState);
        }
        let mut out = Vec3::ZERO;
        for axis in 0..3 {
            let target_position = component(self.target_position, axis);
            let target_velocity = component(self.target_velocity, axis);
            let cap = component(self.max_effort, axis);
            let effort = if cap == 0.0 {
                0.0
            } else {
                let position_error = if self.stiffness == 0.0 {
                    0.0
                } else {
                    f64::from(self.stiffness) * f64::from(target_position - component(position, axis))
                };
                let velocity_error = if self.damping == 0.0 {
                    0.0
                } else {
                    f64::from(self.damping)
                        * f64::from(target_velocity - component(velocity, axis))
                };
                let capped = (position_error + velocity_error).clamp(-f64::from(cap), f64::from(cap));
                capped as f32
            };
            out = set_component(out, axis, effort);
        }
        if out.is_finite() {
            Ok(out)
        } else {
            Err(BoundedPdError::NonFiniteEffort)
        }
    }
}

fn component(value: Vec3, axis: usize) -> f32 {
    match axis {
        0 => value.x,
        1 => value.y,
        _ => value.z,
    }
}

fn set_component(mut value: Vec3, axis: usize, component: f32) -> Vec3 {
    match axis {
        0 => value.x = component,
        1 => value.y = component,
        _ => value.z = component,
    }
    value
}

/// A validated bounded-PD law for one joint family's coordinate chart.
///
/// See the [module documentation](self) for the three charts. The scalar
/// constructor keeps the original hinge/slider signature; the vector
/// constructors exist because a spherical or fixed joint has no single scalar
/// coordinate to drive.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serialize",
    serde(try_from = "BoundedPdParameters", into = "BoundedPdParameters")
)]
pub struct BoundedPd {
    law: BoundedPdLaw,
}

/// Invalid authored parameters or an unevaluable actuator sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundedPdError {
    /// Position and velocity targets must both be finite.
    NonFiniteTarget,
    /// Feedback gains must be finite and nonnegative.
    InvalidGain,
    /// The effort limit must not be NaN; its absolute value is used.
    InvalidEffortLimit,
    /// The sampled coordinate and generalized velocity must be finite.
    NonFiniteState,
    /// Arithmetic did not produce a finite effort, even after capping.
    NonFiniteEffort,
    /// The scalar sampler was asked to evaluate a vector chart. Use
    /// [`AxisPd::effort`] or [`BoundedPdLaw`] instead.
    UnsupportedChart,
}

/// Observable per-joint failure of the last enabled substep sample.
/// Failures do not silently substitute a different actuation model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundedPdFailure {
    /// The law's chart does not belong to the joint's family. For example a
    /// scalar law on a spherical joint, or an angular law on a hinge.
    UnsupportedFamily,
    /// A compliant XPBD motor cannot also own the same coordinate.
    ConflictingMotor,
    /// An endpoint is stale, missing, or aliases the other endpoint.
    InvalidEndpoints,
    /// A frame, axis, coordinate, or twist gradient is undefined.
    InvalidGeometry,
    /// Feedback sampling failed; no impulse was applied.
    Sample(BoundedPdError),
    /// Effort times dt, its wrenches, or resulting velocities cannot be
    /// represented as finite body-state values. Neither endpoint is changed.
    NonFiniteImpulse,
}

impl core::fmt::Display for BoundedPdError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NonFiniteTarget => "bounded-PD targets must be finite",
            Self::InvalidGain => "bounded-PD gains must be finite and nonnegative",
            Self::InvalidEffortLimit => "bounded-PD effort limit must not be NaN",
            Self::NonFiniteState => "bounded-PD coordinate and speed must be finite",
            Self::NonFiniteEffort => "bounded-PD effort is not finite after capping",
            Self::UnsupportedChart => "bounded-PD scalar sampler used on a vector chart",
        })
    }
}

impl core::error::Error for BoundedPdError {}

impl BoundedPd {
    /// Constructs the scalar law of a hinge or slider.
    pub fn new(
        target_position: f64,
        target_velocity: f64,
        stiffness: f64,
        damping: f64,
        max_effort: f64,
    ) -> Result<Self, BoundedPdError> {
        Ok(Self {
            law: BoundedPdLaw::Scalar(ScalarPd::new(
                target_position,
                target_velocity,
                stiffness,
                damping,
                max_effort,
            )?),
        })
    }

    /// Constructs the three-axis law of a spherical joint.
    ///
    /// Targets are the body-frame rotation vector and the body-frame relative
    /// angular velocity of the joint; caps are torques.
    pub fn angular(
        target_position: Vec3,
        target_velocity: Vec3,
        stiffness: f32,
        damping: f32,
        max_torque: Vec3,
    ) -> Result<Self, BoundedPdError> {
        Ok(Self {
            law: BoundedPdLaw::Angular(AxisPd::new(
                target_position,
                target_velocity,
                stiffness,
                damping,
                max_torque,
            )?),
        })
    }

    /// Constructs the six-axis pose law of a fixed joint from two validated
    /// three-axis laws.
    #[must_use]
    pub const fn pose(translation: AxisPd, rotation: AxisPd) -> Self {
        Self {
            law: BoundedPdLaw::Pose {
                translation,
                rotation,
            },
        }
    }

    #[must_use]
    pub const fn chart(self) -> BoundedPdChart {
        match self.law {
            BoundedPdLaw::Scalar(_) => BoundedPdChart::Scalar,
            BoundedPdLaw::Angular(_) => BoundedPdChart::Angular,
            BoundedPdLaw::Pose { .. } => BoundedPdChart::Pose,
        }
    }

    #[must_use]
    pub const fn law(self) -> BoundedPdLaw {
        self.law
    }

    /// The scalar law, when this policy is a hinge/slider policy.
    #[must_use]
    pub const fn scalar(self) -> Option<ScalarPd> {
        match self.law {
            BoundedPdLaw::Scalar(law) => Some(law),
            _ => None,
        }
    }

    /// Samples the scalar chart. Vector charts reject this sampler.
    pub fn effort(self, coordinate: f64, speed: f64) -> Result<f64, BoundedPdError> {
        match self.law {
            BoundedPdLaw::Scalar(law) => law.effort(coordinate, speed),
            _ => Err(BoundedPdError::UnsupportedChart),
        }
    }
}

// The wire representation goes through the same validation as authored data.
// Private runtime fields alone do not protect invariants during deserialization.
#[cfg(feature = "serialize")]
#[derive(serde::Serialize, serde::Deserialize)]
struct ScalarPdParameters {
    target_position: f64,
    target_velocity: f64,
    stiffness: f64,
    damping: f64,
    max_effort: f64,
}

#[cfg(feature = "serialize")]
impl TryFrom<ScalarPdParameters> for ScalarPd {
    type Error = BoundedPdError;

    fn try_from(value: ScalarPdParameters) -> Result<Self, Self::Error> {
        Self::new(
            value.target_position,
            value.target_velocity,
            value.stiffness,
            value.damping,
            value.max_effort,
        )
    }
}

#[cfg(feature = "serialize")]
impl From<ScalarPd> for ScalarPdParameters {
    fn from(value: ScalarPd) -> Self {
        Self {
            target_position: value.target_position,
            target_velocity: value.target_velocity,
            stiffness: value.stiffness,
            damping: value.damping,
            max_effort: value.max_effort,
        }
    }
}

#[cfg(feature = "serialize")]
#[derive(serde::Serialize, serde::Deserialize)]
struct AxisPdParameters {
    target_position: Vec3,
    target_velocity: Vec3,
    stiffness: f32,
    damping: f32,
    max_effort: Vec3,
}

#[cfg(feature = "serialize")]
impl TryFrom<AxisPdParameters> for AxisPd {
    type Error = BoundedPdError;

    fn try_from(value: AxisPdParameters) -> Result<Self, Self::Error> {
        Self::new(
            value.target_position,
            value.target_velocity,
            value.stiffness,
            value.damping,
            value.max_effort,
        )
    }
}

#[cfg(feature = "serialize")]
impl From<AxisPd> for AxisPdParameters {
    fn from(value: AxisPd) -> Self {
        Self {
            target_position: value.target_position,
            target_velocity: value.target_velocity,
            stiffness: value.stiffness,
            damping: value.damping,
            max_effort: value.max_effort,
        }
    }
}

// Untagged: a scalar policy keeps its original five-field wire shape, and the
// vector charts are distinguished by their `Vec3` fields. Every branch still
// goes through the validating constructors.
#[cfg(feature = "serialize")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum BoundedPdParameters {
    Scalar(ScalarPdParameters),
    Angular(AxisPdParameters),
    Pose {
        translation: AxisPdParameters,
        rotation: AxisPdParameters,
    },
}

#[cfg(feature = "serialize")]
impl TryFrom<BoundedPdParameters> for BoundedPd {
    type Error = BoundedPdError;

    fn try_from(value: BoundedPdParameters) -> Result<Self, Self::Error> {
        match value {
            BoundedPdParameters::Scalar(scalar) => Ok(Self {
                law: BoundedPdLaw::Scalar(scalar.try_into()?),
            }),
            BoundedPdParameters::Angular(angular) => Ok(Self {
                law: BoundedPdLaw::Angular(angular.try_into()?),
            }),
            BoundedPdParameters::Pose {
                translation,
                rotation,
            } => Ok(Self::pose(translation.try_into()?, rotation.try_into()?)),
        }
    }
}

#[cfg(feature = "serialize")]
impl From<BoundedPd> for BoundedPdParameters {
    fn from(value: BoundedPd) -> Self {
        match value.law {
            BoundedPdLaw::Scalar(law) => Self::Scalar(law.into()),
            BoundedPdLaw::Angular(law) => Self::Angular(law.into()),
            BoundedPdLaw::Pose {
                translation,
                rotation,
            } => Self::Pose {
                translation: translation.into(),
                rotation: rotation.into(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_and_velocity_targets_contribute_simultaneously() {
        let policy = BoundedPd::new(2.0, -3.0, 7.0, 5.0, 100.0).unwrap();
        assert_eq!(policy.effort(1.0, 1.0), Ok(-13.0));
        assert_eq!(policy.effort(2.0, -3.0), Ok(0.0));
    }

    #[test]
    fn effort_not_each_feedback_term_is_capped() {
        let policy = BoundedPd::new(10.0, -9.0, 1.0, 1.0, 2.0).unwrap();
        assert_eq!(policy.effort(0.0, 0.0), Ok(1.0));
        assert_eq!(policy.effort(-10.0, 0.0), Ok(2.0));
        assert_eq!(policy.effort(20.0, 0.0), Ok(-2.0));
    }

    #[test]
    fn caps_are_absolute_and_zero_is_inert() {
        let positive = BoundedPd::new(10.0, 0.0, 8.0, 0.0, 3.0).unwrap();
        let negative = BoundedPd::new(10.0, 0.0, 8.0, 0.0, -3.0).unwrap();
        assert_eq!(positive, negative);
        let zero = BoundedPd::new(f64::MAX, 0.0, f64::MAX, 0.0, -0.0).unwrap();
        let scalar = zero.scalar().unwrap();
        assert_eq!(scalar.max_effort().to_bits(), 0.0_f64.to_bits());
        assert_eq!(zero.effort(-f64::MAX, 0.0), Ok(0.0));
    }

    #[test]
    fn unbounded_cap_is_explicit_and_finite_caps_survive_large_efforts() {
        let unbounded = BoundedPd::new(3.0, 0.0, 2.0, 0.0, -f64::INFINITY).unwrap();
        assert_eq!(unbounded.effort(0.0, 0.0), Ok(6.0));
        let bounded = BoundedPd::new(f64::MAX, 0.0, 2.0, 0.0, 4.0).unwrap();
        assert_eq!(bounded.effort(-f64::MAX, 0.0), Ok(4.0));
        let overflow = BoundedPd::new(f64::MAX, 0.0, 2.0, 0.0, f64::INFINITY).unwrap();
        assert_eq!(
            overflow.effort(-f64::MAX, 0.0),
            Err(BoundedPdError::NonFiniteEffort)
        );
    }

    #[test]
    fn continuous_hinge_errors_are_never_wrapped_or_rounded_to_f32() {
        let q = core::f64::consts::TAU * 10_000_000.0;
        let policy = BoundedPd::new(q + 0.25, 0.0, 4.0, 0.0, 100.0).unwrap();
        assert_eq!(policy.effort(q, 0.0), Ok(1.0));
        let full_turn = BoundedPd::new(core::f64::consts::TAU, 0.0, 1.0, 0.0, 100.0).unwrap();
        assert_eq!(full_turn.effort(0.0, 0.0), Ok(core::f64::consts::TAU));
    }

    #[test]
    fn zero_gain_does_not_evaluate_unused_overflowing_error() {
        let policy = BoundedPd::new(f64::MAX, 2.0, 0.0, 3.0, 100.0).unwrap();
        assert_eq!(policy.effort(-f64::MAX, 1.0), Ok(3.0));
    }

    #[test]
    fn invalid_parameters_and_samples_are_errors() {
        assert_eq!(
            BoundedPd::new(f64::NAN, 0.0, 1.0, 1.0, 1.0),
            Err(BoundedPdError::NonFiniteTarget)
        );
        assert_eq!(
            BoundedPd::new(0.0, f64::INFINITY, 1.0, 1.0, 1.0),
            Err(BoundedPdError::NonFiniteTarget)
        );
        for gain in [-1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(
                BoundedPd::new(0.0, 0.0, gain, 1.0, 1.0),
                Err(BoundedPdError::InvalidGain)
            );
            assert_eq!(
                BoundedPd::new(0.0, 0.0, 1.0, gain, 1.0),
                Err(BoundedPdError::InvalidGain)
            );
        }
        assert_eq!(
            BoundedPd::new(0.0, 0.0, 1.0, 1.0, f64::NAN),
            Err(BoundedPdError::InvalidEffortLimit)
        );
        let policy = BoundedPd::new(0.0, 0.0, 1.0, 1.0, 1.0).unwrap();
        assert_eq!(
            policy.effort(f64::NAN, 0.0),
            Err(BoundedPdError::NonFiniteState)
        );
        assert_eq!(
            policy.effort(0.0, f64::INFINITY),
            Err(BoundedPdError::NonFiniteState)
        );
    }

    #[test]
    fn vector_charts_sample_per_axis_and_reject_the_scalar_sampler() {
        let angular = BoundedPd::angular(
            Vec3::new(1.0, -2.0, 0.5),
            Vec3::new(0.0, 3.0, 0.0),
            2.0,
            4.0,
            Vec3::new(1.0, 2.0, f32::INFINITY),
        )
        .unwrap();
        assert_eq!(angular.chart(), BoundedPdChart::Angular);
        assert_eq!(angular.effort(0.0, 0.0), Err(BoundedPdError::UnsupportedChart));
        let BoundedPdLaw::Angular(law) = angular.law() else {
            unreachable!("chart is angular")
        };
        // Axis 0 overflows its cap, axis 1 saturates its own cap, axis 2 is free.
        let effort = law.effort(Vec3::new(10.0, 0.0, 0.5), Vec3::splat(0.0)).unwrap();
        assert_eq!(effort, Vec3::new(-1.0, 2.0, 0.0));
    }

    #[test]
    fn a_zero_axis_cap_leaves_that_axis_inert() {
        let law = AxisPd::new(
            Vec3::splat(1.0),
            Vec3::ZERO,
            10.0,
            0.0,
            Vec3::new(0.0, 5.0, 0.0),
        )
        .unwrap();
        let effort = law.effort(Vec3::ZERO, Vec3::ZERO).unwrap();
        assert_eq!(effort, Vec3::new(0.0, 5.0, 0.0));
    }

    #[test]
    fn vector_samples_reject_non_finite_components_atomically() {
        let law = AxisPd::new(
            Vec3::splat(1.0),
            Vec3::ZERO,
            1.0,
            0.0,
            Vec3::splat(10.0),
        )
        .unwrap();
        assert_eq!(
            law.effort(Vec3::new(0.0, f32::NAN, 0.0), Vec3::ZERO),
            Err(BoundedPdError::NonFiniteState)
        );
        assert_eq!(
            AxisPd::new(Vec3::NAN, Vec3::ZERO, 1.0, 0.0, Vec3::splat(1.0)),
            Err(BoundedPdError::NonFiniteTarget)
        );
        assert_eq!(
            AxisPd::new(Vec3::ZERO, Vec3::ZERO, 1.0, 0.0, Vec3::new(f32::NAN, 1.0, 1.0)),
            Err(BoundedPdError::InvalidEffortLimit)
        );
    }

    #[test]
    fn pose_law_pairs_translation_and_rotation_charts() {
        let translation = AxisPd::new(Vec3::ZERO, Vec3::ZERO, 1.0, 0.0, Vec3::splat(2.0)).unwrap();
        let rotation = AxisPd::new(Vec3::ZERO, Vec3::ZERO, 1.0, 0.0, Vec3::splat(3.0)).unwrap();
        let policy = BoundedPd::pose(translation, rotation);
        assert_eq!(policy.chart(), BoundedPdChart::Pose);
        assert_eq!(policy.scalar(), None);
        let BoundedPdLaw::Pose {
            translation,
            rotation,
        } = policy.law()
        else {
            unreachable!("chart is pose")
        };
        assert_eq!(translation.effort(Vec3::splat(4.0), Vec3::ZERO), Ok(Vec3::splat(-2.0)));
        assert_eq!(rotation.effort(Vec3::splat(4.0), Vec3::ZERO), Ok(Vec3::splat(-3.0)));
    }

    #[cfg(feature = "serialize")]
    #[test]
    fn deserialize_validates_the_wire_representation() {
        use serde::de::value::{Error, MapDeserializer};
        use serde::Deserialize;

        let deserialize = |gain| {
            let fields = [
                ("target_position", 1.0),
                ("target_velocity", 2.0),
                ("stiffness", gain),
                ("damping", 3.0),
                ("max_effort", -4.0),
            ];
            BoundedPd::deserialize(MapDeserializer::<_, Error>::new(fields.into_iter()))
        };
        assert_eq!(
            deserialize(5.0).unwrap(),
            BoundedPd::new(1.0, 2.0, 5.0, 3.0, 4.0).unwrap()
        );
        assert!(deserialize(-1.0).is_err());
        assert!(deserialize(f64::NAN).is_err());
    }

    #[cfg(feature = "serialize")]
    #[test]
    fn vector_charts_roundtrip_through_the_untagged_wire_shape() {
        let angular = BoundedPd::angular(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(-1.0, 0.0, 1.0),
            2.0,
            0.5,
            Vec3::splat(4.0),
        )
        .unwrap();
        let json = serde_json::to_string(&angular).unwrap();
        assert_eq!(serde_json::from_str::<BoundedPd>(&json).unwrap(), angular);
        let pose = BoundedPd::pose(
            AxisPd::new(Vec3::ONE, Vec3::ZERO, 1.0, 0.0, Vec3::splat(2.0)).unwrap(),
            AxisPd::new(Vec3::ZERO, Vec3::ZERO, 3.0, 0.0, Vec3::splat(4.0)).unwrap(),
        );
        let json = serde_json::to_string(&pose).unwrap();
        assert_eq!(serde_json::from_str::<BoundedPd>(&json).unwrap(), pose);
    }
}
