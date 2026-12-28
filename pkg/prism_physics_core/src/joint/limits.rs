//! Per-family hard limits expressed in each family's own coordinate chart.
//!
//! A [`JointKind::Fixed`](crate::joint::JointKind) has no free degrees of
//! freedom, so a plain weld cannot express "these axes may move, but only
//! inside this range". [`FixedLimits`] supplies the missing contract: the
//! translation and rotation *deviation* from the zero-coordinate pose is
//! confined to a per-axis box. Zero bounds therefore reproduce the weld
//! exactly, which is why a limit-free joint keeps its original point/frame
//! constraint instead of a box.
//!
//! A [`JointKind::Spherical`](crate::joint::JointKind) is limited in either of
//! two charts:
//!
//! * [`AxisBox`] (`SphericalLimit::Components`) clamps each component of the
//!   relative-rotation vector, which is exactly the reduced-coordinate
//!   generalized limit that
//!   [`Articulation`](crate::reduced::Articulation) applies, so a handoff
//!   preserves it without narrowing the reachable set.
//! * [`ConeTwistLimits`] (`SphericalLimit::ConeTwist`) uses the same
//!   swing-twist decomposition as
//!   [`SwingTwistJoint`](crate::joint::SwingTwistJoint): an elliptical swing
//!   cone plus a signed twist interval.
//!
//! Every limit here is a *hard* position range with a one-sided correction:
//! inside the range the constraint produces no impulse at all, so a joint that
//! rests inside its limits never drifts, and the projection cannot inject
//! energy because it only ever removes the excess.
//!
//! The position solver and the velocity pass must agree on what "outward"
//! means, otherwise a joint clamped onto its boundary keeps absorbing the
//! velocity of the projection itself. Both read the same chart: the per-axis
//! boxes compare the same components the projection clamps, and the cone/twist
//! pair uses the [`SwingTwistJoint::measure`] report that the projection
//! corrects. The velocity pass subtracts the recorded projection kick first and
//! only then removes a remaining outward component, so a satisfied limit is a
//! bit-exact no-op and a snapped joint comes to rest instead of being carried
//! back across the allowed set.
//!
//! # Provenance
//!
//! Original limit vocabulary. The swing-twist cone and twist interval reuse the
//! existing M13 decomposition in [`swing_twist`](crate::joint::swing_twist),
//! not a second copy of those equations.

use glam::{Quat, Vec3};

use super::kind::JointKind;
use super::swing_twist::{SwingTwistJoint, SwingTwistConfig};

/// The small-angle threshold below which a projection is treated as satisfied.
const EPS: f32 = 1.0e-6;

/// Rejection of an authored limit. Construction is the only validation gate, so
/// a live [`JointLimit`] always holds finite, ordered, non-NaN data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum JointLimitError {
    /// A bound, or the compliance, was NaN or infinite where finiteness is
    /// required.
    NonFiniteParameter,
    /// `lower > upper` on at least one axis.
    InvertedBound,
    /// Compliance must be finite and nonnegative.
    InvalidCompliance,
    /// A swing half-angle must be finite, in `(0, π]`.
    InvalidSwingLimit,
    /// A twist interval must be finite, ordered, and inside `[-π, π]`.
    InvalidTwistRange,
    /// The limit's chart does not belong to the joint's family.
    FamilyMismatch,
}

impl core::fmt::Display for JointLimitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NonFiniteParameter => "joint limit parameter must be finite",
            Self::InvertedBound => "joint limit lower bound exceeds its upper bound",
            Self::InvalidCompliance => "joint limit compliance must be finite and nonnegative",
            Self::InvalidSwingLimit => "swing limit must be in (0, pi]",
            Self::InvalidTwistRange => "twist limits must be finite, ordered, and inside [-pi, pi]",
            Self::FamilyMismatch => "joint limit chart does not match the joint family",
        })
    }
}

impl core::error::Error for JointLimitError {}

/// A per-axis interval on three chart components, with one compliance.
///
/// An axis with `lower == upper` is locked. `±INFINITY` bounds are accepted and
/// explicitly mean "this axis is free"; NaN is rejected because it cannot be
/// expressed as an interval.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serialize",
    serde(try_from = "AxisBoxParameters", into = "AxisBoxParameters")
)]
pub struct AxisBox {
    lower: Vec3,
    upper: Vec3,
    compliance: f32,
}

impl AxisBox {
    /// Creates a compliant interval box.
    pub fn new(lower: Vec3, upper: Vec3) -> Result<Self, JointLimitError> {
        if lower.is_nan() || upper.is_nan() {
            return Err(JointLimitError::NonFiniteParameter);
        }
        if !ordered(lower, upper) {
            return Err(JointLimitError::InvertedBound);
        }
        Ok(Self {
            lower,
            upper,
            compliance: 0.0,
        })
    }

    /// Creates a zero-width box, which is the locked configuration.
    #[must_use]
    pub const fn locked() -> Self {
        Self {
            lower: Vec3::ZERO,
            upper: Vec3::ZERO,
            compliance: 0.0,
        }
    }

    /// Sets the XPBD-style compliance. `0` is a hard stop.
    pub fn with_compliance(mut self, compliance: f32) -> Result<Self, JointLimitError> {
        if !compliance.is_finite() || compliance < 0.0 {
            return Err(JointLimitError::InvalidCompliance);
        }
        self.compliance = compliance;
        Ok(self)
    }

    #[must_use]
    pub const fn lower(self) -> Vec3 {
        self.lower
    }

    #[must_use]
    pub const fn upper(self) -> Vec3 {
        self.upper
    }

    #[must_use]
    pub const fn compliance(self) -> f32 {
        self.compliance
    }

    /// Projects each component of `chart` into its interval.
    #[must_use]
    pub fn clamp(self, chart: Vec3) -> Vec3 {
        Vec3::new(
            chart.x.clamp(self.lower.x, self.upper.x),
            chart.y.clamp(self.lower.y, self.upper.y),
            chart.z.clamp(self.lower.z, self.upper.z),
        )
    }

    /// One-sided excess of one component: positive above the upper bound,
    /// negative below the lower bound, and exactly zero inside the interval.
    #[must_use]
    pub fn excess(self, component: usize, value: f32) -> f32 {
        let lower = axis_of(self.lower, component);
        let upper = axis_of(self.upper, component);
        value - value.clamp(lower, upper)
    }

    /// True when every bound is finite and ordered.
    #[must_use]
    fn validated(self) -> bool {
        !self.lower.is_nan()
            && !self.upper.is_nan()
            && ordered(self.lower, self.upper)
            && self.compliance.is_finite()
            && self.compliance >= 0.0
    }
}

fn ordered(lower: Vec3, upper: Vec3) -> bool {
    lower.x <= upper.x && lower.y <= upper.y && lower.z <= upper.z
}

pub(super) fn axis_of(value: Vec3, component: usize) -> f32 {
    match component {
        0 => value.x,
        1 => value.y,
        _ => value.z,
    }
}

// The wire representation is validated exactly like authored data.
#[cfg(feature = "serialize")]
#[derive(serde::Serialize, serde::Deserialize)]
struct AxisBoxParameters {
    lower: Vec3,
    upper: Vec3,
    compliance: f32,
}

#[cfg(feature = "serialize")]
impl TryFrom<AxisBoxParameters> for AxisBox {
    type Error = JointLimitError;

    fn try_from(value: AxisBoxParameters) -> Result<Self, Self::Error> {
        Self::new(value.lower, value.upper)?.with_compliance(value.compliance)
    }
}

#[cfg(feature = "serialize")]
impl From<AxisBox> for AxisBoxParameters {
    fn from(value: AxisBox) -> Self {
        Self {
            lower: value.lower,
            upper: value.upper,
            compliance: value.compliance,
        }
    }
}

/// Per-axis translational and rotational limits for a [`JointKind::Fixed`].
///
/// Both boxes are measured in the joint's first anchor frame: the translation
/// box applies to `frame_a⁻¹ (anchor_b - anchor_a)` and the rotation box to the
/// rotation vector of `frame_a⁻¹ frame_b`. Ordered boxes are validated at
/// construction; a `FixedLimits` is always usable.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub struct FixedLimits {
    translation: AxisBox,
    rotation: AxisBox,
}

impl FixedLimits {
    /// Combines a validated translation box with a validated rotation box.
    #[must_use]
    pub const fn new(translation: AxisBox, rotation: AxisBox) -> Self {
        Self {
            translation,
            rotation,
        }
    }

    #[must_use]
    pub const fn translation(self) -> AxisBox {
        self.translation
    }

    #[must_use]
    pub const fn rotation(self) -> AxisBox {
        self.rotation
    }

    /// True when both boxes are internally consistent.
    #[must_use]
    pub fn validated(self) -> bool {
        self.translation.validated() && self.rotation.validated()
    }
}

/// An elliptical swing cone plus a signed twist interval for a spherical joint.
///
/// The cone constrains the swing half-angle to
/// `radius(azimuth)` between `swing_1` (along the anchor's local `y`) and
/// `swing_2` (along the orthogonal swing direction); the twist interval bounds
/// the signed rotation about the anchor's local `x`. Both bounds are inclusive.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serialize",
    serde(try_from = "ConeTwistParameters", into = "ConeTwistParameters")
)]
pub struct ConeTwistLimits {
    swing_1: f32,
    swing_2: f32,
    twist_min: f32,
    twist_max: f32,
    compliance: f32,
}

impl ConeTwistLimits {
    /// Creates a hard cone/twist limit.
    pub fn new(
        swing_1: f32,
        swing_2: f32,
        twist_min: f32,
        twist_max: f32,
    ) -> Result<Self, JointLimitError> {
        if !valid_swing(swing_1) || !valid_swing(swing_2) {
            return Err(JointLimitError::InvalidSwingLimit);
        }
        if !twist_min.is_finite()
            || !twist_max.is_finite()
            || twist_min > twist_max
            || twist_min < -core::f32::consts::PI
            || twist_max > core::f32::consts::PI
        {
            return Err(JointLimitError::InvalidTwistRange);
        }
        Ok(Self {
            swing_1,
            swing_2,
            twist_min,
            twist_max,
            compliance: 0.0,
        })
    }

    /// Sets the XPBD-style compliance of both the swing and twist stop.
    pub fn with_compliance(mut self, compliance: f32) -> Result<Self, JointLimitError> {
        if !compliance.is_finite() || compliance < 0.0 {
            return Err(JointLimitError::InvalidCompliance);
        }
        self.compliance = compliance;
        Ok(self)
    }

    #[must_use]
    pub const fn swing_1(self) -> f32 {
        self.swing_1
    }

    #[must_use]
    pub const fn swing_2(self) -> f32 {
        self.swing_2
    }

    #[must_use]
    pub const fn twist_min(self) -> f32 {
        self.twist_min
    }

    #[must_use]
    pub const fn twist_max(self) -> f32 {
        self.twist_max
    }

    #[must_use]
    pub const fn compliance(self) -> f32 {
        self.compliance
    }

    /// The validated swing-twist decomposition with rigid responses, no drive,
    /// and no friction: exactly the decomposition the position constraint uses.
    #[must_use]
    pub(crate) fn swing_twist(self) -> Option<SwingTwistJoint> {
        if !self.validated() {
            return None;
        }
        SwingTwistJoint::try_new(
            SwingTwistConfig::symmetric(Vec3::X, Vec3::X, Vec3::Y, Vec3::Y, self.swing_1, 0.0)
                .with_swing_limits(self.swing_1, self.swing_2)
                .with_twist_limits(self.twist_min, self.twist_max),
        )
        .ok()
    }

    /// Projects a relative rotation into the cone and twist interval.
    ///
    /// The returned rotation differs from `relative` only by the one-sided
    /// excess; a rotation already inside both bounds is returned unchanged
    /// (up to normalisation). This makes the projection idempotent and free of
    /// restitution: it never adds energy, it only removes the violation.
    #[must_use]
    pub fn clamp_rotation(self, relative: Quat) -> Quat {
        let Some(joint) = self.swing_twist() else {
            return relative;
        };
        let Some(relative) = normalized_rotation(relative) else {
            return relative;
        };
        let mut corrected = relative;
        let swing = joint.measure(Quat::IDENTITY, corrected);
        if swing.swing_violation > EPS {
            corrected = Quat::from_axis_angle(
                swing.swing_correction_axis_world,
                -swing.swing_violation,
            ) * corrected;
        }
        // The swing correction moves the twist axis, so the twist angle has to
        // be measured again on the corrected rotation. Clamping a stale
        // measurement would leave a residual violation behind.
        let twist = joint.measure(Quat::IDENTITY, corrected);
        let goal = twist.twist_angle.clamp(self.twist_min, self.twist_max);
        let delta = goal - twist.twist_angle;
        if delta != 0.0 {
            corrected = Quat::from_axis_angle(twist.twist_axis_world, delta) * corrected;
        }
        corrected.normalize()
    }

    /// True when every parameter is finite, ordered and inside its range.
    #[must_use]
    pub fn validated(self) -> bool {
        valid_swing(self.swing_1)
            && valid_swing(self.swing_2)
            && self.twist_min.is_finite()
            && self.twist_max.is_finite()
            && self.twist_min <= self.twist_max
            && self.twist_min >= -core::f32::consts::PI
            && self.twist_max <= core::f32::consts::PI
            && self.compliance.is_finite()
            && self.compliance >= 0.0
    }
}

fn valid_swing(limit: f32) -> bool {
    limit.is_finite() && limit > 0.0 && limit <= core::f32::consts::PI
}

/// Rotation vector of a unit quaternion.
///
/// The half-angle is folded to `[0, pi]`, so the chart depends on the rotation
/// and not on the sign of its quaternion. This is the chart of the reduced
/// spherical and fixed joints and the chart every rotation drive and limit uses.
#[must_use]
pub(crate) fn rotation_vector(rotation: Quat) -> Vec3 {
    let rotation = if rotation.w < 0.0 {
        -rotation
    } else {
        rotation
    };
    let sin_half = rotation.xyz().length();
    if sin_half > 1.0e-6 {
        rotation.xyz() * (2.0 * sin_half.atan2(rotation.w) / sin_half)
    } else {
        // The small-angle chart is the sine to first order.
        rotation.xyz() * 2.0
    }
}

fn normalized_rotation(rotation: Quat) -> Option<Quat> {
    if !rotation.is_finite() || rotation.length_squared() <= EPS * EPS {
        return None;
    }
    Some(rotation.normalize())
}

#[cfg(feature = "serialize")]
#[derive(serde::Serialize, serde::Deserialize)]
struct ConeTwistParameters {
    swing_1: f32,
    swing_2: f32,
    twist_min: f32,
    twist_max: f32,
    compliance: f32,
}

#[cfg(feature = "serialize")]
impl TryFrom<ConeTwistParameters> for ConeTwistLimits {
    type Error = JointLimitError;

    fn try_from(value: ConeTwistParameters) -> Result<Self, Self::Error> {
        Self::new(
            value.swing_1,
            value.swing_2,
            value.twist_min,
            value.twist_max,
        )?
        .with_compliance(value.compliance)
    }
}

#[cfg(feature = "serialize")]
impl From<ConeTwistLimits> for ConeTwistParameters {
    fn from(value: ConeTwistLimits) -> Self {
        Self {
            swing_1: value.swing_1,
            swing_2: value.swing_2,
            twist_min: value.twist_min,
            twist_max: value.twist_max,
            compliance: value.compliance,
        }
    }
}

/// The limit chart of a [`JointKind::Spherical`] joint.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum SphericalLimit {
    /// Per-component bounds on the relative-rotation vector. This is the
    /// chart the reduced-coordinate generalized limit uses.
    Components(AxisBox),
    /// Elliptical swing cone plus signed twist interval.
    ConeTwist(ConeTwistLimits),
}

/// The enabled limit of one live joint, tagged with its family.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum JointLimit {
    /// No limit beyond the joint's own constraint.
    #[default]
    None,
    /// Per-axis translational and rotational deviation box of a fixed joint.
    Fixed(FixedLimits),
    /// Rotation limit of a spherical joint.
    Spherical(SphericalLimit),
}

impl JointLimit {
    /// True when a limit is configured.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    /// True when this limit's chart can drive the given joint kind.
    #[must_use]
    pub fn matches_kind(self, kind: JointKind) -> bool {
        matches!(
            (self, kind),
            (Self::None, _) | (Self::Fixed(_), JointKind::Fixed(_))
                | (Self::Spherical(_), JointKind::Spherical(_))
        )
    }

    /// True when the stored parameters are internally consistent. Authored
    /// limits always are; this guard only matters for deserialized data.
    #[must_use]
    pub fn validated(self) -> bool {
        match self {
            Self::None => true,
            Self::Fixed(limits) => limits.validated(),
            Self::Spherical(SphericalLimit::Components(limits)) => limits.validated(),
            Self::Spherical(SphericalLimit::ConeTwist(limits)) => limits.validated(),
        }
    }

    /// Clamps a spherical drive's rotation-vector target into the enabled hard
    /// limits.
    ///
    /// A drive that targets a pose outside a hard stop would otherwise push
    /// against the stop every substep and inject energy. Clamping the target
    /// keeps the authored velocity target and gains but never aims past a
    /// limit. A joint without a spherical limit returns the target unchanged.
    #[must_use]
    pub fn clamp_spherical_rotation(self, target: Vec3) -> Vec3 {
        match self {
            Self::Spherical(SphericalLimit::ConeTwist(limits)) => {
                rotation_vector(limits.clamp_rotation(Quat::from_scaled_axis(target)))
            }
            Self::Spherical(SphericalLimit::Components(bounds)) => bounds.clamp(target),
            _ => target,
        }
    }

    /// Clamps a fixed joint's translational drive target into its hard limits.
    #[must_use]
    pub fn clamp_fixed_translation(self, target: Vec3) -> Vec3 {
        match self {
            Self::Fixed(limits) => limits.translation().clamp(target),
            _ => target,
        }
    }

    /// Clamps a fixed joint's rotational drive target into its hard limits.
    #[must_use]
    pub fn clamp_fixed_rotation(self, target: Vec3) -> Vec3 {
        match self {
            Self::Fixed(limits) => limits.rotation().clamp(target),
            _ => target,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_box_rejects_nan_and_inverted_bounds() {
        assert_eq!(
            AxisBox::new(Vec3::new(f32::NAN, -1.0, -1.0), Vec3::splat(1.0)),
            Err(JointLimitError::NonFiniteParameter)
        );
        assert_eq!(
            AxisBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, -0.5, 1.0)),
            Err(JointLimitError::InvertedBound)
        );
        let free = AxisBox::new(
            Vec3::new(f32::NEG_INFINITY, -1.0, -1.0),
            Vec3::new(f32::INFINITY, 1.0, 1.0),
        )
        .unwrap();
        assert_eq!(free.excess(0, 1.0e6), 0.0);
        assert_eq!(free.clamp(Vec3::new(1.0e6, 4.0, -4.0)), Vec3::new(1.0e6, 1.0, -1.0));
    }

    #[test]
    fn cone_twist_validates_angles_and_compliance() {
        assert_eq!(
            ConeTwistLimits::new(0.0, 0.5, -1.0, 1.0),
            Err(JointLimitError::InvalidSwingLimit)
        );
        assert_eq!(
            ConeTwistLimits::new(0.5, 0.5, 1.0, -1.0),
            Err(JointLimitError::InvalidTwistRange)
        );
        assert_eq!(
            ConeTwistLimits::new(0.5, 0.5, -4.0, 1.0),
            Err(JointLimitError::InvalidTwistRange)
        );
        let limits = ConeTwistLimits::new(0.5, 0.25, -0.75, 0.75).unwrap();
        assert_eq!(
            limits.with_compliance(-1.0),
            Err(JointLimitError::InvalidCompliance)
        );
        assert!(limits.swing_twist().is_some());
    }

    #[test]
    fn clamp_rotation_is_idempotent_and_inside_bounds() {
        let limits = ConeTwistLimits::new(0.4, 0.4, -0.3, 0.3).unwrap();
        // 1.2 rad swing about local z, well outside the 0.4 rad cone.
        let outside = Quat::from_axis_angle(Vec3::Z, 1.2);
        let once = limits.clamp_rotation(outside);
        let twice = limits.clamp_rotation(once);
        let joint = limits.swing_twist().unwrap();
        let measurement = joint.measure(Quat::IDENTITY, once);
        assert!(measurement.swing_violation <= 1.0e-5);
        assert!(measurement.twist_violation == 0.0);
        assert!((once.dot(twice)).abs() > 1.0 - 1.0e-6);
        // Pure twist beyond the interval is clamped to the bound.
        let twist = Quat::from_axis_angle(Vec3::X, 1.1);
        let clamped = limits.clamp_rotation(twist);
        let measurement = limits.swing_twist().unwrap().measure(Quat::IDENTITY, clamped);
        assert!(measurement.twist_violation.abs() <= 1.0e-5);
        assert!(measurement.swing_violation <= 1.0e-5);
    }

    #[test]
    fn family_mismatch_is_reported_instead_of_silently_dropped() {
        use super::super::kind::{FixedJoint, PrismaticJoint, SphericalJoint};
        let box_ = AxisBox::new(Vec3::splat(-0.2), Vec3::splat(0.2)).unwrap();
        let fixed = JointLimit::Fixed(FixedLimits::new(box_, box_));
        let spherical = JointLimit::Spherical(SphericalLimit::Components(box_));
        assert!(fixed.matches_kind(JointKind::Fixed(FixedJoint { compliance: 0.0 })));
        assert!(!fixed.matches_kind(JointKind::Spherical(SphericalJoint { compliance: 0.0 })));
        assert!(spherical.matches_kind(JointKind::Spherical(SphericalJoint { compliance: 0.0 })));
        assert!(!spherical.matches_kind(JointKind::Fixed(FixedJoint { compliance: 0.0 })));
        assert!(!spherical.matches_kind(JointKind::Prismatic(PrismaticJoint::new(
            Vec3::X
        ))));
        assert!(JointLimit::None.matches_kind(JointKind::Spherical(SphericalJoint {
            compliance: 0.0
        })));
        assert!(JointLimit::None.is_enabled() == false);
        assert!(spherical.is_enabled());
    }

    #[test]
    fn clamp_rotation_leaves_an_inside_rotation_alone() {
        let limits = ConeTwistLimits::new(0.5, 0.5, -0.5, 0.5).unwrap();
        let inside = Quat::from_scaled_axis(Vec3::new(0.0, 0.1, 0.2));
        let clamped = limits.clamp_rotation(inside);
        assert!(clamped.angle_between(inside) <= 1.0e-6);
    }
}
