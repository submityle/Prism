//! The value type used to create a joint.
//!
//! [`JointDesc`] bundles the two [`JointAnchor`]s with a [`JointKind`] and an
//! enabled flag, and offers convenience constructors for each joint family so
//! callers rarely have to spell out the anchors and kind separately.
//!
//! # Provenance
//!
//! Original builder type. It contains **no Unreal Engine source or derived
//! code**.

use crate::joint::anchor::JointAnchor;
use crate::joint::armature::JointArmature;
use crate::joint::bounded_pd::BoundedPd;
use crate::joint::damping::JointDamping;
use crate::joint::kind::{
    DistanceJoint, FixedJoint, GearJoint, JointKind, PrismaticJoint, RevoluteJoint, SphericalJoint,
};
use crate::joint::limits::{JointLimit, JointLimitError};
use crate::state::handle::BodyHandle;
use glam::Vec3;

/// A description of a joint to be inserted into a
/// [`JointStorage`](crate::joint::JointStorage).
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub struct JointDesc {
    /// Attachment on the first body.
    pub anchor_a: JointAnchor,
    /// Attachment on the second body.
    pub anchor_b: JointAnchor,
    /// The constraint family and its parameters.
    pub kind: JointKind,
    /// Whether the joint is solved. Disabled joints are skipped entirely.
    pub enabled: bool,
    /// Hard limits in the joint family's own chart. Authored data is validated
    /// by [`JointDesc::with_limits`]; a value that arrives from a
    /// deserialized description with the wrong chart is refused there instead
    /// of being silently reinterpreted.
    #[cfg_attr(feature = "serialize", serde(default))]
    pub limits: JointLimit,
    /// Scalar bounded-PD force law, distinct from an XPBD position motor.
    /// Supported on revolute/prismatic joints without a legacy `Motor`.
    #[cfg_attr(feature = "serialize", serde(default))]
    pub bounded_pd: Option<BoundedPd>,
    /// Physical scalar viscous damping, independent of motor policy.
    #[cfg_attr(feature = "serialize", serde(default))]
    pub joint_damping: Option<JointDamping>,
    /// Reflected rotor inertia on the joint's own coordinate. It adds to the
    /// generalized inertia used by damping, drives, and limit projections
    /// without touching either body's mass properties. A fixed joint has no
    /// free coordinate, so the value is inert there.
    #[cfg_attr(feature = "serialize", serde(default))]
    pub joint_armature: Option<JointArmature>,
}

impl JointDesc {
    /// Creates a joint description from explicit anchors and kind.
    #[must_use]
    pub const fn new(anchor_a: JointAnchor, anchor_b: JointAnchor, kind: JointKind) -> JointDesc {
        JointDesc {
            anchor_a,
            anchor_b,
            kind,
            enabled: true,
            limits: JointLimit::None,
            bounded_pd: None,
            joint_damping: None,
            joint_armature: None,
        }
    }

    /// Enables or disables the joint and returns the modified description.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> JointDesc {
        self.enabled = enabled;
        self
    }

    /// Attaches hard limits that belong to this joint's family.
    ///
    /// Rejects a chart that cannot be expressed by the joint kind, so a
    /// `FixedLimits` on a spherical joint can never reach the solver.
    pub fn with_limits(mut self, limits: JointLimit) -> Result<JointDesc, JointLimitError> {
        if !limits.matches_kind(self.kind) {
            return Err(JointLimitError::FamilyMismatch);
        }
        self.limits = limits;
        Ok(self)
    }

    /// Attaches a force law. Unsupported families or simultaneous legacy
    /// motors are reported by `Joint::bounded_pd_failure` when sampled.
    #[must_use]
    pub const fn with_bounded_pd(mut self, policy: BoundedPd) -> JointDesc {
        self.bounded_pd = Some(policy);
        self
    }

    /// Attaches passive physical damping. Unsupported joint families report a
    /// runtime diagnostic and reject the whole damping batch atomically.
    #[must_use]
    pub const fn with_joint_damping(mut self, policy: JointDamping) -> JointDesc {
        self.joint_damping = Some(policy);
        self
    }

    /// Attaches reflected rotor inertia to the joint's own coordinate.
    ///
    /// The value is validated by [`JointArmature::new`]; zero is a no-op. A
    /// joint without a free coordinate (fixed) keeps the value but never
    /// applies it.
    #[must_use]
    pub const fn with_joint_armature(mut self, policy: JointArmature) -> JointDesc {
        self.joint_armature = Some(policy);
        self
    }

    /// Convenience: a rigid weld between two bodies at the given anchors.
    #[must_use]
    pub const fn fixed(anchor_a: JointAnchor, anchor_b: JointAnchor) -> JointDesc {
        JointDesc::new(
            anchor_a,
            anchor_b,
            JointKind::Fixed(FixedJoint { compliance: 0.0 }),
        )
    }

    /// Convenience: a length-limited link between two body-local points.
    #[must_use]
    pub const fn distance(
        body_a: BodyHandle,
        local_a: Vec3,
        body_b: BodyHandle,
        local_b: Vec3,
        joint: DistanceJoint,
    ) -> JointDesc {
        JointDesc::new(
            JointAnchor::at_point(body_a, local_a),
            JointAnchor::at_point(body_b, local_b),
            JointKind::Distance(joint),
        )
    }

    /// Convenience: a ball-and-socket joint at the given anchors.
    #[must_use]
    pub const fn spherical(anchor_a: JointAnchor, anchor_b: JointAnchor) -> JointDesc {
        JointDesc::new(
            anchor_a,
            anchor_b,
            JointKind::Spherical(SphericalJoint { compliance: 0.0 }),
        )
    }

    /// Convenience: a hinge joint at the given anchors.
    #[must_use]
    pub const fn revolute(
        anchor_a: JointAnchor,
        anchor_b: JointAnchor,
        joint: RevoluteJoint,
    ) -> JointDesc {
        JointDesc::new(anchor_a, anchor_b, JointKind::Revolute(joint))
    }

    /// Convenience: a slider joint at the given anchors.
    #[must_use]
    pub const fn prismatic(
        anchor_a: JointAnchor,
        anchor_b: JointAnchor,
        joint: PrismaticJoint,
    ) -> JointDesc {
        JointDesc::new(anchor_a, anchor_b, JointKind::Prismatic(joint))
    }

    /// Couples the two shaft angles without constraining translation or swing.
    /// Mount the shafts separately (for example with revolute joints).
    /// Invalid gear parameters or non-unit anchor frames are skipped by XPBD.
    #[must_use]
    pub const fn gear(anchor_a: JointAnchor, anchor_b: JointAnchor, joint: GearJoint) -> JointDesc {
        JointDesc::new(anchor_a, anchor_b, JointKind::Gear(joint))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint::limits::{AxisBox, FixedLimits, SphericalLimit};

    #[test]
    fn defaults_to_enabled() {
        let d = JointDesc::fixed(
            JointAnchor::at_center(BodyHandle::INVALID),
            JointAnchor::at_center(BodyHandle::INVALID),
        );
        assert!(d.enabled);
    }

    #[test]
    fn with_limits_rejects_a_chart_from_another_family() {
        let box_ =
            AxisBox::new(Vec3::splat(-0.2), Vec3::splat(0.2)).unwrap();
        let anchor = JointAnchor::at_center(BodyHandle::INVALID);
        let spherical = JointLimit::Spherical(SphericalLimit::Components(box_));
        let desc = JointDesc::fixed(anchor, anchor);
        assert_eq!(
            desc.with_limits(spherical).unwrap_err(),
            JointLimitError::FamilyMismatch
        );
        let desc = JointDesc::spherical(anchor, anchor);
        let fixed = JointLimit::Fixed(FixedLimits::new(box_, box_));
        assert_eq!(
            desc.with_limits(fixed).unwrap_err(),
            JointLimitError::FamilyMismatch
        );
        assert!(desc
            .with_limits(JointLimit::Spherical(SphericalLimit::Components(box_)))
            .is_ok());
    }

    #[test]
    fn distance_helper_sets_points() {
        let d = JointDesc::distance(
            BodyHandle::INVALID,
            Vec3::X,
            BodyHandle::INVALID,
            Vec3::NEG_X,
            DistanceJoint::rigid(2.0),
        );
        assert_eq!(d.anchor_a.local_point, Vec3::X);
        assert_eq!(d.anchor_b.local_point, Vec3::NEG_X);
        assert!(matches!(d.kind, JointKind::Distance(_)));
    }
}
