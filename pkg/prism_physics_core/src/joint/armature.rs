//! Reflected rotor inertia on a joint's own degree of freedom.
//!
//! Armature is a mass term, not a force law: it adds inertia to the joint's own
//! coordinate without changing the bodies' mass properties, the joint geometry,
//! or its limits. The XPBD joint solve therefore sees the generalized inverse
//! mass
//!
//! ```text
//! W' = 1 / (1 / W + I_a),   W = J M^-1 J^T,
//! ```
//!
//! instead of `W`. Equivalently, `W' = W / (1 + I_a * W)`. The term is applied
//! to the joint's free coordinate only (the hinge/slide axis, or each of the
//! three spherical rotation axes), never to the locked rows of the same joint
//! and never to contact impulses, which act on the bodies directly. It is
//! unit-consistent with [`JointDamping`](crate::joint::JointDamping): `kg m^2`
//! for angular coordinates and `kg` for translational ones.

/// A validated reflected-rotor-inertia coefficient for one joint.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serialize", serde(try_from = "f64", into = "f64"))]
pub struct JointArmature {
    inertia: f64,
}

/// Invalid authored armature parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum JointArmatureError {
    /// The reflected inertia must be finite and nonnegative.
    InvalidInertia,
}

impl core::fmt::Display for JointArmatureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("joint armature must be finite and nonnegative")
    }
}

impl core::error::Error for JointArmatureError {}

impl JointArmature {
    /// Constructs a reflected-inertia policy. Zero is a valid no-op.
    pub fn new(inertia: f64) -> Result<Self, JointArmatureError> {
        if !inertia.is_finite() || inertia < 0.0 {
            return Err(JointArmatureError::InvalidInertia);
        }
        Ok(Self { inertia })
    }

    /// Returns the reflected inertia in the joint family's own units.
    #[must_use]
    pub const fn inertia(self) -> f64 {
        self.inertia
    }

    /// Effective generalized inverse mass after adding this armature.
    ///
    /// `W` is the unaugmented `J M^-1 J^T` of the joint's own coordinate. A
    /// zero armature, or an infinite/absent `W`, leaves the input unchanged;
    /// an infinite armature locks the coordinate (`0`).
    #[must_use]
    pub fn effective_inverse_mass(self, w: f64) -> f64 {
        if self.inertia == 0.0 {
            return w;
        }
        let augmented = 1.0 / w + self.inertia;
        if augmented > 0.0 && augmented.is_finite() {
            augmented.recip()
        } else {
            0.0
        }
    }
}

impl TryFrom<f64> for JointArmature {
    type Error = JointArmatureError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<JointArmature> for f64 {
    fn from(value: JointArmature) -> Self {
        value.inertia
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_physical_inertia() {
        assert_eq!(JointArmature::new(0.0).unwrap().inertia(), 0.0);
        assert_eq!(JointArmature::new(2.5).unwrap().inertia(), 2.5);
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                JointArmature::new(invalid),
                Err(JointArmatureError::InvalidInertia)
            );
        }
    }

    #[test]
    fn effective_inverse_mass_adds_inertia_in_parallel() {
        let armature = JointArmature::new(3.0).unwrap();
        // A body whose coordinate inertia is 1 has W = 1.
        assert_eq!(armature.effective_inverse_mass(1.0), 0.25);
        // No body inertia (W = 0) is fully carried by the armature.
        assert_eq!(armature.effective_inverse_mass(0.0), 0.0);
        assert_eq!(
            JointArmature::new(0.0).unwrap().effective_inverse_mass(0.5),
            0.5
        );
        // A massless body coordinate is carried entirely by the armature.
        assert!((armature.effective_inverse_mass(f64::INFINITY) - 1.0 / 3.0).abs() < 1e-12);
    }
}
