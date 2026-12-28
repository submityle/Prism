//! Passive scalar joint damping, independent of any motor policy.

/// A validated physical viscous-damping coefficient for one scalar joint.
///
/// The coefficient maps generalized speed to generalized force: torque per
/// angular speed for a revolute joint, or force per linear speed for a
/// prismatic joint. The XPBD solver integrates it implicitly once per fixed
/// substep.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serialize", serde(try_from = "f64", into = "f64"))]
pub struct JointDamping {
    coefficient: f64,
}

/// Invalid authored damping parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum JointDampingError {
    /// The coefficient must be finite and nonnegative.
    InvalidCoefficient,
}

/// Observable failure of the last enabled implicit damping batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum JointDampingFailure {
    /// Only scalar revolute and prismatic coordinates are supported.
    UnsupportedFamily,
    /// An endpoint is stale, missing, or aliases the other endpoint.
    InvalidEndpoints,
    /// A frame, axis, coordinate, or twist gradient is undefined.
    InvalidGeometry,
    /// Another row failed validation, so the atomic batch was not committed.
    BatchRejected,
    /// The coupled backward-Euler system could not be factored.
    SingularSystem,
    /// The solved impulse or resulting body velocity was not finite.
    NonFiniteImpulse,
}

impl core::fmt::Display for JointDampingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("joint damping must be finite and nonnegative")
    }
}

impl core::error::Error for JointDampingError {}

impl JointDamping {
    /// Constructs a physical viscous-damping policy. Zero is a valid no-op.
    pub fn new(coefficient: f64) -> Result<Self, JointDampingError> {
        if !coefficient.is_finite() || coefficient < 0.0 {
            return Err(JointDampingError::InvalidCoefficient);
        }
        Ok(Self { coefficient })
    }

    /// Returns the physical generalized damping coefficient.
    #[must_use]
    pub const fn coefficient(self) -> f64 {
        self.coefficient
    }
}

impl TryFrom<f64> for JointDamping {
    type Error = JointDampingError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<JointDamping> for f64 {
    fn from(value: JointDamping) -> Self {
        value.coefficient
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_physical_coefficient() {
        assert_eq!(JointDamping::new(0.0).unwrap().coefficient(), 0.0);
        assert_eq!(JointDamping::new(3.5).unwrap().coefficient(), 3.5);
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                JointDamping::new(invalid),
                Err(JointDampingError::InvalidCoefficient)
            );
        }
    }

    #[cfg(feature = "serialize")]
    #[test]
    fn deserialization_revalidates_the_coefficient() {
        use serde::de::value::Error;
        use serde::de::IntoDeserializer;
        use serde::Deserialize;

        let valid: serde::de::value::F64Deserializer<Error> = 2.0_f64.into_deserializer();
        assert!(JointDamping::deserialize(valid).is_ok());
        let negative: serde::de::value::F64Deserializer<Error> = (-1.0_f64).into_deserializer();
        assert!(JointDamping::deserialize(negative).is_err());
    }
}
