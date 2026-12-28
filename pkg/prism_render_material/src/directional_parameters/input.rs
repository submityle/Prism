//! Typed runtime optical inputs; topology and physical units remain immutable.

use crate::{OpticalCodegenError, OpticalOp};

/// One independently mutable source in the compiled optical graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DirectionalInputValue {
    /// Area fraction consumed by a closure Mix, in `[0, 1]`.
    Scalar(f32),
    /// Geometric coverage in `[0, 1]`; never interpreted as transmission.
    Coverage(f32),
    /// Positive refractive indices on the two sides of an interface.
    Interface {
        /// Incident-side index of refraction.
        eta_a: f32,
        /// Transmitted-side index of refraction.
        eta_b: f32,
        /// Runtime GGX roughness in `[0, 1]`; only meaningful (and only
        /// overridable) for rough-capable interfaces.
        roughness: f32,
        /// Authored geometric normal variance in `[0, 1]`; widens the GGX
        /// lobe the way specular anti-aliasing does. Like `roughness` it is
        /// only meaningful (and only overridable) for rough-capable
        /// interfaces, and stays exactly `0` for smooth ones.
        normal_variance: f32,
    },
    /// Homogeneous absorption in inverse scene units, with scene-unit thickness.
    Medium {
        /// Non-negative linear RGB extinction coefficients.
        absorption: [f32; 3],
        /// Non-negative path-normal thickness.
        thickness: f32,
    },
}

impl DirectionalInputValue {
    pub(super) fn from_op(
        op: &OpticalOp,
        roughness: f32,
        normal_variance: f32,
    ) -> Option<Self> {
        Some(match *op {
            OpticalOp::ScalarConstant { value } => Self::Scalar(value),
            OpticalOp::CoverageConstant { value } => Self::Coverage(value),
            OpticalOp::Interface { eta_a, eta_b } => Self::Interface {
                eta_a,
                eta_b,
                roughness,
                normal_variance,
            },
            OpticalOp::Medium {
                absorption,
                thickness,
            } => Self::Medium {
                absorption,
                thickness,
            },
            _ => return None,
        })
    }

    pub(super) fn tag(self) -> u32 {
        match self {
            Self::Scalar(_) => 0,
            Self::Coverage(_) => 1,
            Self::Interface { .. } => 2,
            Self::Medium { .. } => 3,
        }
    }

    /// Fixed-size GPU encoding. Padding must be zero for deterministic identity
    /// and to reject corrupted or incorrectly typed writes on the GPU.
    pub fn words(self) -> [u32; 4] {
        match self {
            Self::Scalar(v) | Self::Coverage(v) => [v.to_bits(), 0, 0, 0],
            Self::Interface {
                eta_a,
                eta_b,
                roughness,
                normal_variance,
            } => [
                eta_a.to_bits(),
                eta_b.to_bits(),
                roughness.to_bits(),
                normal_variance.to_bits(),
            ],
            Self::Medium {
                absorption: [r, g, b],
                thickness,
            } => [r.to_bits(), g.to_bits(), b.to_bits(), thickness.to_bits()],
        }
    }

    pub(super) fn validate(self) -> Result<(), OpticalCodegenError> {
        let valid = match self {
            Self::Scalar(v) | Self::Coverage(v) => v.is_finite() && (0.0..=1.0).contains(&v),
            Self::Interface {
                eta_a,
                eta_b,
                roughness,
                normal_variance,
            } => {
                let ratio = eta_b / eta_a;
                eta_a.is_finite()
                    && eta_b.is_finite()
                    && eta_a >= f32::MIN_POSITIVE
                    && eta_b >= f32::MIN_POSITIVE
                    && ratio.is_finite()
                    && ratio >= f32::MIN_POSITIVE
                    && (ratio * ratio).is_finite()
                    && ratio * ratio >= f32::MIN_POSITIVE
                    && roughness.is_finite()
                    && (0.0..=1.0).contains(&roughness)
                    && normal_variance.is_finite()
                    && (0.0..=1.0).contains(&normal_variance)
            }
            Self::Medium {
                absorption,
                thickness,
            } => {
                thickness.is_finite()
                    && thickness >= 0.0
                    && absorption
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.0 && (*v * thickness).is_finite())
            }
        };
        if valid {
            Ok(())
        } else {
            Err(OpticalCodegenError::InvalidTerminalPayload)
        }
    }
}

/// A source slot is addressed by its graph node, never an arbitrary heap word.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalInputSlot {
    /// Stable source identity for authoring diagnostics and overrides.
    pub node: crate::OpticalNodeId,
    /// Four-word offset within this material's checked parameter span.
    pub offset_words: u32,
    /// Definition default and the immutable type of this source slot.
    pub default: DirectionalInputValue,
    /// Whether this source is an interface declared rough-capable at authoring
    /// time. Smooth interfaces keep word 2 zero and never expose roughness.
    pub rough_capable: bool,
}
