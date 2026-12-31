//! Query-vector extraction from plain position slices.
//!
//! [`FeatureExtractor`] is the only place where a feature's [`scale`] is
//! applied. It accepts caller-owned slices of [`Vec3`] (trajectory samples, foot
//! positions) and scalars, so this crate never depends on a scene, a component
//! table or a renderer. Positions are turned into hip-relative offsets here,
//! which is what makes the match invariant under character translation: two
//! characters doing the same gait at different world positions produce the same
//! vector.
//!
//! # Ordering invariant
//!
//! Descriptors consume their kind's inputs in declaration order:
//!
//! - the `n`-th [`FeatureKind::Position`] descriptor reads
//!   `trajectory_positions[n]`,
//! - the `n`-th [`FeatureKind::Velocity`] descriptor reads
//!   `trajectory_velocities[n]`,
//! - the `n`-th [`FeatureKind::FootContact`] descriptor reads `feet[n]` and
//!   `foot_contacts[n]`,
//! - every [`FeatureKind::HipSpeed`] descriptor reads the same single
//!   `hip_velocity`, so declaring it twice only re-weights it.
//!
//! [`scale`]: crate::FeatureDescriptor::scale

use prism_anim_core::{JointIndex, Pose};
use prism_math::Vec3;

use crate::error::MatchError;
use crate::feature::{FeatureKind, FeatureSchema, FeatureVector};

/// Everything a query vector needs, expressed as plain data.
///
/// All positions are world (or model) space; the extractor subtracts
/// [`PoseInputs::hip_position`] so the vector is hip-relative. Velocities are
/// translation invariant and are used as given.
///
/// Trajectory samples are ordered from the nearest future sample to the
/// farthest; only the first `n` samples are read, where `n` is the number of
/// descriptors of that kind.
#[derive(Clone, Copy, Debug)]
pub struct PoseInputs<'a> {
    /// Future trajectory sample positions, nearest first.
    pub trajectory_positions: &'a [Vec3],
    /// Future trajectory sample velocities, matching `trajectory_positions`.
    pub trajectory_velocities: &'a [Vec3],
    /// Foot positions, one per [`FeatureKind::FootContact`] descriptor.
    pub feet: &'a [Vec3],
    /// Contact amounts in `[0, 1]`, one per foot.
    pub foot_contacts: &'a [f32],
    /// Hip joint position of the current pose.
    pub hip_position: Vec3,
    /// Hip joint linear velocity of the current pose, in units per second.
    pub hip_velocity: Vec3,
}

impl Default for PoseInputs<'_> {
    fn default() -> Self {
        Self {
            trajectory_positions: &[],
            trajectory_velocities: &[],
            feet: &[],
            foot_contacts: &[],
            hip_position: Vec3::ZERO,
            hip_velocity: Vec3::ZERO,
        }
    }
}

/// How many input entries a schema's extractor requires.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputRequirements {
    /// Number of future trajectory sample positions.
    pub trajectory_positions: usize,
    /// Number of future trajectory sample velocities.
    pub trajectory_velocities: usize,
    /// Number of feet, each with one contact amount.
    pub feet: usize,
}

/// Builds query vectors for one [`FeatureSchema`].
///
/// The extractor owns a snapshot of the schema, so a caller can keep the
/// database and the extractor aliased without borrow gymnastics.
#[derive(Clone, Debug)]
pub struct FeatureExtractor {
    schema: FeatureSchema,
    requirements: InputRequirements,
}

impl FeatureExtractor {
    /// Builds an extractor for `schema`, caching its input requirements.
    pub fn new(schema: FeatureSchema) -> Self {
        let mut requirements = InputRequirements::default();
        for descriptor in schema.descriptors() {
            match descriptor.kind() {
                FeatureKind::Position => requirements.trajectory_positions += 1,
                FeatureKind::Velocity => requirements.trajectory_velocities += 1,
                FeatureKind::FootContact => requirements.feet += 1,
                FeatureKind::HipSpeed => {}
            }
        }
        Self {
            schema,
            requirements,
        }
    }

    /// The schema this extractor fills.
    pub fn schema(&self) -> &FeatureSchema {
        &self.schema
    }

    /// Input lengths this extractor needs.
    pub fn requirements(&self) -> InputRequirements {
        self.requirements
    }

    /// Allocates and fills a query vector.
    ///
    /// # Errors
    ///
    /// Any error [`FeatureExtractor::extract_into`] can return.
    pub fn extract(&self, inputs: &PoseInputs<'_>) -> Result<FeatureVector, MatchError> {
        let mut vector = FeatureVector::zeros(self.schema.dim());
        self.extract_into(inputs, vector.as_mut_slice())?;
        Ok(vector)
    }

    /// Fills `out` with the query vector, reusing the caller's buffer.
    ///
    /// # Errors
    ///
    /// - [`MatchError::DimensionMismatch`] when `out` is not
    ///   [`FeatureSchema::dim`] long.
    /// - [`MatchError::InputTooShort`] when an input slice misses entries.
    /// - [`MatchError::NonFiniteInput`] for a NaN or infinite sample.
    /// - [`MatchError::InvalidContact`] for a contact amount outside `[0, 1]`.
    pub fn extract_into(&self, inputs: &PoseInputs<'_>, out: &mut [f32]) -> Result<(), MatchError> {
        let dim = self.schema.dim();
        if out.len() != dim {
            return Err(MatchError::DimensionMismatch {
                expected: dim,
                found: out.len(),
            });
        }
        let requirements = self.requirements;
        check_length(
            "trajectory_positions",
            requirements.trajectory_positions,
            inputs.trajectory_positions.len(),
        )?;
        check_length(
            "trajectory_velocities",
            requirements.trajectory_velocities,
            inputs.trajectory_velocities.len(),
        )?;
        check_length("feet", requirements.feet, inputs.feet.len())?;
        check_length(
            "foot_contacts",
            requirements.feet,
            inputs.foot_contacts.len(),
        )?;
        if !inputs.hip_position.is_finite() {
            return Err(MatchError::NonFiniteInput {
                source: "hip_position",
                index: 0,
            });
        }
        if !inputs.hip_velocity.is_finite() {
            return Err(MatchError::NonFiniteInput {
                source: "hip_velocity",
                index: 0,
            });
        }
        for index in 0..requirements.trajectory_positions {
            if !inputs.trajectory_positions[index].is_finite() {
                return Err(MatchError::NonFiniteInput {
                    source: "trajectory_positions",
                    index,
                });
            }
        }
        for index in 0..requirements.trajectory_velocities {
            if !inputs.trajectory_velocities[index].is_finite() {
                return Err(MatchError::NonFiniteInput {
                    source: "trajectory_velocities",
                    index,
                });
            }
        }
        for index in 0..requirements.feet {
            if !inputs.feet[index].is_finite() {
                return Err(MatchError::NonFiniteInput {
                    source: "feet",
                    index,
                });
            }
            let contact = inputs.foot_contacts[index];
            if !contact.is_finite() || !(0.0..=1.0).contains(&contact) {
                return Err(MatchError::InvalidContact {
                    index,
                    value: contact,
                });
            }
        }

        let hip = inputs.hip_position;
        let mut position_cursor = 0usize;
        let mut velocity_cursor = 0usize;
        let mut foot_cursor = 0usize;
        let mut offset = 0usize;
        for descriptor in self.schema.descriptors() {
            let inverse_scale = 1.0 / descriptor.scale();
            match descriptor.kind() {
                FeatureKind::Position => {
                    let relative = inputs.trajectory_positions[position_cursor] - hip;
                    out[offset] = relative.x * inverse_scale;
                    out[offset + 1] = relative.y * inverse_scale;
                    out[offset + 2] = relative.z * inverse_scale;
                    position_cursor += 1;
                }
                FeatureKind::Velocity => {
                    let velocity = inputs.trajectory_velocities[velocity_cursor];
                    out[offset] = velocity.x * inverse_scale;
                    out[offset + 1] = velocity.y * inverse_scale;
                    out[offset + 2] = velocity.z * inverse_scale;
                    velocity_cursor += 1;
                }
                FeatureKind::FootContact => {
                    let relative = inputs.feet[foot_cursor] - hip;
                    out[offset] = inputs.foot_contacts[foot_cursor];
                    out[offset + 1] = relative.x * inverse_scale;
                    out[offset + 2] = relative.y * inverse_scale;
                    out[offset + 3] = relative.z * inverse_scale;
                    foot_cursor += 1;
                }
                FeatureKind::HipSpeed => {
                    let velocity = inputs.hip_velocity;
                    let speed = (velocity.x * velocity.x + velocity.z * velocity.z).sqrt();
                    out[offset] = speed * inverse_scale;
                }
            }
            offset += descriptor.dimension();
        }
        Ok(())
    }
}

/// Resolves joint positions out of a [`Pose`] into plain [`Vec3`]s.
///
/// This is the bridge from the skeleton domain to this crate's plain-slice
/// inputs: it copies the hip and foot translations, and never allocates. The
/// caller still owns velocity estimation, because that needs the pose history
/// rather than a single pose.
///
/// # Errors
///
/// - [`MatchError::DimensionMismatch`] when `out.len() != feet.len()`.
/// - [`MatchError::MissingJoint`] when a joint is absent from `pose`.
pub fn resolve_pose_joints(
    pose: &Pose,
    hip: JointIndex,
    feet: &[JointIndex],
    out: &mut [Vec3],
) -> Result<Vec3, MatchError> {
    if out.len() != feet.len() {
        return Err(MatchError::DimensionMismatch {
            expected: feet.len(),
            found: out.len(),
        });
    }
    let hip_transform = pose
        .get(hip)
        .ok_or(MatchError::MissingJoint { index: hip.get() })?;
    for (slot, joint) in out.iter_mut().zip(feet.iter()) {
        let transform = pose
            .get(*joint)
            .ok_or(MatchError::MissingJoint { index: joint.get() })?;
        *slot = transform.translation;
    }
    Ok(hip_transform.translation)
}

fn check_length(source: &'static str, needed: usize, found: usize) -> Result<(), MatchError> {
    if found < needed {
        return Err(MatchError::InputTooShort {
            source,
            needed,
            found,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::FeatureDescriptor;

    fn single(kind: FeatureKind, name: &'static str) -> FeatureSchema {
        FeatureSchema::new(vec![FeatureDescriptor::new(name, kind)]).expect("schema")
    }

    #[test]
    fn hip_speed_uses_horizontal_component_only() {
        let extractor = FeatureExtractor::new(single(FeatureKind::HipSpeed, "speed"));
        let inputs = PoseInputs {
            hip_velocity: Vec3::new(3.0, 100.0, 4.0),
            ..PoseInputs::default()
        };
        let vector = extractor.extract(&inputs).expect("vector");
        assert!((vector.as_slice()[0] - 5.0).abs() < 1.0e-6);
    }

    #[test]
    fn requirements_count_descriptors_per_kind() {
        let schema = FeatureSchema::new(vec![
            FeatureDescriptor::new("p0", FeatureKind::Position),
            FeatureDescriptor::new("v0", FeatureKind::Velocity),
            FeatureDescriptor::new("f0", FeatureKind::FootContact),
            FeatureDescriptor::new("p1", FeatureKind::Position),
            FeatureDescriptor::new("s", FeatureKind::HipSpeed),
        ])
        .expect("schema");
        let requirements = FeatureExtractor::new(schema).requirements();
        assert_eq!(
            requirements,
            InputRequirements {
                trajectory_positions: 2,
                trajectory_velocities: 1,
                feet: 1,
            }
        );
    }
}
