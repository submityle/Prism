//! Feature descriptors, the dense feature layout and query vectors.
//!
//! # Layout invariant
//!
//! A [`FeatureSchema`] concatenates its descriptors in declaration order. Each
//! descriptor contributes [`FeatureKind::dimension`] contiguous `f32`s, and a
//! descriptor's offset is the sum of the widths declared before it. The schema
//! stores those offsets once so query kernels can walk the vector with a
//! running cursor instead of a lookup.
//!
//! | kind | width | components |
//! | --- | --- | --- |
//! | [`FeatureKind::Position`] | 3 | trajectory sample `x, y, z`, hip-relative |
//! | [`FeatureKind::Velocity`] | 3 | trajectory sample velocity `x, y, z` |
//! | [`FeatureKind::FootContact`] | 4 | `contact, x, y, z`, foot hip-relative |
//! | [`FeatureKind::HipSpeed`] | 1 | horizontal hip speed |
//!
//! The total width is capped at [`MAX_FEATURE_DIM`] (`48`), the feature budget
//! from the design's `0.15 ms` per-character query (§15.5). A schema is
//! immutable once built, so weights and scales cannot drift between the build
//! of the database and the queries against it.

use crate::error::MatchError;

/// Largest feature vector width this build accepts.
///
/// The design budget is `feature dimension ≤ 48` for a `k = 8`, `0.15 ms`
/// query; wider schemas are rejected at construction rather than silently
/// blowing the budget.
pub const MAX_FEATURE_DIM: usize = 48;

/// What a feature descriptor measures, and therefore how wide it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FeatureKind {
    /// A future trajectory sample position, relative to the hip joint.
    Position,
    /// A future trajectory sample linear velocity.
    Velocity,
    /// One foot: its contact amount followed by its hip-relative position.
    FootContact,
    /// The horizontal speed of the hip joint at the current frame.
    HipSpeed,
}

impl FeatureKind {
    /// Number of `f32` components one descriptor of this kind contributes.
    pub const fn dimension(self) -> usize {
        match self {
            Self::Position | Self::Velocity => 3,
            Self::FootContact => 4,
            Self::HipSpeed => 1,
        }
    }

    /// Stable short label used by diagnostics and tests.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Position => "position",
            Self::Velocity => "velocity",
            Self::FootContact => "foot-contact",
            Self::HipSpeed => "hip-speed",
        }
    }
}

/// One named feature in a [`FeatureSchema`].
///
/// `weight` scales that feature's contribution to the query cost, and `scale`
/// converts the raw input units into the schema's canonical units during
/// extraction. Both are validated when the schema is built:
///
/// - `weight` must be finite and non-negative. `0.0` disables the feature.
/// - `scale` must be finite and strictly positive. A world in centimetres uses
///   `scale = 100.0` so extracted positions read in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureDescriptor {
    name: &'static str,
    kind: FeatureKind,
    weight: f32,
    scale: f32,
}

impl FeatureDescriptor {
    /// Creates a descriptor with weight `1.0` and scale `1.0`.
    pub const fn new(name: &'static str, kind: FeatureKind) -> Self {
        Self {
            name,
            kind,
            weight: 1.0,
            scale: 1.0,
        }
    }

    /// Sets the query weight; `0.0` disables the feature.
    #[must_use]
    pub const fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Sets the extraction scale (raw units per canonical unit).
    #[must_use]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Diagnostic name, unique within a schema by convention.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// What this descriptor measures.
    pub const fn kind(&self) -> FeatureKind {
        self.kind
    }

    /// Query weight; `0.0` prunes the feature from the cost loop.
    pub const fn weight(&self) -> f32 {
        self.weight
    }

    /// Extraction scale, always finite and positive for a built schema.
    pub const fn scale(&self) -> f32 {
        self.scale
    }

    /// Number of `f32` components this descriptor contributes.
    pub const fn dimension(&self) -> usize {
        self.kind.dimension()
    }
}

/// An ordered, validated list of [`FeatureDescriptor`]s plus their offsets.
///
/// Construction is the only place where weight and scale are validated, so
/// every later consumer can trust them.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureSchema {
    descriptors: Vec<FeatureDescriptor>,
    offsets: Vec<usize>,
    dim: usize,
}

impl FeatureSchema {
    /// Validates `descriptors` and computes the dense layout.
    ///
    /// # Errors
    ///
    /// - [`MatchError::EmptySchema`] when no descriptor is declared.
    /// - [`MatchError::FeatureDimExceeded`] when the total width passes
    ///   [`MAX_FEATURE_DIM`].
    /// - [`MatchError::InvalidWeight`] for a negative or non-finite weight.
    /// - [`MatchError::InvalidScale`] for a non-positive or non-finite scale.
    pub fn new(descriptors: Vec<FeatureDescriptor>) -> Result<Self, MatchError> {
        if descriptors.is_empty() {
            return Err(MatchError::EmptySchema);
        }
        let mut offsets = Vec::with_capacity(descriptors.len());
        let mut dim = 0usize;
        for (index, descriptor) in descriptors.iter().enumerate() {
            let weight = descriptor.weight();
            if !weight.is_finite() || weight < 0.0 {
                return Err(MatchError::InvalidWeight { index, weight });
            }
            let scale = descriptor.scale();
            if !scale.is_finite() || scale <= 0.0 {
                return Err(MatchError::InvalidScale { index, scale });
            }
            offsets.push(dim);
            dim = dim.saturating_add(descriptor.dimension());
            if dim > MAX_FEATURE_DIM {
                return Err(MatchError::FeatureDimExceeded {
                    dim,
                    limit: MAX_FEATURE_DIM,
                });
            }
        }
        Ok(Self {
            descriptors,
            offsets,
            dim,
        })
    }

    /// Total width of a feature vector for this schema.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of descriptors, which is also the length of a cost breakdown.
    pub fn len(&self) -> usize {
        self.descriptors.len()
    }

    /// Always `false`; a built schema holds at least one descriptor.
    pub fn is_empty(&self) -> bool {
        self.descriptors.is_empty()
    }

    /// Descriptors in declaration order.
    pub fn descriptors(&self) -> &[FeatureDescriptor] {
        &self.descriptors
    }

    /// One descriptor by index.
    pub fn descriptor(&self, index: usize) -> Option<&FeatureDescriptor> {
        self.descriptors.get(index)
    }

    /// First component offset of every descriptor, in declaration order.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// First component offset of one descriptor.
    pub fn offset(&self, index: usize) -> Option<usize> {
        self.offsets.get(index).copied()
    }

    /// Weight of one descriptor, or `None` when the index is out of range.
    pub fn weight(&self, index: usize) -> Option<f32> {
        self.descriptors.get(index).map(FeatureDescriptor::weight)
    }
}

/// A dense feature vector laid out according to a [`FeatureSchema`].
///
/// The vector carries no schema pointer: callers keep the pairing. Every
/// [`crate::MotionDatabase`] and [`crate::FeatureExtractor`] entry point checks
/// [`FeatureVector::dim`] before touching components, so a mismatched pairing
/// is a typed error, not a misread.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FeatureVector {
    values: Vec<f32>,
}

impl FeatureVector {
    /// Wraps a dense component buffer.
    pub fn new(values: Vec<f32>) -> Self {
        Self { values }
    }

    /// Allocates a zeroed vector of `dim` components.
    pub fn zeros(dim: usize) -> Self {
        Self {
            values: vec![0.0; dim],
        }
    }

    /// Components in layout order.
    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    /// Mutable components, for kernels that fill a vector in place.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.values
    }

    /// Consumes the vector and returns its buffer.
    pub fn into_vec(self) -> Vec<f32> {
        self.values
    }

    /// Number of components.
    pub fn dim(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when the vector holds no components.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// One component by index.
    pub fn get(&self, index: usize) -> Option<f32> {
        self.values.get(index).copied()
    }
}

impl From<Vec<f32>> for FeatureVector {
    fn from(values: Vec<f32>) -> Self {
        Self::new(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_follow_the_documented_layout() {
        assert_eq!(FeatureKind::Position.dimension(), 3);
        assert_eq!(FeatureKind::Velocity.dimension(), 3);
        assert_eq!(FeatureKind::FootContact.dimension(), 4);
        assert_eq!(FeatureKind::HipSpeed.dimension(), 1);
        assert_eq!(FeatureKind::Position.label(), "position");
    }

    #[test]
    fn schema_offsets_are_prefix_sums() {
        let schema = FeatureSchema::new(vec![
            FeatureDescriptor::new("traj_0", FeatureKind::Position),
            FeatureDescriptor::new("vel_0", FeatureKind::Velocity),
            FeatureDescriptor::new("foot_l", FeatureKind::FootContact),
            FeatureDescriptor::new("hip_speed", FeatureKind::HipSpeed),
        ])
        .expect("valid schema");
        assert_eq!(schema.len(), 4);
        assert_eq!(schema.dim(), 11);
        assert_eq!(schema.offsets(), &[0, 3, 6, 10]);
        assert_eq!(schema.offset(2), Some(6));
        assert_eq!(schema.offset(4), None);
        assert!(!schema.is_empty());
    }

    #[test]
    fn descriptor_builder_keeps_values() {
        let descriptor = FeatureDescriptor::new("traj", FeatureKind::Position)
            .with_weight(2.5)
            .with_scale(100.0);
        assert_eq!(descriptor.name(), "traj");
        assert_eq!(descriptor.kind(), FeatureKind::Position);
        assert_eq!(descriptor.weight(), 2.5);
        assert_eq!(descriptor.scale(), 100.0);
        assert_eq!(descriptor.dimension(), 3);
    }
}
