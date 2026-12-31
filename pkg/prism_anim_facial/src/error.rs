//! Typed failures for the facial pipeline.
//!
//! Every fallible constructor and solver returns [`FaceError`]. Each variant
//! owns a stable `FACE_*` code ([`FaceError::code`]) so logs, diagnostics and
//! the degradation ladder can match on it without parsing text. Rendering
//! never panics on malformed face data: the error is reported, the offending
//! channel is dropped or zeroed, and the frame continues (design §11.4).

use core::fmt;

use prism_anim_core::AnimError;

use crate::rig::MorphId;

/// A facial-animation failure with a stable machine-readable code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FaceError {
    /// A rig was built with no neutral vertices.
    EmptyMesh,
    /// The morph-target table would exceed [`crate::MAX_MORPH_TARGETS`].
    TargetLimit {
        /// Inclusive limit from the design budget.
        limit: usize,
        /// Count the caller requested.
        actual: usize,
    },
    /// The neutral mesh would exceed [`crate::MAX_VERTICES`].
    VertexLimit {
        /// Inclusive limit from the design budget.
        limit: usize,
        /// Count the caller requested.
        actual: usize,
    },
    /// A delta block or mesh does not match the rig's vertex count.
    VertexCountMismatch {
        /// Vertex count the rig was built with.
        expected: usize,
        /// Vertex count of the offending input.
        actual: usize,
    },
    /// A weight slice, layer or solver does not match the rig's target count.
    TargetCountMismatch {
        /// Target count the rig was built with.
        expected: usize,
        /// Target count of the offending input.
        actual: usize,
    },
    /// Two morph targets share a name.
    DuplicateName {
        /// Target that collided with an already registered name.
        target: MorphId,
    },
    /// A morph target was registered with an empty name.
    EmptyTargetName {
        /// Target being registered.
        target: MorphId,
    },
    /// A neutral position is not finite.
    NonFiniteNeutral {
        /// Offending vertex.
        vertex: usize,
    },
    /// A morph delta is not finite.
    NonFiniteDelta {
        /// Target being registered.
        target: MorphId,
        /// Offending vertex.
        vertex: usize,
    },
    /// A layer weight or layer value is not finite.
    ///
    /// `layer` is the position in the drive chain: `0` is the base weight
    /// set, `1..=n` are the `n` additive layers, and `n + 1` is the override
    /// set.
    NonFiniteWeight {
        /// Index of the offending additive layer in the solve input.
        layer: usize,
    },
    /// The corrective table would exceed [`crate::MAX_CORRECTIVES`].
    CorrectiveLimit {
        /// Inclusive limit from the design budget.
        limit: usize,
        /// Count the caller requested.
        actual: usize,
    },
    /// Two corrective rules share an id.
    DuplicateRule {
        /// Offending rule id.
        rule: u32,
    },
    /// A corrective rule references a target that the rig does not have.
    InvalidRuleReference {
        /// Offending rule id.
        rule: u32,
    },
    /// A corrective target has no non-zero delta, so it cannot be fitted.
    EmptyTargetDelta {
        /// Offending target.
        target: MorphId,
    },
    /// An RBF fit was given more probes than [`crate::corrective::MAX_RBF_PROBES`].
    ProbeLimit {
        /// Inclusive limit.
        limit: usize,
        /// Count the caller requested.
        actual: usize,
    },
    /// RBF probes disagree on the weight-space dimension.
    ProbeLayout {
        /// Dimension of the first probe.
        expected: usize,
        /// Dimension of the offending probe.
        actual: usize,
    },
    /// A probe's authored mesh contains a non-finite position.
    NonFiniteProbe {
        /// Index of the offending probe in the fit input.
        probe: usize,
        /// Offending vertex.
        vertex: usize,
    },
    /// A probe's weight vector contains a non-finite value.
    NonFiniteProbeWeight {
        /// Index of the offending probe in the fit input.
        probe: usize,
        /// Offending target index inside the weight vector.
        target: usize,
    },
    /// A corrective rule parameter (threshold, gain or band) is invalid.
    InvalidRuleParameter {
        /// Offending rule id.
        rule: u32,
    },
    /// An RBF kernel width is non-finite or not positive.
    InvalidEpsilon,
    /// A jaw rotation axis is non-finite or zero length.
    InvalidJawAxis,
    /// A jaw opening limit is non-finite or outside `(0, 80]` degrees.
    InvalidJawLimit,
    /// An eye cone limit is non-finite or outside `(0, 180]` degrees.
    InvalidEyeLimit,
    /// A head frame is non-finite or degenerate (zero-length or parallel
    /// forward/up axes).
    InvalidHeadFrame,
    /// A gaze target, audio level or other scalar input is not finite.
    NonFiniteTarget,
    /// A blink timing parameter is out of range.
    InvalidBlinkTiming {
        /// Name of the offending parameter.
        field: &'static str,
    },
    /// A smoothing time constant, gain or gate is invalid.
    InvalidTimeConstant {
        /// Name of the offending parameter.
        field: &'static str,
    },
    /// A viseme track has no keys.
    EmptyVisemeTrack,
    /// Viseme keys are not strictly ordered by tick.
    UnsortedVisemeKey {
        /// Index of the offending key.
        index: usize,
    },
    /// A viseme key weight is not finite or outside `[0, 1]`.
    NonFiniteVisemeWeight {
        /// Index of the offending key.
        index: usize,
    },
    /// A viseme track would exceed [`crate::viseme::MAX_VISEME_KEYS`].
    VisemeKeyLimit {
        /// Inclusive limit.
        limit: usize,
        /// Count the caller requested.
        actual: usize,
    },
    /// A phoneme label is missing from [`crate::viseme::PHONEME_TABLE`].
    UnknownPhoneme,
}

impl FaceError {
    /// Stable, machine-readable failure code (`FACE_*`).
    ///
    /// These strings are part of the observable contract: never rename them
    /// without a migration note.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptyMesh => "FACE_EMPTY_MESH",
            Self::TargetLimit { .. } => "FACE_TARGET_LIMIT",
            Self::VertexLimit { .. } => "FACE_VERTEX_LIMIT",
            Self::VertexCountMismatch { .. } => "FACE_VERTEX_COUNT_MISMATCH",
            Self::TargetCountMismatch { .. } => "FACE_TARGET_COUNT_MISMATCH",
            Self::DuplicateName { .. } => "FACE_DUPLICATE_NAME",
            Self::EmptyTargetName { .. } => "FACE_EMPTY_TARGET_NAME",
            Self::NonFiniteNeutral { .. } => "FACE_NON_FINITE_NEUTRAL",
            Self::NonFiniteDelta { .. } => "FACE_NON_FINITE_DELTA",
            Self::NonFiniteWeight { .. } => "FACE_NON_FINITE_WEIGHT",
            Self::CorrectiveLimit { .. } => "FACE_CORRECTIVE_LIMIT",
            Self::DuplicateRule { .. } => "FACE_DUPLICATE_RULE",
            Self::InvalidRuleReference { .. } => "FACE_INVALID_RULE_REFERENCE",
            Self::EmptyTargetDelta { .. } => "FACE_EMPTY_TARGET_DELTA",
            Self::ProbeLimit { .. } => "FACE_PROBE_LIMIT",
            Self::ProbeLayout { .. } => "FACE_PROBE_LAYOUT",
            Self::NonFiniteProbe { .. } => "FACE_NON_FINITE_PROBE",
            Self::NonFiniteProbeWeight { .. } => "FACE_NON_FINITE_PROBE_WEIGHT",
            Self::InvalidRuleParameter { .. } => "FACE_INVALID_RULE_PARAMETER",
            Self::InvalidEpsilon => "FACE_INVALID_EPSILON",
            Self::InvalidJawAxis => "FACE_INVALID_JAW_AXIS",
            Self::InvalidJawLimit => "FACE_INVALID_JAW_LIMIT",
            Self::InvalidEyeLimit => "FACE_INVALID_EYE_LIMIT",
            Self::InvalidHeadFrame => "FACE_INVALID_HEAD_FRAME",
            Self::NonFiniteTarget => "FACE_NON_FINITE_TARGET",
            Self::InvalidBlinkTiming { .. } => "FACE_INVALID_BLINK_TIMING",
            Self::InvalidTimeConstant { .. } => "FACE_INVALID_TIME_CONSTANT",
            Self::EmptyVisemeTrack => "FACE_EMPTY_VISEME_TRACK",
            Self::UnsortedVisemeKey { .. } => "FACE_UNSORTED_VISEME_KEY",
            Self::NonFiniteVisemeWeight { .. } => "FACE_NON_FINITE_VISEME_WEIGHT",
            Self::VisemeKeyLimit { .. } => "FACE_VISEME_KEY_LIMIT",
            Self::UnknownPhoneme => "FACE_UNKNOWN_PHONEME",
        }
    }
}

impl fmt::Display for FaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => f.write_str("facial rig has no neutral vertices"),
            Self::TargetLimit { limit, actual } => {
                write!(f, "morph target budget exceeded: {actual} requested, limit {limit}")
            }
            Self::VertexLimit { limit, actual } => {
                write!(f, "vertex budget exceeded: {actual} requested, limit {limit}")
            }
            Self::VertexCountMismatch { expected, actual } => write!(
                f,
                "vertex count mismatch: expected {expected}, got {actual}"
            ),
            Self::TargetCountMismatch { expected, actual } => write!(
                f,
                "morph target count mismatch: expected {expected}, got {actual}"
            ),
            Self::DuplicateName { target } => {
                write!(f, "duplicate morph target name at {target:?}")
            }
            Self::EmptyTargetName { target } => {
                write!(f, "morph target {target:?} has an empty name")
            }
            Self::NonFiniteNeutral { vertex } => {
                write!(f, "neutral position of vertex {vertex} is not finite")
            }
            Self::NonFiniteDelta { target, vertex } => {
                write!(f, "delta of {target:?} at vertex {vertex} is not finite")
            }
            Self::NonFiniteWeight { layer } => {
                write!(f, "additive layer {layer} has a non-finite weight")
            }
            Self::CorrectiveLimit { limit, actual } => write!(
                f,
                "corrective budget exceeded: {actual} requested, limit {limit}"
            ),
            Self::DuplicateRule { rule } => write!(f, "duplicate corrective rule id {rule}"),
            Self::InvalidRuleReference { rule } => {
                write!(f, "corrective rule {rule} references a missing morph target")
            }
            Self::EmptyTargetDelta { target } => {
                write!(f, "corrective target {target:?} has a zero delta")
            }
            Self::ProbeLimit { limit, actual } => {
                write!(f, "RBF probe budget exceeded: {actual} requested, limit {limit}")
            }
            Self::ProbeLayout { expected, actual } => write!(
                f,
                "RBF probes disagree on dimension: expected {expected}, got {actual}"
            ),
            Self::NonFiniteProbe { probe, vertex } => write!(
                f,
                "RBF probe {probe} has a non-finite position at vertex {vertex}"
            ),
            Self::NonFiniteProbeWeight { probe, target } => write!(
                f,
                "RBF probe {probe} has a non-finite weight for target {target}"
            ),
            Self::InvalidRuleParameter { rule } => {
                write!(f, "corrective rule {rule} has an invalid parameter")
            }
            Self::InvalidEpsilon => f.write_str("RBF kernel width is degenerate"),
            Self::InvalidJawAxis => f.write_str("jaw rotation axis is degenerate"),
            Self::InvalidJawLimit => f.write_str("jaw opening limit is out of range"),
            Self::InvalidEyeLimit => f.write_str("eye cone limit is out of range"),
            Self::InvalidHeadFrame => f.write_str("head frame is degenerate"),
            Self::NonFiniteTarget => f.write_str("gaze target is not finite"),
            Self::InvalidBlinkTiming { field } => {
                write!(f, "blink parameter `{field}` is out of range")
            }
            Self::InvalidTimeConstant { field } => {
                write!(f, "smoothing parameter `{field}` is out of range")
            }
            Self::EmptyVisemeTrack => f.write_str("viseme track has no keys"),
            Self::UnsortedVisemeKey { index } => {
                write!(f, "viseme key {index} is not ordered by tick")
            }
            Self::NonFiniteVisemeWeight { index } => {
                write!(f, "viseme key {index} has an invalid weight")
            }
            Self::VisemeKeyLimit { limit, actual } => {
                write!(f, "viseme key budget exceeded: {actual} requested, limit {limit}")
            }
            Self::UnknownPhoneme => f.write_str("phoneme label is not in the mapping table"),
        }
    }
}

impl std::error::Error for FaceError {}

impl From<FaceError> for AnimError {
    fn from(value: FaceError) -> Self {
        match value {
            FaceError::TargetLimit { limit, actual } => AnimError::BudgetExceeded {
                limit: limit as u64,
                actual: actual as u64,
                unit: "morph_targets",
            },
            FaceError::VertexLimit { limit, actual } => AnimError::BudgetExceeded {
                limit: limit as u64,
                actual: actual as u64,
                unit: "vertices",
            },
            FaceError::CorrectiveLimit { limit, actual } => AnimError::BudgetExceeded {
                limit: limit as u64,
                actual: actual as u64,
                unit: "correctives",
            },
            FaceError::ProbeLimit { limit, actual } => AnimError::BudgetExceeded {
                limit: limit as u64,
                actual: actual as u64,
                unit: "rbf_probes",
            },
            FaceError::VisemeKeyLimit { limit, actual } => AnimError::BudgetExceeded {
                limit: limit as u64,
                actual: actual as u64,
                unit: "viseme_keys",
            },
            FaceError::InvalidRuleReference { .. } => AnimError::invalid_reference("morph_target"),
            FaceError::DuplicateName { .. } => AnimError::malformed("duplicate morph target name"),
            FaceError::EmptyTargetName { .. } => AnimError::malformed("empty morph target name"),
            FaceError::NonFiniteNeutral { .. } => AnimError::malformed("non-finite neutral position"),
            FaceError::NonFiniteDelta { .. } => AnimError::malformed("non-finite morph delta"),
            FaceError::NonFiniteWeight { .. } => AnimError::malformed("non-finite layer weight"),
            FaceError::DuplicateRule { .. } => AnimError::malformed("duplicate corrective rule id"),
            FaceError::EmptyTargetDelta { .. } => {
                AnimError::malformed("corrective target has zero delta")
            }
            FaceError::ProbeLayout { .. } => AnimError::malformed("RBF probe layout mismatch"),
            FaceError::NonFiniteProbe { .. } => AnimError::malformed("non-finite RBF probe"),
            FaceError::NonFiniteProbeWeight { .. } => {
                AnimError::malformed("non-finite RBF probe weight")
            }
            FaceError::InvalidRuleParameter { .. } => {
                AnimError::malformed("invalid corrective rule parameter")
            }
            FaceError::InvalidEpsilon => AnimError::malformed("degenerate RBF kernel width"),
            FaceError::InvalidJawAxis => AnimError::malformed("degenerate jaw axis"),
            FaceError::InvalidJawLimit => AnimError::malformed("jaw limit out of range"),
            FaceError::InvalidEyeLimit => AnimError::malformed("eye limit out of range"),
            FaceError::InvalidHeadFrame => AnimError::malformed("degenerate head frame"),
            FaceError::NonFiniteTarget => AnimError::malformed("non-finite gaze target"),
            FaceError::InvalidBlinkTiming { .. } => AnimError::malformed("blink timing out of range"),
            FaceError::InvalidTimeConstant { .. } => {
                AnimError::malformed("smoothing parameter out of range")
            }
            FaceError::EmptyVisemeTrack => AnimError::malformed("empty viseme track"),
            FaceError::UnsortedVisemeKey { .. } => AnimError::malformed("unsorted viseme key"),
            FaceError::NonFiniteVisemeWeight { .. } => AnimError::malformed("invalid viseme weight"),
            FaceError::UnknownPhoneme => AnimError::Unsupported { feature: "unknown_phoneme" },
            FaceError::EmptyMesh => AnimError::malformed("empty face mesh"),
            FaceError::VertexCountMismatch { .. } => AnimError::malformed("vertex count mismatch"),
            FaceError::TargetCountMismatch { .. } => {
                AnimError::malformed("morph target count mismatch")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;
    use alloc::vec::Vec;

    fn sample_errors() -> Vec<FaceError> {
        vec![
            FaceError::EmptyMesh,
            FaceError::TargetLimit {
                limit: 4,
                actual: 5,
            },
            FaceError::VertexLimit {
                limit: 4,
                actual: 5,
            },
            FaceError::VertexCountMismatch {
                expected: 1,
                actual: 2,
            },
            FaceError::TargetCountMismatch {
                expected: 1,
                actual: 2,
            },
            FaceError::DuplicateName {
                target: MorphId::new(1),
            },
            FaceError::EmptyTargetName {
                target: MorphId::new(0),
            },
            FaceError::NonFiniteNeutral { vertex: 3 },
            FaceError::NonFiniteDelta {
                target: MorphId::new(0),
                vertex: 3,
            },
            FaceError::NonFiniteWeight { layer: 0 },
            FaceError::CorrectiveLimit {
                limit: 32,
                actual: 33,
            },
            FaceError::DuplicateRule { rule: 7 },
            FaceError::InvalidRuleReference { rule: 7 },
            FaceError::EmptyTargetDelta {
                target: MorphId::new(2),
            },
            FaceError::ProbeLimit {
                limit: 64,
                actual: 65,
            },
            FaceError::ProbeLayout {
                expected: 4,
                actual: 5,
            },
            FaceError::NonFiniteProbe {
                probe: 2,
                vertex: 5,
            },
            FaceError::NonFiniteProbeWeight {
                probe: 2,
                target: 3,
            },
            FaceError::InvalidRuleParameter { rule: 4 },
            FaceError::InvalidEpsilon,
            FaceError::InvalidJawAxis,
            FaceError::InvalidJawLimit,
            FaceError::InvalidEyeLimit,
            FaceError::InvalidHeadFrame,
            FaceError::NonFiniteTarget,
            FaceError::InvalidBlinkTiming { field: "duration" },
            FaceError::InvalidTimeConstant { field: "attack" },
            FaceError::EmptyVisemeTrack,
            FaceError::UnsortedVisemeKey { index: 3 },
            FaceError::NonFiniteVisemeWeight { index: 3 },
            FaceError::VisemeKeyLimit {
                limit: 4096,
                actual: 4097,
            },
            FaceError::UnknownPhoneme,
        ]
    }

    #[test]
    fn codes_are_stable_and_distinct() {
        let errors = sample_errors();
        let mut codes: Vec<&'static str> = errors.iter().map(FaceError::code).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), errors.len());
        for code in &codes {
            assert!(code.starts_with("FACE_"), "unexpected code {code}");
        }
    }

    #[test]
    fn display_is_stable_and_maps_to_anim_error() {
        let err = FaceError::VertexCountMismatch {
            expected: 10,
            actual: 11,
        };
        assert!(err.to_string().contains("10"));
        assert_eq!(err.clone().code(), "FACE_VERTEX_COUNT_MISMATCH");
        assert_eq!(err.to_string(), "vertex count mismatch: expected 10, got 11");

        let anim: AnimError = FaceError::TargetLimit {
            limit: 4,
            actual: 9,
        }
        .into();
        assert_eq!(anim.code(), "ANIM_BUDGET_EXCEEDED");
        let anim: AnimError = FaceError::InvalidRuleReference { rule: 3 }.into();
        assert_eq!(anim.code(), "ANIM_INVALID_REFERENCE");
    }
}
