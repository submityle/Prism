//! Typed failure model for the IK solvers.
//!
//! Solver inputs come from animation data (rest poses), authoring (contact
//! markers, targets from gameplay) and P2 physics queries, all of which can be
//! malformed. Following the crate-wide `SAF-*` contract, every failure is a
//! value in a [`Result`]; nothing panics and nothing propagates a `NaN`.
//!
//! # Invariants
//!
//! - Every variant carries enough context (the offending field name or joint)
//!   to be logged without the call site.
//! - [`IkError::code`] strings are stable and machine-readable (`REL-10`);
//!   never rename one without a migration note.
//! - [`From<IkError> for AnimError`] maps onto the shared degradation ladder, so
//!   the runtime treats a broken solver call exactly like a broken asset.

use core::fmt;
use prism_anim_core::{AnimError, JointIndex};

/// Result alias used by every fallible IK API.
pub type IkResult<T> = Result<T, IkError>;

/// A solver rejected its input.
///
/// The variants are deliberately coarse: they describe *why* the input cannot
/// produce a pose, not which internal branch noticed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IkError {
    /// A vector, quaternion or angle argument held a non-finite component.
    NonFinite {
        /// Name of the offending argument.
        field: &'static str,
    },
    /// A joint index does not resolve in the supplied skeleton or pose.
    JointOutOfRange {
        /// The index that failed to resolve.
        joint: JointIndex,
    },
    /// The three joints are not laid out as `root -> mid -> end`.
    NotAChain {
        /// The joint whose parent is not the previous chain joint.
        joint: JointIndex,
    },
    /// A bone has (numerically) zero length, so its direction is undefined.
    DegenerateBone {
        /// The joint at the head of the degenerate bone.
        joint: JointIndex,
    },
    /// A limit band is inverted, negative or outside its valid domain.
    InvalidLimit {
        /// Name of the offending limit.
        what: &'static str,
    },
    /// The pose holds fewer joints than the skeleton it is evaluated against.
    PoseTooSmall {
        /// Joint count of the pose.
        pose: usize,
        /// Joint count of the skeleton.
        skeleton: usize,
    },
    /// A direction had zero length where an aim/bend direction is required.
    DegenerateDirection {
        /// Name of the offending argument.
        field: &'static str,
    },
    /// The skeleton has more joints than a [`JointIndex`] can address.
    TooManyJoints {
        /// Joint count of the skeleton.
        count: usize,
    },
    /// A limb's bone lengths leave no reachable shell (a bone is too short).
    DegenerateLimb,
}

impl IkError {
    /// Short, stable machine-readable code for diagnostics and logs.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::NonFinite { .. } => "IK_NON_FINITE",
            Self::JointOutOfRange { .. } => "IK_JOINT_OUT_OF_RANGE",
            Self::NotAChain { .. } => "IK_NOT_A_CHAIN",
            Self::DegenerateBone { .. } => "IK_DEGENERATE_BONE",
            Self::InvalidLimit { .. } => "IK_INVALID_LIMIT",
            Self::PoseTooSmall { .. } => "IK_POSE_TOO_SMALL",
            Self::DegenerateDirection { .. } => "IK_DEGENERATE_DIRECTION",
            Self::TooManyJoints { .. } => "IK_TOO_MANY_JOINTS",
            Self::DegenerateLimb => "IK_DEGENERATE_LIMB",
        }
    }

    /// Convenience constructor for a non-finite argument.
    pub const fn non_finite(field: &'static str) -> Self {
        Self::NonFinite { field }
    }
}

impl fmt::Display for IkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { field } => write!(f, "non-finite IK input: {field}"),
            Self::JointOutOfRange { joint } => {
                write!(f, "joint {joint:?} is outside the skeleton")
            }
            Self::NotAChain { joint } => {
                write!(f, "joint {joint:?} is not the child of the previous chain joint")
            }
            Self::DegenerateBone { joint } => {
                write!(f, "joint {joint:?} heads a zero-length bone")
            }
            Self::InvalidLimit { what } => write!(f, "invalid IK limit: {what}"),
            Self::PoseTooSmall { pose, skeleton } => write!(
                f,
                "pose holds {pose} joints but the skeleton needs {skeleton}"
            ),
            Self::DegenerateDirection { field } => {
                write!(f, "zero-length IK direction: {field}")
            }
            Self::TooManyJoints { count } => {
                write!(f, "skeleton has {count} joints, more than a JointIndex can address")
            }
            Self::DegenerateLimb => {
                write!(f, "limb bone is shorter than the minimum solvable length")
            }
        }
    }
}

impl std::error::Error for IkError {}

impl From<IkError> for AnimError {
    fn from(value: IkError) -> Self {
        match value {
            IkError::NonFinite { .. }
            | IkError::DegenerateBone { .. }
            | IkError::DegenerateLimb => {
                AnimError::malformed("non-finite IK input")
            }
            _ => AnimError::invalid_reference("ik"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable_and_distinct() {
        let errors = [
            IkError::non_finite("target"),
            IkError::JointOutOfRange {
                joint: JointIndex::new(1),
            },
            IkError::NotAChain {
                joint: JointIndex::new(2),
            },
            IkError::DegenerateBone {
                joint: JointIndex::new(1),
            },
            IkError::InvalidLimit { what: "bend" },
            IkError::PoseTooSmall {
                pose: 1,
                skeleton: 3,
            },
            IkError::DegenerateDirection { field: "pole" },
            IkError::TooManyJoints { count: 70_000 },
            IkError::DegenerateLimb,
        ];
        let mut codes: Vec<_> = errors.iter().map(IkError::code).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), errors.len());
        for error in errors {
            assert!(error.to_string().len() > 8);
        }
    }

    #[test]
    fn maps_onto_shared_animation_error() {
        let mapped: AnimError = IkError::non_finite("target").into();
        assert_eq!(mapped.code(), "ANIM_MALFORMED");
        let dangling: AnimError = IkError::NotAChain {
            joint: JointIndex::new(4),
        }
        .into();
        assert_eq!(dangling.code(), "ANIM_INVALID_REFERENCE");
    }
}
