//! Typed failures for feature extraction, database construction and queries.
//!
//! The crate never panics on caller data: a short trajectory slice, a NaN
//! weight, a dimension mismatch or an empty database all surface here as a
//! [`MatchError`] with a stable [`MatchError::code`] string for diagnostics.

use core::fmt;

/// Everything that can go wrong while building or querying a feature database.
///
/// The variants are deliberately flat. Each one names the offending input so a
/// test can assert the exact failure instead of matching on a message.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MatchError {
    /// A schema was built without any feature descriptor.
    EmptySchema,
    /// The schema's total dimension exceeds [`MAX_FEATURE_DIM`].
    ///
    /// [`MAX_FEATURE_DIM`]: crate::feature::MAX_FEATURE_DIM
    FeatureDimExceeded {
        /// Requested total dimension.
        dim: usize,
        /// Largest dimension this build accepts.
        limit: usize,
    },
    /// A descriptor declares a negative or non-finite weight.
    InvalidWeight {
        /// Descriptor index inside the schema.
        index: usize,
        /// Rejected weight.
        weight: f32,
    },
    /// A descriptor declares a non-positive or non-finite scale.
    InvalidScale {
        /// Descriptor index inside the schema.
        index: usize,
        /// Rejected scale.
        scale: f32,
    },
    /// A vector, buffer or joint slice length does not match what was expected.
    DimensionMismatch {
        /// Length the callee needed.
        expected: usize,
        /// Length the caller supplied.
        found: usize,
    },
    /// A feature input slice was shorter than the schema requires.
    InputTooShort {
        /// Which input was short (`trajectory_positions`, `feet`, …).
        source: &'static str,
        /// Number of entries the schema needs.
        needed: usize,
        /// Number of entries supplied.
        found: usize,
    },
    /// A feature input position, velocity or contact amount was not finite.
    NonFiniteInput {
        /// Which input held the bad value.
        source: &'static str,
        /// Index inside that input.
        index: usize,
    },
    /// A contact amount fell outside `[0, 1]`.
    InvalidContact {
        /// Index inside the foot-contact slice.
        index: usize,
        /// Rejected amount.
        value: f32,
    },
    /// A stored frame held a non-finite component.
    NonFiniteFeature {
        /// Component index inside the frame vector.
        index: usize,
    },
    /// A query vector held a non-finite component.
    NonFiniteQuery {
        /// Component index inside the query vector.
        index: usize,
    },
    /// The database holds no frames at all.
    EmptyDatabase,
    /// The database has never been normalized (or was invalidated).
    NotNormalized,
    /// A frame was pushed after [`MotionDatabase::normalize`].
    ///
    /// [`MotionDatabase::normalize`]: crate::MotionDatabase::normalize
    AlreadyNormalized,
    /// `QueryOptions::k` was zero.
    ZeroNeighbours,
    /// `QueryOptions::k` exceeded [`MAX_NEIGHBOURS`].
    ///
    /// [`MAX_NEIGHBOURS`]: crate::query::MAX_NEIGHBOURS
    TooManyNeighbours {
        /// Requested neighbour count.
        requested: usize,
        /// Largest accepted neighbour count.
        max: usize,
    },
    /// `QueryOptions::window` was zero.
    ZeroWindow,
    /// The requested window is longer than the whole database.
    WindowTooLong {
        /// Requested window length in frames.
        window: usize,
        /// Frames available.
        frames: usize,
    },
    /// `QueryOptions::avoid_index` pointed past the last frame.
    InvalidAvoidIndex {
        /// Rejected frame index.
        index: usize,
        /// Frames available.
        frames: usize,
    },
    /// Every candidate window was excluded, so there is nothing to return.
    NoCandidate,
    /// A joint index used for pose resolution does not exist in that pose.
    MissingJoint {
        /// Rejected joint slot.
        index: u16,
    },
}

impl MatchError {
    /// Stable machine-readable code for logs and diagnostics.
    ///
    /// These strings are part of the observable contract: never rename one
    /// without a migration note.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptySchema => "MM_EMPTY_SCHEMA",
            Self::FeatureDimExceeded { .. } => "MM_FEATURE_DIM_EXCEEDED",
            Self::InvalidWeight { .. } => "MM_INVALID_WEIGHT",
            Self::InvalidScale { .. } => "MM_INVALID_SCALE",
            Self::DimensionMismatch { .. } => "MM_DIMENSION_MISMATCH",
            Self::InputTooShort { .. } => "MM_INPUT_TOO_SHORT",
            Self::NonFiniteInput { .. } => "MM_NON_FINITE_INPUT",
            Self::InvalidContact { .. } => "MM_INVALID_CONTACT",
            Self::NonFiniteFeature { .. } => "MM_NON_FINITE_FEATURE",
            Self::NonFiniteQuery { .. } => "MM_NON_FINITE_QUERY",
            Self::EmptyDatabase => "MM_EMPTY_DATABASE",
            Self::NotNormalized => "MM_NOT_NORMALIZED",
            Self::AlreadyNormalized => "MM_ALREADY_NORMALIZED",
            Self::ZeroNeighbours => "MM_ZERO_NEIGHBOURS",
            Self::TooManyNeighbours { .. } => "MM_TOO_MANY_NEIGHBOURS",
            Self::ZeroWindow => "MM_ZERO_WINDOW",
            Self::WindowTooLong { .. } => "MM_WINDOW_TOO_LONG",
            Self::InvalidAvoidIndex { .. } => "MM_INVALID_AVOID_INDEX",
            Self::NoCandidate => "MM_NO_CANDIDATE",
            Self::MissingJoint { .. } => "MM_MISSING_JOINT",
        }
    }

    /// Returns `true` when retrying with identical input cannot succeed.
    ///
    /// Every current variant is deterministic; the method exists so callers
    /// never encode that assumption themselves.
    pub const fn is_permanent(&self) -> bool {
        true
    }
}

impl fmt::Display for MatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySchema => f.write_str("feature schema declares no descriptors"),
            Self::FeatureDimExceeded { dim, limit } => {
                write!(f, "feature vector dimension {dim} exceeds limit {limit}")
            }
            Self::InvalidWeight { index, weight } => {
                write!(f, "feature {index} has invalid weight {weight}")
            }
            Self::InvalidScale { index, scale } => {
                write!(f, "feature {index} has invalid scale {scale}")
            }
            Self::DimensionMismatch { expected, found } => {
                write!(f, "expected {expected} values, found {found}")
            }
            Self::InputTooShort {
                source,
                needed,
                found,
            } => write!(
                f,
                "feature input `{source}` needs {needed} entries, found {found}"
            ),
            Self::NonFiniteInput { source, index } => {
                write!(f, "feature input `{source}`[{index}] is not finite")
            }
            Self::InvalidContact { index, value } => {
                write!(f, "foot contact {index} is {value}, expected [0, 1]")
            }
            Self::NonFiniteFeature { index } => {
                write!(f, "stored frame component {index} is not finite")
            }
            Self::NonFiniteQuery { index } => {
                write!(f, "query component {index} is not finite")
            }
            Self::EmptyDatabase => f.write_str("motion database holds no frames"),
            Self::NotNormalized => f.write_str("motion database has not been normalized"),
            Self::AlreadyNormalized => {
                f.write_str("cannot push a frame after the database was normalized")
            }
            Self::ZeroNeighbours => f.write_str("query asked for zero neighbours"),
            Self::TooManyNeighbours { requested, max } => {
                write!(
                    f,
                    "query asked for {requested} neighbours, maximum is {max}"
                )
            }
            Self::ZeroWindow => f.write_str("query window must span at least one frame"),
            Self::WindowTooLong { window, frames } => {
                write!(f, "query window of {window} frames exceeds {frames} frames")
            }
            Self::InvalidAvoidIndex { index, frames } => {
                write!(f, "avoid index {index} is outside {frames} frames")
            }
            Self::NoCandidate => f.write_str("every candidate window was excluded"),
            Self::MissingJoint { index } => {
                write!(f, "joint {index} is missing from the pose")
            }
        }
    }
}

impl std::error::Error for MatchError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable_and_distinct() {
        let errors = [
            MatchError::EmptySchema,
            MatchError::FeatureDimExceeded { dim: 64, limit: 48 },
            MatchError::InvalidWeight {
                index: 0,
                weight: -1.0,
            },
            MatchError::InvalidScale {
                index: 0,
                scale: 0.0,
            },
            MatchError::DimensionMismatch {
                expected: 3,
                found: 2,
            },
            MatchError::InputTooShort {
                source: "feet",
                needed: 1,
                found: 0,
            },
            MatchError::NonFiniteInput {
                source: "hip_position",
                index: 0,
            },
            MatchError::InvalidContact {
                index: 0,
                value: 2.0,
            },
            MatchError::NonFiniteFeature { index: 1 },
            MatchError::NonFiniteQuery { index: 1 },
            MatchError::EmptyDatabase,
            MatchError::NotNormalized,
            MatchError::AlreadyNormalized,
            MatchError::ZeroNeighbours,
            MatchError::TooManyNeighbours {
                requested: 9,
                max: 8,
            },
            MatchError::ZeroWindow,
            MatchError::WindowTooLong {
                window: 4,
                frames: 2,
            },
            MatchError::InvalidAvoidIndex {
                index: 9,
                frames: 2,
            },
            MatchError::NoCandidate,
            MatchError::MissingJoint { index: 7 },
        ];
        let mut codes: Vec<_> = errors.iter().map(MatchError::code).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), errors.len());
    }

    #[test]
    fn display_names_the_offending_value() {
        let error = MatchError::TooManyNeighbours {
            requested: 12,
            max: 8,
        };
        assert!(error.to_string().contains("12"));
        assert!(error.is_permanent());
    }
}
