//! The shared animation error model.
//!
//! Everything that can consume untrusted data — compressed clips, graph
//! assets, hot-reloaded definitions — funnels into [`AnimError`]. The runtime
//! maps each variant onto a degradation rung (`L0`–`L4`) and never panics on
//! bad input, which is the contract behind the `SAF-*` requirements.

use core::fmt;

/// Result alias used by every fallible animation API.
pub type AnimResult<T> = Result<T, AnimError>;

/// Typed animation failure.
///
/// The five variants are deliberately coarse: they map one-to-one onto the
/// degradation ladder documented in the design (`REL-01`).
#[derive(Clone, PartialEq, Eq)]
pub enum AnimError {
    /// The bytes or in-memory structure are structurally invalid (unsorted
    /// keys, duplicated joints, truncated tables, non-finite constants).
    Malformed {
        /// Human-readable context naming the offending field.
        context: &'static str,
    },
    /// The asset declares a format version this build cannot read.
    UnsupportedVersion {
        /// Version found in the asset header.
        found: u32,
        /// Highest version this build understands.
        supported: u32,
    },
    /// A hard resource limit would be exceeded.
    ///
    /// `limit` and `actual` are in the unit named by `unit` (`bytes`,
    /// `joints`, `nodes`, …).
    BudgetExceeded {
        /// Limit declared by the engine's budget policy.
        limit: u64,
        /// Value the asset or call requested.
        actual: u64,
        /// Unit of both numbers.
        unit: &'static str,
    },
    /// A reference (joint, clip, node, marker, slot) does not resolve.
    InvalidReference {
        /// Kind of the dangling reference.
        kind: &'static str,
    },
    /// The feature exists in the format but is not implemented by this build.
    Unsupported {
        /// Name of the unimplemented feature.
        feature: &'static str,
    },
}

impl AnimError {
    /// Short, stable machine-readable code for logs and diagnostics.
    ///
    /// These strings are part of the observable contract (`REL-10`): never
    /// rename them without a migration note.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Malformed { .. } => "ANIM_MALFORMED",
            Self::UnsupportedVersion { .. } => "ANIM_UNSUPPORTED_VERSION",
            Self::BudgetExceeded { .. } => "ANIM_BUDGET_EXCEEDED",
            Self::InvalidReference { .. } => "ANIM_INVALID_REFERENCE",
            Self::Unsupported { .. } => "ANIM_UNSUPPORTED",
        }
    }

    /// Convenience constructor for structural failures.
    pub const fn malformed(context: &'static str) -> Self {
        Self::Malformed { context }
    }

    /// Convenience constructor for dangling references.
    pub const fn invalid_reference(kind: &'static str) -> Self {
        Self::InvalidReference { kind }
    }

    /// Returns `true` when retrying with identical input cannot succeed.
    ///
    /// All current variants are deterministic failures; the method exists so
    /// callers never encode that assumption themselves.
    pub const fn is_permanent(&self) -> bool {
        true
    }
}

impl fmt::Display for AnimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { context } => write!(f, "malformed animation data: {context}"),
            Self::UnsupportedVersion { found, supported } => write!(
                f,
                "unsupported animation version {found} (this build supports up to {supported})"
            ),
            Self::BudgetExceeded {
                limit,
                actual,
                unit,
            } => write!(
                f,
                "animation budget exceeded: {actual} {unit} requested, limit {limit} {unit}"
            ),
            Self::InvalidReference { kind } => write!(f, "dangling animation reference: {kind}"),
            Self::Unsupported { feature } => write!(f, "unsupported animation feature: {feature}"),
        }
    }
}

impl fmt::Debug for AnimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.code())?;
        fmt::Display::fmt(self, f)?;
        f.write_str(")")
    }
}

impl std::error::Error for AnimError {}

impl From<AnimError> for String {
    fn from(value: AnimError) -> Self {
        value.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable_and_distinct() {
        let errors = [
            AnimError::malformed("keys"),
            AnimError::UnsupportedVersion {
                found: 3,
                supported: 2,
            },
            AnimError::BudgetExceeded {
                limit: 1,
                actual: 2,
                unit: "joints",
            },
            AnimError::invalid_reference("clip"),
            AnimError::Unsupported { feature: "vat" },
        ];
        let mut codes: Vec<_> = errors.iter().map(AnimError::code).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), errors.len());
    }

    #[test]
    fn display_includes_context() {
        let err = AnimError::UnsupportedVersion {
            found: 9,
            supported: 2,
        };
        assert!(err.to_string().contains('9'));
    }
}
