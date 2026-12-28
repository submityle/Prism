//! Tunables that shape a fracture pattern.
//!
//! # Provenance
//!
//! This module contains **no Unreal Engine source or derived code**. These are
//! plain authoring parameters with no algorithmic content.

use crate::math::scalar::Real;

/// Maximum number of seed sites a fracture pattern may scatter.
///
/// The decomposition intersects every site's cell against a bisector for every
/// other site, so the work is quadratic in the seed count and the cell planes
/// are `O(n)` per site. `seed_count` is authored data (and serialized with the
/// config), so it is capped before any buffer is sized from it. 8192 seeds is
/// already far past a shippable fracture pattern and keeps a single shatter
/// inside an interactive budget.
pub const MAX_FRACTURE_SEEDS: usize = 1 << 13;

/// A [`FractureConfig`] whose parameters cannot be used safely.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FractureConfigError {
    /// `seed_count` exceeded [`MAX_FRACTURE_SEEDS`].
    TooManySeeds {
        /// The requested seed count.
        count: usize,
        /// The configured cap.
        max: usize,
    },
    /// A floating-point parameter was non-finite or outside its valid range.
    InvalidParameter {
        /// Name of the offending field.
        name: &'static str,
    },
}

impl core::fmt::Display for FractureConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FractureConfigError::TooManySeeds { count, max } => {
                write!(f, "fracture seed count {count} exceeds the cap of {max}")
            }
            FractureConfigError::InvalidParameter { name } => {
                write!(f, "fracture config field `{name}` is non-finite or negative")
            }
        }
    }
}

/// Parameters controlling how seed sites are scattered and how the resulting
/// convex cells are filtered.
#[derive(Clone, Copy, PartialEq, Debug)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub struct FractureConfig {
    /// Total number of seed sites (and therefore fragments before filtering).
    pub seed_count: usize,
    /// Fraction of seeds (in `[0, 1]`) concentrated near the impact point for
    /// [`crate::fracture::pattern::scatter_impact`]; the remainder are uniform.
    pub impact_cluster_fraction: Real,
    /// Radius of the impact cluster in world units.
    pub impact_cluster_radius: Real,
    /// Fragments whose volume is below this threshold are discarded as slivers.
    pub min_fragment_volume: Real,
    /// Magnitude of the deterministic symbolic perturbation applied to seeds
    /// to break exact geometric ties.
    pub seed_jitter: Real,
    /// Seed for the deterministic scatter generator.
    pub rng_seed: u64,
}

impl FractureConfig {
    /// Default number of seeds.
    pub const DEFAULT_SEED_COUNT: usize = 16;
    /// Default impact cluster fraction.
    pub const DEFAULT_IMPACT_CLUSTER_FRACTION: Real = 0.6;
    /// Default impact cluster radius.
    pub const DEFAULT_IMPACT_CLUSTER_RADIUS: Real = 0.25;
    /// Default sliver-rejection volume.
    pub const DEFAULT_MIN_FRAGMENT_VOLUME: Real = 1e-6;
    /// Default symbolic-perturbation magnitude.
    pub const DEFAULT_SEED_JITTER: Real = 1e-4;
    /// Default generator seed.
    pub const DEFAULT_RNG_SEED: u64 = 0x5EED;

    /// Returns the seed count actually used by the scatters, clamped to
    /// [`MAX_FRACTURE_SEEDS`].
    ///
    /// The scatter functions are infallible, so they clamp rather than reject;
    /// call [`FractureConfig::validate`] when an over-cap request should be an
    /// error instead of a trivially smaller pattern.
    #[must_use]
    pub const fn effective_seed_count(&self) -> usize {
        if self.seed_count > MAX_FRACTURE_SEEDS {
            MAX_FRACTURE_SEEDS
        } else {
            self.seed_count
        }
    }

    /// Validates the authored parameters before a fracture run.
    ///
    /// Rejects a seed count above [`MAX_FRACTURE_SEEDS`] and non-finite (or
    /// negative) radius, volume, or jitter values. The scatter functions clamp
    /// the seed count and ignore a non-positive jitter, so this is the strict
    /// entry point for callers that would rather fail loudly than silently
    /// produce a different pattern than they authored.
    pub fn validate(&self) -> Result<(), FractureConfigError> {
        if self.seed_count > MAX_FRACTURE_SEEDS {
            return Err(FractureConfigError::TooManySeeds {
                count: self.seed_count,
                max: MAX_FRACTURE_SEEDS,
            });
        }
        for (name, value, allow_negative) in [
            (
                "impact_cluster_fraction",
                self.impact_cluster_fraction,
                true,
            ),
            ("impact_cluster_radius", self.impact_cluster_radius, false),
            ("min_fragment_volume", self.min_fragment_volume, false),
            ("seed_jitter", self.seed_jitter, false),
        ] {
            if !value.is_finite() || (!allow_negative && value < 0.0) {
                return Err(FractureConfigError::InvalidParameter { name });
            }
        }
        Ok(())
    }
}

impl Default for FractureConfig {
    fn default() -> Self {
        FractureConfig {
            seed_count: Self::DEFAULT_SEED_COUNT,
            impact_cluster_fraction: Self::DEFAULT_IMPACT_CLUSTER_FRACTION,
            impact_cluster_radius: Self::DEFAULT_IMPACT_CLUSTER_RADIUS,
            min_fragment_volume: Self::DEFAULT_MIN_FRAGMENT_VOLUME,
            seed_jitter: Self::DEFAULT_SEED_JITTER,
            rng_seed: Self::DEFAULT_RNG_SEED,
        }
    }
}
