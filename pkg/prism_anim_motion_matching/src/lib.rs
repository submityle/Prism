//! Motion matching: feature extraction, a normalized frame database and a
//! deterministic nearest-segment query.
//!
//! Motion matching picks a clip frame by searching a database of recorded
//! frames for the entry whose features best continue the character's current
//! pose and trajectory (design §15.5). This crate is the retrieval half only:
//! it never touches a scene, a skeleton instance or a renderer. Callers hand in
//! plain position slices and get back a [`ClipId`] plus a [`Tick`], which is
//! what the runtime needs to start an inertialized transition.
//!
//! # Module map
//!
//! - [`feature`]: [`FeatureKind`], [`FeatureDescriptor`], [`FeatureSchema`] and
//!   [`FeatureVector`] — the dense layout every other module speaks.
//! - [`extract`]: [`FeatureExtractor`] turns plain [`Vec3`] slices and contact
//!   amounts into a query vector, applying each feature's declared scale.
//! - [`database`]: [`MotionDatabase`] stores frames, normalizes them once and
//!   answers [`MotionDatabase::query`] lookups.
//! - [`query`]: [`QueryOptions`], [`MatchResult`] and [`CostBreakdown`].
//! - [`error`]: [`MatchError`], the typed failure model.
//!
//! # Invariants
//!
//! 1. **Layout.** A schema concatenates its descriptors in declaration order.
//!    One descriptor contributes [`FeatureKind::dimension`] contiguous `f32`s:
//!    `3` for [`FeatureKind::Position`], `3` for [`FeatureKind::Velocity`],
//!    `4` for [`FeatureKind::FootContact`] (`contact, x, y, z`) and `1` for
//!    [`FeatureKind::HipSpeed`]. Offsets are prefix sums of those widths, so a
//!    vector's length always equals [`FeatureSchema::dim`].
//! 2. **Scaling.** There is exactly one scaling step, inside
//!    [`FeatureExtractor`]. Position and velocity components are multiplied by
//!    `1 / scale`; the unitless contact amount is not scaled. Weight is never
//!    applied during extraction, only to costs at query time.
//! 3. **Normalization.** [`MotionDatabase::normalize`] rewrites every stored
//!    component once as a per-component z-score, `(x - mean) / std`, using the
//!    population standard deviation over all stored frames. Components whose
//!    variance is at most `1e-12` (constant tracks) are pinned to exactly
//!    `0.0` and get a standard deviation of `1.0`, so they contribute the raw
//!    deviation instead of being amplified by a near-zero divisor. Queries are
//!    normalized with the same `mean`/`std` pair; querying an unnormalized
//!    database is an error rather than a silent mismatch.
//! 4. **Cost.** The cost of one frame is
//!    `Σ_d weight_d · Σ_{j ∈ d} (q'_j − f'_j)²` over normalized components.
//!    A weight of exactly `0.0` prunes that feature's components from the loop
//!    entirely. A segment's cost is the arithmetic mean of its frames' costs,
//!    so it stays comparable with a single-frame cost.
//! 5. **Segments.** A match is a run of `window` consecutive database entries
//!    that belong to one clip and whose frame ticks strictly increase. Windows
//!    containing [`QueryOptions::avoid_index`] are skipped. One scan keeps the
//!    [`database::MAX_CANDIDATES`] cheapest candidate segments, and overlap
//!    filtering then walks that pool in cost order, so the genuinely cheapest
//!    segments are always considered first and matches returned by one query
//!    never overlap each other.
//! 6. **Tie-break.** Costs are ordered with [`f32::total_cmp`]; on an exact
//!    cost tie the smallest [`ClipId`] wins, then the smallest [`Tick`], then
//!    the smallest frame index. The rule is total and independent of scan
//!    order, so it is stable across platforms.
//! 7. **Determinism.** Every kernel is a fixed-order scalar loop over `f32`,
//!    with no hash iteration, no `sort` and no reduced-precision maths. Two
//!    identical queries against the same database return bit-identical costs.
//! 8. **No panics.** Malformed databases, mismatched dimensions, non-finite
//!    values and nonsense options all return [`MatchError`]; nothing here
//!    indexes unvalidated input.
//! 9. **Allocation.** [`MotionDatabase::query`] allocates nothing: it normalizes
//!    the query into a fixed stack buffer and keeps its candidates in fixed
//!    arrays. [`MotionDatabase::query_top_k`] allocates one result [`Vec`], and
//!    debug mode allocates one [`CostBreakdown`] per result. A hot path can use
//!    [`MotionDatabase::normalize_query_into`] plus
//!    [`MotionDatabase::query_normalized`] to allocate nothing at all.
//!
//! [`ClipId`]: prism_anim_core::ClipId
//! [`Tick`]: prism_anim_core::Tick
//! [`Vec3`]: prism_math::Vec3
#![forbid(unsafe_code)]

pub mod database;
pub mod error;
pub mod extract;
pub mod feature;
pub mod query;

#[cfg(test)]
mod tests;

pub use database::{MotionDatabase, CONSTANT_VARIANCE_EPSILON, MAX_CANDIDATES};
pub use error::MatchError;
pub use extract::{resolve_pose_joints, FeatureExtractor, InputRequirements, PoseInputs};
pub use feature::{FeatureDescriptor, FeatureKind, FeatureSchema, FeatureVector};
pub use query::{CostBreakdown, MatchResult, QueryOptions, MAX_NEIGHBOURS};
