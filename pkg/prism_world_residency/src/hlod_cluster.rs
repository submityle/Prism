//! Deterministic bottom-up partition of leaf nodes into an HLOD cluster hierarchy.
//!
//! [`build_hlod_clusters`] turns a flat table of leaves (each an integer AABB
//! plus a content digest) into a hierarchy of [`HlodClusterNode`]s. Every node
//! records its integer bounds, its members, its level, and its parent, and
//! [`HlodClusterPartition::hlod_cluster`] projects a node onto the existing
//! [`HlodCluster`] declaration type, so the result is consumed directly by the
//! streaming selector without an adapter.
//!
//! # Algorithm
//!
//! 1. The pass validates its configuration, rejects a leaf count above
//!    `max_leaves`, sorts the copies into canonical order by stable leaf
//!    identity, and rejects duplicate identities. Nothing has been allocated
//!    that is not bounded by `max_leaves` when this step ends.
//! 2. A **root cube** is derived from the union AABB: it starts at the minimum
//!    corner (exact `i64` arithmetic) and its edge is the smallest power of two
//!    that covers the widest extent, raised so that at least `max_level`
//!    resolutions exist and never below an explicitly pinned `span_bits`.
//! 3. Candidate resolutions are visited from the finest (`max_level - 1`
//!    subdivisions of the root cube) to the coarsest (the whole root cube).
//!    At one resolution a leaf or cluster belongs to the cell that contains its
//!    center, and cells are taken in ascending `(cell, canonical index)` order,
//!    so the grouping never depends on caller iteration order or a hash map.
//! 4. Every cell run is one **merge group**; a run larger than `max_members` is
//!    split into balanced contiguous chunks instead. A cell holding a single
//!    child is passed through unchanged, because a one-child proxy is a copy of
//!    the payload it replaces, and a resolution that forms no cluster at all is
//!    skipped, so `max_level` is an upper bound and the effective depth is
//!    data-driven.
//! 5. The groups of one resolution become the parent nodes of the previous
//!    resolution: each node points at its parent by identity, and the topmost
//!    resolution yields the roots. Levels are numbered from `1` (the finest
//!    merge of leaves) upward.
//!
//! # Error metric and switch distance
//!
//! Replacing a node's children by its own proxy introduces the bounding-box
//! expansion
//!
//! ```text
//! radius_units  = ceil(half_diagonal(node bounds))          // integer, no libm
//! error_units   = radius_units - max(child radius_units)    // saturating
//! ```
//!
//! which is zero exactly when the proxy adds no volume over its largest child.
//! The screen-space coefficient lives in [`HlodClusterErrorPolicy`]: a proxy
//! whose world-space error is `error_units` is admitted at the distance where
//! its projected error drops to `max_screen_error_milli`:
//!
//! ```text
//! enter_distance = ceil(error_units * screen_scale_milli / max_screen_error_milli)
//! ```
//!
//! clamped into `[min_enter_distance, distance_ceiling]`. The value is
//! therefore monotone in the error, exactly proportional to it while it stays
//! inside the clamp, and derived only from bounds plus the camera coefficient.
//!
//! # Stability envelope
//!
//! A leaf's cell at every resolution depends only on its own center, and a
//! node's identity depends only on its own members and bounds. An edit whose
//! union AABB stays inside the same root cube (a purely interior insertion or
//! removal) therefore rewrites only the ancestor chain of the edited leaf: its
//! first-level cluster and each cluster above it, never an unrelated branch.
//! The measurable form of that claim is
//! [`HlodClusterDiff::removed`] `<= level_count + 1`: the clusters of the
//! previous partition that disappear are exactly the edited chain. Clusters
//! that *appear* can outnumber them, because an ancestor whose child count
//! crosses `max_members` splits into balanced chunks and the new siblings are
//! additional records; the invalidated set stays the chain either way.
//! [`HlodClusterPartition::diff`] measures that, and
//! [`HlodClusterConfig::with_span_bits`] pins the root cube so even a boundary
//! edit stays local. An edit that changes the automatically derived root cube
//! re-derives the whole partition by design; the two partitions then differ in
//! [`HlodClusterPartition::root_span_bits`].
//!
//! A split at the coarsest resolution is also how a forest arises: when the
//! topmost resolution still holds more children than `max_members`, it is
//! chunked like any other resolution and [`HlodClusterPartition::roots`] reports
//! more than one root. The member cap is therefore uniform on every level
//! instead of being waived for a single root.
//!
//! # Budgets
//!
//! [`HlodClusterBudget`] limits leaves, merge steps, clusters, and work. All
//! four are decided before the partition allocates a cluster record, a member
//! list, or a per-level table, so an over-budget request fails without touching
//! the allocator beyond `max_leaves`-bounded scratch.
//!
//! # Degenerate input
//!
//! An empty table produces an empty partition, a single leaf produces no cluster
//! (a one-member proxy cannot save work), coincident leaves collapse into one
//! cell whose members are chunked into balanced clusters, zero-volume bounds are
//! accepted and contribute no expansion, a collinear set simply leaves two axes
//! degenerate, and leaves spanning the whole `i32` domain use exact `i64` offsets
//! and saturate the derived distance instead of overflowing.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::fmt;

use crate::hlod::{HlodBounds, HlodCluster, HlodError, HlodLevel};

/// Work units charged for every leaf read by the pass.
const WORK_PER_LEAF: u64 = 4;
/// Work units charged for every child linked into a parent.
const WORK_PER_MERGE_STEP: u64 = 2;
/// Work units charged for every member link stored by a cluster.
const WORK_PER_MEMBER_LINK: u64 = 1;
/// Work units charged for every cluster record created.
const WORK_PER_CLUSTER: u64 = 8;
/// Largest root-cube edge exponent the offset arithmetic supports.
const MAX_SPAN_BITS: u32 = 33;
/// Largest hierarchy depth a caller may request.
const MAX_LEVEL: u32 = 33;

/// Returns the smaller of two integers in a `const` context.
const fn min_i32(left: i32, right: i32) -> i32 {
    if left <= right {
        left
    } else {
        right
    }
}

/// Returns the larger of two integers in a `const` context.
const fn max_i32(left: i32, right: i32) -> i32 {
    if left >= right {
        left
    } else {
        right
    }
}

/// Integer-axis-aligned bounds of one leaf or one cluster.
///
/// Corners are inclusive and stored in the caller's integer world units, so the
/// partition is independent of floating-point rounding. `new` normalizes an
/// inverted pair instead of rejecting it, which keeps a caller that stores
/// corners in either order usable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodClusterBounds {
    /// Inclusive minimum corner.
    pub min: [i32; 3],
    /// Inclusive maximum corner.
    pub max: [i32; 3],
}

impl HlodClusterBounds {
    /// Creates bounds from two corners, normalizing each axis independently.
    pub const fn new(min: [i32; 3], max: [i32; 3]) -> Self {
        Self {
            min: [
                min_i32(min[0], max[0]),
                min_i32(min[1], max[1]),
                min_i32(min[2], max[2]),
            ],
            max: [
                max_i32(min[0], max[0]),
                max_i32(min[1], max[1]),
                max_i32(min[2], max[2]),
            ],
        }
    }

    /// Creates zero-volume bounds around `at`.
    pub const fn point(at: [i32; 3]) -> Self {
        Self { min: at, max: at }
    }

    /// Returns the inclusive per-axis extent in world units.
    ///
    /// The subtraction happens in `i64`, so bounds spanning the whole `i32`
    /// domain report `u32::MAX` instead of wrapping.
    pub const fn extent(self) -> [u32; 3] {
        [
            (self.max[0] as i64 - self.min[0] as i64) as u32,
            (self.max[1] as i64 - self.min[1] as i64) as u32,
            (self.max[2] as i64 - self.min[2] as i64) as u32,
        ]
    }

    /// Returns the integer center, truncated toward zero.
    pub const fn center(self) -> [i32; 3] {
        [
            ((self.min[0] as i64 + self.max[0] as i64) / 2) as i32,
            ((self.min[1] as i64 + self.max[1] as i64) / 2) as i32,
            ((self.min[2] as i64 + self.max[2] as i64) / 2) as i32,
        ]
    }

    /// Returns whether every axis has zero extent.
    pub const fn is_zero_volume(self) -> bool {
        self.min[0] == self.max[0] && self.min[1] == self.max[1] && self.min[2] == self.max[2]
    }

    /// Returns whether `self` fully contains `other`.
    pub const fn contains(self, other: Self) -> bool {
        self.min[0] <= other.min[0]
            && self.min[1] <= other.min[1]
            && self.min[2] <= other.min[2]
            && self.max[0] >= other.max[0]
            && self.max[1] >= other.max[1]
            && self.max[2] >= other.max[2]
    }

    /// Returns the smallest bounds containing both inputs.
    pub const fn union(self, other: Self) -> Self {
        Self {
            min: [
                min_i32(self.min[0], other.min[0]),
                min_i32(self.min[1], other.min[1]),
                min_i32(self.min[2], other.min[2]),
            ],
            max: [
                max_i32(self.max[0], other.max[0]),
                max_i32(self.max[1], other.max[1]),
                max_i32(self.max[2], other.max[2]),
            ],
        }
    }

    /// Returns the conservative scalar radius in whole world units.
    ///
    /// This is the ceiling of half the diagonal length, computed with an exact
    /// integer square root so no platform `libm` participates. Zero-volume
    /// bounds report zero.
    pub fn radius_units(self) -> u64 {
        let extent = self.extent();
        let mut sum = 0_u128;
        for axis in extent {
            let value = u128::from(axis);
            sum += value * value;
        }
        // `isqrt` floors the diagonal length, so it is raised to the exact
        // ceiling before the halving; the result is the ceiling of half the
        // diagonal and never under-estimates the volume a proxy adds.
        let floor = sum.isqrt();
        let diagonal = if floor * floor == sum {
            floor
        } else {
            floor + 1
        };
        let diagonal = u64::try_from(diagonal).unwrap_or(u64::MAX);
        diagonal.div_ceil(2)
    }

    /// Converts to the floating-point bounds declared by the HLOD artifact seam.
    ///
    /// Every component is an exactly representable `i32`-derived value, so the
    /// conversion cannot introduce a non-finite result.
    pub fn to_hlod_bounds(self) -> HlodBounds {
        let center = self.center();
        HlodBounds::new(
            [self.min[0] as f32, self.min[1] as f32, self.min[2] as f32],
            [self.max[0] as f32, self.max[1] as f32, self.max[2] as f32],
            [center[0] as f32, center[1] as f32, center[2] as f32],
            self.radius_units() as f32,
        )
    }
}

/// One leaf node offered to the clustering pass.
///
/// `id` must be unique inside one pass. `content_hash` is the caller's digest of
/// the leaf's geometry/material revision: it participates in cluster identity,
/// so a content revision invalidates the clusters that contain it without the
/// pass reading any payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodClusterLeaf {
    /// Stable leaf identity, unique inside one pass.
    pub id: u64,
    /// Integer world-space bounds of the leaf.
    pub bounds: HlodClusterBounds,
    /// Stable digest of the leaf's content revision.
    pub content_hash: u64,
}

impl HlodClusterLeaf {
    /// Creates a leaf record.
    pub const fn new(id: u64, bounds: HlodClusterBounds, content_hash: u64) -> Self {
        Self {
            id,
            bounds,
            content_hash,
        }
    }
}

/// Bounding-box and screen-space coefficients that turn an error into a switch
/// distance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodClusterErrorPolicy {
    /// Projected pixels per world unit at unit distance, in milli-pixels.
    pub screen_scale_milli: u64,
    /// Admissible screen-space error, in milli-pixels.
    pub max_screen_error_milli: u64,
    /// Smallest switch distance a non-zero error may produce.
    pub min_enter_distance: u32,
    /// Distance at which a switch distance saturates.
    pub distance_ceiling: u32,
    /// Half-width of every declared transition band.
    pub transition_width: u32,
}

impl HlodClusterErrorPolicy {
    /// Creates a policy from the projection coefficient and the error budget.
    pub const fn new(
        screen_scale_milli: u64,
        max_screen_error_milli: u64,
        min_enter_distance: u32,
        distance_ceiling: u32,
        transition_width: u32,
    ) -> Self {
        Self {
            screen_scale_milli,
            max_screen_error_milli,
            min_enter_distance,
            distance_ceiling,
            transition_width,
        }
    }

    /// Returns the switch distance for a proxy whose expansion is `error_units`.
    ///
    /// The quotient is computed in `u128` and rounded up, so an error of one
    /// unit at an exact bound is admitted rather than slipping under the
    /// projection budget. The result is clamped into
    /// `[min_enter_distance, distance_ceiling]`.
    pub fn enter_distance(self, error_units: u64) -> u32 {
        let numerator = u128::from(error_units) * u128::from(self.screen_scale_milli);
        let denominator = u128::from(self.max_screen_error_milli);
        let projected = numerator.div_ceil(denominator);
        let floor = u128::from(self.min_enter_distance);
        let ceiling = u128::from(self.distance_ceiling);
        let clamped = projected.clamp(floor, ceiling);
        u32::try_from(clamped).unwrap_or(self.distance_ceiling)
    }

    /// Returns the projected error of `error_units` seen from `distance_units`.
    ///
    /// This is the inverse of [`Self::enter_distance`] and exists so a caller
    /// can log or assert the screen-space error of a chosen level without
    /// re-deriving the coefficient.
    pub fn screen_error_milli(self, error_units: u64, distance_units: u32) -> u64 {
        let distance = u64::from(distance_units.max(1));
        u64::try_from(
            (u128::from(error_units) * u128::from(self.screen_scale_milli)) / u128::from(distance),
        )
        .unwrap_or(u64::MAX)
    }
}

/// Hard limits applied before the partition allocates anything.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodClusterBudget {
    /// Maximum number of leaf nodes accepted.
    pub max_leaves: u32,
    /// Maximum number of child-to-parent links committed.
    pub max_merge_steps: u64,
    /// Maximum number of clusters emitted.
    pub max_clusters: u32,
    /// Maximum work units admitted.
    pub max_work: u64,
}

impl HlodClusterBudget {
    /// Creates a budget. Every limit must be at least one.
    pub const fn new(
        max_leaves: u32,
        max_merge_steps: u64,
        max_clusters: u32,
        max_work: u64,
    ) -> Self {
        Self {
            max_leaves,
            max_merge_steps,
            max_clusters,
            max_work,
        }
    }
}

/// Which limit of [`HlodClusterBudget`] rejected a request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodClusterBudgetKind {
    /// Leaf nodes accepted by one pass.
    Leaves,
    /// Child-to-parent links committed by one pass.
    MergeSteps,
    /// Cluster records emitted by one pass.
    Clusters,
    /// Work units admitted by one pass.
    Work,
}

/// Partitioning parameters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodClusterConfig {
    /// Target minimum number of children per cluster.
    ///
    /// The maximum is enforced, the minimum is a target: a cell that genuinely
    /// holds fewer leaves than this emits an undersized cluster, reported by
    /// [`HlodClusterNode::is_undersized`], because reaching across a cell
    /// boundary for one more member would break the containment invariant that
    /// makes the partition deterministic.
    pub min_members: u32,
    /// Hard maximum number of children per cluster.
    pub max_members: u32,
    /// Maximum number of hierarchy levels; `1` permits leaf groups only.
    pub max_level: u32,
    /// Error-to-distance coefficients.
    pub error: HlodClusterErrorPolicy,
    /// Hard limits.
    pub budget: HlodClusterBudget,
    /// Seed mixed into every derived identity and digest.
    pub identity_seed: u64,
    /// Pinned root-cube edge exponent, or `None` to derive it from the input.
    pub span_bits: Option<u32>,
}

impl HlodClusterConfig {
    /// Creates a configuration whose root cube follows the input extent.
    pub const fn new(
        min_members: u32,
        max_members: u32,
        max_level: u32,
        error: HlodClusterErrorPolicy,
        budget: HlodClusterBudget,
        identity_seed: u64,
    ) -> Self {
        Self {
            min_members,
            max_members,
            max_level,
            error,
            budget,
            identity_seed,
            span_bits: None,
        }
    }

    /// Returns a copy that pins the root cube to `2^span_bits` world units.
    ///
    /// Pinning makes the grid independent of the input extent, which keeps a
    /// boundary edit from moving the cells every other leaf belongs to.
    pub const fn with_span_bits(mut self, span_bits: u32) -> Self {
        self.span_bits = Some(span_bits);
        self
    }

    fn validate(self) -> Result<(), HlodClusterError> {
        if self.min_members == 0
            || self.max_members < self.min_members
            || self.max_level == 0
            || self.max_level > MAX_LEVEL
            || self.error.screen_scale_milli == 0
            || self.error.max_screen_error_milli == 0
            || self.error.min_enter_distance == 0
            || self.error.min_enter_distance > self.error.distance_ceiling
            || self.error.distance_ceiling == 0
            || self.error.transition_width == 0
            || self.budget.max_leaves == 0
            || self.budget.max_merge_steps == 0
            || self.budget.max_clusters == 0
            || self.budget.max_work == 0
            || self.span_bits.is_some_and(|bits| bits > MAX_SPAN_BITS)
        {
            return Err(HlodClusterError::InvalidConfig);
        }
        Ok(())
    }
}

/// Errors returned by the clustering pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodClusterError {
    /// The configuration is internally inconsistent.
    InvalidConfig,
    /// Two leaves share one stable identity.
    DuplicateLeaf(u64),
    /// A limit of [`HlodClusterBudget`] was exceeded before any cluster was
    /// materialized.
    BudgetExceeded {
        /// Limit that was exceeded.
        kind: HlodClusterBudgetKind,
        /// Amount the request needs.
        required: u64,
        /// Configured limit.
        limit: u64,
    },
    /// A pinned root cube cannot contain the input extent.
    SpanTooSmall {
        /// Edge exponent the input needs.
        required_bits: u32,
        /// Edge exponent the configuration pinned.
        pinned_bits: u32,
    },
    /// A checked size calculation overflowed.
    SizeOverflow,
    /// Two generated clusters collided on one identity.
    DuplicateCluster(u64),
    /// A requested cluster identity is not part of the partition.
    UnknownCluster(u64),
    /// The projection onto [`HlodCluster`] was rejected by its own validation.
    InvalidDeclaration(HlodError),
}

impl fmt::Display for HlodClusterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig => f.write_str("invalid HLOD cluster configuration"),
            Self::DuplicateLeaf(id) => write!(f, "duplicate HLOD cluster leaf {id}"),
            Self::BudgetExceeded {
                kind,
                required,
                limit,
            } => write!(
                f,
                "HLOD cluster {kind:?} budget exceeded: required {required}, limit {limit}"
            ),
            Self::SpanTooSmall {
                required_bits,
                pinned_bits,
            } => write!(
                f,
                "HLOD cluster root cube needs {required_bits} bits but {pinned_bits} are pinned"
            ),
            Self::SizeOverflow => f.write_str("HLOD cluster size overflow"),
            Self::DuplicateCluster(id) => write!(f, "duplicate HLOD cluster identity {id}"),
            Self::UnknownCluster(id) => write!(f, "unknown HLOD cluster {id}"),
            Self::InvalidDeclaration(error) => {
                write!(f, "invalid HLOD cluster declaration: {error}")
            }
        }
    }
}

/// Work charged by one partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodClusterWork {
    /// Leaves read by the pass.
    pub leaves: u32,
    /// Child-to-parent links committed.
    pub merge_steps: u64,
    /// Clusters emitted.
    pub clusters: u32,
    /// Member links stored across all clusters.
    pub member_links: u64,
}

impl HlodClusterWork {
    /// Returns the weighted work units of this partition.
    ///
    /// The weights are the constants documented on [`build_hlod_clusters`]; the
    /// sum saturates instead of wrapping so a hostile input cannot report a
    /// small cost.
    pub fn units(self) -> u64 {
        u64::from(self.leaves)
            .saturating_mul(WORK_PER_LEAF)
            .saturating_add(self.merge_steps.saturating_mul(WORK_PER_MERGE_STEP))
            .saturating_add(self.member_links.saturating_mul(WORK_PER_MEMBER_LINK))
            .saturating_add(u64::from(self.clusters).saturating_mul(WORK_PER_CLUSTER))
    }
}

/// One cluster of the hierarchy.
///
/// A node owns the leaves it covers, the identity of each child (a leaf identity
/// at level one, a cluster identity above), and the bounds that a proxy would
/// use. Its `enter_distance` is derived from `error_units` through
/// [`HlodClusterErrorPolicy::enter_distance`].
#[derive(Clone, Debug, PartialEq)]
pub struct HlodClusterNode {
    id: u64,
    level: u32,
    bounds: HlodClusterBounds,
    proxy: HlodBounds,
    members: Vec<u64>,
    children: Vec<u64>,
    parent: Option<u64>,
    radius_units: u64,
    error_units: u64,
    enter_distance: u32,
    transition_width: u32,
    content_hash: u64,
    leaf_set_asset_key: u64,
}

impl HlodClusterNode {
    /// Returns the stable cluster identity.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Returns the hierarchy level, `1` being the finest merge of leaves.
    pub const fn level(&self) -> u32 {
        self.level
    }

    /// Returns the integer bounds covered by the cluster.
    pub const fn bounds(&self) -> HlodClusterBounds {
        self.bounds
    }

    /// Returns the floating-point proxy bounds for the artifact/streaming seam.
    pub const fn proxy(&self) -> &HlodBounds {
        &self.proxy
    }

    /// Returns the covered leaf identities in ascending order.
    pub fn members(&self) -> &[u64] {
        &self.members
    }

    /// Returns the child identities: leaves at level one, clusters above.
    pub fn children(&self) -> &[u64] {
        &self.children
    }

    /// Returns the parent cluster identity, or `None` for a root cluster.
    pub const fn parent(&self) -> Option<u64> {
        self.parent
    }

    /// Returns the number of immediate children.
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Returns the conservative scalar radius of the cluster bounds.
    pub const fn radius_units(&self) -> u64 {
        self.radius_units
    }

    /// Returns the expansion the proxy introduces over its largest child.
    pub const fn error_units(&self) -> u64 {
        self.error_units
    }

    /// Returns the distance at which this cluster's proxy replaces its children.
    pub const fn enter_distance(&self) -> u32 {
        self.enter_distance
    }

    /// Returns the half-width of the transition band around `enter_distance`.
    pub const fn transition_width(&self) -> u32 {
        self.transition_width
    }

    /// Returns the digest of the children identities and content revisions.
    pub const fn content_hash(&self) -> u64 {
        self.content_hash
    }

    /// Returns the asset key of the finest representation, which is the member
    /// set itself rather than a proxy.
    pub const fn leaf_set_asset_key(&self) -> u64 {
        self.leaf_set_asset_key
    }

    /// Returns whether the cluster holds fewer than `min_members` children.
    ///
    /// Undersized clusters are unavoidable when a cell genuinely holds fewer
    /// leaves than the target; they are reported instead of being merged across
    /// a cell boundary, because crossing the boundary would break the invariant
    /// that every child of a cluster lies in the cluster's own cell.
    pub fn is_undersized(&self, min_members: u32) -> bool {
        self.child_count() < min_members as usize
    }
}

/// Difference between two partitions of nearly the same leaf table.
///
/// Clusters are compared by identity, so a cluster whose membership changed is
/// reported as one removal plus one addition. [`Self::removed`] is the number of
/// previous clusters that no longer exist and is the quantity a locality bound
/// is stated on: an interior single-leaf edit invalidates exactly the ancestor
/// chain of that leaf. [`Self::added`] can be larger, because an ancestor that
/// overflows its member cap splits into balanced chunks and every chunk is a new
/// record. [`Self::total`] is the churn on both sides and [`Self::changed`] the
/// larger side alone.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HlodClusterDiff {
    /// Clusters of the left partition that the right partition no longer holds.
    pub removed: u32,
    /// Clusters present on the right side only.
    pub added: u32,
}

impl HlodClusterDiff {
    /// Returns the larger side, the number of identity slots replaced.
    ///
    /// A cluster that was replaced by a split counts once here and twice in
    /// [`Self::total`]; use [`Self::removed`] for the locality bound.
    pub const fn changed(self) -> u32 {
        if self.removed > self.added {
            self.removed
        } else {
            self.added
        }
    }

    /// Returns the number of individual cluster identities that appeared or
    /// disappeared.
    pub const fn total(self) -> u32 {
        self.removed.saturating_add(self.added)
    }
}

/// Complete, replayable result of one partitioning pass.
#[derive(Clone, Debug, PartialEq)]
pub struct HlodClusterPartition {
    leaves: Vec<u64>,
    nodes: Vec<HlodClusterNode>,
    roots: Vec<u64>,
    work: HlodClusterWork,
    min_members: u32,
    max_level: u32,
    distance_ceiling: u32,
    root_min: [i64; 3],
    root_span_bits: u32,
    input_hash: u64,
    partition_hash: u64,
}

impl HlodClusterPartition {
    /// Returns the canonical leaf identities the partition was built from.
    pub fn leaves(&self) -> &[u64] {
        &self.leaves
    }

    /// Returns the clusters ordered by level and then by canonical position.
    pub fn nodes(&self) -> &[HlodClusterNode] {
        &self.nodes
    }

    /// Returns the topmost cluster identities in canonical order.
    ///
    /// More than one root appears when the coarsest resolution still exceeds
    /// `max_members`, in which case the roots partition the leaf set into
    /// sibling hierarchies instead of being forced into one over-wide cluster.
    pub fn roots(&self) -> &[u64] {
        &self.roots
    }

    /// Returns the number of clusters.
    pub fn cluster_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of emitted levels.
    pub fn level_count(&self) -> u32 {
        self.nodes.last().map_or(0, HlodClusterNode::level)
    }

    /// Returns the cluster count of every emitted level, ascending.
    pub fn level_counts(&self) -> Vec<u32> {
        let mut counts = Vec::with_capacity(self.level_count() as usize);
        for level in 1..=self.level_count() {
            counts.push(self.clusters_at_level(level).count() as u32);
        }
        counts
    }

    /// Returns the clusters of one level in canonical order.
    pub fn clusters_at_level(&self, level: u32) -> impl Iterator<Item = &HlodClusterNode> {
        self.nodes.iter().filter(move |node| node.level == level)
    }

    /// Returns the cluster with identity `id` in `O(nodes)`.
    pub fn node(&self, id: u64) -> Option<&HlodClusterNode> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// Returns the work charged by the pass.
    pub const fn work(&self) -> HlodClusterWork {
        self.work
    }

    /// Returns the target minimum number of children per cluster.
    pub const fn min_members(&self) -> u32 {
        self.min_members
    }

    /// Returns the effective level cap this partition was built with.
    pub const fn max_level(&self) -> u32 {
        self.max_level
    }

    /// Returns the number of clusters below the configured `min_members`.
    pub fn undersized_clusters(&self) -> u32 {
        let min_members = self.min_members;
        self.nodes
            .iter()
            .filter(|node| node.is_undersized(min_members))
            .count() as u32
    }

    /// Returns the exact minimum corner of the derived root cube.
    pub const fn root_min(&self) -> [i64; 3] {
        self.root_min
    }

    /// Returns the edge exponent of the derived root cube.
    ///
    /// Two partitions of the same leaf table that report different values were
    /// built on different grids, which is the signal that an edit moved the
    /// extent-derived cell grid instead of being confined to one branch.
    pub const fn root_span_bits(&self) -> u32 {
        self.root_span_bits
    }

    /// Returns the digest of the canonical input table.
    pub const fn input_hash(&self) -> u64 {
        self.input_hash
    }

    /// Returns the digest of the complete partition.
    pub fn partition_hash(&self) -> u64 {
        self.partition_hash
    }

    /// Projects one cluster onto the existing [`HlodCluster`] declaration.
    ///
    /// The level table starts with the member set itself at distance zero and
    /// continues with the proxies of the cluster and of each ancestor, using the
    /// derived switch distances. Distances are forced to increase strictly; the
    /// chain is truncated at the policy's distance ceiling when a farther proxy
    /// would need a distance beyond it, because a declaration cannot express a
    /// non-increasing boundary.
    pub fn hlod_cluster(&self, cluster_id: u64) -> Result<HlodCluster, HlodClusterError> {
        let node = self
            .node(cluster_id)
            .ok_or(HlodClusterError::UnknownCluster(cluster_id))?;
        let mut levels = Vec::new();
        levels.push(HlodLevel {
            asset_key: node.leaf_set_asset_key,
            enter_distance: 0,
            transition_width: node.transition_width,
        });
        let mut previous = 0_u32;
        let mut cursor = Some(node);
        while let Some(current) = cursor {
            let enter_distance = current.enter_distance.max(previous.saturating_add(1));
            if enter_distance > self.distance_ceiling {
                break;
            }
            levels.push(HlodLevel {
                asset_key: current.id,
                enter_distance,
                transition_width: current.transition_width,
            });
            previous = enter_distance;
            cursor = current.parent.and_then(|parent_id| self.node(parent_id));
        }
        HlodCluster::new(node.id, node.members.clone(), levels)
            .map_err(HlodClusterError::InvalidDeclaration)
    }

    /// Measures how many cluster identities differ between two partitions.
    pub fn diff(&self, other: &Self) -> HlodClusterDiff {
        let mine: BTreeMap<u64, &HlodClusterNode> =
            self.nodes.iter().map(|node| (node.id, node)).collect();
        let theirs: BTreeMap<u64, &HlodClusterNode> =
            other.nodes.iter().map(|node| (node.id, node)).collect();
        let mut diff = HlodClusterDiff::default();
        for id in mine.keys() {
            if !theirs.contains_key(id) {
                diff.removed = diff.removed.saturating_add(1);
            }
        }
        for id in theirs.keys() {
            if !mine.contains_key(id) {
                diff.added = diff.added.saturating_add(1);
            }
        }
        diff
    }
}

/// Builds the deterministic cluster hierarchy for `leaves`.
///
/// The four limits of [`HlodClusterConfig::budget`] are checked before the
/// partition allocates a cluster record, a member list, or a level table: only
/// the canonical leaf order, which is bounded by `max_leaves`, exists when the
/// merge-step, cluster, and work limits are decided. The work charge is
/// `4 * leaves + 2 * merge_steps + 1 * member_links + 8 * clusters`.
///
/// The result is order-independent: the input is copied and sorted by stable
/// identity, cells are visited in ascending `(cell, canonical index)` order, and
/// no hash-map iteration participates. Two calls on permuted input produce the
/// same [`HlodClusterPartition::partition_hash`].
pub fn build_hlod_clusters(
    config: HlodClusterConfig,
    leaves: &[HlodClusterLeaf],
) -> Result<HlodClusterPartition, HlodClusterError> {
    config.validate()?;
    let leaf_count = u32::try_from(leaves.len()).map_err(|_| HlodClusterError::SizeOverflow)?;
    if u64::from(leaf_count) > u64::from(config.budget.max_leaves) {
        return Err(HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::Leaves,
            required: u64::from(leaf_count),
            limit: u64::from(config.budget.max_leaves),
        });
    }

    // Canonical order and duplicate rejection. This `Vec` is bounded by
    // `max_leaves`, which is the first budget that was already validated.
    let mut order = Vec::with_capacity(leaves.len());
    order.extend(0..leaf_count);
    order.sort_unstable_by_key(|index| leaves[*index as usize].id);
    for pair in order.windows(2) {
        let left = leaves[pair[0] as usize].id;
        let right = leaves[pair[1] as usize].id;
        if left == right {
            return Err(HlodClusterError::DuplicateLeaf(left));
        }
    }

    let input_hash = hash_input(config.identity_seed, leaves, &order);
    if leaves.is_empty() {
        return Ok(HlodClusterPartition {
            leaves: Vec::new(),
            nodes: Vec::new(),
            roots: Vec::new(),
            work: HlodClusterWork {
                leaves: 0,
                merge_steps: 0,
                clusters: 0,
                member_links: 0,
            },
            min_members: config.min_members,
            max_level: config.max_level,
            distance_ceiling: config.error.distance_ceiling,
            root_min: [0; 3],
            root_span_bits: 0,
            input_hash,
            partition_hash: hash_empty(config.identity_seed, input_hash),
        });
    }

    let grid = ClusterGrid::derive(&config, leaves, &order)?;
    let shapes = level_shapes(&config, &grid, leaves, &order)?;

    let mut merge_steps = 0_u64;
    let mut clusters = 0_u64;
    let mut member_links = 0_u64;
    for shape in &shapes {
        merge_steps = merge_steps.saturating_add(u64::from(shape.children));
        clusters = clusters.saturating_add(u64::from(shape.clusters));
        member_links = member_links.saturating_add(shape.member_links);
    }
    if merge_steps > config.budget.max_merge_steps {
        return Err(HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::MergeSteps,
            required: merge_steps,
            limit: config.budget.max_merge_steps,
        });
    }
    let cluster_count = u32::try_from(clusters).map_err(|_| HlodClusterError::SizeOverflow)?;
    if cluster_count > config.budget.max_clusters {
        return Err(HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::Clusters,
            required: u64::from(cluster_count),
            limit: u64::from(config.budget.max_clusters),
        });
    }
    let work = HlodClusterWork {
        leaves: leaf_count,
        merge_steps,
        clusters: cluster_count,
        member_links,
    };
    if work.units() > config.budget.max_work {
        return Err(HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::Work,
            required: work.units(),
            limit: config.budget.max_work,
        });
    }

    materialize(&config, &grid, leaves, &order, work, input_hash)
}

/// One emitted level, used to slice the budget arithmetic before any record is
/// allocated.
#[derive(Clone, Copy, Debug)]
struct LevelShape {
    clusters: u32,
    children: u32,
    member_links: u64,
}

/// One item of a candidate resolution: a leaf at the bottom, a cluster above.
#[derive(Clone, Copy, Debug)]
struct LevelItem {
    /// Offset of the item center inside the root cube, in world units.
    offset: [u64; 3],
    /// Leaf identity for a leaf item, cluster identity for a cluster item.
    id: u64,
    /// Number of leaves covered by the item.
    members: u32,
    /// Node index for a cluster item; `None` for a leaf item.
    node: Option<u32>,
    /// Integer bounds covered by the item.
    bounds: HlodClusterBounds,
    /// Conservative bounds radius in whole world units.
    radius: u64,
    /// Digest of the covered content.
    content: u64,
}

/// Grouping of one resolution: cells sorted together with the item order.
struct LevelGroups {
    keyed: Vec<([u64; 3], u32)>,
    groups: Vec<(u32, u32)>,
}

impl LevelGroups {
    /// Returns the item indices of group `index`, in canonical order.
    fn items(&self, index: usize) -> impl Iterator<Item = u32> + '_ {
        let (start, end) = self.groups[index];
        self.keyed[start as usize..end as usize]
            .iter()
            .map(|entry| entry.1)
    }

    /// Returns the child count of group `index`.
    fn child_count(&self, index: usize) -> u32 {
        self.groups[index].1 - self.groups[index].0
    }

    /// Returns whether a group of `child_count` children becomes a cluster.
    ///
    /// A single child would produce a proxy identical to the child it replaces,
    /// so it is passed through to the next resolution instead of duplicating the
    /// payload. The decision depends only on the group's own population, never on
    /// the population of a sibling group, which keeps it stable under an edit
    /// elsewhere in the same resolution.
    fn qualifies(child_count: u32) -> bool {
        child_count >= 2
    }

    /// Returns whether at least one group of this resolution becomes a cluster.
    fn forms_clusters(&self) -> bool {
        self.groups
            .iter()
            .any(|(start, end)| Self::qualifies(end.saturating_sub(*start)))
    }
}

/// Root cube and resolution ladder of one pass.
#[derive(Clone, Copy, Debug)]
struct ClusterGrid {
    root_min: [i64; 3],
    span_bits: u32,
    finest_depth: u32,
}

impl ClusterGrid {
    /// Derives the root cube from the configured pin or the input extent.
    fn derive(
        config: &HlodClusterConfig,
        leaves: &[HlodClusterLeaf],
        order: &[u32],
    ) -> Result<Self, HlodClusterError> {
        let mut min = [i64::MAX; 3];
        let mut max = [i64::MIN; 3];
        for index in order {
            let bounds = leaves[*index as usize].bounds;
            for axis in 0..3 {
                min[axis] = min[axis].min(i64::from(bounds.min[axis]));
                max[axis] = max[axis].max(i64::from(bounds.max[axis]));
            }
        }
        let mut extent = 0_u64;
        for axis in 0..3 {
            extent = extent.max((max[axis] - min[axis]) as u64);
        }
        let finest_depth = config.max_level - 1;
        // Two requirements pin the ladder: the extent must fit, and the finest
        // resolution must keep cells at least one world unit wide so that a cell
        // boundary never falls inside a single unit.
        let needed = bits_for(extent).max(finest_depth).min(MAX_SPAN_BITS);
        let span_bits = match config.span_bits {
            Some(pinned) => {
                if pinned < needed {
                    return Err(HlodClusterError::SpanTooSmall {
                        required_bits: needed,
                        pinned_bits: pinned,
                    });
                }
                pinned
            }
            None => needed,
        };
        Ok(Self {
            root_min: min,
            span_bits,
            finest_depth,
        })
    }

    /// Returns the candidate resolutions from the finest to the coarsest.
    fn depths(&self) -> impl Iterator<Item = u32> + '_ {
        (0..=self.finest_depth).rev()
    }

    /// Returns the cell of `offset` at `depth` subdivisions of the root cube.
    fn cell(&self, offset: [u64; 3], depth: u32) -> [u64; 3] {
        let shift = self.span_bits.saturating_sub(depth);
        [offset[0] >> shift, offset[1] >> shift, offset[2] >> shift]
    }

    /// Returns the offset of an integer center inside the root cube.
    fn offset(&self, center: [i32; 3]) -> [u64; 3] {
        [
            (i64::from(center[0]) - self.root_min[0]).max(0) as u64,
            (i64::from(center[1]) - self.root_min[1]).max(0) as u64,
            (i64::from(center[2]) - self.root_min[2]).max(0) as u64,
        ]
    }
}

/// Returns `ceil(log2(value))` with `value` promoted to at least one.
fn bits_for(value: u64) -> u32 {
    if value <= 1 {
        0
    } else {
        u64::BITS - (value - 1).leading_zeros()
    }
}

/// Groups the items of one resolution into cell runs with balanced chunking.
fn level_groups(
    items: &[LevelItem],
    grid: &ClusterGrid,
    depth: u32,
    config: &HlodClusterConfig,
) -> LevelGroups {
    let mut keyed = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        keyed.push((grid.cell(item.offset, depth), index as u32));
    }
    keyed.sort_unstable_by_key(|entry| *entry);
    let mut groups = Vec::new();
    let mut start = 0_usize;
    while start < keyed.len() {
        let cell = keyed[start].0;
        let mut end = start + 1;
        while end < keyed.len() && keyed[end].0 == cell {
            end += 1;
        }
        push_balanced(
            &mut groups,
            start as u32,
            (end - start) as u32,
            config.max_members,
        );
        start = end;
    }
    LevelGroups { keyed, groups }
}

/// Appends balanced contiguous chunks of one cell run to `groups`.
///
/// A run within `max_members` becomes one group. A larger run is split into
/// `ceil(len / max_members)` chunks whose sizes differ by at most one, so the
/// chunk count stays minimal and no chunk exceeds `max_members`. Chunk sizes
/// then live in `[floor(len / count), floor(len / count) + 1]`; a chunk below
/// `min_members` is only possible when the cell population cannot fill the
/// minimum number of chunks, and the emitted node reports itself as undersized
/// rather than reaching across a cell boundary.
fn push_balanced(groups: &mut Vec<(u32, u32)>, start: u32, len: u32, max_members: u32) {
    if len <= max_members {
        groups.push((start, start + len));
        return;
    }
    let count = len.div_ceil(max_members);
    let base = len / count;
    let extra = len % count;
    let mut cursor = start;
    for chunk in 0..count {
        let size = base + u32::from(chunk < extra);
        groups.push((cursor, cursor + size));
        cursor += size;
    }
}

/// Converts the canonical leaf order into the first resolution's items.
fn leaf_items(leaves: &[HlodClusterLeaf], grid: &ClusterGrid, order: &[u32]) -> Vec<LevelItem> {
    let mut items = Vec::with_capacity(order.len());
    for index in order {
        let leaf = leaves[*index as usize];
        items.push(LevelItem {
            offset: grid.offset(leaf.bounds.center()),
            id: leaf.id,
            members: 1,
            node: None,
            bounds: leaf.bounds,
            radius: leaf.bounds.radius_units(),
            content: leaf.content_hash,
        });
    }
    items
}

/// Counts every emitted level without allocating a cluster record.
fn level_shapes(
    config: &HlodClusterConfig,
    grid: &ClusterGrid,
    leaves: &[HlodClusterLeaf],
    order: &[u32],
) -> Result<Vec<LevelShape>, HlodClusterError> {
    let mut items = leaf_items(leaves, grid, order);
    let mut shapes = Vec::new();
    for depth in grid.depths() {
        let groups = level_groups(&items, grid, depth, config);
        if !groups.forms_clusters() {
            continue;
        }
        let mut shape = LevelShape {
            clusters: 0,
            children: 0,
            member_links: 0,
        };
        let mut next = Vec::with_capacity(groups.groups.len());
        for index in 0..groups.groups.len() {
            let child_count = groups.child_count(index);
            let mut members = 0_u64;
            let mut bounds = HlodClusterBounds::point([0; 3]);
            let mut radius = 0_u64;
            let mut content = 0_u64;
            let mut first_offset = [0_u64; 3];
            for (position, item_index) in groups.items(index).enumerate() {
                let item = items[item_index as usize];
                if position == 0 {
                    bounds = item.bounds;
                    first_offset = item.offset;
                } else {
                    bounds = bounds.union(item.bounds);
                }
                radius = radius.max(item.radius);
                members = members.saturating_add(u64::from(item.members));
                content = hash_u64(content ^ config.identity_seed, item.content ^ item.id);
            }
            if LevelGroups::qualifies(child_count) {
                shape.clusters = shape.clusters.saturating_add(1);
                shape.children = shape.children.saturating_add(child_count);
                shape.member_links = shape.member_links.saturating_add(members);
                next.push(LevelItem {
                    offset: first_offset,
                    id: 0,
                    members: match u32::try_from(members) {
                        Ok(value) => value,
                        Err(_) => return Err(HlodClusterError::SizeOverflow),
                    },
                    node: None,
                    bounds,
                    radius: bounds.radius_units().max(radius),
                    content,
                });
            } else {
                match groups.items(index).next() {
                    Some(item_index) => next.push(items[item_index as usize]),
                    None => return Err(HlodClusterError::SizeOverflow),
                }
            }
        }
        shapes.push(shape);
        items = next;
    }
    Ok(shapes)
}

/// Materializes the counted levels into cluster records.
///
/// The dry run in [`level_shapes`] and this pass share [`level_groups`] and the
/// same per-group arithmetic, so the emitted counts are exactly the counted
/// ones; the budget limits were already checked against them before the first
/// record was allocated.
fn materialize(
    config: &HlodClusterConfig,
    grid: &ClusterGrid,
    leaves: &[HlodClusterLeaf],
    order: &[u32],
    work: HlodClusterWork,
    input_hash: u64,
) -> Result<HlodClusterPartition, HlodClusterError> {
    let mut items = leaf_items(leaves, grid, order);
    let mut nodes: Vec<HlodClusterNode> = Vec::with_capacity(work.clusters as usize);
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    let mut roots: Vec<u64> = Vec::new();
    let mut level = 0_u32;
    for depth in grid.depths() {
        let groups = level_groups(&items, grid, depth, config);
        if !groups.forms_clusters() {
            continue;
        }
        level += 1;
        let mut next = Vec::with_capacity(groups.groups.len());
        roots = Vec::with_capacity(groups.groups.len());
        for index in 0..groups.groups.len() {
            if !LevelGroups::qualifies(groups.child_count(index)) {
                match groups.items(index).next() {
                    Some(item_index) => next.push(items[item_index as usize]),
                    None => return Err(HlodClusterError::SizeOverflow),
                }
                roots.push(next[next.len() - 1].id);
                continue;
            }
            let mut members: Vec<u64> = Vec::new();
            let mut children: Vec<u64> = Vec::with_capacity(groups.child_count(index) as usize);
            let mut bounds = HlodClusterBounds::point([0; 3]);
            let mut child_radius = 0_u64;
            let mut content = 0_u64;
            let mut first_offset = [0_u64; 3];
            for (position, item_index) in groups.items(index).enumerate() {
                let item = items[item_index as usize];
                if position == 0 {
                    bounds = item.bounds;
                    first_offset = item.offset;
                } else {
                    bounds = bounds.union(item.bounds);
                }
                child_radius = child_radius.max(item.radius);
                children.push(item.id);
                match item.node {
                    Some(node_index) => {
                        members.extend_from_slice(nodes[node_index as usize].members());
                    }
                    None => members.push(item.id),
                }
                content = hash_u64(content ^ config.identity_seed, item.content ^ item.id);
            }
            // Sorted so the recorded member set is the canonical one, which also
            // makes the derived identity independent of the child order.
            members.sort_unstable();
            let radius = bounds.radius_units().max(child_radius);
            let error_units = radius.saturating_sub(child_radius);
            let id = node_id(config.identity_seed, level, bounds, &members, content);
            if !seen.insert(id) {
                return Err(HlodClusterError::DuplicateCluster(id));
            }
            let node_index =
                u32::try_from(nodes.len()).map_err(|_| HlodClusterError::SizeOverflow)?;
            for item_index in groups.items(index) {
                if let Some(child_index) = items[item_index as usize].node
                    && let Some(child) = nodes.get_mut(child_index as usize)
                {
                    child.parent = Some(id);
                }
            }
            let member_count =
                u32::try_from(members.len()).map_err(|_| HlodClusterError::SizeOverflow)?;
            nodes.push(HlodClusterNode {
                id,
                level,
                bounds,
                proxy: bounds.to_hlod_bounds(),
                members,
                children,
                parent: None,
                radius_units: radius,
                error_units,
                enter_distance: config.error.enter_distance(error_units),
                transition_width: config.error.transition_width,
                content_hash: content,
                leaf_set_asset_key: hash_leaf_set(config.identity_seed, content),
            });
            next.push(LevelItem {
                offset: first_offset,
                id,
                members: member_count,
                node: Some(node_index),
                bounds,
                radius,
                content,
            });
            roots.push(id);
        }
        items = next;
    }

    let partition_hash = hash_partition(input_hash, grid, &nodes, &roots);
    Ok(HlodClusterPartition {
        leaves: order
            .iter()
            .map(|index| leaves[*index as usize].id)
            .collect(),
        nodes,
        roots,
        work,
        min_members: config.min_members,
        max_level: config.max_level,
        distance_ceiling: config.error.distance_ceiling,
        root_min: grid.root_min,
        root_span_bits: grid.span_bits,
        input_hash,
        partition_hash,
    })
}

const HASH_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Mixes one value into an FNV-1a style digest.
fn hash_u64(state: u64, value: u64) -> u64 {
    let mut hash = state;
    for byte in value.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(HASH_PRIME);
    }
    hash
}

/// Returns the digest of the canonical leaf table.
fn hash_input(seed: u64, leaves: &[HlodClusterLeaf], order: &[u32]) -> u64 {
    let mut hash = HASH_OFFSET ^ seed;
    hash = hash_u64(hash, order.len() as u64);
    for index in order {
        let leaf = leaves[*index as usize];
        hash = hash_u64(hash, leaf.id);
        hash = hash_u64(hash, leaf.content_hash);
        for axis in 0..3 {
            hash = hash_u64(hash, u64::from(leaf.bounds.min[axis] as u32));
            hash = hash_u64(hash, u64::from(leaf.bounds.max[axis] as u32));
        }
    }
    hash
}

/// Returns the digest of an empty partition.
fn hash_empty(seed: u64, input_hash: u64) -> u64 {
    let mut hash = hash_u64(seed, input_hash);
    hash = hash_u64(hash, 0x484c_4f44_434c);
    hash
}

/// Returns the stable identity of one cluster.
fn node_id(seed: u64, level: u32, bounds: HlodClusterBounds, members: &[u64], content: u64) -> u64 {
    let mut hash = hash_u64(HASH_OFFSET ^ seed, u64::from(level));
    for axis in 0..3 {
        hash = hash_u64(hash, u64::from(bounds.min[axis] as u32));
        hash = hash_u64(hash, u64::from(bounds.max[axis] as u32));
    }
    hash = hash_u64(hash, members.len() as u64);
    for member in members {
        hash = hash_u64(hash, *member);
    }
    hash_u64(hash, content)
}

/// Returns the asset key of the finest representation of a cluster.
///
/// The finest representation is the member set itself rather than a proxy, so
/// its key must change whenever the member set or any member's content revision
/// changes; the node content digest already covers both.
fn hash_leaf_set(seed: u64, content: u64) -> u64 {
    hash_u64(HASH_OFFSET ^ seed, 0x4c45_4146) ^ content
}

/// Returns the digest of the complete partition.
fn hash_partition(
    input_hash: u64,
    grid: &ClusterGrid,
    nodes: &[HlodClusterNode],
    roots: &[u64],
) -> u64 {
    let mut hash = hash_u64(input_hash, u64::from(grid.span_bits));
    for axis in 0..3 {
        hash = hash_u64(hash, grid.root_min[axis] as u64);
    }
    hash = hash_u64(hash, nodes.len() as u64);
    for node in nodes {
        hash = hash_u64(hash, node.id);
        hash = hash_u64(hash, u64::from(node.level));
        hash = hash_u64(hash, u64::from(node.enter_distance));
        hash = hash_u64(hash, node.error_units);
        hash = hash_u64(hash, node.members.len() as u64);
        for member in node.members() {
            hash = hash_u64(hash, *member);
        }
    }
    hash = hash_u64(hash, roots.len() as u64);
    for root in roots {
        hash = hash_u64(hash, *root);
    }
    hash
}
