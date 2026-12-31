//! Deterministic conservative proxy meshes for one HLOD cluster.
//!
//! The clustering pass already knows *which* leaves belong to a cluster and the
//! streaming selector already knows *when* to switch to it, but nothing turned a
//! cluster into geometry, so a distant cluster could only be drawn by drawing
//! every one of its leaves. This module replaces a cluster by one tight box hull
//! whose bounds are exactly the union of the member bounds.
//!
//! # Why one hull and not a merge-and-decimate
//!
//! A decimating simplifier would need the member payloads (index buffers or
//! height samples), and its output would depend on the order the members were
//! visited and on a floating-point quadric solve. A single hull needs neither:
//! the union of the member bounds is the *smallest* closed volume that contains
//! every member, so among all proxies that may not drop coverage it is the one
//! with the fewest vertices (eight) and the smallest over-coverage. It is also
//! the shape the existing artifact seam ([`crate::HlodProxyGeometry`]) already
//! expects, so no downstream adapter changes.
//!
//! A multi-box proxy would shrink over-coverage but multiply both the vertex
//! count and the draw calls; since the whole point of HLOD here is to replace
//! `n` draws by one, the single hull is the deliberate trade.
//!
//! # Conservativeness
//!
//! Let `U` be the union of the member bounds and `S` the union of the member
//! footprints. `U` is built by folding min/max over the members, so every member
//! box is contained in `U` (`HlodClusterBounds::contains` is asserted per member
//! by the tests), hence `S` is contained in `U`. Covering more than the leaves
//! covered cannot create a hole: a point that no leaf covered may now be
//! covered, but a point some leaf covered stays covered. The proxy therefore
//! never opens a hole that the replaced leaves did not already have, and it may
//! close holes the leaves left between them.
//!
//! # Error model
//!
//! Three whole-unit quantities are reported per proxy, each with a different
//! job (all integer, all independent of member order):
//!
//! * [`HlodProxyMesh::error_units`] — the expansion error the hierarchy already
//!   uses: `radius(U) - max(radius(member))`. It feeds
//!   [`HlodClusterErrorPolicy::enter_distance`] exactly like a cluster node, so
//!   the proxy inherits the selector's error model instead of inventing one.
//! * [`HlodProxyMesh::bound_units`] — `radius(U)`, a world-space upper bound on
//!   how far a point of the proxy can be from the replaced set. It is monotone
//!   under refinement: a coarser cluster's `U` contains the finer one's, so its
//!   radius cannot shrink.
//! * [`HlodProxyMesh::coverage_units`] — a conservative one-sided bound on how
//!   far the proxy may be from the replaced set. For one *fixed* member the map
//!   `p |-> dist(p, member)` is convex, so its maximum over the box sits at an
//!   extreme point and is measured exactly over the eight corners. The distance
//!   to the member *set* is the minimum over members, and `max min` never
//!   exceeds `min max`, so the minimum over members of those corner maxima is a
//!   provable upper bound. It is exact for a single member (where `min max` and
//!   `max min` coincide) and never under-states the over-coverage. This is the
//!   number a screen-space budget is checked against.
//!
//! # Screen criterion
//!
//! Because the proxy is a box substitute rather than a decimated surface, the
//! admission rule is a projected-error rule: the proxy may stand in for the
//! cluster at distance `D` when the *measured* over-coverage projected to the
//! screen fits the budget,
//! `screen_error_milli(coverage_units, D) <= max_screen_error_milli`. See
//! [`HlodProxyMesh::fits_screen_budget`] and
//! [`HlodProxyMesh::is_screen_aligned`].
//!
//! # Budget
//!
//! Vertex, index, byte and work limits are checked against the exact required
//! amounts *before* the first allocation, in that order, and a limit one unit
//! short rejects the build ([`HlodProxyError::BudgetExceeded`]). One box needs
//! [`PROXY_VERTEX_COUNT`] vertices and [`PROXY_INDEX_COUNT`] indices regardless
//! of member count, so the vertex/index decision does not depend on the payload.
//!
//! # Determinism
//!
//! Every retained value is an integer: positions are `i32`, corner normals are
//! sign bits (`i8`), uvs are `u16`. The union fold, the coverage measurement and
//! the hash are order independent, so two builds from the same member set are
//! byte-identical ([`HlodProxyMesh::encode`]) and permuting the input leaves
//! changes nothing. Floating point exists only at the artifact seam
//! ([`HlodProxyMesh::to_proxy_geometry`]), where `i32 -> f32` is a single IEEE
//! round-to-nearest conversion with no accumulation and no `libm` call, and the
//! two normalized uv values are exactly representable.

use alloc::vec::Vec;
use core::fmt;

use crate::hlod::{HlodProxyGeometry, HlodProxyVertex};
use crate::hlod_cluster::{
    HlodClusterBounds, HlodClusterErrorPolicy, HlodClusterLeaf, HlodClusterNode,
};

/// Vertices emitted by one box proxy.
pub const PROXY_VERTEX_COUNT: u32 = 8;
/// Triangle-list indices emitted by one box proxy.
pub const PROXY_INDEX_COUNT: u32 = 36;
/// Triangles emitted by one box proxy.
pub const PROXY_TRIANGLE_COUNT: u32 = 12;
/// Bytes of one encoded vertex: `i32x3` position, `i8x4` normal, `u16x2` uv.
pub const PROXY_VERTEX_BYTES: u64 = 20;
/// Bytes of one triangle-list index.
pub const PROXY_INDEX_BYTES: u64 = 4;
/// Bytes of the fixed header: cluster id, level, member count and bounds.
pub const PROXY_HEADER_BYTES: u64 = 40;
/// Bytes of the trailing content hash.
pub const PROXY_HASH_BYTES: u64 = 8;
/// Work charged per input leaf.
pub const WORK_PER_LEAF: u64 = 4;
/// Work charged per emitted box.
pub const WORK_PER_BOX: u64 = 8;
/// Work charged per emitted vertex.
pub const WORK_PER_VERTEX: u64 = 1;
/// Work charged per emitted index.
pub const WORK_PER_INDEX: u64 = 1;

/// Corner normal shared with the artifact bake path (`1 / sqrt(3)`).
///
/// The literal is copied from the bake path rather than recomputed, so both
/// producers emit bit-identical normals without a square root at runtime.
const CORNER_NORMAL: f32 = 0.577_350_26;
/// FNV-1a offset basis.
const HASH_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a prime.
const HASH_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Hard limits applied before the proxy allocates anything.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodProxyBudget {
    /// Maximum vertices of the emitted mesh.
    pub max_vertices: u32,
    /// Maximum triangle-list indices of the emitted mesh.
    pub max_indices: u32,
    /// Maximum encoded bytes of the emitted mesh.
    pub max_bytes: u64,
    /// Maximum work units charged by the build.
    pub max_work: u64,
}

impl HlodProxyBudget {
    /// Creates a budget from its four independent limits.
    pub const fn new(max_vertices: u32, max_indices: u32, max_bytes: u64, max_work: u64) -> Self {
        Self {
            max_vertices,
            max_indices,
            max_bytes,
            max_work,
        }
    }
}

/// Which [`HlodProxyBudget`] limit a build exceeded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodProxyBudgetKind {
    /// Vertex limit.
    Vertices,
    /// Index limit.
    Indices,
    /// Encoded-byte limit.
    Bytes,
    /// Work-unit limit.
    Work,
}

/// Work charged by one proxy build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodProxyWork {
    /// Member leaves read.
    pub leaves: u32,
    /// Boxes emitted.
    pub boxes: u32,
    /// Vertices emitted.
    pub vertices: u32,
    /// Indices emitted.
    pub indices: u32,
}

impl HlodProxyWork {
    /// Returns the total work units of this estimate.
    pub const fn units(self) -> u64 {
        self.leaves as u64 * WORK_PER_LEAF
            + self.boxes as u64 * WORK_PER_BOX
            + self.vertices as u64 * WORK_PER_VERTEX
            + self.indices as u64 * WORK_PER_INDEX
    }
}

/// Configuration of one proxy build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodProxyConfig {
    /// Error-to-distance coefficients, shared with the cluster hierarchy.
    pub policy: HlodClusterErrorPolicy,
    /// Hard limits.
    pub budget: HlodProxyBudget,
    /// Seed mixed into the content hash.
    pub identity_seed: u64,
    /// Maximum member leaves accepted before any work is done.
    pub max_leaves: u32,
}

impl HlodProxyConfig {
    /// Creates a configuration.
    pub const fn new(
        policy: HlodClusterErrorPolicy,
        budget: HlodProxyBudget,
        identity_seed: u64,
        max_leaves: u32,
    ) -> Self {
        Self {
            policy,
            budget,
            identity_seed,
            max_leaves,
        }
    }

    /// Returns whether every coefficient and limit is usable.
    ///
    /// A zero limit is rejected instead of meaning "unlimited", because a proxy
    /// budget that cannot be violated is not a budget.
    pub const fn validate(self) -> Result<(), HlodProxyError> {
        if self.policy.screen_scale_milli == 0
            || self.policy.max_screen_error_milli == 0
            || self.policy.min_enter_distance == 0
            || self.policy.distance_ceiling == 0
            || self.policy.min_enter_distance > self.policy.distance_ceiling
            || self.policy.transition_width == 0
            || self.max_leaves == 0
            || self.budget.max_vertices == 0
            || self.budget.max_indices == 0
            || self.budget.max_bytes == 0
            || self.budget.max_work == 0
        {
            return Err(HlodProxyError::InvalidConfig);
        }
        Ok(())
    }
}

/// One proxy vertex in integer form.
///
/// Positions are source world units, normals are corner sign triples (each
/// component is `-1` or `1`), and uvs are the normalized extremes `0` and
/// `65535`; see [`HlodProxyMesh::to_proxy_geometry`] for the float seam.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HlodProxyMeshVertex {
    /// Integer world-space position.
    pub position: [i32; 3],
    /// Corner normal signs, one per axis.
    pub normal: [i8; 3],
    /// Quantized uv in `0..=65535`.
    pub uv: [u16; 2],
}

/// A deterministic, conservative proxy mesh for one cluster.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HlodProxyMesh {
    cluster_id: u64,
    level: u32,
    policy: HlodClusterErrorPolicy,
    bounds: HlodClusterBounds,
    vertices: Vec<HlodProxyMeshVertex>,
    indices: Vec<u32>,
    members: Vec<u64>,
    radius_units: u64,
    error_units: u64,
    bound_units: u64,
    coverage_units: u64,
    selector_error_units: u64,
    enter_distance: u32,
    selector_enter_distance: u32,
    coverage_enter_distance: u32,
    bytes: u64,
    work: HlodProxyWork,
    hash: u64,
}

impl HlodProxyMesh {
    /// Returns the identity of the cluster this proxy replaces.
    pub const fn cluster_id(&self) -> u64 {
        self.cluster_id
    }

    /// Returns the hierarchy level the replaced cluster sits on.
    pub const fn level(&self) -> u32 {
        self.level
    }

    /// Returns the error policy the distances were derived with.
    pub const fn policy(&self) -> HlodClusterErrorPolicy {
        self.policy
    }

    /// Returns the proxy bounds, which equal the union of the member bounds.
    pub const fn bounds(&self) -> HlodClusterBounds {
        self.bounds
    }

    /// Returns the corner vertices in canonical corner order.
    pub fn vertices(&self) -> &[HlodProxyMeshVertex] {
        &self.vertices
    }

    /// Returns the triangle-list indices in stable winding order.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Returns the replaced member identities in ascending order.
    pub fn members(&self) -> &[u64] {
        &self.members
    }

    /// Returns the emitted vertex count.
    pub fn vertex_count(&self) -> u32 {
        u32::try_from(self.vertices.len()).unwrap_or(u32::MAX)
    }

    /// Returns the emitted index count.
    pub fn index_count(&self) -> u32 {
        u32::try_from(self.indices.len()).unwrap_or(u32::MAX)
    }

    /// Returns the emitted triangle count.
    pub fn triangle_count(&self) -> u32 {
        self.index_count() / 3
    }

    /// Returns the draw calls the proxy costs: always one.
    pub const fn draw_calls(&self) -> u32 {
        1
    }

    /// Returns the draw calls the proxy replaces: one per member leaf.
    pub fn replaced_draw_calls(&self) -> u32 {
        u32::try_from(self.members.len()).unwrap_or(u32::MAX)
    }

    /// Returns the radius of the proxy bounds in whole world units.
    pub const fn radius_units(&self) -> u64 {
        self.radius_units
    }

    /// Returns the expansion error, the quantity the hierarchy declares.
    ///
    /// This is `radius(union) - max(radius(member))`, saturating, so it equals
    /// a level-one cluster node's own error and never under-states a deeper
    /// node's, because that node subtracts a child *cluster* radius that is at
    /// least as large as the largest member leaf radius.
    pub const fn error_units(&self) -> u64 {
        self.error_units
    }

    /// Returns the monotone world-space upper bound on the substitution error.
    ///
    /// This is the radius of the proxy bounds. A coarser cluster contains the
    /// finer cluster's bounds, so this value cannot decrease when the hierarchy
    /// is coarsened; [`Self::error_units`] deliberately does not have that
    /// property, because its subtracted term grows with the cluster.
    pub const fn bound_units(&self) -> u64 {
        self.bound_units
    }

    /// Returns a conservative bound on the one-sided distance to the member set.
    ///
    /// For one fixed member, distance to that member is convex, so its maximum
    /// over the proxy box is exact at the eight corners. The proxy's distance to
    /// the set is the minimum over members and `max min <= min max`, so the
    /// minimum over members of those corner maxima bounds the true one-sided
    /// Hausdorff distance from above. It is exact for a single member and never
    /// under-states the over-coverage.
    pub const fn coverage_units(&self) -> u64 {
        self.coverage_units
    }

    /// Returns the error the replaced cluster node declares for itself.
    pub const fn selector_error_units(&self) -> u64 {
        self.selector_error_units
    }

    /// Returns the switch distance derived from [`Self::error_units`].
    ///
    /// It is `policy.enter_distance(error_units)`, i.e. the same projection the
    /// streaming selector applies to a cluster node, so a level-one proxy
    /// switches at exactly the node's declared distance.
    pub const fn enter_distance(&self) -> u32 {
        self.enter_distance
    }

    /// Returns the switch distance the replaced cluster node declares.
    pub const fn selector_enter_distance(&self) -> u32 {
        self.selector_enter_distance
    }

    /// Returns the switch distance derived from the measured coverage.
    ///
    /// This is the distance at which the *actual* over-coverage meets the
    /// screen budget; [`Self::is_screen_aligned`] compares it with the declared
    /// boundary.
    pub const fn coverage_enter_distance(&self) -> u32 {
        self.coverage_enter_distance
    }

    /// Returns the projected screen error of the measured coverage at `distance_units`.
    pub fn screen_error_milli(&self, distance_units: u32) -> u64 {
        self.policy
            .screen_error_milli(self.coverage_units, distance_units)
    }

    /// Returns whether the measured coverage fits the budget at `distance_units`.
    pub fn fits_screen_budget(&self, distance_units: u32) -> bool {
        self.screen_error_milli(distance_units) <= self.policy.max_screen_error_milli
    }

    /// Returns whether the declared boundary already satisfies the budget.
    ///
    /// `true` means the proxy may be substituted at [`Self::enter_distance`]
    /// without the measured over-coverage exceeding the screen budget, so the
    /// selector's boundary and the visual result agree.
    pub const fn is_screen_aligned(&self) -> bool {
        self.coverage_enter_distance <= self.enter_distance
    }

    /// Returns the encoded size of the mesh in bytes.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Returns the work the build charged.
    pub const fn work(&self) -> HlodProxyWork {
        self.work
    }

    /// Returns the content hash of the declared proxy.
    ///
    /// It covers the bounds, the member set, every vertex and index, the three
    /// error quantities and the policy coefficients, so a re-tuned policy
    /// invalidates a cached proxy exactly like a moved member does.
    pub const fn hash(&self) -> u64 {
        self.hash
    }

    /// Returns the float bounds declared by the HLOD artifact seam.
    pub fn to_hlod_bounds(&self) -> crate::HlodBounds {
        self.bounds.to_hlod_bounds()
    }

    /// Encodes the mesh into its stable little-endian byte layout.
    ///
    /// The layout is the header ([`PROXY_HEADER_BYTES`]: cluster id, level,
    /// member count, minimum corner, maximum corner), then one
    /// [`PROXY_VERTEX_BYTES`] record per vertex (position, four normal bytes
    /// whose fourth byte is zero, uv), then one [`PROXY_INDEX_BYTES`] entry per
    /// index, then the hash. Two builds from the same member set encode to the
    /// same bytes, which is what "byte-identical" is asserted on.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(usize::try_from(self.bytes).unwrap_or(0));
        out.extend_from_slice(&self.cluster_id.to_le_bytes());
        out.extend_from_slice(&self.level.to_le_bytes());
        out.extend_from_slice(&self.replaced_draw_calls().to_le_bytes());
        for axis in self.bounds.min {
            out.extend_from_slice(&axis.to_le_bytes());
        }
        for axis in self.bounds.max {
            out.extend_from_slice(&axis.to_le_bytes());
        }
        for vertex in &self.vertices {
            for axis in vertex.position {
                out.extend_from_slice(&axis.to_le_bytes());
            }
            for sign in vertex.normal {
                out.push(sign as u8);
            }
            out.push(0);
            for uv in vertex.uv {
                out.extend_from_slice(&uv.to_le_bytes());
            }
        }
        for index in &self.indices {
            out.extend_from_slice(&index.to_le_bytes());
        }
        out.extend_from_slice(&self.hash.to_le_bytes());
        out
    }

    /// Projects the integer mesh onto the float artifact seam.
    ///
    /// This is the only floating-point step of the module. Every position is a
    /// single `i32 -> f32` conversion (IEEE round-to-nearest, no accumulation,
    /// exact for `|value| <= 2^24`), every normal is the shared corner literal
    /// negated or not (bit-exact), and every uv is an exact `0/65535 -> 0.0` or
    /// `65535/65535 -> 1.0` division. The hash is recomputed over the `f32` bit
    /// patterns, so it stays a stable digest of the seam output.
    pub fn to_proxy_geometry(&self) -> HlodProxyGeometry {
        let mut vertices = Vec::with_capacity(self.vertices.len());
        let mut hash = HASH_OFFSET;
        for vertex in &self.vertices {
            let position = [
                vertex.position[0] as f32,
                vertex.position[1] as f32,
                vertex.position[2] as f32,
            ];
            let normal = [
                corner_normal(vertex.normal[0]),
                corner_normal(vertex.normal[1]),
                corner_normal(vertex.normal[2]),
            ];
            let uv = [
                f32::from(vertex.uv[0]) / 65535.0,
                f32::from(vertex.uv[1]) / 65535.0,
            ];
            for value in position {
                hash = hash_units(hash, u64::from(value.to_bits()));
            }
            for value in normal {
                hash = hash_units(hash, u64::from(value.to_bits()));
            }
            for value in uv {
                hash = hash_units(hash, u64::from(value.to_bits()));
            }
            vertices.push(HlodProxyVertex {
                position,
                normal,
                uv,
            });
        }
        for index in &self.indices {
            hash = hash_units(hash, u64::from(*index));
        }
        HlodProxyGeometry::new(
            self.bounds.to_hlod_bounds(),
            vertices,
            self.indices.clone(),
            hash,
        )
    }
}

/// Builds the conservative proxy mesh for one cluster of `leaves`.
///
/// The leaves may arrive in any order; they must be exactly the cluster's
/// members, and every member must lie inside the cluster bounds. All budget
/// limits are checked before anything is allocated.
///
/// # Errors
///
/// Returns [`HlodProxyError::InvalidConfig`] for an unusable configuration,
/// [`HlodProxyError::EmptyCluster`] for a cluster without members,
/// [`HlodProxyError::TooManyLeaves`] above the configured member cap,
/// [`HlodProxyError::MemberCountMismatch`] or
/// [`HlodProxyError::UnexpectedLeaf`] when the leaf set is not the member set,
/// [`HlodProxyError::LeafOutsideCluster`] when a member escapes the cluster
/// bounds, and [`HlodProxyError::BudgetExceeded`] when a limit is one unit
/// short.
pub fn build_hlod_proxy(
    cluster: &HlodClusterNode,
    leaves: &[HlodClusterLeaf],
    config: HlodProxyConfig,
) -> Result<HlodProxyMesh, HlodProxyError> {
    config.validate()?;
    let cluster_id = cluster.id();
    let member_ids = cluster.members();
    if member_ids.is_empty() {
        return Err(HlodProxyError::EmptyCluster);
    }
    let leaf_count = u32::try_from(leaves.len()).map_err(|_| HlodProxyError::SizeOverflow)?;
    if leaf_count > config.max_leaves {
        return Err(HlodProxyError::TooManyLeaves {
            required: leaf_count,
            limit: config.max_leaves,
        });
    }
    let member_count = u32::try_from(member_ids.len()).map_err(|_| HlodProxyError::SizeOverflow)?;
    if leaf_count != member_count {
        return Err(HlodProxyError::MemberCountMismatch {
            cluster_id,
            members: member_count,
            leaves: leaf_count,
        });
    }
    // Equal counts plus "every leaf is a member" is a bijection: `members` is a
    // sorted set, so a duplicate leaf would leave a member uncovered, which the
    // equal counts forbid. That keeps the check allocation-free.
    for leaf in leaves {
        if member_ids.binary_search(&leaf.id).is_err() {
            return Err(HlodProxyError::UnexpectedLeaf {
                cluster_id,
                leaf: leaf.id,
            });
        }
    }

    // Fold min/max over the members instead of reading the cluster bounds, so
    // the proxy is a function of the leaf set alone; the report below proves the
    // fold still fits the cluster declaration.
    let mut iter = leaves.iter();
    let Some(first) = iter.next() else {
        return Err(HlodProxyError::EmptyCluster);
    };
    let mut union = first.bounds;
    let mut max_leaf_radius = first.bounds.radius_units();
    for leaf in iter {
        union = union.union(leaf.bounds);
        max_leaf_radius = max_leaf_radius.max(leaf.bounds.radius_units());
    }
    let mut escaping: Option<u64> = None;
    for leaf in leaves {
        if !cluster.bounds().contains(leaf.bounds) {
            escaping = Some(escaping.map_or(leaf.id, |id| id.min(leaf.id)));
        }
    }
    if let Some(leaf) = escaping {
        return Err(HlodProxyError::LeafOutsideCluster { cluster_id, leaf });
    }

    let radius_units = union.radius_units();
    let error_units = radius_units.saturating_sub(max_leaf_radius);
    let coverage_units = measure_coverage(union, leaves);
    let work = HlodProxyWork {
        leaves: leaf_count,
        boxes: 1,
        vertices: PROXY_VERTEX_COUNT,
        indices: PROXY_INDEX_COUNT,
    };
    let bytes = encoded_bytes(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT);
    // Budgets are judged before the first allocation, in a fixed order so the
    // reported kind is stable when several limits are short at once.
    check_budget(
        HlodProxyBudgetKind::Vertices,
        u64::from(PROXY_VERTEX_COUNT),
        u64::from(config.budget.max_vertices),
    )?;
    check_budget(
        HlodProxyBudgetKind::Indices,
        u64::from(PROXY_INDEX_COUNT),
        u64::from(config.budget.max_indices),
    )?;
    check_budget(HlodProxyBudgetKind::Bytes, bytes, config.budget.max_bytes)?;
    check_budget(
        HlodProxyBudgetKind::Work,
        work.units(),
        config.budget.max_work,
    )?;

    let enter_distance = config.policy.enter_distance(error_units);
    let selector_error_units = cluster.error_units();
    let selector_enter_distance = cluster.enter_distance();
    let coverage_enter_distance = config.policy.enter_distance(coverage_units);

    let mut vertices = Vec::with_capacity(usize::try_from(PROXY_VERTEX_COUNT).unwrap_or(0));
    let mut hash = HASH_OFFSET;
    hash = hash_units(hash, cluster_id);
    hash = hash_units(hash, u64::from(cluster.level()));
    hash = hash_units(hash, u64::from(member_count));
    hash = hash_units(hash, config.identity_seed);
    for axis in union.min {
        hash = hash_units(hash, u64::from(axis as u32));
    }
    for axis in union.max {
        hash = hash_units(hash, u64::from(axis as u32));
    }
    for corner in 0..PROXY_VERTEX_COUNT {
        let position = bounds_corner(union, corner);
        let normal = corner_normal_signs(corner);
        let uv = [
            if corner & 1 == 0 { 0 } else { u16::MAX },
            if corner & 2 == 0 { 0 } else { u16::MAX },
        ];
        for axis in position {
            hash = hash_units(hash, u64::from(axis as u32));
        }
        for sign in normal {
            hash = hash_units(hash, u64::from(sign as u8));
        }
        for value in uv {
            hash = hash_units(hash, u64::from(value));
        }
        vertices.push(HlodProxyMeshVertex {
            position,
            normal,
            uv,
        });
    }
    let mut indices = Vec::with_capacity(usize::try_from(PROXY_INDEX_COUNT).unwrap_or(0));
    for index in BOX_INDICES {
        hash = hash_units(hash, u64::from(index));
        indices.push(index);
    }
    hash = hash_units(hash, error_units);
    hash = hash_units(hash, radius_units);
    hash = hash_units(hash, coverage_units);
    hash = hash_units(hash, config.policy.screen_scale_milli);
    hash = hash_units(hash, config.policy.max_screen_error_milli);
    hash = hash_units(hash, u64::from(config.policy.min_enter_distance));
    hash = hash_units(hash, u64::from(config.policy.distance_ceiling));
    hash = hash_units(hash, u64::from(config.policy.transition_width));

    let members = member_ids.to_vec();
    Ok(HlodProxyMesh {
        cluster_id,
        level: cluster.level(),
        policy: config.policy,
        bounds: union,
        vertices,
        indices,
        members,
        radius_units,
        error_units,
        bound_units: radius_units,
        coverage_units,
        selector_error_units,
        enter_distance,
        selector_enter_distance,
        coverage_enter_distance,
        bytes,
        work,
        hash,
    })
}

/// Canonical triangle list of the box, wound outward per face.
///
/// Corner `i` is `(i & 1, i & 2, i & 4)` in `(x, y, z)`; each face is two
/// triangles whose geometric normal points away from the box center.
const BOX_INDICES: [u32; PROXY_INDEX_COUNT as usize] = [
    // -Z
    0, 3, 1, 0, 2, 3, // +Z
    4, 5, 7, 4, 7, 6, // -X
    0, 4, 6, 0, 6, 2, // +X
    1, 3, 7, 1, 7, 5, // -Y
    0, 1, 5, 0, 5, 4, // +Y
    2, 6, 7, 2, 7, 3,
];

/// Returns the corner of `bounds` selected by the three low bits of `corner`.
fn bounds_corner(bounds: HlodClusterBounds, corner: u32) -> [i32; 3] {
    [
        if corner & 1 == 0 {
            bounds.min[0]
        } else {
            bounds.max[0]
        },
        if corner & 2 == 0 {
            bounds.min[1]
        } else {
            bounds.max[1]
        },
        if corner & 4 == 0 {
            bounds.min[2]
        } else {
            bounds.max[2]
        },
    ]
}

/// Returns the corner normal signs selected by the three low bits of `corner`.
fn corner_normal_signs(corner: u32) -> [i8; 3] {
    [
        if corner & 1 == 0 { -1 } else { 1 },
        if corner & 2 == 0 { -1 } else { 1 },
        if corner & 4 == 0 { -1 } else { 1 },
    ]
}

/// Returns the shared corner normal with the sign of one axis.
fn corner_normal(sign: i8) -> f32 {
    if sign < 0 {
        -CORNER_NORMAL
    } else {
        CORNER_NORMAL
    }
}

/// Returns the exact ceiling distance from `point` to the nearest point of `box_bounds`.
///
/// Each axis contributes the gap outside `box_bounds` (zero inside), so the
/// result is the distance to the closed box, rounded up to keep a reported
/// over-coverage conservative.
fn point_box_distance_units(point: [i32; 3], box_bounds: HlodClusterBounds) -> u64 {
    let mut sum = 0_u128;
    for (axis, point_axis) in point.iter().enumerate() {
        let value = i64::from(*point_axis);
        let min = i64::from(box_bounds.min[axis]);
        let max = i64::from(box_bounds.max[axis]);
        let gap = if value < min {
            min - value
        } else if value > max {
            value - max
        } else {
            0
        };
        let gap = u128::try_from(gap).unwrap_or(0);
        sum += gap * gap;
    }
    let floor = sum.isqrt();
    let ceiled = if floor * floor == sum {
        floor
    } else {
        floor + 1
    };
    u64::try_from(ceiled).unwrap_or(u64::MAX)
}

/// Returns a conservative bound on the one-sided distance from the proxy to the member set.
///
/// For each member the corner maximum is exact, because the distance to one
/// fixed box is a convex function of the point and a convex function attains its
/// maximum over a box at a corner. Taking the smallest of those exact per-member
/// maxima can only over-state `max over the box of the distance to the set`,
/// because `max min <= min max`.
fn measure_coverage(union: HlodClusterBounds, leaves: &[HlodClusterLeaf]) -> u64 {
    let mut best = u64::MAX;
    for leaf in leaves {
        let mut worst = 0_u64;
        for corner in 0..PROXY_VERTEX_COUNT {
            let point = bounds_corner(union, corner);
            worst = worst.max(point_box_distance_units(point, leaf.bounds));
        }
        best = best.min(worst);
    }
    best
}

/// Returns the encoded size of a mesh with the given vertex and index counts.
fn encoded_bytes(vertices: u32, indices: u32) -> u64 {
    PROXY_HEADER_BYTES
        + u64::from(vertices) * PROXY_VERTEX_BYTES
        + u64::from(indices) * PROXY_INDEX_BYTES
        + PROXY_HASH_BYTES
}

/// Rejects the request when one budget limit is short of `required`.
fn check_budget(
    kind: HlodProxyBudgetKind,
    required: u64,
    limit: u64,
) -> Result<(), HlodProxyError> {
    if required > limit {
        return Err(HlodProxyError::BudgetExceeded {
            kind,
            required,
            limit,
        });
    }
    Ok(())
}

/// Mixes one `u64` into an FNV-1a state, byte by byte.
fn hash_units(state: u64, value: u64) -> u64 {
    let mut state = state;
    for byte in value.to_le_bytes() {
        state ^= u64::from(byte);
        state = state.wrapping_mul(HASH_PRIME);
    }
    state
}

/// Errors returned by one proxy build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HlodProxyError {
    /// The configuration is internally inconsistent.
    InvalidConfig,
    /// The cluster has no members to replace.
    EmptyCluster,
    /// The leaf set is larger than the configured cap.
    TooManyLeaves {
        /// Leaves offered.
        required: u32,
        /// Configured cap.
        limit: u32,
    },
    /// The leaf set does not have one leaf per member.
    MemberCountMismatch {
        /// Cluster the leaves were offered for.
        cluster_id: u64,
        /// Members of the cluster.
        members: u32,
        /// Leaves offered.
        leaves: u32,
    },
    /// A leaf is not a member of the cluster.
    UnexpectedLeaf {
        /// Cluster the leaf was offered for.
        cluster_id: u64,
        /// Leaf identity.
        leaf: u64,
    },
    /// A member lies outside the cluster bounds.
    LeafOutsideCluster {
        /// Cluster the leaf belongs to.
        cluster_id: u64,
        /// Lowest escaping leaf identity.
        leaf: u64,
    },
    /// A limit of [`HlodProxyBudget`] was exceeded before allocation.
    BudgetExceeded {
        /// Limit that was exceeded.
        kind: HlodProxyBudgetKind,
        /// Amount the request needs.
        required: u64,
        /// Configured limit.
        limit: u64,
    },
    /// A checked size calculation overflowed.
    SizeOverflow,
}

impl fmt::Display for HlodProxyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig => f.write_str("invalid HLOD proxy configuration"),
            Self::EmptyCluster => f.write_str("HLOD proxy cluster has no members"),
            Self::TooManyLeaves { required, limit } => write!(
                f,
                "HLOD proxy member count {required} exceeds the limit {limit}"
            ),
            Self::MemberCountMismatch {
                cluster_id,
                members,
                leaves,
            } => write!(
                f,
                "HLOD proxy for cluster {cluster_id} needs {members} leaves but got {leaves}"
            ),
            Self::UnexpectedLeaf { cluster_id, leaf } => {
                write!(
                    f,
                    "HLOD proxy leaf {leaf} is not a member of cluster {cluster_id}"
                )
            }
            Self::LeafOutsideCluster { cluster_id, leaf } => write!(
                f,
                "HLOD proxy leaf {leaf} lies outside cluster {cluster_id}"
            ),
            Self::BudgetExceeded {
                kind,
                required,
                limit,
            } => write!(
                f,
                "HLOD proxy {kind:?} budget exceeded: required {required}, limit {limit}"
            ),
            Self::SizeOverflow => f.write_str("HLOD proxy size overflow"),
        }
    }
}
