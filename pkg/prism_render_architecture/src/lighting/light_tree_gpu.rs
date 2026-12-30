//! GPU packing for the deterministic light tree (`lighting::light_tree`).
//!
//! The CPU tree is a `Vec<LightTreeNode>` / `Vec<LightTreeLeaf>` pair with
//! `[f32; 3]` fields. A GPU twin cannot use that layout: WGSL aggregates align
//! `vec3<f32>` to 16 bytes, which would silently insert padding the CPU does
//! not know about. This module therefore defines the **only** layout the two
//! sides may share, with padding made explicit so a byte-level round trip is
//! exact.
//!
//! Two invariants make the twin safe to consume:
//!
//! * every record is a whole number of 16-byte words, so a `storage` array of
//!   either record type has the same stride on both sides;
//! * `link.z` (the importance) is stored as a bit pattern, so re-encoding never
//!   rounds it and a GPU parity check compares bits rather than values.
//!
//! Node/leaf traversal itself stays on the GPU; this module only owns the
//! packing, the WGSL declarations, and the validation that a buffer slice is
//! big enough for a given node/leaf index.

use core::mem::size_of_val;

use bytemuck::{Pod, Zeroable};

use super::light_tree::{LightTree, LightTreeLeaf, LightTreeNode};

/// Bytes per packed node record (`GpuLightTreeNode`).
pub const LIGHT_TREE_GPU_NODE_BYTES: usize = 48;

/// Bytes per packed leaf record (`GpuLightTreeLeaf`).
pub const LIGHT_TREE_GPU_LEAF_BYTES: usize = 32;

/// Bytes per gathered candidate (`GpuLightCandidate`).
pub const LIGHT_TREE_GPU_CANDIDATE_BYTES: usize = 8;

/// Alignment every packed record satisfies, matching WGSL's `vec4<f32>`.
pub const LIGHT_TREE_GPU_ALIGNMENT: usize = 16;

/// Deepest hierarchy a GPU consumer may walk.
///
/// The WGSL traversal keeps a fixed-size stack, so a producer must reject a
/// deeper tree instead of letting the twin stop early and bias the estimate.
pub const LIGHT_TREE_GPU_MAX_DEPTH: u32 = 64;

/// WGSL declarations matching [`GpuLightTreeNode`], [`GpuLightTreeLeaf`] and
/// [`GpuLightCandidate`], plus the traversal every GPU consumer shares.
///
/// The snippet carries no bindings: the caller decides which group/binding the
/// node and leaf arrays occupy, because the light table's slot budget is owned
/// by the render pass that consumes it.
///
/// The traversal mirrors `light_tree::sample_light`'s culling and importance
/// exactly, so the CPU oracle and the GPU twin agree on which lights survive
/// and what each one weighs. It reports overflow instead of truncating: a
/// truncated candidate list would bias the estimate.
pub const LIGHT_TREE_GPU_WGSL: &str = r#"
const LT_MIN_DISTANCE_SQ: f32 = 1.0e-4;
const LT_MIN_FACING: f32 = 1.0e-3;
const LT_DRAW_SCALE: f32 = 1.0 / 16777216.0;
const LT_MAX_DEPTH: u32 = 64u;

struct GpuLightTreeNode {
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    importance: f32,
    first_child: u32,
    count: u32,
    _pad: u32,
};

struct GpuLightTreeLeaf {
    center: vec4<f32>,
    radius_and_power: vec2<f32>,
    light: u32,
    _pad: u32,
};

struct GpuLightCandidate {
    light: u32,
    importance: f32,
};

struct GpuLightCollect {
    count: u32,
    visited: u32,
    candidate_overflow: bool,
    visit_overflow: bool,
};

// A node with count > 0 is a leaf block over `count` consecutive leaf records
// starting at `first_child`; a node with count == 0 is an internal node whose
// children are `first_child` and `first_child + 1`.
fn light_tree_is_leaf(node: GpuLightTreeNode) -> bool {
    return node.count > 0u;
}

fn lt_hash(value: u32) -> u32 {
    var v = value;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

// Draw mapping shared with `gpu_light_draw`: 24 mantissa bits of the mixed
// hash, so a host and the GPU replay the identical sequence.
fn lt_draw(seed: u32, salt: u32, draw: u32) -> f32 {
    let mixed = lt_hash(seed ^ lt_hash(salt ^ lt_hash(draw)));
    return f32(mixed >> 8u) * LT_DRAW_SCALE;
}

fn lt_has_orientation(normal: vec3<f32>) -> bool {
    let length_sq = dot(normal, normal);
    return length_sq > 0.0 && length_sq < 3.4028235e38;
}

fn lt_distance_sq_point_aabb(point: vec3<f32>, bounds_min: vec4<f32>, bounds_max: vec4<f32>) -> f32 {
    let clamped = clamp(point, bounds_min.xyz, bounds_max.xyz);
    let delta = point - clamped;
    return dot(delta, delta);
}

// `dot` is linear per axis, so the maximum over a box is the per-axis maximum
// of the two endpoint products.
fn lt_max_plane_dot(bounds_min: vec4<f32>, bounds_max: vec4<f32>, point: vec3<f32>, normal: vec3<f32>) -> f32 {
    let low = normal * (bounds_min.xyz - point);
    let high = normal * (bounds_max.xyz - point);
    return dot(max(low, high), vec3<f32>(1.0, 1.0, 1.0));
}

fn lt_importance(point: vec3<f32>, normal: vec3<f32>, leaf: GpuLightTreeLeaf) -> f32 {
    let delta = leaf.center.xyz - point;
    let distance_sq = dot(delta, delta);
    let radius = leaf.radius_and_power.x;
    let power = leaf.radius_and_power.y;
    if distance_sq > radius * radius {
        return 0.0;
    }
    let falloff = max(distance_sq, LT_MIN_DISTANCE_SQ);
    if !lt_has_orientation(normal) {
        return power / falloff;
    }
    let center_dot = dot(normal, delta);
    let abs_normal = dot(abs(normal), vec3<f32>(1.0, 1.0, 1.0));
    if center_dot + radius * abs_normal <= 0.0 {
        return 0.0;
    }
    let distance = sqrt(distance_sq);
    var facing = 1.0;
    if distance > 0.0 {
        facing = max(dot(normal, delta / distance), LT_MIN_FACING);
    }
    return power * facing / falloff;
}

fn lt_node_relevant(node: GpuLightTreeNode, point: vec3<f32>, normal: vec3<f32>, oriented: bool) -> bool {
    if lt_distance_sq_point_aabb(point, node.bounds_min, node.bounds_max) > 0.0 {
        return false;
    }
    if oriented && lt_max_plane_dot(node.bounds_min, node.bounds_max, point, normal) <= 0.0 {
        return false;
    }
    return true;
}

// Depth-first, left-subtree-first, matching the CPU oracle's pop order. The
// stack is fixed size because WGSL has no dynamic allocation; a tree deeper
// than LT_MAX_DEPTH must be rejected by the producer, not silently walked.
//
// The consumer declares the three storage bindings this reads, at whatever
// group/binding its pass owns:
//
//     @group(0) @binding(N) var<storage, read> lt_nodes: array<GpuLightTreeNode>;
//     @group(0) @binding(N) var<storage, read> lt_leaves: array<GpuLightTreeLeaf>;
//     @group(0) @binding(N) var<storage, read_write> lt_candidates: array<GpuLightCandidate>;
fn lt_collect_candidates(
    point: vec3<f32>,
    normal: vec3<f32>,
    capacity: u32,
    visit_budget: u32,
) -> GpuLightCollect {
    var result = GpuLightCollect(0u, 0u, false, false);
    if (arrayLength(&lt_nodes) == 0u) {
        return result;
    }
    let oriented = lt_has_orientation(normal);
    var stack: array<u32, LT_MAX_DEPTH>;
    var depth = 1u;
    stack[0] = 0u;
    while (depth > 0u) {
        depth = depth - 1u;
        let index = stack[depth];
        result.visited = result.visited + 1u;
        if (result.visited > visit_budget) {
            result.visit_overflow = true;
            return result;
        }
        let node = lt_nodes[index];
        if (!lt_node_relevant(node, point, normal, oriented)) {
            continue;
        }
        if (node.count > 0u) {
            let end = node.first_child + node.count;
            var leaf_index = node.first_child;
            while (leaf_index < end) {
                let leaf = lt_leaves[leaf_index];
                let importance = lt_importance(point, normal, leaf);
                if (importance > 0.0) {
                    if (result.count >= capacity) {
                        result.candidate_overflow = true;
                        return result;
                    }
                    lt_candidates[result.count] = GpuLightCandidate(leaf.light, importance);
                    result.count = result.count + 1u;
                }
                leaf_index = leaf_index + 1u;
            }
        } else {
            if (depth + 2u > LT_MAX_DEPTH) {
                result.candidate_overflow = true;
                return result;
            }
            stack[depth] = node.first_child + 1u;
            depth = depth + 1u;
            stack[depth] = node.first_child;
            depth = depth + 1u;
        }
    }
    return result;
}
"#;

/// One packed hierarchy node.
///
/// `importance` is the subtree's aggregate power, kept bit-exact by the
/// round-trip tests; `count > 0` marks a leaf block starting at `first_child`,
/// `count == 0` marks an internal node with children `first_child` and
/// `first_child + 1`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuLightTreeNode {
    /// Minimum corner of the subtree AABB, `w` unused.
    pub bounds_min: [f32; 4],
    /// Maximum corner of the subtree AABB, `w` unused.
    pub bounds_max: [f32; 4],
    /// Aggregate power of the subtree.
    pub importance: f32,
    /// First leaf block (leaf) or left child (internal node).
    pub first_child: u32,
    /// Number of lights in the leaf block; `0` for an internal node.
    pub count: u32,
    /// Padding so the record is three 16-byte words.
    pub _pad: u32,
}

/// One packed leaf record.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuLightTreeLeaf {
    /// Light center in world space, `w` unused.
    pub center: [f32; 4],
    /// Total influence radius and scalar power.
    pub radius_and_power: [f32; 2],
    /// Index into the source light slice.
    pub light: u32,
    /// Padding so the record is two 16-byte words.
    pub _pad: u32,
}

/// One gathered candidate, as the traversal writes it.
///
/// `importance` is the same value [`gpu_light_importance`] returns, so a
/// consumer can rebuild the sampling weight without re-deriving the geometry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuLightCandidate {
    /// Index into the source light slice.
    pub light: u32,
    /// Selection importance at the query point.
    pub importance: f32,
}

/// Why a GPU tree could not be produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuLightTreeError {
    /// The tree has more nodes than a `u32` index can address.
    TooManyNodes {
        /// Node count that failed the bound.
        count: usize,
    },
    /// The tree has more leaf records than a `u32` index can address.
    TooManyLeaves {
        /// Leaf count that failed the bound.
        count: usize,
    },
    /// A node or leaf carried a value the GPU layout cannot represent.
    NonFinite {
        /// Index of the offending record.
        index: usize,
    },
    /// A supplied destination slice is smaller than the encoded tree.
    DestinationTooSmall {
        /// Bytes the destination needed.
        required: usize,
        /// Bytes the destination had.
        available: usize,
    },
}

impl core::fmt::Display for GpuLightTreeError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooManyNodes { count } => {
                write!(
                    formatter,
                    "light tree has {count} nodes, above the u32 bound"
                )
            }
            Self::TooManyLeaves { count } => {
                write!(
                    formatter,
                    "light tree has {count} leaf records, above the u32 bound"
                )
            }
            Self::NonFinite { index } => {
                write!(
                    formatter,
                    "light tree record {index} holds a non-finite value"
                )
            }
            Self::DestinationTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "light tree needs {required} bytes but the destination has {available}"
            ),
        }
    }
}

impl std::error::Error for GpuLightTreeError {}

/// A light tree packed into the layout [`LIGHT_TREE_GPU_WGSL`] declares.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuLightTree {
    /// Packed nodes, depth-first pre-order, node 0 is the root.
    pub nodes: Vec<GpuLightTreeNode>,
    /// Packed leaf records, grouped into blocks of `LIGHT_TREE_LEAF_SIZE`.
    pub leaves: Vec<GpuLightTreeLeaf>,
}

impl GpuLightTree {
    /// Packs a CPU tree, rejecting values the GPU layout cannot carry.
    pub fn encode(tree: &LightTree) -> Result<Self, GpuLightTreeError> {
        if tree.nodes.len() > u32::MAX as usize {
            return Err(GpuLightTreeError::TooManyNodes {
                count: tree.nodes.len(),
            });
        }
        if tree.leaves.len() > u32::MAX as usize {
            return Err(GpuLightTreeError::TooManyLeaves {
                count: tree.leaves.len(),
            });
        }
        let nodes = tree
            .nodes
            .iter()
            .enumerate()
            .map(|(index, node)| encode_node(node, index))
            .collect::<Result<Vec<_>, _>>()?;
        let leaves = tree
            .leaves
            .iter()
            .enumerate()
            .map(|(index, leaf)| encode_leaf(leaf, index))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { nodes, leaves })
    }

    /// Number of node records.
    #[must_use]
    pub fn node_count(&self) -> u32 {
        self.nodes.len() as u32
    }

    /// Number of leaf records.
    #[must_use]
    pub fn leaf_count(&self) -> u32 {
        self.leaves.len() as u32
    }

    /// Node buffer size in bytes.
    #[must_use]
    pub fn node_bytes(&self) -> usize {
        self.nodes.len() * LIGHT_TREE_GPU_NODE_BYTES
    }

    /// Leaf buffer size in bytes.
    #[must_use]
    pub fn leaf_bytes(&self) -> usize {
        self.leaves.len() * LIGHT_TREE_GPU_LEAF_BYTES
    }

    /// Copies the nodes into `destination`, which must be at least
    /// [`Self::node_bytes`] long.
    pub fn write_nodes(&self, destination: &mut [u8]) -> Result<(), GpuLightTreeError> {
        write_records(&self.nodes, destination)
    }

    /// Copies the leaves into `destination`, which must be at least
    /// [`Self::leaf_bytes`] long.
    pub fn write_leaves(&self, destination: &mut [u8]) -> Result<(), GpuLightTreeError> {
        write_records(&self.leaves, destination)
    }
}

/// Deterministic 32-bit hash the WGSL traversal uses (`lt_hash`).
///
/// This is a separate function from `light_tree`'s `splitmix64` on purpose:
/// WGSL has no 64-bit integers, so the GPU twin needs a 32-bit derivation. The
/// two are never mixed — a caller either replays the CPU oracle's draws or the
/// GPU twin's, and [`gpu_light_salt`]/[`gpu_light_draw`] mirror the latter
/// bit-for-bit.
#[must_use]
pub fn gpu_light_hash(value: u32) -> u32 {
    let mut v = value;
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^= v >> 16;
    v
}

/// Salt that keys the GPU twin's draws to a shaded point and orientation.
///
/// Mirrors the `lt_draw` call chain: the six components are folded through
/// [`gpu_light_hash`] in the same order the WGSL traversal would see them.
#[must_use]
pub fn gpu_light_salt(point: [f32; 3], normal: [f32; 3]) -> u32 {
    let mut hash = gpu_light_hash(point[0].to_bits());
    for component in [point[1], point[2], normal[0], normal[1], normal[2]] {
        hash = gpu_light_hash(hash ^ component.to_bits());
    }
    hash
}

/// Draw `draw` of the GPU twin's sequence, uniform in `[0, 1)`.
///
/// Floor of 24 mantissa bits, identical to the WGSL `lt_draw`, so a host can
/// reproduce a shader's draws exactly.
#[must_use]
pub fn gpu_light_draw(seed: u32, salt: u32, draw: u32) -> f32 {
    let mixed = gpu_light_hash(seed ^ gpu_light_hash(salt ^ gpu_light_hash(draw)));
    ((mixed >> 8) as f32) * (1.0 / 16_777_216.0)
}

/// Selection importance of one light, mirroring the WGSL `lt_importance`.
///
/// `center` is the leaf center and `radius_and_power` its packed reach/power,
/// so a parity test can feed the packed record straight in.
#[must_use]
pub fn gpu_light_importance(
    point: [f32; 3],
    normal: [f32; 3],
    center: [f32; 3],
    radius_and_power: [f32; 2],
) -> f32 {
    let [radius, power] = radius_and_power;
    let mut delta = [0.0_f32; 3];
    let mut distance_sq = 0.0_f32;
    for axis in 0..3 {
        delta[axis] = center[axis] - point[axis];
        distance_sq += delta[axis] * delta[axis];
    }
    if distance_sq > radius * radius {
        return 0.0;
    }
    let falloff = distance_sq.max(1.0e-4);
    let length_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if !(length_sq > 0.0 && length_sq < f32::MAX) {
        return power / falloff;
    }
    let center_dot = normal[0] * delta[0] + normal[1] * delta[1] + normal[2] * delta[2];
    let abs_normal = normal[0].abs() + normal[1].abs() + normal[2].abs();
    if center_dot + radius * abs_normal <= 0.0 {
        return 0.0;
    }
    let distance = distance_sq.sqrt();
    let facing = if distance > 0.0 {
        // Divide each component first, then dot, exactly like the shader's
        // `dot(normal, delta / distance)`. Folding this into `center_dot /
        // distance` is equal in real arithmetic but not in f32 (up to ~19 ULP
        // apart when the three terms cancel), and the GPU/CPU parity test is
        // only meaningful if both sides evaluate the same sequence.
        let direction = [
            delta[0] / distance,
            delta[1] / distance,
            delta[2] / distance,
        ];
        let cosine =
            normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2];
        cosine.max(1.0e-3)
    } else {
        1.0
    };
    power * facing / falloff
}

/// Outcome of one GPU-twin candidate collection.
///
/// Mirrors the WGSL `GpuLightCollect`. Both overflow flags are returned
/// rather than raised as errors because the shader cannot abort the dispatch,
/// and both mean the caller must **not** treat the returned list as complete:
/// `candidate_overflow` says the array was full, `visit_overflow` says the
/// traversal stopped early. A partial list silently reused as if it were
/// complete biases every `1 / (K · p)` estimate downstream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuLightCollect {
    /// Number of candidates written.
    pub count: u32,
    /// Nodes popped from the stack, including pruned subtrees.
    pub visited: u32,
    /// The candidate array filled before the traversal finished.
    pub candidate_overflow: bool,
    /// The traversal popped more nodes than the visit budget allowed.
    pub visit_overflow: bool,
}

/// CPU mirror of the WGSL `lt_collect_candidates`.
///
/// The pop order (left child pushed last, so it is visited first), the pruning
/// tests and the importance evaluation are copied operation for operation from
/// the shader; the D2 parity test compares the two candidate lists bit for bit,
/// so any divergence here is a real behaviour change rather than a refactor.
///
/// `candidates` is overwritten with the collected set. An overflow leaves the
/// partial set in place, exactly like the shader leaves its partial writes.
pub fn collect_light_candidates(
    tree: &GpuLightTree,
    point: [f32; 3],
    normal: [f32; 3],
    capacity: u32,
    visit_budget: u32,
    candidates: &mut Vec<GpuLightCandidate>,
) -> GpuLightCollect {
    candidates.clear();
    let mut result = GpuLightCollect::default();
    if tree.nodes.is_empty() {
        return result;
    }
    let oriented = has_orientation(normal);
    let max_depth = LIGHT_TREE_GPU_MAX_DEPTH as usize;
    let mut stack = [0_u32; LIGHT_TREE_GPU_MAX_DEPTH as usize];
    let mut depth = 1_usize;
    stack[0] = 0;
    while depth > 0 {
        depth -= 1;
        let index = stack[depth] as usize;
        result.visited = result.visited.saturating_add(1);
        if result.visited > visit_budget {
            result.visit_overflow = true;
            return result;
        }
        let node = tree.nodes[index];
        if !node_is_relevant(&node, point, normal, oriented) {
            continue;
        }
        if node.count > 0 {
            let end = node.first_child + node.count;
            let mut leaf_index = node.first_child;
            while leaf_index < end {
                let leaf = tree.leaves[leaf_index as usize];
                let importance = gpu_light_importance(
                    point,
                    normal,
                    [leaf.center[0], leaf.center[1], leaf.center[2]],
                    leaf.radius_and_power,
                );
                if importance > 0.0 {
                    if result.count >= capacity {
                        result.candidate_overflow = true;
                        return result;
                    }
                    candidates.push(GpuLightCandidate {
                        light: leaf.light,
                        importance,
                    });
                    result.count += 1;
                }
                leaf_index += 1;
            }
        } else {
            if depth + 2 > max_depth {
                result.candidate_overflow = true;
                return result;
            }
            stack[depth] = node.first_child + 1;
            depth += 1;
            stack[depth] = node.first_child;
            depth += 1;
        }
    }
    result
}

fn has_orientation(normal: [f32; 3]) -> bool {
    let length_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    length_sq > 0.0 && length_sq < f32::MAX
}

fn distance_sq_point_aabb(point: [f32; 3], bounds_min: [f32; 4], bounds_max: [f32; 4]) -> f32 {
    let mut distance_sq = 0.0_f32;
    for axis in 0..3 {
        let clamped = point[axis].clamp(bounds_min[axis], bounds_max[axis]);
        let delta = point[axis] - clamped;
        distance_sq += delta * delta;
    }
    distance_sq
}

fn max_plane_dot(
    bounds_min: [f32; 4],
    bounds_max: [f32; 4],
    point: [f32; 3],
    normal: [f32; 3],
) -> f32 {
    let mut total = 0.0_f32;
    for axis in 0..3 {
        let low = normal[axis] * (bounds_min[axis] - point[axis]);
        let high = normal[axis] * (bounds_max[axis] - point[axis]);
        total += low.max(high);
    }
    total
}

fn node_is_relevant(
    node: &GpuLightTreeNode,
    point: [f32; 3],
    normal: [f32; 3],
    oriented: bool,
) -> bool {
    if distance_sq_point_aabb(point, node.bounds_min, node.bounds_max) > 0.0 {
        return false;
    }
    if oriented && max_plane_dot(node.bounds_min, node.bounds_max, point, normal) <= 0.0 {
        return false;
    }
    true
}

fn encode_node(node: &LightTreeNode, index: usize) -> Result<GpuLightTreeNode, GpuLightTreeError> {
    if !node.min.into_iter().all(f32::is_finite)
        || !node.max.into_iter().all(f32::is_finite)
        || !node.importance.is_finite()
    {
        return Err(GpuLightTreeError::NonFinite { index });
    }
    Ok(GpuLightTreeNode {
        bounds_min: [node.min[0], node.min[1], node.min[2], 0.0],
        bounds_max: [node.max[0], node.max[1], node.max[2], 0.0],
        importance: node.importance,
        first_child: node.first_child,
        count: node.count,
        _pad: 0,
    })
}

fn encode_leaf(leaf: &LightTreeLeaf, index: usize) -> Result<GpuLightTreeLeaf, GpuLightTreeError> {
    if !leaf.center.into_iter().all(f32::is_finite)
        || !leaf.radius.is_finite()
        || !leaf.power.is_finite()
    {
        return Err(GpuLightTreeError::NonFinite { index });
    }
    Ok(GpuLightTreeLeaf {
        center: [leaf.center[0], leaf.center[1], leaf.center[2], 0.0],
        radius_and_power: [leaf.radius, leaf.power],
        light: leaf.light,
        _pad: 0,
    })
}

fn write_records<T: Pod>(records: &[T], destination: &mut [u8]) -> Result<(), GpuLightTreeError> {
    let required = size_of_val(records);
    if destination.len() < required {
        return Err(GpuLightTreeError::DestinationTooSmall {
            required,
            available: destination.len(),
        });
    }
    destination[..required].copy_from_slice(bytemuck::cast_slice(records));
    Ok(())
}

#[cfg(test)]
#[path = "../../text/unit/light_tree_gpu.rs"]
mod light_tree_gpu_tests;
