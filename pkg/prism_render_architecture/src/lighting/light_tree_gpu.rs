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
//!
//! Both sides of the twin treat an area emitter's
//! [`UNBOUNDED_REACH`](super::light_tree::UNBOUNDED_REACH) leaf the same way
//! without a special case: `radius * radius` overflows to `f32::INFINITY`, so
//! the `distance² > reach²` rejection never fires, the per-node plane test is
//! dominated by `radius * |normal|` and never rejects, and the AABB
//! `center ± reach` contains every query point. An area light is therefore
//! never pruned on the GPU either — it only loses the fast path for the
//! subtrees it shares with bounded lights.

use core::mem::{size_of, size_of_val};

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

/// Deepest leaf depth [`build_light_tree`](super::light_tree::build_light_tree)
/// output may have and still be walked without the stack ever filling.
///
/// The traversal pops the node at stack level `d` for tree depth `d` and then
/// pushes both children at levels `d + 1` and `d + 2`, so an internal node at
/// depth `d` needs `d + 2 <= LIGHT_TREE_GPU_MAX_DEPTH`. Leaves are only popped,
/// so a leaf at depth `d` needs `d <= LIGHT_TREE_GPU_MAX_DEPTH - 1`. Bounding
/// the deepest *leaf* by `LIGHT_TREE_GPU_MAX_DEPTH - 2` therefore also bounds
/// every internal ancestor by that value, and the runtime overflow branch in
/// the WGSL becomes unreachable for any tree this module encoded.
pub const LIGHT_TREE_GPU_MAX_TREE_DEPTH: u32 = LIGHT_TREE_GPU_MAX_DEPTH - 2;

/// `u32` words in the packed light-tree storage header.
///
/// A consumer that can only bind one storage slot packs the hierarchy into a
/// single `array<u32>`: this header first, then the node records, then the
/// leaf records. The header is what makes the packing self-describing, so the
/// shader never needs the three values stamped into the evaluator config (the
/// published 16-word uniform ABI cannot grow without a version bump).
///
/// Word layout: `0` node count, `1` leaf offset in words from the start of the
/// buffer, `2` selection capacity (`0` means "do not prune"), `3` visit budget
/// (`0` means "do not traverse"). Node word `i` starts at
/// [`LIGHT_TREE_GPU_HEADER_WORDS`]` + i * 3`.
pub const LIGHT_TREE_GPU_HEADER_WORDS: usize = 4;

/// Bytes of the packed light-tree storage header; the node array starts at
/// this byte offset and every node record is 16-byte aligned.
pub const LIGHT_TREE_GPU_HEADER_BYTES: usize = LIGHT_TREE_GPU_HEADER_WORDS
    * size_of::<u32>();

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
    // An area emitter's `UNBOUNDED_REACH` makes `radius * radius` overflow to
    // infinity, so this rejection never fires for it (see the module docs).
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
// This is the **only** traversal implementation. A consumer does not copy it;
// it provides three module-scope functions, so the same text walks a typed
// `array<GpuLightTreeNode>` binding (see
// LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL) and a single packed `array<u32>` buffer
// that also holds the header (see the Native evaluator):
//
//     fn lt_load_node(index: u32) -> GpuLightTreeNode;
//     fn lt_load_leaf(index: u32) -> GpuLightTreeLeaf;
//     fn lt_emit_candidate(slot: u32, candidate: GpuLightCandidate);
//
// `node_count` is passed in rather than read from a binding, because the
// packed layout has no `arrayLength` that equals the node count. A zero node
// count returns immediately: an absent tree must never index the node array.
fn lt_collect_candidates(
    point: vec3<f32>,
    normal: vec3<f32>,
    node_count: u32,
    capacity: u32,
    visit_budget: u32,
) -> GpuLightCollect {
    var result = GpuLightCollect(0u, 0u, false, false);
    if (node_count == 0u) {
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
        let node = lt_load_node(index);
        if (!lt_node_relevant(node, point, normal, oriented)) {
            continue;
        }
        if (node.count > 0u) {
            let end = node.first_child + node.count;
            var leaf_index = node.first_child;
            while (leaf_index < end) {
                let leaf = lt_load_leaf(leaf_index);
                let importance = lt_importance(point, normal, leaf);
                if (importance > 0.0) {
                    if (result.count >= capacity) {
                        result.candidate_overflow = true;
                        return result;
                    }
                    lt_emit_candidate(result.count, GpuLightCandidate(leaf.light, importance));
                    result.count = result.count + 1u;
                }
                leaf_index = leaf_index + 1u;
            }
        } else {
            // Unreachable for a tree encoded with depth <= LT_MAX_DEPTH - 2, but
            // kept because a shader cannot abort the dispatch and a truncated
            // list must be reported rather than silently reused.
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

// Typed-binding accessors for a consumer that stores nodes and leaves as the
// declared record arrays. `LIGHT_TREE_GPU_WGSL` plus this string compiles as a
// complete module once the consumer declares:
//
//     @group(G) @binding(N) var<storage, read> lt_nodes: array<GpuLightTreeNode>;
//     @group(G) @binding(N) var<storage, read> lt_leaves: array<GpuLightTreeLeaf>;
//     @group(G) @binding(N) var<storage, read_write> lt_candidates: array<GpuLightCandidate>;
pub const LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL: &str = r#"
fn lt_load_node(index: u32) -> GpuLightTreeNode {
    return lt_nodes[index];
}

fn lt_load_leaf(index: u32) -> GpuLightTreeLeaf {
    return lt_leaves[index];
}

fn lt_emit_candidate(slot: u32, candidate: GpuLightCandidate) {
    lt_candidates[slot] = candidate;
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
    /// The tree is deeper than the shader's fixed traversal stack can walk.
    ///
    /// The WGSL cannot raise this at run time, so it must be proven here: a
    /// tree this deep would otherwise set `candidate_overflow` on every shaded
    /// point of every frame and every consumer would silently degrade to its
    /// fallback.
    TreeTooDeep {
        /// Deepest leaf depth in the rejected tree.
        depth: u32,
        /// Deepest depth this layout may carry.
        limit: u32,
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
            Self::TreeTooDeep { depth, limit } => {
                write!(
                    formatter,
                    "light tree is {depth} levels deep, above the {limit}-level GPU stack bound"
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
        // Proven here, never at run time: the shader's stack overflow branch
        // reuses `candidate_overflow`, so a tree this deep would render every
        // frame at every point with a silent degraded fallback.
        if tree.stats.depth > LIGHT_TREE_GPU_MAX_TREE_DEPTH {
            return Err(GpuLightTreeError::TreeTooDeep {
                depth: tree.stats.depth,
                limit: LIGHT_TREE_GPU_MAX_TREE_DEPTH,
            });
        }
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

    /// Offset of the first leaf word from the start of the packed buffer.
    ///
    /// Nodes start after [`LIGHT_TREE_GPU_HEADER_WORDS`] and each record is
    /// three words ([`LIGHT_TREE_GPU_NODE_BYTES`]), so the raw offset is a pure
    /// function of the node count; it is then rounded up to
    /// [`LIGHT_TREE_GPU_ALIGNMENT`], which keeps the leaf segment 16-byte
    /// aligned even when the node count is odd. The at most three padding words
    /// are written as zero by [`Self::write_packed`]. [`GpuLightTreeHeader`] and
    /// the shader accessors both rely on this staying in lockstep with
    /// [`Self::node_bytes`].
    #[must_use]
    pub const fn leaf_offset_words_for(node_count: u32) -> u32 {
        let words_per_node = (LIGHT_TREE_GPU_NODE_BYTES / size_of::<u32>()) as u32;
        let alignment_words = (LIGHT_TREE_GPU_ALIGNMENT / size_of::<u32>()) as u32;
        let raw = LIGHT_TREE_GPU_HEADER_WORDS as u32 + node_count * words_per_node;
        raw.div_ceil(alignment_words) * alignment_words
    }

    /// Offset of the first leaf word for this tree.
    #[must_use]
    pub fn leaf_offset_words(&self) -> u32 {
        Self::leaf_offset_words_for(self.node_count())
    }

    /// Words the header plus both record arrays occupy.
    #[must_use]
    pub fn packed_words(&self) -> usize {
        self.leaf_offset_words() as usize + self.leaf_bytes() / size_of::<u32>()
    }

    /// Bytes the header plus both record arrays occupy.
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        self.packed_words() * size_of::<u32>()
    }

    /// Packs header, nodes and leaves into one `u32` word slice.
    ///
    /// This is the single-slot form a pass uses when its storage budget leaves
    /// no room for three separate bindings. `destination` must be at least
    /// [`Self::packed_words`] long; the header is written first so a reader can
    /// reject a truncated buffer before indexing anything.
    pub fn write_packed(
        &self,
        header: GpuLightTreeHeader,
        destination: &mut [u32],
    ) -> Result<(), GpuLightTreeError> {
        let required = self.packed_words();
        if destination.len() < required {
            return Err(GpuLightTreeError::DestinationTooSmall {
                required: required * size_of::<u32>(),
                available: size_of_val(destination),
            });
        }
        destination[..LIGHT_TREE_GPU_HEADER_WORDS].copy_from_slice(&header.words());
        let node_words = LIGHT_TREE_GPU_HEADER_WORDS;
        let leaf_words = self.leaf_offset_words() as usize;
        // The alignment gap between the node and leaf segments is part of the
        // buffer, so it must be deterministic instead of caller garbage.
        destination[node_words + self.node_bytes() / size_of::<u32>()..leaf_words]
            .fill(0);
        bytemuck::cast_slice(&self.nodes)
            .iter()
            .copied()
            .enumerate()
            .for_each(|(index, word)| destination[node_words + index] = word);
        bytemuck::cast_slice(&self.leaves)
            .iter()
            .copied()
            .enumerate()
            .for_each(|(index, word)| destination[leaf_words + index] = word);
        Ok(())
    }

    /// Reads the packed header back, rejecting a buffer too short for it.
    #[must_use]
    pub fn read_header(words: &[u32]) -> Option<GpuLightTreeHeader> {
        let head = words.get(..LIGHT_TREE_GPU_HEADER_WORDS)?;
        Some(GpuLightTreeHeader {
            node_count: head[0],
            leaf_offset: head[1],
            select_capacity: head[2],
            visit_budget: head[3],
        })
    }
}

/// First four words of a packed light-tree storage buffer.
///
/// The published 16-word evaluator uniform cannot grow without an ABI bump, so
/// the counts live in the storage buffer itself: a consumer reads them once per
/// hit, and an absent tree is simply a 16-byte zeroed buffer whose
/// `node_count == 0` and `select_capacity == 0` mean "no tree" and "do not
/// prune" respectively. Nothing else in the shader may index the node array
/// before `node_count` has been checked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuLightTreeHeader {
    /// Node records following the header; `0` means the tree is absent.
    pub node_count: u32,
    /// Word offset of the first leaf record, from the buffer start.
    pub leaf_offset: u32,
    /// Candidate slots the traversal may fill; `0` means "do not prune".
    pub select_capacity: u32,
    /// Nodes the traversal may visit; `0` means "do not traverse".
    pub visit_budget: u32,
}

impl GpuLightTreeHeader {
    /// Header that binds a tree but never lets it change shading.
    ///
    /// `select_capacity == 0` is the P0 sentinel: the hierarchy is uploaded and
    /// validated, yet the consumer keeps its unpruned light loop, so the
    /// response stays bit-identical to a build without a light tree.
    #[must_use]
    pub fn bound_without_selection(tree: &GpuLightTree) -> Self {
        Self {
            node_count: tree.node_count(),
            leaf_offset: tree.leaf_offset_words(),
            select_capacity: 0,
            visit_budget: 0,
        }
    }

    /// Header that lets the traversal fill `select_capacity` candidate slots.
    ///
    /// `visit_budget` must be at least `node_count` for a complete pass over the
    /// hierarchy; it is a separate bound because a partially traversed list is
    /// reported (`visit_overflow`) rather than reused.
    #[must_use]
    pub fn with_selection(tree: &GpuLightTree, select_capacity: u32, visit_budget: u32) -> Self {
        Self {
            node_count: tree.node_count(),
            leaf_offset: tree.leaf_offset_words(),
            select_capacity,
            visit_budget,
        }
    }

    /// The header as the four storage words it is stored as.
    #[must_use]
    pub const fn words(self) -> [u32; LIGHT_TREE_GPU_HEADER_WORDS] {
        [self.node_count, self.leaf_offset, self.select_capacity, self.visit_budget]
    }

    /// Whether this header describes a traversal that may run at all.
    #[must_use]
    pub const fn selects(self) -> bool {
        self.node_count > 0 && self.select_capacity > 0 && self.visit_budget > 0
    }

    /// Whether the header is internally consistent with its own node count.
    ///
    /// A reader rejects an inconsistent header instead of trusting it: a
    /// `leaf_offset` that does not match the node count would make the leaf
    /// accessor read node padding as leaf centers.
    #[must_use]
    pub const fn is_consistent(self) -> bool {
        self.node_count == 0 || self.leaf_offset == GpuLightTree::leaf_offset_words_for(self.node_count)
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
///
/// A reach of [`UNBOUNDED_REACH`](super::light_tree::UNBOUNDED_REACH) — every
/// area emitter — makes `radius * radius` overflow to `f32::INFINITY`, so the
/// `distance² > reach²` rejection can never fire and the light stays selectable
/// at any distance. The returned value is then the centre-distance density, not
/// a bound; [`LightTreeSource::radiance_bound`](super::light_tree::LightTreeSource::radiance_bound)
/// is the bound.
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
