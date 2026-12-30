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

/// Alignment every packed record satisfies, matching WGSL's `vec4<f32>`.
pub const LIGHT_TREE_GPU_ALIGNMENT: usize = 16;

/// WGSL declarations matching [`GpuLightTreeNode`] and [`GpuLightTreeLeaf`].
///
/// The snippet carries no bindings: the caller decides which group/binding the
/// node and leaf arrays occupy, because the light table's slot budget is owned
/// by the render pass that consumes it.
pub const LIGHT_TREE_GPU_WGSL: &str = r#"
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
    radius_and_power: vec4<f32>,
    light: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// A node with count > 0 is a leaf block over `count` consecutive leaf records
// starting at `first_child`; a node with count == 0 is an internal node whose
// children are `first_child` and `first_child + 1`.
fn light_tree_is_leaf(node: GpuLightTreeNode) -> bool {
    return node.count > 0u;
}

fn light_tree_leaf_at(leaves: ptr<storage, array<GpuLightTreeLeaf>, read>, index: u32) -> GpuLightTreeLeaf {
    return (*leaves)[index];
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
