//! Tests for the GPU packing of the light tree (`lighting::light_tree_gpu`).
//!
//! The GPU twin only works if the byte layout is exactly what the WGSL
//! declarations in [`LIGHT_TREE_GPU_WGSL`] describe, so these tests pin the
//! record sizes, the padding, the round-trip bit-exactness and the failure
//! paths a producer must handle rather than ignore.

use core::mem::size_of;

use super::*;
use crate::lighting::light_tree::{build_light_tree, LightTreeSource};

fn spread_sources(count: u32) -> Vec<LightTreeSource> {
    (0..count)
        .map(|i| {
            let f = i as f32;
            LightTreeSource {
                center: [
                    (f * 0.37) % 11.0 - 5.5,
                    (f * 0.61) % 7.0 - 3.5,
                    (f * 0.29) % 13.0 - 6.5,
                ],
                radius: 0.05 + (f % 3.0) * 0.01,
                power: 1.0 + (f % 7.0) * 1.5,
                influence_range: 0.5 + (f % 5.0) * 0.25,
            }
        })
        .collect()
}

#[test]
fn record_sizes_match_the_wgsl_declarations() {
    assert_eq!(
        size_of::<GpuLightTreeNode>(),
        LIGHT_TREE_GPU_NODE_BYTES
    );
    assert_eq!(
        size_of::<GpuLightTreeLeaf>(),
        LIGHT_TREE_GPU_LEAF_BYTES
    );
    assert_eq!(
        core::mem::align_of::<GpuLightTreeNode>(),
        LIGHT_TREE_GPU_ALIGNMENT
    );
    assert_eq!(
        core::mem::align_of::<GpuLightTreeLeaf>(),
        LIGHT_TREE_GPU_ALIGNMENT
    );
    assert_eq!(LIGHT_TREE_GPU_NODE_BYTES % LIGHT_TREE_GPU_ALIGNMENT, 0);
    assert_eq!(LIGHT_TREE_GPU_LEAF_BYTES % LIGHT_TREE_GPU_ALIGNMENT, 0);
}

#[test]
fn the_wgsl_snippet_declares_both_record_types() {
    assert!(LIGHT_TREE_GPU_WGSL.contains("struct GpuLightTreeNode"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("struct GpuLightTreeLeaf"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("node.count > 0u"));
}

#[test]
fn encoding_preserves_every_field_of_a_large_tree() {
    let tree = build_light_tree(&spread_sources(3072)).expect("tree");
    let gpu = GpuLightTree::encode(&tree).expect("encode");
    assert_eq!(gpu.node_count() as usize, tree.nodes.len());
    assert_eq!(gpu.leaf_count() as usize, tree.leaves.len());
    assert_eq!(gpu.nodes.len(), gpu.node_count() as usize);
    assert_eq!(gpu.leaves.len(), gpu.leaf_count() as usize);

    for (packed, cpu) in gpu.nodes.iter().zip(&tree.nodes) {
        assert_eq!(&packed.bounds_min[..3], &cpu.min[..]);
        assert_eq!(&packed.bounds_max[..3], &cpu.max[..]);
        assert_eq!(packed.bounds_min[3], 0.0);
        assert_eq!(packed.bounds_max[3], 0.0);
        assert_eq!(packed.importance.to_bits(), cpu.importance.to_bits());
        assert_eq!(packed.first_child, cpu.first_child);
        assert_eq!(packed.count, cpu.count);
        assert_eq!(packed._pad, 0);
    }
    for (packed, cpu) in gpu.leaves.iter().zip(&tree.leaves) {
        assert_eq!(&packed.center[..3], &cpu.center[..]);
        assert_eq!(packed.center[3], 0.0);
        assert_eq!(packed.radius_and_power[0].to_bits(), cpu.radius.to_bits());
        assert_eq!(packed.radius_and_power[1].to_bits(), cpu.power.to_bits());
        assert_eq!(packed.light, cpu.light);
        assert_eq!(packed._pad, 0);
    }

    // The leaf-block count the GPU uses to decide "leaf vs internal" must equal
    // the build statistic, otherwise traversal would descend past a block.
    let blocks = gpu.nodes.iter().filter(|node| node.count > 0).count();
    assert_eq!(blocks as u32, tree.stats.leaf_count);
}

#[test]
fn the_written_buffers_match_the_record_strides() {
    let tree = build_light_tree(&spread_sources(300)).expect("tree");
    let gpu = GpuLightTree::encode(&tree).expect("encode");
    let mut nodes = vec![0xa5u8; gpu.node_bytes()];
    let mut leaves = vec![0x5au8; gpu.leaf_bytes()];
    gpu.write_nodes(&mut nodes).expect("write nodes");
    gpu.write_leaves(&mut leaves).expect("write leaves");

    assert_eq!(nodes.len() % LIGHT_TREE_GPU_NODE_BYTES, 0);
    assert_eq!(leaves.len() % LIGHT_TREE_GPU_LEAF_BYTES, 0);
    let decoded: &[GpuLightTreeNode] = bytemuck::cast_slice(&nodes);
    assert_eq!(decoded, gpu.nodes.as_slice());
    assert_eq!(decoded[0], gpu.nodes[0]);
    let decoded: &[GpuLightTreeLeaf] = bytemuck::cast_slice(&leaves);
    assert_eq!(decoded, gpu.leaves.as_slice());
}

#[test]
fn a_destination_that_is_too_small_is_rejected_instead_of_truncated() {
    let tree = build_light_tree(&spread_sources(64)).expect("tree");
    let gpu = GpuLightTree::encode(&tree).expect("encode");
    let mut nodes = vec![0u8; gpu.node_bytes() - 1];
    let error = gpu.write_nodes(&mut nodes).expect_err("must reject");
    assert_eq!(
        error,
        GpuLightTreeError::DestinationTooSmall {
            required: gpu.node_bytes(),
            available: gpu.node_bytes() - 1
        }
    );
    let mut leaves = vec![0u8; gpu.leaf_bytes() - 1];
    let error = gpu.write_leaves(&mut leaves).expect_err("must reject");
    assert_eq!(
        error,
        GpuLightTreeError::DestinationTooSmall {
            required: gpu.leaf_bytes(),
            available: gpu.leaf_bytes() - 1
        }
    );
}

#[test]
fn non_finite_records_are_rejected_with_the_offending_index() {
    let mut tree = build_light_tree(&spread_sources(8)).expect("tree");
    assert!(
        !tree.nodes.is_empty(),
        "the built tree has a node to corrupt"
    );
    let index = tree.nodes.len() - 1;
    tree.nodes[index].importance = f32::INFINITY;
    let error = GpuLightTree::encode(&tree).expect_err("must reject");
    assert_eq!(error, GpuLightTreeError::NonFinite { index });

    let mut tree = build_light_tree(&spread_sources(8)).expect("tree");
    let index = tree.leaves.len() - 1;
    tree.leaves[index].power = f32::NAN;
    let error = GpuLightTree::encode(&tree).expect_err("must reject");
    assert_eq!(error, GpuLightTreeError::NonFinite { index });
}

#[test]
fn an_empty_tree_packs_to_empty_buffers() {
    let tree = build_light_tree(&[]).expect("tree");
    let gpu = GpuLightTree::encode(&tree).expect("encode");
    assert_eq!(gpu.node_count(), 0);
    assert_eq!(gpu.leaf_count(), 0);
    assert_eq!(gpu.node_bytes(), 0);
    assert_eq!(gpu.leaf_bytes(), 0);
    let mut destination = [0u8; 4];
    gpu.write_nodes(&mut destination)
        .expect("empty writes are fine");
}

#[test]
fn the_default_packing_is_the_zero_record() {
    let node = GpuLightTreeNode::default();
    assert_eq!(node.bounds_min, [0.0; 4]);
    assert_eq!(node.count, 0);
    let leaf = GpuLightTreeLeaf::default();
    assert_eq!(leaf.light, 0);
    assert_eq!(leaf.radius_and_power, [0.0; 2]);
}
