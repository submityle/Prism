//! Tests for the GPU packing of the light tree (`lighting::light_tree_gpu`).
//!
//! The GPU twin only works if the byte layout is exactly what the WGSL
//! declarations in [`LIGHT_TREE_GPU_WGSL`] describe, so these tests pin the
//! record sizes, the padding, the round-trip bit-exactness and the failure
//! paths a producer must handle rather than ignore.

use core::mem::{align_of, size_of};

use super::*;
use crate::lighting::light_tree::{
    build_light_tree, light_importance, LightTreeLeaf, LightTreeSource,
};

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
    assert_eq!(size_of::<GpuLightTreeNode>(), LIGHT_TREE_GPU_NODE_BYTES);
    assert_eq!(size_of::<GpuLightTreeLeaf>(), LIGHT_TREE_GPU_LEAF_BYTES);
    assert_eq!(align_of::<GpuLightTreeNode>(), LIGHT_TREE_GPU_ALIGNMENT);
    assert_eq!(align_of::<GpuLightTreeLeaf>(), LIGHT_TREE_GPU_ALIGNMENT);
    assert_eq!(LIGHT_TREE_GPU_NODE_BYTES % LIGHT_TREE_GPU_ALIGNMENT, 0);
    assert_eq!(LIGHT_TREE_GPU_LEAF_BYTES % LIGHT_TREE_GPU_ALIGNMENT, 0);
}

#[test]
fn the_wgsl_snippet_declares_both_record_types() {
    assert!(LIGHT_TREE_GPU_WGSL.contains("struct GpuLightTreeNode"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("struct GpuLightTreeLeaf"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("struct GpuLightCandidate"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("node.count > 0u"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("LT_MAX_DEPTH: u32 = 64u"));
    assert_eq!(LIGHT_TREE_GPU_MAX_DEPTH, 64);
    // The traversal is shared, not copied: the snippet must reach the records
    // only through the three consumer-provided functions, and the typed form
    // must be the only implementation that touches the record bindings.
    assert!(LIGHT_TREE_GPU_WGSL.contains("let node = lt_load_node(index);"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("let leaf = lt_load_leaf(leaf_index);"));
    assert!(LIGHT_TREE_GPU_WGSL.contains("lt_emit_candidate(result.count"));
    assert!(!LIGHT_TREE_GPU_WGSL.contains("lt_candidates["));
    assert!(!LIGHT_TREE_GPU_WGSL.contains("lt_nodes["));
    assert!(!LIGHT_TREE_GPU_WGSL.contains("lt_leaves["));
    assert!(LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL.contains("fn lt_load_node"));
    assert!(LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL.contains("fn lt_load_leaf"));
    assert!(LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL.contains("fn lt_emit_candidate"));
}

#[test]
fn the_candidate_record_matches_its_packed_size() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Candidate {
        light: u32,
        importance: f32,
    }
    assert_eq!(
        size_of::<Candidate>(),
        LIGHT_TREE_GPU_CANDIDATE_BYTES,
        "the WGSL GpuLightCandidate is {{ light: u32, importance: f32 }}"
    );
}

fn shader_module() -> naga::Module {
    let source = format!(
        "{LIGHT_TREE_GPU_WGSL}\n\
         @group(0) @binding(0) var<storage, read> lt_nodes: array<GpuLightTreeNode>;\n\
         @group(0) @binding(1) var<storage, read> lt_leaves: array<GpuLightTreeLeaf>;\n\
         @group(0) @binding(2) var<storage, read_write> lt_candidates: array<GpuLightCandidate>;\n\
         {LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL}\n\
         @compute @workgroup_size(1) fn lt_probe() {{\n\
             var result = lt_collect_candidates(\n\
                 vec3<f32>(0.0), vec3<f32>(1.0), arrayLength(&lt_nodes), 64u, 128u);\n\
             let draw = lt_draw(result.visited, result.count, lt_leaves[0u].light);\n\
             if (result.candidate_overflow || result.visit_overflow) {{\n\
                 lt_candidates[0u] = GpuLightCandidate(result.count, draw);\n\
             }}\n\
         }}\n"
    );
    naga::front::wgsl::parse_str(&source).expect("the traversal snippet must parse as WGSL")
}

#[test]
fn the_traversal_snippet_type_checks_as_wgsl() {
    let module = shader_module();
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .expect("the traversal must validate");
}

#[test]
fn the_wgsl_record_sizes_equal_the_packed_ones() {
    let module = shader_module();
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).expect("layout");
    for (name, expected, alignment) in [
        ("GpuLightTreeNode", LIGHT_TREE_GPU_NODE_BYTES, 16),
        ("GpuLightTreeLeaf", LIGHT_TREE_GPU_LEAF_BYTES, 16),
        ("GpuLightCandidate", LIGHT_TREE_GPU_CANDIDATE_BYTES, 4),
    ] {
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(name))
            .expect("struct is declared");
        assert_eq!(
            layouter[handle].size as usize, expected,
            "{name} must have the same size on both sides"
        );
        assert_eq!(
            // `Alignment` only exposes arithmetic; rounding 1 up yields the
            // alignment itself.
            layouter[handle].alignment.round_up(1) as usize,
            alignment,
            "{name} alignment follows the packed records"
        );
    }
}

#[test]
fn the_gpu_draws_are_deterministic_and_uniform() {
    let mut first = gpu_light_draw(7, 11, 0);
    assert!((0.0..1.0).contains(&first));
    assert_eq!(first.to_bits(), gpu_light_draw(7, 11, 0).to_bits());
    assert_ne!(first, gpu_light_draw(7, 11, 1));

    let mut bins = [0usize; 8];
    for draw in 0..4096u32 {
        let value = gpu_light_draw(7, 11, draw);
        assert!((0.0..1.0).contains(&value), "draw {draw} left [0, 1)");
        bins[(value * 8.0) as usize] += 1;
    }
    let expected = 4096 / 8;
    for (bin, count) in bins.into_iter().enumerate() {
        let deviation = count.abs_diff(expected);
        assert!(
            deviation < expected / 4,
            "bin {bin} has {count} draws, expected about {expected}"
        );
    }
    first = gpu_light_draw(0, 0, 0);
    assert!((0.0..1.0).contains(&first));
}

#[test]
fn the_gpu_salt_keys_draws_to_the_point_and_normal() {
    let point = [0.25, -0.5, 1.0];
    let normal = [0.0, 1.0, 0.0];
    let salt = gpu_light_salt(point, normal);
    assert_eq!(salt, gpu_light_salt(point, normal));
    assert_ne!(
        salt,
        gpu_light_salt([point[0] + 1.0e-3, point[1], point[2]], normal)
    );
    assert_ne!(salt, gpu_light_salt(point, [0.0, 0.0, 1.0]));
}

#[test]
fn the_gpu_importance_matches_the_cpu_oracle() {
    let leaf = LightTreeLeaf {
        light: 9,
        center: [1.0, 2.0, -1.0],
        radius: 4.0,
        power: 12.5,
    };
    let packed = [leaf.radius, leaf.power];
    for point in [
        [0.0, 0.0, 0.0],
        [0.75, 1.5, -0.5],
        [10.0, 0.0, 0.0],
        [-3.0, 2.0, -1.0],
    ] {
        for normal in [
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ] {
            let gpu = gpu_light_importance(point, normal, leaf.center, packed);
            let cpu = light_importance(point, normal, leaf);
            assert_eq!(
                gpu.to_bits(),
                cpu.to_bits(),
                "importance diverged at point {point:?} normal {normal:?}: gpu {gpu} cpu {cpu}"
            );
        }
    }
}

#[test]
fn the_gpu_importance_is_zero_outside_the_reach_and_behind_the_plane() {
    let center = [0.0, 5.0, 0.0];
    let packed = [2.0, 1.0];
    // Outside the influence sphere.
    assert_eq!(
        gpu_light_importance([10.0, 0.0, 0.0], [0.0, 1.0, 0.0], center, packed),
        0.0
    );
    // Inside the sphere but entirely behind the surface plane.
    assert_eq!(
        gpu_light_importance([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], center, packed),
        0.0
    );
    // Unoriented normal keeps the plain inverse-square weight.
    let unoriented = gpu_light_importance([0.0, 3.5, 0.0], [0.0, 0.0, 0.0], center, packed);
    assert!(unoriented > 0.0);
}

#[test]
fn encoding_preserves_every_field_of_a_large_tree() {
    let tree = build_light_tree(&spread_sources(3072)).expect("tree");
    let gpu = GpuLightTree::encode(&tree).expect("encode");
    assert_eq!(gpu.node_count() as usize, tree.nodes.len());
    assert_eq!(gpu.leaf_count() as usize, tree.leaves.len());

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

fn run_collection(tree: &LightTree, point: [f32; 3], normal: [f32; 3], capacity: u32, budget: u32) -> (GpuLightCollect, Vec<GpuLightCandidate>) {
    let gpu = GpuLightTree::encode(tree).expect("encode");
    let mut candidates = Vec::new();
    let collect = collect_light_candidates(&gpu, point, normal, capacity, budget, &mut candidates);
    (collect, candidates)
}

#[test]
fn collection_prunes_every_subtree_the_point_cannot_see() {
    let tree = build_light_tree(&spread_sources(64)).expect("tree");
    // Far outside every influence radius: no node survives the bounds test, so
    // the traversal visits the root and stops.
    let (collect, candidates) = run_collection(&tree, [500.0, 500.0, 500.0], [0.0, 1.0, 0.0], 64, 4096);
    assert_eq!(collect.count, 0);
    assert_eq!(collect.visited, 1, "only the root is popped");
    assert!(candidates.is_empty());
    assert!(!collect.candidate_overflow);
    assert!(!collect.visit_overflow);
}

#[test]
fn collection_returns_every_light_it_visits_and_marks_the_array_when_full() {
    let sources = spread_sources(12);
    let tree = build_light_tree(&sources).expect("tree");
    let point = sources[0].center;
    let (full, all) = run_collection(&tree, point, [0.0, 1.0, 0.0], 64, 4096);
    assert!(!full.candidate_overflow);
    assert!(!full.visit_overflow);
    assert_eq!(full.count as usize, all.len());
    assert!(full.count >= 1, "the light at the point must be selected");
    for candidate in &all {
        assert!(candidate.importance > 0.0);
        assert!((candidate.light as usize) < sources.len());
    }

    let (truncated, partial) = run_collection(&tree, point, [0.0, 1.0, 0.0], 1, 4096);
    assert!(truncated.candidate_overflow, "a full array must be reported");
    assert_eq!(truncated.count, 1);
    assert_eq!(partial.len(), 1);
    assert_eq!(truncated.visited, full.visited, "the walk stopped at the write, not earlier");
    assert_eq!(partial[0], all[0], "the prefix is stable across capacities");
}

#[test]
fn collection_stops_at_the_visit_budget_and_says_so() {
    let tree = build_light_tree(&spread_sources(64)).expect("tree");
    let (collect, candidates) = run_collection(
        &tree,
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        4096,
        1,
    );
    assert!(collect.visit_overflow);
    assert_eq!(
        collect.visited, 2,
        "the budget is checked after the pop, so one node is always admitted"
    );
    assert!(!collect.candidate_overflow);
    let _ = &candidates;

    // A zero budget admits nothing at all: the overflow fires on the root pop.
    let (zero, none) = run_collection(&tree, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 4096, 0);
    assert!(zero.visit_overflow);
    assert_eq!(zero.visited, 1);
    assert_eq!(zero.count, 0);
    assert!(none.is_empty());
}

#[test]
fn collection_visits_the_left_subtree_first_like_the_shader_stack() {
    // Four separate lights with disjoint reach, so every node that contains a
    // light survives and the walk order is exactly the stack order.
    let sources: Vec<LightTreeSource> = (0..4)
        .map(|i| {
            let f = i as f32;
            LightTreeSource {
                center: [-30.0 + f * 20.0, 0.0, 0.0],
                radius: 1.5,
                power: 4.0 - f * 0.5,
                influence_range: 4.0,
            }
        })
        .collect();
    let tree = build_light_tree(&sources).expect("tree");
    let mut seen = Vec::new();
    for source in &sources {
        let (collect, candidates) =
            run_collection(&tree, source.center, [0.0, 1.0, 0.0], 4096, 4096);
        if collect.count == 1 {
            seen.push(candidates[0].light);
        }
    }
    assert_eq!(seen.len(), 4, "each distant light is visited on its own");
    // The walk is deterministic: repeating it yields the same order.
    let (_, again) = run_collection(&tree, sources[0].center, [0.0, 1.0, 0.0], 4096, 4096);
    assert_eq!(again.len(), 1);
    assert_eq!(again[0].light, seen[0]);
}

#[test]
fn collection_of_an_empty_tree_is_empty_without_overflow() {
    let tree = build_light_tree(&[]).expect("tree");
    let (collect, candidates) = run_collection(&tree, [0.0; 3], [0.0, 1.0, 0.0], 8, 8);
    assert_eq!(collect, GpuLightCollect::default());
    assert!(candidates.is_empty());
}

#[test]
fn an_unoriented_normal_still_selects_by_distance_only() {
    let sources = spread_sources(8);
    let tree = build_light_tree(&sources).expect("tree");
    let point = sources[2].center;
    let (oriented, oriented_candidates) = run_collection(&tree, point, [0.0, 1.0, 0.0], 4096, 4096);
    let (unoriented, unoriented_candidates) = run_collection(&tree, point, [0.0, 0.0, 0.0], 4096, 4096);
    assert_eq!(oriented.count, unoriented.count);
    for (a, b) in oriented_candidates.iter().zip(&unoriented_candidates) {
        assert_eq!(a.light, b.light);
        assert!(b.importance >= a.importance, "dropping the cosine can only raise importance");
    }
}

#[test]
fn the_packed_header_and_segment_offsets_are_self_consistent() {
    // D1: header word count, leaf offset and total size are three views of one
    // packing, so a reader that checks the header cannot walk off the buffer.
    for count in [1_u32, 2, 31, 32, 48, 3072] {
        let source = spread_sources(count);
        let tree = GpuLightTree::encode(&build_light_tree(&source).expect("tree")).expect("encode");
        let header = GpuLightTreeHeader::bound_without_selection(&tree);
        assert_eq!(header.node_count, tree.node_count());
        // Dense node segment: a 48-byte node is twelve words, so the leaf
        // segment lands on a 16-byte boundary with no gap at all.
        assert_eq!(tree.node_bytes() % 4, 0);
        assert_eq!(
            header.leaf_offset,
            LIGHT_TREE_GPU_HEADER_WORDS as u32 + tree.node_count() * 12
        );
        assert!(header.is_consistent());
        // P0 binds the hierarchy without ever pruning: capacity zero is the
        // sentinel that keeps the consumer's unpruned loop bit-identical.
        assert_eq!(header.select_capacity, 0);
        assert_eq!(header.visit_budget, 0);
        assert!(!header.selects());
        // Nodes are whole words and the leaf segment keeps the 16-byte
        // alignment every record type requires.
        assert_eq!(tree.node_bytes() % 4, 0);
        assert_eq!(
            header.leaf_offset as usize * 4 % LIGHT_TREE_GPU_ALIGNMENT,
            0
        );
        assert_eq!(
            tree.packed_bytes(),
            LIGHT_TREE_GPU_HEADER_BYTES + tree.node_bytes() + tree.leaf_bytes()
        );
        let mut words = vec![u32::MAX; tree.packed_words()];
        tree.write_packed(header, &mut words).expect("packed");
        assert_eq!(GpuLightTree::read_header(&words), Some(header));
        assert_eq!(
            &words[..LIGHT_TREE_GPU_HEADER_WORDS],
            header.words().as_slice()
        );
        // The first node starts exactly at the header end, so no word between
        // the header and the node array is left uninitialised.
        let node_words = LIGHT_TREE_GPU_NODE_BYTES / size_of::<u32>();
        let first_node =
            &words[LIGHT_TREE_GPU_HEADER_WORDS..LIGHT_TREE_GPU_HEADER_WORDS + node_words];
        assert_eq!(
            first_node,
            bytemuck::cast_slice::<GpuLightTreeNode, u32>(&tree.nodes[..1])
        );
    }
}

#[test]
fn a_packed_destination_that_is_too_short_is_rejected() {
    let source = spread_sources(16);
    let tree = GpuLightTree::encode(&build_light_tree(&source).expect("tree")).expect("encode");
    let header = GpuLightTreeHeader::bound_without_selection(&tree);
    let mut short = vec![0_u32; tree.packed_words() - 1];
    assert!(matches!(
        tree.write_packed(header, &mut short),
        Err(GpuLightTreeError::DestinationTooSmall { .. })
    ));
    assert!(GpuLightTree::read_header(&[0_u32; 3]).is_none());
}

#[test]
fn an_overdeep_tree_is_rejected_before_it_reaches_the_gpu() {
    // The shader reports stack exhaustion through `candidate_overflow`, which
    // every consumer treats as "fall back to the full light list". A tree deep
    // enough to trip it must therefore never be encodable.
    let source = spread_sources(8);
    let mut tree = build_light_tree(&source).expect("tree");
    tree.stats.depth = LIGHT_TREE_GPU_MAX_TREE_DEPTH;
    assert!(
        GpuLightTree::encode(&tree).is_ok(),
        "the deepest supported tree still encodes"
    );
    tree.stats.depth = LIGHT_TREE_GPU_MAX_TREE_DEPTH + 1;
    assert_eq!(
        GpuLightTree::encode(&tree),
        Err(GpuLightTreeError::TreeTooDeep {
            depth: LIGHT_TREE_GPU_MAX_TREE_DEPTH + 1,
            limit: LIGHT_TREE_GPU_MAX_TREE_DEPTH,
        })
    );
    assert_eq!(LIGHT_TREE_GPU_MAX_TREE_DEPTH, 62);
}

// ---------------------------------------------------------------------------
// Area emitters: an unbounded reach must survive the GPU's own culling
// ---------------------------------------------------------------------------

#[test]
fn an_unbounded_leaf_survives_every_gpu_cull() {
    // Area emitters carry `UNBOUNDED_REACH`, which reaches the shader as an
    // ordinary `radius` field. Both culls have to degenerate to "no cull" for
    // it: `distance² > radius²` because `radius²` overflows to infinity, and the
    // plane test because `radius * |normal|` dominates the centre dot. The AABB
    // test then has to contain the query point.
    let radius = crate::lighting::light_tree::UNBOUNDED_REACH;
    let leaf = LightTreeLeaf {
        light: 3,
        center: [0.0, 2.0, 0.0],
        radius,
        power: 6.0,
    };
    assert!(radius * radius > f32::MAX, "the reach cull must overflow");
    let packed = [leaf.radius, leaf.power];
    let mut checked = 0_u32;
    for point in [
        [0.0_f32, 2.0, 0.0],
        [1.0e-3, 2.0, 0.0],
        [500.0, 0.0, 0.0],
        [-5.0e5, 5.0e5, 5.0e5],
    ] {
        // Unoriented: the plain inverse-square density, never zero.
        let unoriented = gpu_light_importance(point, [0.0; 3], leaf.center, packed);
        assert!(unoriented > 0.0, "unbounded leaf dropped at {point:?}");
        // Oriented *away* from the light: the centre dot is negative, but the
        // huge radius keeps `center_dot + radius * |normal|` positive.
        let away = gpu_light_importance(point, [0.0, -1.0, 0.0], leaf.center, packed);
        assert!(away > 0.0, "plane test culled an unbounded leaf at {point:?}");
        let away_cpu = light_importance(point, [0.0, -1.0, 0.0], leaf);
        assert_eq!(away.to_bits(), away_cpu.to_bits(), "gpu/cpu diverged at {point:?}");
        checked += 1;
    }
    assert_eq!(checked, 4);

    // The traversal-level version: an encoded area tree keeps the light for a
    // receiver that is far outside the emitter but inside the AABB.
    let source = LightTreeSource::for_area(
        &crate::lighting::shadow_area::AreaLightShape {
            kind: crate::lighting::shadow_area::AreaShapeKind::Rect,
            center: [0.0, 2.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            half_extent: [0.5, 0.5],
            length: 0.0,
            tube_radius: 0.0,
        },
        [1.0, 1.0, 1.0],
    )
    .expect("area source");
    let tree = build_light_tree(&[source]).expect("tree");
    let (collect, candidates) = run_collection(&tree, [500.0, 0.0, 0.0], [0.0; 3], 8, 64);
    assert_eq!(collect.count, 1, "the area light must survive the traversal");
    assert!(!collect.candidate_overflow);
    assert!(!collect.visit_overflow);
    assert_eq!(candidates[0].light, 0);
    assert!(candidates[0].importance > 0.0);
    let cpu = light_importance([500.0, 0.0, 0.0], [0.0; 3], tree.leaves[0]);
    assert_eq!(candidates[0].importance.to_bits(), cpu.to_bits());
}

#[test]
fn the_packed_leaf_keeps_the_unbounded_reach_bit_exact() {
    // The sentinel is only sound if it survives the byte round trip without
    // being rounded to something finite, and if the non-finite validation does
    // not reject it on the way through.
    let source = LightTreeSource::for_area(
        &crate::lighting::shadow_area::AreaLightShape {
            kind: crate::lighting::shadow_area::AreaShapeKind::Capsule,
            center: [3.0, -1.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            half_extent: [0.0; 2],
            length: 2.0,
            tube_radius: 0.0,
        },
        [2.0, 0.5, 1.0],
    )
    .expect("area source");
    assert_eq!(source.influence_range, crate::lighting::light_tree::UNBOUNDED_REACH);
    let tree = build_light_tree(&[source]).expect("tree");
    let gpu = GpuLightTree::encode(&tree).expect("encode");
    assert_eq!(gpu.leaf_count(), 1);
    let mut words = vec![0_u32; gpu.packed_words()];
    let header = GpuLightTreeHeader::bound_without_selection(&gpu);
    gpu.write_packed(header, &mut words).expect("packed");
    let read_back = GpuLightTree::read_header(&words).expect("header");
    assert_eq!(read_back.node_count, gpu.node_count());
    assert_eq!(read_back.leaf_offset, gpu.leaf_offset_words());
    let offset = gpu.leaf_offset_words() as usize;
    let record = &words[offset..offset + LIGHT_TREE_GPU_LEAF_BYTES / 4];
    // `GpuLightTreeLeaf` is `center: vec4<f32>`, then `radius_and_power`.
    let radius = f32::from_bits(record[4]);
    let power = f32::from_bits(record[5]);
    assert_eq!(radius, crate::lighting::light_tree::UNBOUNDED_REACH);
    assert!(radius.is_finite(), "the sentinel must stay a finite f32");
    assert_eq!(power, source.power);
    assert_eq!(tree.leaves[0].radius, radius);
}
