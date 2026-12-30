// Light-tree candidate collection on a physical GPU: the shader's
// `lt_collect_candidates` and the Rust mirror `collect_light_candidates` run the
// same tree and the same query set, and must agree on the whole traversal —
// candidate order, light indices, both overflow flags — bit for bit.
//
// Evidence level D2. The packing and the CPU mirror live in
// `prism_render_architecture::lighting::light_tree_gpu`; the WGSL traversal is
// shared verbatim, so this file only contributes the three storage bindings the
// snippet deliberately leaves open, one entry point, and the hardware harness.
//
// The traversal is held to exact equality; the selection *weight* is not, and
// the split is the finding of this test rather than a convenience.
//
//   * `count`, `visited`, both overflow flags and every candidate's `light`
//     must match exactly. That is the traversal — pop order, pruning, capacity
//     and budget accounting — and it does match, bit for bit, on every query.
//   * `importance` is held to 1e-5 relative. It is *not* an ordering or
//     short-circuit difference: an instrumented kernel fed one leaf record
//     printed identical `distance_sq` (`0x3f81d5e6`), identical `falloff`,
//     identical `power` (`0x40e00000`) and identical `center_dot`, yet
//     `power / falloff` came back one ULP low, and `sqrt` one ULP low too
//     (`0x3f77d171` against `0x3f77d172`). One operand-identical IEEE division
//     cannot do that. Two causes, both outside the mirror's reach:
//     the shader groups the facing term as `dot(normal, delta / distance)`
//     while the mirror divides the summed `center_dot`, and the backend
//     compiles `sqrt` and `/` approximately.
//
// The metal backend's math mode is the second one: `wgpu-hal` 30.0.1 builds
// every pipeline with a bare `MTLCompileOptions::new()`
// (`wgpu-hal-30.0.1/src/metal/device.rs:272`), and Apple's default is fast
// math. Reaching true bit equality would need that flag turned off in the
// backend, or `fma`-based (Markstein) division and root written identically
// into shader and mirror. Neither belongs in a test, so the test pins what the
// contract can promise: the traversal exactly, the weight to the precision the
// hardware is willing to round.

use std::borrow::Cow;

use prism_render_architecture::lighting::light_tree::{build_light_tree, LightTreeSource};
use prism_render_architecture::lighting::light_tree_gpu::{
    collect_light_candidates, GpuLightCandidate, GpuLightCollect, GpuLightTree,
    LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL, LIGHT_TREE_GPU_WGSL,
};
use prism_render_driver as rhi;
use prism_render_driver::{
    BindGroupDescriptor, BindGroupEntry, BindGroupId, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, BufferDescriptor,
    BufferUsages, ComputePipelineDescriptor, Extent3d, PipelineLayoutDescriptor, RenderDevice,
    RenderQueue, ShaderModuleDescriptor, ShaderSource, ShaderStages,
};
use prism_render_driver_wgpu::{require_hardware_gpu, WgpuInstance};
use prism_render_runtime::RenderRuntime;

/// One query point and its shading normal. 64 of them exercise the traversal.
const QUERY_COUNT: usize = 64;

/// Bytes reserved per query for its candidate list: `capacity = 64` records.
const CANDIDATE_SLOT_BYTES: u64 = 64 * 8;

/// Uniform-offset alignment the RHI's `min_uniform_buffer_offset_alignment`
/// guarantees, so one params struct per query can live in a single buffer.
const PARAM_STRIDE: u64 = 256;

/// `point.xyz` and `normal.xyz` per query, each padded to a `vec4<f32>`.
const QUERY_STRIDE: u64 = 32;

/// Extra WGSL on top of [`LIGHT_TREE_GPU_WGSL`]: the bindings the snippet reads,
/// the query/params records, and an entry point that runs one query per
/// dispatch.
///
/// One query per dispatch is deliberate. `lt_collect_candidates` writes
/// `lt_candidates[result.count]` from index zero, so two queries sharing a
/// bound range would overwrite each other. Binding each query's own 512-byte
/// window of the candidate buffer keeps the shared snippet untouched.
const PARITY_WGSL: &str = r#"
struct LtQuery {
    point: vec4<f32>,
    normal: vec4<f32>,
};

struct LtParams {
    query_index: u32,
    slot: u32,
    capacity: u32,
    visit_budget: u32,
};

@group(0) @binding(0) var<storage, read> lt_nodes: array<GpuLightTreeNode>;
@group(0) @binding(1) var<storage, read> lt_leaves: array<GpuLightTreeLeaf>;
@group(0) @binding(2) var<storage, read_write> lt_candidates: array<GpuLightCandidate>;
@group(0) @binding(3) var<storage, read> lt_queries: array<LtQuery>;
@group(0) @binding(4) var<uniform> lt_params: LtParams;
@group(0) @binding(5) var<storage, read_write> lt_flags: array<vec4<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    // One dispatch runs one query; the rest of the workgroup is idle.
    if (global_id.x != 0u) {
        return;
    }
    let query = lt_queries[lt_params.query_index];
    let collected = lt_collect_candidates(
        query.point.xyz,
        query.normal.xyz,
        arrayLength(&lt_nodes),
        lt_params.capacity,
        lt_params.visit_budget,
    );
    lt_flags[lt_params.slot] = vec4<u32>(
        collected.count,
        collected.visited,
        select(0u, 1u, collected.candidate_overflow),
        select(0u, 1u, collected.visit_overflow),
    );
}
"#;

fn shader_source() -> String {
    let mut source = String::with_capacity(
        LIGHT_TREE_GPU_WGSL.len() + PARITY_WGSL.len() + LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL.len(),
    );
    source.push_str(LIGHT_TREE_GPU_WGSL);
    source.push_str(PARITY_WGSL);
    // The typed-binding instantiation of the shared traversal: this is the
    // same text the Native evaluator compiles, with only the three accessor
    // functions differing.
    source.push_str(LIGHT_TREE_GPU_TYPED_ACCESSORS_WGSL);
    source
}

/// The largest relative drift a selection weight may show.
///
/// Two effects contribute and neither is a logic difference. The shader forms
/// the facing term as `dot(normal, delta / distance)` while the mirror divides
/// the already-summed `center_dot`, so the terms are grouped differently; when
/// the three products cancel, that grouping decides the low bits. On top of it
/// Metal's fast-math mode rounds `sqrt` and both divisions approximately. The
/// worst case measured over 1213 candidates is 1.25e-6, so the budget is set at
/// 1e-5 — eight times the observation and still far below anything a real defect
/// (a swapped `max` constant, a missing `1 / distance`, a different term order)
/// would produce.
const WEIGHT_RELATIVE_BUDGET: f32 = 1.0e-5;

/// Deterministic light set: centers sweep a box, radius/power/reach cycle so
/// the tree splits, prunes, and produces a spread of importances.
fn spread_sources(count: u32) -> Vec<LightTreeSource> {
    (0..count)
        .map(|index| {
            let f = index as f32;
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

/// 64 queries covering the cases the traversal branches on: a zero normal, a
/// normal pointing away from every light, a grazing normal, an unnormalized
/// normal, a point exactly at a light center (the `distance == 0` path) and a
/// point far outside every influence radius.
fn queries(sources: &[LightTreeSource]) -> Vec<([f32; 3], [f32; 3])> {
    let mut queries = Vec::with_capacity(QUERY_COUNT);
    for index in 0..QUERY_COUNT {
        let f = index as f32;
        let point = [
            (f * 0.71) % 9.0 - 4.5,
            (f * 0.43) % 7.0 - 3.5,
            (f * 0.53) % 11.0 - 5.5,
        ];
        let normal = match index % 8 {
            0 => [0.0, 0.0, 0.0],
            1 => [0.0, 1.0, 0.0],
            2 => [0.0, -1.0, 0.0],
            3 => [1.0, 0.0, 0.0],
            4 => [0.3, 0.9, -0.2],
            5 => [0.0, 0.0, -1.0],
            6 => [-0.5, 0.5, 0.5],
            // Oriented but almost degenerate: exercises `lt_has_orientation`
            // without falling into the zero-normal branch.
            _ => [1.0e-7, 0.0, 0.0],
        };
        queries.push((point, normal));
    }
    queries[62] = (sources[0].center, [0.0, 1.0, 0.0]);
    queries[63] = ([1000.0, 1000.0, 1000.0], [0.0, 1.0, 0.0]);
    queries
}

fn read_buffer(runtime: &RenderRuntime<WgpuInstance>, buffer: rhi::BufferId, size: u64) -> Vec<u8> {
    let mut ticket = runtime
        .queue()
        .request_buffer_readback(
            &[rhi::BufferReadbackRange {
                buffer,
                offset: 0,
                size,
            }],
            size,
        )
        .expect("the parity lane is readable");
    assert!(runtime.wait_idle(), "the readback completes on the GPU");
    let mut ranges = ticket
        .try_complete()
        .expect("readback ticket")
        .expect("readback result");
    assert_eq!(ranges.len(), 1, "one range in, one range out");
    ranges.pop().expect("one range")
}

fn storage_entry(binding: u32, min_binding_size: u64, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: Some(min_binding_size),
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, min_binding_size: u64) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(min_binding_size),
        },
        count: None,
    }
}

fn buffer_binding(binding: u32, buffer: rhi::BufferId, offset: u64, size: u64) -> BindGroupEntry {
    BindGroupEntry {
        binding,
        resource: BindingResource::Buffer {
            buffer,
            offset,
            size: Some(size),
        },
    }
}

fn create_buffer(
    device: &<WgpuInstance as rhi::Instance>::Device,
    label: &str,
    size: u64,
    usage: BufferUsages,
) -> rhi::BufferId {
    device.create_buffer(&BufferDescriptor {
        label: Some(label.into()),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Uploads one params record per query: `[query_index, slot, capacity, budget]`.
fn upload_params(
    runtime: &RenderRuntime<WgpuInstance>,
    params: rhi::BufferId,
    capacity: u32,
    visit_budget: u32,
) {
    let mut bytes = vec![0_u8; (QUERY_COUNT as u64 * PARAM_STRIDE) as usize];
    for query_index in 0..QUERY_COUNT {
        let slot = query_index as u32;
        let record = [query_index as u32, slot, capacity, visit_budget];
        let start = (query_index as u64 * PARAM_STRIDE) as usize;
        for (word, value) in record.into_iter().enumerate() {
            bytes[start + word * 4..start + word * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    runtime.queue().write_buffer(params, 0, &bytes);
}

fn upload_queries(
    runtime: &RenderRuntime<WgpuInstance>,
    queries: rhi::BufferId,
    set: &[([f32; 3], [f32; 3])],
) {
    let mut bytes = vec![0_u8; (QUERY_COUNT as u64 * QUERY_STRIDE) as usize];
    for (index, (point, normal)) in set.iter().enumerate() {
        let start = (index as u64 * QUERY_STRIDE) as usize;
        for (axis, value) in point.iter().enumerate() {
            let at = start + axis * 4;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (axis, value) in normal.iter().enumerate() {
            let at = start + 16 + axis * 4;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    runtime.queue().write_buffer(queries, 0, &bytes);
}

/// Uploads the packed tree and returns its two storage buffers plus the sizes a
/// bind-group layout must declare for them.
fn upload_tree(
    runtime: &RenderRuntime<WgpuInstance>,
    tree: &GpuLightTree,
) -> (rhi::BufferId, u64, rhi::BufferId, u64) {
    let device = runtime.device();
    let node_bytes = tree.node_bytes() as u64;
    let leaf_bytes = tree.leaf_bytes() as u64;
    let nodes = create_buffer(
        device,
        "light-tree-parity-nodes",
        node_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    let leaves = create_buffer(
        device,
        "light-tree-parity-leaves",
        leaf_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    let mut node_data = vec![0_u8; node_bytes as usize];
    tree.write_nodes(&mut node_data).expect("node bytes");
    let mut leaf_data = vec![0_u8; leaf_bytes as usize];
    tree.write_leaves(&mut leaf_data).expect("leaf bytes");
    runtime.queue().write_buffer(nodes, 0, &node_data);
    runtime.queue().write_buffer(leaves, 0, &leaf_data);
    (nodes, node_bytes, leaves, leaf_bytes)
}

/// Runs one configuration on the GPU and asserts every query agrees with the
/// mirror, then hands back the mirror's own results so a caller can assert the
/// configuration actually exercised the overflow it claims to.
fn assert_gpu_matches_mirror(
    runtime: &RenderRuntime<WgpuInstance>,
    tree: &GpuLightTree,
    sources: &[LightTreeSource],
    label: &str,
    capacity: u32,
    visit_budget: u32,
) -> Vec<GpuLightCollect> {
    let device = runtime.device();
    let shader = device.create_shader_module(&ShaderModuleDescriptor {
        label: Some("light-tree-parity-shader".into()),
        source: ShaderSource::Wgsl(Cow::Owned(shader_source())),
    });
    let (nodes, node_bytes, leaves, leaf_bytes) = upload_tree(runtime, tree);
    let candidates = create_buffer(
        device,
        "light-tree-parity-candidates",
        QUERY_COUNT as u64 * CANDIDATE_SLOT_BYTES,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    let query_set = queries(sources);
    let query_buffer = create_buffer(
        device,
        "light-tree-parity-queries",
        QUERY_COUNT as u64 * QUERY_STRIDE,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    upload_queries(runtime, query_buffer, &query_set);
    let params = create_buffer(
        device,
        "light-tree-parity-params",
        QUERY_COUNT as u64 * PARAM_STRIDE,
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    );
    upload_params(runtime, params, capacity, visit_budget);
    const FLAG_BYTES: u64 = 16;
    let flags = create_buffer(
        device,
        "light-tree-parity-flags",
        QUERY_COUNT as u64 * FLAG_BYTES,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );

    let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("light-tree-parity-layout".into()),
        entries: vec![
            storage_entry(0, node_bytes, true),
            storage_entry(1, leaf_bytes, true),
            storage_entry(2, CANDIDATE_SLOT_BYTES, false),
            storage_entry(3, QUERY_COUNT as u64 * QUERY_STRIDE, true),
            uniform_entry(4, 16),
            storage_entry(5, QUERY_COUNT as u64 * FLAG_BYTES, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("light-tree-parity-pipeline-layout".into()),
        bind_group_layouts: vec![layout],
        push_constant_ranges: Vec::new(),
    });
    let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("light-tree-parity-compute".into()),
        layout: Some(pipeline_layout),
        module: shader,
        entry_point: "main".into(),
    });

    let bind_group = |query_index: usize| -> BindGroupId {
        let slot = query_index as u64;
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("light-tree-parity-bind-group".into()),
            layout: Some(layout),
            entries: vec![
                buffer_binding(0, nodes, 0, node_bytes),
                buffer_binding(1, leaves, 0, leaf_bytes),
                buffer_binding(
                    2,
                    candidates,
                    slot * CANDIDATE_SLOT_BYTES,
                    CANDIDATE_SLOT_BYTES,
                ),
                buffer_binding(3, query_buffer, 0, QUERY_COUNT as u64 * QUERY_STRIDE),
                buffer_binding(4, params, slot * PARAM_STRIDE, 16),
                buffer_binding(5, flags, 0, QUERY_COUNT as u64 * FLAG_BYTES),
            ],
        })
    };

    let mut commands = vec![rhi::ComputeCommand::SetPipeline(pipeline)];
    for query_index in 0..QUERY_COUNT {
        commands.push(rhi::ComputeCommand::SetBindGroup {
            index: 0,
            bind_group: bind_group(query_index),
            dynamic_offsets: Vec::new(),
        });
        commands.push(rhi::ComputeCommand::Dispatch { x: 1, y: 1, z: 1 });
    }
    let mut encoder = rhi::CommandEncoder::new();
    encoder.push_compute_pass(Some("prism-test-light-tree-parity".into()), commands);
    runtime.queue().submit(&[encoder.finish()]);
    assert!(
        runtime.wait_idle(),
        "{label}: the traversal completes on the GPU"
    );

    let flag_bytes = read_buffer(runtime, flags, QUERY_COUNT as u64 * FLAG_BYTES);
    let candidate_bytes = read_buffer(
        runtime,
        candidates,
        QUERY_COUNT as u64 * CANDIDATE_SLOT_BYTES,
    );

    let mut mirror_results = Vec::with_capacity(QUERY_COUNT);
    let mut candidate_total = 0_u64;
    let mut weights_exact = 0_u64;
    let mut weights_drifted = 0_u64;
    let mut weight_gap_max = 0.0_f32;
    for (query_index, (point, normal)) in query_set.iter().enumerate() {
        let mut expected_candidates: Vec<GpuLightCandidate> = Vec::new();
        let expected = collect_light_candidates(
            tree,
            *point,
            *normal,
            capacity,
            visit_budget,
            &mut expected_candidates,
        );
        mirror_results.push(expected);

        let flag_at = query_index * FLAG_BYTES as usize;
        let word = |index: usize| {
            u32::from_le_bytes(
                flag_bytes[flag_at + index * 4..flag_at + index * 4 + 4]
                    .try_into()
                    .expect("flag word"),
            )
        };
        let observed = GpuLightCollect {
            count: word(0),
            visited: word(1),
            candidate_overflow: word(2) != 0,
            visit_overflow: word(3) != 0,
        };
        assert_eq!(
            observed, expected,
            "{label}: query {query_index} at {point:?} with normal {normal:?} \
             diverged from the CPU mirror"
        );

        let slot_at = query_index * CANDIDATE_SLOT_BYTES as usize;
        for (index, want) in expected_candidates.iter().enumerate() {
            let at = slot_at + index * 8;
            let light = u32::from_le_bytes(
                candidate_bytes[at..at + 4]
                    .try_into()
                    .expect("candidate light"),
            );
            let importance = f32::from_le_bytes(
                candidate_bytes[at + 4..at + 8]
                    .try_into()
                    .expect("candidate importance"),
            );
            assert_eq!(
                light, want.light,
                "{label}: query {query_index} candidate {index} picked a different light"
            );
            let weight_gap =
                (importance - want.importance).abs() / want.importance.abs().max(f32::MIN_POSITIVE);
            assert!(
                weight_gap <= WEIGHT_RELATIVE_BUDGET,
                "{label}: query {query_index} candidate {index} (light {}) importance drifted \
                 {weight_gap:e}, past the {WEIGHT_RELATIVE_BUDGET:e} rounding budget: \
                 gpu {importance:e} ({:#010x}) vs mirror {:e} ({:#010x}) \
                 at {point:?} with normal {normal:?}",
                want.light,
                importance.to_bits(),
                want.importance,
                want.importance.to_bits(),
            );
            weight_gap_max = weight_gap_max.max(weight_gap);
            if importance.to_bits() == want.importance.to_bits() {
                weights_exact += 1;
            } else {
                weights_drifted += 1;
            }
            candidate_total += 1;
        }
    }
    eprintln!(
        "{label}: {QUERY_COUNT} queries, {candidate_total} candidates, capacity {capacity}, \
         budget {visit_budget} — traversal bit-identical, {weights_exact} weights exact, \
         {weights_drifted} drifted at most {weight_gap_max:e} relative"
    );

    for buffer in [nodes, leaves, candidates, query_buffer, params, flags] {
        device.destroy_buffer(buffer);
    }
    mirror_results
}

fn hardware_runtime(label: &str) -> Option<RenderRuntime<WgpuInstance>> {
    let extent = Extent3d::new_2d(8, 8);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "{label}: PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED {label}: no adapter");
            return None;
        }
        Err(error) => panic!("{label}: device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "{label}: this test requires a physical GPU"
        );
        eprintln!("SKIPPED {label}: non-hardware adapter");
        return None;
    }
    let _ = &mut runtime;
    Some(runtime)
}

#[test]
fn light_tree_gpu_parity_matches_the_cpu_mirror() {
    let Some(runtime) = hardware_runtime("light-tree parity") else {
        return;
    };
    let sources = spread_sources(48);
    let tree = GpuLightTree::encode(&build_light_tree(&sources).expect("the tree builds"))
        .expect("the tree packs");
    assert_eq!(
        tree.node_count(),
        3,
        "48 lights must split into two leaf blocks"
    );

    // The unconstrained run: 48 lights cannot fill 64 slots, and the whole tree
    // is well under the visit budget, so nothing may report overflow.
    let clean = assert_gpu_matches_mirror(&runtime, &tree, &sources, "small tree", 64, 4096);
    assert!(
        clean
            .iter()
            .all(|result| !result.candidate_overflow && !result.visit_overflow),
        "capacity 64 over 48 lights must not overflow: {clean:?}"
    );

    // Capacity 1: every query that finds at least two lights must flag a
    // truncated candidate list, and the flag must match the mirror.
    let capped = assert_gpu_matches_mirror(&runtime, &tree, &sources, "capacity 1", 1, 4096);
    assert!(
        capped.iter().any(|result| result.candidate_overflow),
        "capacity 1 must overflow for at least one query: {capped:?}"
    );

    // Budget 2: the second pop within a subtree must flag the early stop.
    let starved = assert_gpu_matches_mirror(&runtime, &tree, &sources, "budget 2", 64, 2);
    assert!(
        starved.iter().any(|result| result.visit_overflow),
        "budget 2 must stop at least one query early: {starved:?}"
    );
}

#[test]
fn light_tree_gpu_parity_holds_for_a_3072_light_tree() {
    let Some(runtime) = hardware_runtime("light-tree parity (3072 lights)") else {
        return;
    };
    let sources = spread_sources(3072);
    let tree = GpuLightTree::encode(&build_light_tree(&sources).expect("the tree builds"))
        .expect("the tree packs");
    eprintln!(
        "3072 lights: {} nodes ({} B), {} leaves ({} B), {} B total",
        tree.node_count(),
        tree.node_bytes(),
        tree.leaf_count(),
        tree.leaf_bytes(),
        tree.node_bytes() + tree.leaf_bytes(),
    );
    assert!(
        tree.leaf_count() > 1,
        "3072 lights must span several leaf blocks"
    );

    assert_gpu_matches_mirror(&runtime, &tree, &sources, "3072 lights", 64, 4096);
}
