//! Device-free shader gate, plus the physical-GPU readback for the merged frame
//! draw plan.
//!
//! `text/unit/frame_draw_plan.rs` proves the layout, the shared input, the empty
//! segments, the budgets and that the golden twin in `text/reference/` reproduces
//! the host plan. This file proves what a unit test cannot:
//!
//! * the merged shader compiles under naga with nine bindings, five entry points
//!   and — the property the whole design leans on — no floating point and no
//!   atomics in the kernels, so a byte comparison is meaningful at all,
//! * a real Metal dispatch writes, into one record buffer, a tile segment and a
//!   scatter segment that are byte for byte what the CPU reference computes from
//!   the same packed words,
//! * each class can run alone and leaves the other class's segment zeroed,
//! * a dispatching twice produces the same bytes, because both compactions are
//!   serial walks,
//! * an empty frame writes an empty plan rather than the previous frame's bytes.
//!
//! The device tests skip cleanly when the machine has no adapter and refuse a
//! software-only adapter. `PRISM_REQUIRE_GPU=1` turns the skip into a failure, so
//! a CI run cannot silently lose its device coverage.

#![cfg(feature = "planet_terrain_rhi")]

#[path = "../reference/frame_draw_plan.rs"]
mod reference;

use prism_world_gpu::{
    frame_draw_instance_rejects, frame_draw_plan_from_packed, frame_draw_plan_from_packed_classes,
    frame_draw_plan_routed, frame_draw_tile_rejects, FrameDrawClasses, FrameDrawFallbackReason,
    FrameDrawFrame, FrameDrawLayout, FrameDrawPlan, FrameDrawPlanBudget, FrameDrawPlanCounters,
    FrameDrawPlanOutcome, FrameView, FrustumPlane, GpuContext, GpuFrameDrawPlan, ScatterBounds,
    ScatterCullGroup, ScatterCullInstance, TerrainCullCandidate, FRAME_DRAW_PLAN_COUNT_BYTES,
    FRAME_DRAW_PLAN_GROUP_BYTES, FRAME_DRAW_PLAN_INDIRECT_BYTES, FRAME_DRAW_PLAN_SLOT_PLANES,
    FRAME_DRAW_PLAN_UNIFORM_BYTES,
};

/// Half extent of the test frustum, in world units.
const HALF_EXTENT: f32 = 100.0;

/// Telemetry frames run in the low `u32` half, so an echo is easy to spot.
const FRAME: u64 = 0x0000_0007_0000_0011;

// ---------------------------------------------------------------------------
// Device-free shader gate
// ---------------------------------------------------------------------------

/// The merged kernel is integer-only, has no atomics, and exposes the ABI the
/// stage binds.
#[test]
fn merged_kernel_matches_the_core_integer_abi() {
    use wgpu::naga::{AddressSpace, ScalarKind, StorageAccess, TypeInner};

    let source = prism_world_gpu::FRAME_DRAW_PLAN_WGSL;
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("frame draw plan: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("frame draw plan: {error}"));

    // Five entries: a clear, and one pair of passes per class.
    let mut entries: Vec<(String, [u32; 3])> = module
        .entry_points
        .iter()
        .map(|entry| (entry.name.clone(), entry.workgroup_size))
        .collect();
    entries.sort();
    let expected: Vec<(String, [u32; 3])> = vec![
        ("frame_draw_plan_clear_main".to_owned(), [1, 1, 1]),
        ("frame_draw_plan_scatter_compact_main".to_owned(), [1, 1, 1]),
        ("frame_draw_plan_scatter_main".to_owned(), [64, 1, 1]),
        ("frame_draw_plan_tiles_compact_main".to_owned(), [1, 1, 1]),
        ("frame_draw_plan_tiles_main".to_owned(), [64, 1, 1]),
    ];
    assert_eq!(entries, expected);

    // Nine bindings on one group: the uniform, four read-only inputs, four
    // read-write outputs. Exactly eight storage buffers is why the stage asks
    // the device for eight.
    let store = StorageAccess::LOAD | StorageAccess::STORE;
    let load = StorageAccess::LOAD;
    let mut bindings = std::collections::BTreeMap::new();
    let mut names = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
            names.insert(
                binding.binding,
                variable.name.as_deref().unwrap_or_default().to_owned(),
            );
        }
    }
    assert_eq!(bindings.len(), 9);

    // The slot order is the ABI: the stage binds them in staging order, so a
    // kernel that renumbers them would silently write one buffer into another.
    for (binding, name) in [
        (0_u32, "uniforms"),
        (1, "tile_candidates"),
        (2, "scatter_candidates"),
        (3, "groups"),
        (4, "occluders"),
        (5, "records"),
        (6, "plan_counts"),
        (7, "slots"),
        (8, "group_state"),
    ] {
        assert_eq!(
            names.get(&binding).map(String::as_str),
            Some(name),
            "binding {binding} must be {name}"
        );
    }
    assert_eq!(bindings[&0].space, AddressSpace::Uniform);
    assert_eq!(bindings[&1].space, AddressSpace::Storage { access: load });
    assert_eq!(bindings[&2].space, AddressSpace::Storage { access: load });
    assert_eq!(bindings[&3].space, AddressSpace::Storage { access: load });
    assert_eq!(bindings[&4].space, AddressSpace::Storage { access: load });
    for binding in 5..=8 {
        assert_eq!(
            bindings[&binding].space,
            AddressSpace::Storage { access: store }
        );
    }

    // The property that makes the byte comparison evidence: no float scalar and
    // no atomic anywhere, and no 64-bit scalar either.
    for (_, ty) in module.types.iter() {
        match ty.inner {
            TypeInner::Scalar(scalar)
            | TypeInner::Atomic(scalar)
            | TypeInner::Vector { scalar, .. }
            | TypeInner::Matrix { scalar, .. } => {
                assert_ne!(
                    scalar.kind,
                    ScalarKind::Float,
                    "the kernel must stay integer"
                );
                assert!(scalar.width <= 4, "the kernel must stay 32-bit");
            }
            _ => {}
        }
    }
    assert_eq!(
        module
            .types
            .iter()
            .filter(|(_, ty)| matches!(ty.inner, TypeInner::Atomic(_)))
            .count(),
        0,
        "the kernel must hold no atomics"
    );

    // The uniform block is the documented 160 bytes: ten `vec4<i32>` rows.
    struct_size_is_160();
}

/// The uniform block size the shader declares is the size the stage binds.
fn struct_size_is_160() {
    assert_eq!(FRAME_DRAW_PLAN_UNIFORM_BYTES, 160);
    assert_eq!(
        core::mem::size_of::<prism_world_gpu::FrameDrawUniform>(),
        160
    );
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Returns a hardware adapter, or `None` when the machine has none.
fn context() -> Option<GpuContext> {
    let acquired = GpuContext::try_headless_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 8,
        ..wgpu::Limits::downlevel_defaults()
    });
    match acquired {
        Ok(Some(context)) if context.evidence().is_hardware() => {
            eprintln!(
                "[prism_world_gpu::frame_draw_plan] {:?}",
                context.evidence()
            );
            Some(context)
        }
        Ok(Some(context)) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "a software adapter was selected and PRISM_REQUIRE_GPU=1 forbids skipping: {:?}",
                context.evidence()
            );
            eprintln!(
                "[prism_world_gpu::frame_draw_plan] skipping, software adapter {:?}",
                context.evidence()
            );
            None
        }
        Ok(None) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "no adapter was available and PRISM_REQUIRE_GPU=1 forbids skipping"
            );
            eprintln!("[prism_world_gpu::frame_draw_plan] skipping, no adapter");
            None
        }
        Err(error) => panic!("headless device request failed: {error}"),
    }
}

fn frustum() -> [FrustumPlane; 6] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([-1.0, 0.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 1.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, -1.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 0.0, 1.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 0.0, -1.0], HALF_EXTENT),
    ]
}

fn view() -> FrameView {
    FrameView::new(FRAME, [0.0; 3], frustum(), [8, 8]).with_policy(2, 4.0, true)
}

/// A nearer band over the top two pyramid rows and an untouched far band below
/// it, so the occlusion rule both fires and refuses.
fn occluders() -> Vec<u32> {
    const CELLS: u32 = 8;
    let far = prism_world_gpu::TERRAIN_CULL_DEPTH_FAR;
    let mut pyramid = vec![far; (CELLS * CELLS) as usize];
    for y in 0..2_u32 {
        for x in 0..CELLS {
            pyramid[(y * CELLS + x) as usize] = 10;
        }
    }
    pyramid
}

/// Sixty-four tiles sweeping from outside the left plane to comfortably inside
/// it, with all four rules firing.
fn tiles() -> Vec<TerrainCullCandidate> {
    const CELLS: u32 = 8;
    let mut candidates = Vec::new();
    for index in 0..64_u32 {
        let slot = f32::from(u16::try_from(index).unwrap_or(u16::MAX));
        let mut candidate = TerrainCullCandidate::unbounded(
            [
                -130.0 + slot * 4.0,
                (slot % 5.0) * 8.0 - 16.0,
                (slot % 3.0) * 10.0 - 5.0,
            ],
            3.0,
        );
        candidate.index_count = 6 * (index + 1);
        candidate.first_index = index * 4;
        candidate.base_vertex = i32::try_from(index % 7).unwrap_or(0) - 3;
        candidate.lod = u8::try_from(index % 4).unwrap_or(0);
        candidate.screen_error = slot * 0.2;
        candidate.max_distance = 140.0;
        if index % 3 == 0 {
            let rect = if index % 6 == 0 {
                prism_world_gpu::TerrainCullRect::new([0, 0], [CELLS - 1, 1], 200)
            } else {
                prism_world_gpu::TerrainCullRect::new([0, 0], [CELLS - 1, CELLS - 1], 200)
            };
            candidate = candidate.with_occluder_rect(rect);
        }
        candidates.push(candidate);
    }
    candidates
}

/// Forty-eight instances over six groups, with culls on both sides.
fn instances() -> Vec<ScatterCullInstance> {
    const CELLS: u32 = 8;
    let mut instances = Vec::new();
    for index in 0..48_u32 {
        let slot = f32::from(u16::try_from(index).unwrap_or(u16::MAX));
        let mut instance = ScatterCullInstance::new(
            index % 6,
            ScatterBounds::sphere(
                [
                    -120.0 + slot * 5.0,
                    (slot % 4.0) * 9.0 - 13.0,
                    (slot % 5.0) * 8.0,
                ],
                2.5,
            ),
        );
        instance.lod = u8::try_from(index % 4).unwrap_or(0);
        instance.screen_error = slot * 0.25;
        instance.max_distance = 130.0;
        if index % 4 == 0 {
            let rect = if index % 8 == 0 {
                prism_world_gpu::ScatterCullRect::new([0, 0], [CELLS - 1, 1], 200)
            } else {
                prism_world_gpu::ScatterCullRect::new([0, 0], [CELLS - 1, CELLS - 1], 200)
            };
            instance = instance.with_occluder_rect(rect);
        }
        instances.push(instance);
    }
    instances
}

fn groups() -> Vec<ScatterCullGroup> {
    (0..6_u32)
        .map(|index| ScatterCullGroup::new(9 * (index + 1), index * 9, index as i32 - 3))
        .collect()
}

fn layout() -> FrameDrawLayout {
    FrameDrawLayout::for_frame(64, 6, 48)
}

/// Packs one frame through the same entry point a renderer uses.
fn pack_frame(
    tiles: &[TerrainCullCandidate],
    instances: &[ScatterCullInstance],
    groups: &[ScatterCullGroup],
    occluders: &[u32],
    layout: FrameDrawLayout,
) -> Option<prism_world_gpu::FrameDrawPlanPacked> {
    FrameDrawFrame::new(&view(), tiles, instances, groups, occluders)
        .pack(layout)
        .ok()
}

fn budget(occluders: &[u32]) -> FrameDrawPlanBudget {
    FrameDrawPlanBudget::for_frame_and_occluders(
        64,
        48,
        6,
        u64::try_from(occluders.len()).unwrap_or(u64::MAX),
    )
}

/// The packed words, flattened for the golden twin.
struct TwinWords {
    rows: Vec<i32>,
    tiles: Vec<i32>,
    instances: Vec<i32>,
    groups: Vec<u32>,
    occluders: Vec<u32>,
}

impl TwinWords {
    fn of(packed: &prism_world_gpu::FrameDrawPlanPacked) -> Self {
        Self {
            rows: packed
                .uniform
                .rows
                .iter()
                .flat_map(|row| row.words())
                .collect(),
            tiles: packed
                .tile_candidates()
                .iter()
                .flat_map(|candidate| candidate.rows.iter().flat_map(|row| row.words()))
                .collect(),
            instances: packed
                .scatter_candidates()
                .iter()
                .flat_map(|candidate| candidate.rows.iter().flat_map(|row| row.words()))
                .collect(),
            groups: packed
                .groups()
                .iter()
                .flat_map(|entry| entry.words())
                .collect(),
            occluders: packed.occluders().to_vec(),
        }
    }

    fn input(&self) -> reference::TwinInput<'_> {
        reference::TwinInput {
            rows: &self.rows,
            tiles: &self.tiles,
            instances: &self.instances,
            groups: &self.groups,
            occluders: &self.occluders,
        }
    }
}

/// The five buffers the stage reads back, in the order it stages them.
fn bytes_of(plan: &FrameDrawPlan) -> Vec<u8> {
    plan.state_bytes()
}

// ---------------------------------------------------------------------------
// Device parity
// ---------------------------------------------------------------------------

/// One dispatch writes both segments, and every device byte matches the CPU
/// reference.
#[test]
fn merged_frame_readback_matches_the_reference_byte_for_byte() {
    let Some(context) = context() else {
        return;
    };
    let tiles = tiles();
    let instances = instances();
    let groups = groups();
    let occluders = occluders();
    let layout = layout();
    let packed = frame_draw_plan_routed(
        None,
        &FrameDrawFrame::new(&view(), &tiles, &instances, &groups, &occluders),
        layout,
        FrameDrawClasses::BOTH,
        &budget(&occluders),
    )
    .map(|outcome| match outcome {
        FrameDrawPlanOutcome::CpuFallback { plan, .. } => plan,
        FrameDrawPlanOutcome::Gpu { plan } => plan,
    })
    .expect("the host plan exists");

    // The fixture must cull on both sides, or the comparison proves less.
    assert!(
        packed.tile_draw_count > 0 && (packed.tile_draw_count as usize) < tiles.len(),
        "the fixture must cull some tiles and keep some"
    );
    assert!(
        packed.visible_instances > 0 && (packed.visible_instances as usize) < instances.len(),
        "the fixture must cull some instances and keep some"
    );

    let Some(packed_frame) = pack_frame(&tiles, &instances, &groups, &occluders, layout) else {
        panic!("the fixture frame packs");
    };
    let words = TwinWords::of(&packed_frame);
    let reference_bytes = reference::twin_state(&words.input()).bytes();

    let stage = match GpuFrameDrawPlan::new(
        &context,
        layout,
        u64::try_from(occluders.len()).unwrap_or(u64::MAX),
        &budget(&occluders),
    ) {
        Ok(stage) => stage,
        Err(error) => panic!("stage allocation failed: {error}"),
    };
    let readback = match stage.dispatch_packed_raw(&context, &packed_frame, FrameDrawClasses::BOTH)
    {
        Ok(readback) => readback,
        Err(error) => panic!("dispatch failed: {error}"),
    };

    if let Some(at) = readback
        .bytes
        .iter()
        .zip(reference_bytes.iter())
        .position(|(left, right)| left != right)
    {
        let word = at / 4;
        panic!(
            "first mismatch at byte {at} (word {word}): device {} reference {}",
            readback.bytes[at], reference_bytes[at]
        );
    }
    assert_eq!(
        readback.bytes.len(),
        reference_bytes.len(),
        "the device and the reference must stage the same footprint"
    );

    // The counter header is the one place a caller reads a number rather than a
    // record, so check it separately as well.
    let counts = readback.count_words().expect("the header is present");
    assert_eq!(counts[0], packed.tile_draw_count);
    assert_eq!(counts[1], packed.scatter_record_count);
    assert_eq!(counts[2], packed.visible_instances);
    assert_eq!(counts[3], FRAME as u32);
    assert_eq!(counts[4], (FRAME >> 32) as u32);

    // And the device bytes decode into the same plan the host describes.
    let device_plan = match readback.plan() {
        Ok(plan) => plan,
        Err(error) => panic!("the readback decodes: {error}"),
    };
    assert_eq!(bytes_of(&device_plan), bytes_of(&packed));
    assert_eq!(
        readback.bytes.len() as u64,
        (layout.total_record_bytes()
            + FRAME_DRAW_PLAN_COUNT_BYTES
            + layout.slot_bytes()
            + u64::from(layout.group_capacity) * FRAME_DRAW_PLAN_GROUP_BYTES),
        "the stage must stage exactly the buffers it owns"
    );
    assert_eq!(FRAME_DRAW_PLAN_INDIRECT_BYTES, 20);
    assert_eq!(FRAME_DRAW_PLAN_SLOT_PLANES, 2);
}

/// Each class alone produces the same bytes the host plan predicts for that
/// class, and the class that did not run leaves zeros.
#[test]
fn every_class_alone_matches_the_host_plan() {
    let Some(context) = context() else {
        return;
    };
    let tiles = tiles();
    let instances = instances();
    let groups = groups();
    let occluders = occluders();
    let layout = layout();
    let Some(packed) = pack_frame(&tiles, &instances, &groups, &occluders, layout) else {
        panic!("the fixture frame packs");
    };
    let stage = match GpuFrameDrawPlan::new(
        &context,
        layout,
        u64::try_from(occluders.len()).unwrap_or(u64::MAX),
        &budget(&occluders),
    ) {
        Ok(stage) => stage,
        Err(error) => panic!("stage allocation failed: {error}"),
    };

    for classes in [
        FrameDrawClasses::TILES_ONLY,
        FrameDrawClasses::INSTANCES_ONLY,
        FrameDrawClasses::NONE,
    ] {
        let readback = match stage.dispatch_packed_raw(&context, &packed, classes) {
            Ok(readback) => readback,
            Err(error) => panic!("dispatch failed: {error}"),
        };
        let host = frame_draw_plan_from_packed_classes(&packed, classes);
        assert_eq!(
            readback.bytes,
            host.state_bytes(),
            "class {classes:?} must match the host plan"
        );

        if !classes.tiles {
            assert!(
                readback
                    .tile_records()
                    .iter()
                    .all(|record| !record.is_draw()),
                "a class that did not run must publish no tile draws"
            );
        }
        if !classes.instances {
            let host = readback.plan().expect("the readback decodes");
            assert_eq!(host.visible_instances, 0);
            assert!(host.instances.iter().all(|slot| *slot == 0));
        }
    }
}

/// Two dispatches of the same packed frame write the same bytes, because both
/// compactions are serial walks.
#[test]
fn a_second_dispatch_is_byte_identical() {
    let Some(context) = context() else {
        return;
    };
    let tiles = tiles();
    let instances = instances();
    let groups = groups();
    let occluders = occluders();
    let layout = layout();
    let Some(packed) = pack_frame(&tiles, &instances, &groups, &occluders, layout) else {
        panic!("the fixture frame packs");
    };
    let stage = match GpuFrameDrawPlan::new(
        &context,
        layout,
        u64::try_from(occluders.len()).unwrap_or(u64::MAX),
        &budget(&occluders),
    ) {
        Ok(stage) => stage,
        Err(error) => panic!("stage allocation failed: {error}"),
    };

    let first = match stage.dispatch_packed_raw(&context, &packed, FrameDrawClasses::BOTH) {
        Ok(readback) => readback,
        Err(error) => panic!("dispatch failed: {error}"),
    };
    let second = match stage.dispatch_packed_raw(&context, &packed, FrameDrawClasses::BOTH) {
        Ok(readback) => readback,
        Err(error) => panic!("dispatch failed: {error}"),
    };
    assert_eq!(first.bytes, second.bytes);
}

/// An empty frame clears the buffers instead of leaving the previous frame in
/// place: no stale records, and a legal zero draw count.
#[test]
fn an_empty_frame_still_writes_a_clean_buffer() {
    let Some(context) = context() else {
        return;
    };
    let layout = frame_draw_empty_layout();
    let occluders = occluders();
    let empty: [TerrainCullCandidate; 0] = [];
    let empty_instances: [ScatterCullInstance; 0] = [];
    let empty_groups: [ScatterCullGroup; 0] = [];
    let Some(packed) = pack_frame(&empty, &empty_instances, &empty_groups, &occluders, layout)
    else {
        panic!("the empty frame packs");
    };
    let stage = match GpuFrameDrawPlan::new(
        &context,
        layout,
        u64::try_from(occluders.len()).unwrap_or(u64::MAX),
        &budget(&occluders),
    ) {
        Ok(stage) => stage,
        Err(error) => panic!("stage allocation failed: {error}"),
    };

    // Seed the buffers with a real frame, then dispatch the empty one, so a
    // missing clear would show up as the previous frame's bytes.
    let Some(seeded) = pack_frame(&tiles(), &instances(), &groups(), &occluders, layout) else {
        panic!("the fixture frame packs");
    };
    match stage.dispatch_packed_raw(&context, &seeded, FrameDrawClasses::BOTH) {
        Ok(_) => {}
        Err(error) => panic!("seed dispatch failed: {error}"),
    }

    let readback = match stage.dispatch_packed_raw(&context, &packed, FrameDrawClasses::BOTH) {
        Ok(readback) => readback,
        Err(error) => panic!("dispatch failed: {error}"),
    };
    let plan = match readback.plan() {
        Ok(plan) => plan,
        Err(error) => panic!("the readback decodes: {error}"),
    };
    assert_eq!(plan.tile_draw_count, 0);
    assert_eq!(plan.scatter_record_count, 0);
    assert_eq!(plan.visible_instances, 0);
    assert!(plan.is_empty());
    let records = readback.record_bytes().expect("the records are present");
    assert!(
        records.iter().all(|byte| *byte == 0),
        "the record buffer must hold no stale record"
    );
    // The serial echo stays live even in an empty frame.
    let counts = readback.count_words().expect("the header is present");
    assert_eq!(counts[3], FRAME as u32);
    assert_eq!(counts[4], (FRAME >> 32) as u32);
}

/// The transparent layout for the empty-frame test: no work, some slack.
fn frame_draw_empty_layout() -> FrameDrawLayout {
    FrameDrawLayout::new(64, 6, 48)
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

/// Without a device the routed call still returns a usable plan and says why.
#[test]
fn without_a_device_the_host_plan_is_returned() {
    let tiles = tiles();
    let instances = instances();
    let groups = groups();
    let occluders = occluders();
    let layout = layout();
    let mut counters = FrameDrawPlanCounters::default();
    let outcome = match frame_draw_plan_routed(
        None,
        &FrameDrawFrame::new(&view(), &tiles, &instances, &groups, &occluders),
        layout,
        FrameDrawClasses::BOTH,
        &budget(&occluders),
    ) {
        Ok(outcome) => outcome,
        Err(error) => panic!("routing failed: {error}"),
    };
    counters.record(&outcome);
    assert!(outcome.is_fallback());
    assert_eq!(
        outcome.fallback_reason(),
        Some(FrameDrawFallbackReason::NoAdapter)
    );
    assert_eq!(counters.cpu_fallbacks, 1);
    assert_eq!(counters.gpu_frames, 0);

    let plan = outcome.plan();
    let Some(packed) = pack_frame(&tiles, &instances, &groups, &occluders, layout) else {
        panic!("the fixture frame packs");
    };
    let host = frame_draw_plan_from_packed(&packed);
    assert_eq!(plan.state_bytes(), host.state_bytes());
    assert!(plan.drawn_record_count() > 0);

    // Verdict helpers answer for the same candidates the kernel saw.
    assert_eq!(
        frame_draw_tile_rejects(&packed, 0),
        reference::twin_tile_rejects(&TwinWords::of(&packed).input(), 0)
    );
    assert_eq!(
        frame_draw_instance_rejects(&packed, 0),
        reference::twin_instance_rejects(&TwinWords::of(&packed).input(), 0)
    );
}
