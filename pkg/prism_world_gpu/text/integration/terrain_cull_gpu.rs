//! Physical-GPU readback for the planet terrain cull kernel.
//!
//! `text/unit/terrain_cull.rs` proves the integer twin agrees with the host
//! frame plan and that the budgets refuse. This file proves what a unit test
//! cannot: that the 20-byte indirect records a real Metal dispatch writes into
//! `records` are byte for byte the records the CPU reference produces from the
//! same packed candidates, and that the frame the renderer would issue is the
//! one the host plan describes.
//!
//! Four regimes are covered:
//!
//! * `mixed_frame_readback_matches_the_reference_byte_for_byte`: candidates that
//!   are culled by the frustum, by distance, by LOD and by occlusion, mixed with
//!   survivors, so the compaction pass has to move records and the draw count has
//!   to stop short of the record buffer.
//! * `an_empty_frame_plans_zero_draws`: every candidate culled. The kernel must
//!   write a zero draw count and the graph must still be issuable.
//! * `a_second_dispatch_is_byte_identical`: the same batch twice, because the
//!   compaction is a serial walk and must not depend on scheduling.
//! * `without_a_device_the_host_plan_is_returned_and_counted`: the fallback
//!   carries the CPU plan and bumps the counter, so a caller draws the correct
//!   direct path instead of silently drawing nothing.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter. `PRISM_REQUIRE_GPU=1` turns the skip into a failure so
//! a CI run cannot silently lose its device coverage.

#![cfg(feature = "planet_terrain_rhi")]

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Extent3d, RenderPipelineId, TextureFormat, TextureId,
    TextureState, TextureViewId,
};
use prism_render_driver::{DeviceDescriptor, Instance, RequestAdapterOptions};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_gpu::planet_terrain_render_graph::{
    build_planet_terrain_indirect_render_graph, PlanetTerrainDrawStage, PlanetTerrainFrame,
    PlanetTerrainGraphLimits, PlanetTerrainImportedBuffer, PlanetTerrainIndirectArgs,
    PlanetTerrainPlanetBounds, PlanetTerrainTarget, PlanetTerrainTargets,
};
use prism_world_gpu::{
    terrain_cull_reference, terrain_cull_routed, FrustumPlane, GpuContext, GpuTerrainCull,
    TerrainCullBudget, TerrainCullCandidate, TerrainCullConfig, TerrainCullCounters,
    TerrainCullFallbackReason, TerrainCullOutcome, TerrainCullRect, TERRAIN_CULL_INDIRECT_BYTES,
};

/// Half extent of the test frustum, in world units.
const HALF_EXTENT: f32 = 100.0;

/// Returns a hardware adapter, or `None` when the machine has none.
///
/// A software adapter is refused because its arithmetic may differ from the
/// reference in ways this file does not model. `PRISM_REQUIRE_GPU` turns the
/// absence into a failed assertion instead of a silent skip.
fn context() -> Option<GpuContext> {
    let acquired = GpuContext::try_headless_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 8,
        ..wgpu::Limits::downlevel_defaults()
    });
    match acquired {
        Ok(Some(context)) if context.evidence().is_hardware() => {
            eprintln!("[prism_world_gpu::terrain_cull] {:?}", context.evidence());
            Some(context)
        }
        Ok(Some(context)) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "a software adapter was selected and PRISM_REQUIRE_GPU=1 forbids skipping: {:?}",
                context.evidence()
            );
            eprintln!(
                "[prism_world_gpu::terrain_cull] skipping, software adapter {:?}",
                context.evidence()
            );
            None
        }
        Ok(None) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "no adapter was available and PRISM_REQUIRE_GPU=1 forbids skipping"
            );
            eprintln!("[prism_world_gpu::terrain_cull] skipping, no adapter");
            None
        }
        Err(error) => panic!("headless device request failed: {error}"),
    }
}

fn imported(index: u32, bytes: u64) -> PlanetTerrainImportedBuffer {
    PlanetTerrainImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn open_frustum() -> [FrustumPlane; 6] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([-1.0, 0.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 1.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, -1.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 0.0, 1.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 0.0, -1.0], HALF_EXTENT),
    ]
}

/// A frame whose tiles are dense enough that the compaction pass has to move
/// records, and varied enough that all four rejection rules fire.
fn mixed_frame() -> (TerrainCullConfig, Vec<TerrainCullCandidate>, Vec<u32>) {
    const CELLS: u32 = 8;
    let config = TerrainCullConfig {
        max_lod: 2,
        max_screen_error: 4.0,
        occluder_cells: [CELLS, CELLS],
        occlusion: true,
        ..TerrainCullConfig::for_planet([0.0; 3], open_frustum())
    };
    // A nearer band in the top two rows of the pyramid, an untouched far band
    // below it, so `fully_occluded` both fires and refuses.
    let mut occluders = vec![prism_world_gpu::TERRAIN_CULL_DEPTH_FAR; (CELLS * CELLS) as usize];
    for y in 0..2_u32 {
        for x in 0..CELLS {
            occluders[(y * CELLS + x) as usize] = 10;
        }
    }
    let mut candidates = Vec::new();
    for index in 0..48_u32 {
        let slot = f32::from(u16::try_from(index).expect("small"));
        let mut candidate = TerrainCullCandidate::unbounded(
            // Sweeps from far outside the left plane to comfortably inside it,
            // with a vertical offset so tiles differ in distance too.
            [-130.0 + slot * 5.0, (slot % 5.0) * 8.0 - 16.0, 0.0],
            3.0,
        );
        candidate.index_count = 6 * (index + 1);
        candidate.first_index = index * 4;
        candidate.base_vertex = i32::try_from(index % 7).expect("small") - 3;
        candidate.lod = u8::try_from(index % 4).expect("small");
        candidate.screen_error = slot * 0.2;
        candidate.max_distance = 140.0;
        if index % 3 == 0 {
            // Alternate between a rectangle that is fully covered by the near
            // band and one that reaches into the untouched far band.
            let rect = if index % 6 == 0 {
                TerrainCullRect::new([0, 0], [CELLS - 1, 1], 200)
            } else {
                TerrainCullRect::new([0, 0], [CELLS - 1, CELLS - 1], 200)
            };
            candidate = candidate.with_occluder_rect(rect);
        }
        candidates.push(candidate);
    }
    (config, candidates, occluders)
}

/// The budget for one batch, including the depth pyramid it will allocate.
///
/// `TerrainCullBudget::for_candidates` deliberately excludes the occluder
/// buffer, so a test that enables occlusion must ask for it explicitly or the
/// stage refuses with `BufferBudgetExceeded`.
fn budget_for(candidates: &[TerrainCullCandidate], occluders: &[u32]) -> TerrainCullBudget {
    TerrainCullBudget::for_candidates_and_occluders(
        u32::try_from(candidates.len()).expect("small"),
        occluders.len() as u64,
    )
}

/// Serialises a record list the way the kernel writes it.
fn record_bytes(words: impl Iterator<Item = [u32; 5]>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for record in words {
        for word in record {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn mixed_frame_readback_matches_the_reference_byte_for_byte() {
    let Some(context) = context() else {
        return;
    };
    let (config, candidates, occluders) = mixed_frame();
    let budget = budget_for(&candidates, &occluders);
    let reference = terrain_cull_reference(&config, &candidates, &occluders).expect("reference");

    // The fixture must exercise every rule, or the comparison proves less than
    // it claims.
    assert!(
        reference.draw_count > 0 && (reference.draw_count as usize) < candidates.len(),
        "the fixture must cull some tiles and keep some, got {} of {}",
        reference.draw_count,
        candidates.len()
    );

    // Tightening the LOD policy must actually reject more tiles, which proves the
    // fixture exercises that rule rather than accidentally surviving on it.
    let stricter = terrain_cull_reference(
        &TerrainCullConfig {
            max_lod: 0,
            ..config
        },
        &candidates,
        &occluders,
    )
    .expect("stricter reference");
    assert!(
        stricter.draw_count < reference.draw_count,
        "the LOD rule must fire on this fixture: {} vs {}",
        stricter.draw_count,
        reference.draw_count
    );

    let stage = GpuTerrainCull::new(
        &context,
        budget.max_candidates,
        occluders.len() as u64,
        &budget,
    )
    .expect("stage");
    let packed = config.pack(&candidates, &occluders).expect("pack");
    let readback = stage
        .dispatch_packed_raw(&context, &packed)
        .expect("dispatch");

    let draw_count = readback.draw_count().expect("a zero count was read back");
    assert_eq!(draw_count, reference.draw_count, "draw count");
    let record_bytes = readback.record_bytes().expect("records were read back");
    let written = u64::from(draw_count) * TERRAIN_CULL_INDIRECT_BYTES;
    assert_eq!(
        record_bytes.len() as u64,
        written,
        "exactly the {draw_count} written records must come back"
    );
    assert!(
        written < u64::from(budget.max_indirect_records) * TERRAIN_CULL_INDIRECT_BYTES,
        "compaction must shorten the window below the candidate capacity"
    );
    let expected = record_bytes_of(&reference);
    assert_eq!(
        record_bytes,
        expected.as_slice(),
        "the {draw_count} indirect records must match the CPU reference byte for byte"
    );

    // And the decorated form agrees too, so a caller decoding through the
    // typed records cannot disagree with the raw comparison.
    let plan = readback.plan().expect("plan");
    assert_eq!(plan, reference);

    eprintln!(
        "[prism_world_gpu::terrain_cull] {} candidates -> {} indirect records ({} bytes) on {:?}",
        candidates.len(),
        draw_count,
        written,
        context.evidence()
    );
}

/// The reference plan's records, in the kernel's packed layout.
fn record_bytes_of(plan: &prism_world_gpu::TerrainCullPlan) -> Vec<u8> {
    record_bytes(plan.records.iter().map(|record| record.words()))
}

#[test]
fn a_second_dispatch_is_byte_identical() {
    let Some(context) = context() else {
        return;
    };
    let (config, candidates, occluders) = mixed_frame();
    let budget = budget_for(&candidates, &occluders);
    let stage = GpuTerrainCull::new(
        &context,
        budget.max_candidates,
        occluders.len() as u64,
        &budget,
    )
    .expect("stage");
    let packed = config.pack(&candidates, &occluders).expect("pack");
    let first = stage
        .dispatch_packed_raw(&context, &packed)
        .expect("dispatch");
    let second = stage
        .dispatch_packed_raw(&context, &packed)
        .expect("dispatch");
    assert_eq!(first.bytes, second.bytes, "a repeat dispatch differs");
    // The compaction walks slots in order, so the survivor slots come back
    // ascending; a schedule-dependent implementation would eventually break it.
    let slots: Vec<u32> = first.records().iter().map(|r| r.first_instance).collect();
    let mut sorted = slots.clone();
    sorted.sort_unstable();
    assert_eq!(slots, sorted, "records must stay in ascending tile order");
}

#[test]
fn an_empty_frame_plans_zero_draws_and_still_issues() {
    let Some(context) = context() else {
        return;
    };
    // Every candidate is far outside the left plane, so the kernel writes a zero
    // draw count and the renderer must issue a graph that draws nothing.
    let config = TerrainCullConfig::for_planet([0.0; 3], open_frustum());
    let candidates: Vec<TerrainCullCandidate> = (0..16_u32)
        .map(|index| {
            TerrainCullCandidate::unbounded(
                [
                    -400.0 - f32::from(u16::try_from(index).expect("small")),
                    0.0,
                    0.0,
                ],
                1.0,
            )
        })
        .collect();
    let budget = TerrainCullBudget::for_candidates(u32::try_from(candidates.len()).expect("small"));
    let stage = GpuTerrainCull::new(&context, budget.max_candidates, 0, &budget).expect("stage");
    let packed = config.pack(&candidates, &[]).expect("pack");
    let readback = stage
        .dispatch_packed_raw(&context, &packed)
        .expect("dispatch");
    assert_eq!(readback.draw_count(), Some(0), "nothing survives the cull");
    assert!(readback.records().is_empty());
    let plan = readback.plan().expect("plan");
    assert!(plan.is_empty());
    assert_eq!(plan.indirect_bytes(), 0);
    // The indirect buffer has to be usable even when empty, because the pass
    // still binds it.
    assert!(stage.records_buffer().size() >= TERRAIN_CULL_INDIRECT_BYTES);
}

#[test]
fn a_fully_occluded_frame_plans_zero_draws() {
    let Some(context) = context() else {
        return;
    };
    let config = TerrainCullConfig {
        occluder_cells: [2, 2],
        occlusion: true,
        ..TerrainCullConfig::for_planet([0.0; 3], open_frustum())
    };
    let occluders = vec![1_u32; 4];
    let candidates: Vec<TerrainCullCandidate> = (0..8_u32)
        .map(|index| {
            TerrainCullCandidate::unbounded(
                [
                    f32::from(u16::try_from(index).expect("small")) - 4.0,
                    0.0,
                    0.0,
                ],
                2.0,
            )
            .with_occluder_rect(TerrainCullRect::new([0, 0], [1, 1], 50))
        })
        .collect();
    let budget = budget_for(&candidates, &occluders);
    let stage = GpuTerrainCull::new(&context, budget.max_candidates, 4, &budget).expect("stage");
    let packed = config.pack(&candidates, &occluders).expect("pack");
    let plan = stage.dispatch_packed(&context, &packed).expect("dispatch");
    assert_eq!(plan.draw_count, 0);
    let reference = terrain_cull_reference(&config, &candidates, &occluders).expect("reference");
    assert_eq!(plan, reference);
}

#[test]
fn without_a_device_the_host_plan_is_returned_and_counted() {
    let (config, candidates, occluders) = mixed_frame();
    let budget = budget_for(&candidates, &occluders);
    let mut counters = TerrainCullCounters::default();
    let outcome = terrain_cull_routed(
        None,
        &config,
        &candidates,
        &occluders,
        &budget,
        &mut counters,
    )
    .expect("a missing adapter is a fallback, not an error");
    assert!(outcome.is_fallback(), "the outcome must say it fell back");
    match &outcome {
        TerrainCullOutcome::CpuFallback { reason, plan } => {
            assert_eq!(*reason, TerrainCullFallbackReason::NoAdapter);
            // The fallback carries the plan so the caller still draws the right
            // tiles through the direct path.
            let reference =
                terrain_cull_reference(&config, &candidates, &occluders).expect("reference");
            assert_eq!(*plan, reference);
            assert!(plan.draw_count > 0);
        }
        TerrainCullOutcome::Gpu { .. } => panic!("expected a CPU fallback"),
    }
    assert_eq!(counters.cpu_fallbacks, 1);
    assert_eq!(counters.gpu_culls, 0);
    assert_eq!(counters.total(), 1);
}

#[test]
fn a_rejected_budget_never_reaches_the_device() {
    let Some(context) = context() else {
        return;
    };
    let (config, candidates, occluders) = mixed_frame();
    let count = u32::try_from(candidates.len()).expect("small");
    // One candidate short: the guard must fire before any buffer is created, so
    // no counter is recorded and no half-built buffer is left behind.
    let budget = TerrainCullBudget {
        max_candidates: count - 1,
        ..TerrainCullBudget::for_candidates(count)
    };
    let mut counters = TerrainCullCounters::default();
    let error = terrain_cull_routed(
        Some(&context),
        &config,
        &candidates,
        &occluders,
        &budget,
        &mut counters,
    )
    .expect_err("a short budget must be refused");
    assert!(matches!(
        error,
        prism_world_gpu::TerrainCullError::CandidateCountExceedsBudget { .. }
    ));
    assert_eq!(counters.total(), 0, "no dispatch may be recorded");
    assert!(GpuTerrainCull::new(&context, count, occluders.len() as u64, &budget).is_err());

    // The byte budget is the last of the three, so it reports only when the two
    // counts fit.
    let tight = TerrainCullBudget {
        max_buffer_bytes: 1,
        ..TerrainCullBudget::for_candidates(count)
    };
    assert!(matches!(
        tight.admit(count, count, 0),
        Err(prism_world_gpu::TerrainCullError::BufferBudgetExceeded { .. })
    ));
}

#[test]
fn a_plan_with_no_survivors_lowers_to_a_graph_that_declares_no_pass() {
    // No device needed beyond the null driver. A fully culled frame must still
    // lower: an error here would make an empty view unrenderable.
    let extent = Extent3d::new_2d(64, 64);
    let stage = PlanetTerrainDrawStage {
        pipeline: RenderPipelineId::from_parts(0, 1),
        bind_group: BindGroupId::from_parts(0, 1),
    };
    let frame = PlanetTerrainFrame {
        view_projection: imported(0, 64),
        planet: imported(1, 64),
        bounds: PlanetTerrainPlanetBounds {
            center: [0.0; 3],
            radius: HALF_EXTENT,
        },
        frustum: open_frustum(),
    };
    // Every candidate was culled, so the plan carries no tiles at all.
    let plan = terrain_cull_reference(
        &TerrainCullConfig::for_planet([0.0; 3], open_frustum()),
        &[TerrainCullCandidate::unbounded([-400.0, 0.0, 0.0], 1.0)],
        &[],
    )
    .expect("plan");
    assert_eq!(plan.draw_count, 0);

    let (device, _queue) = null_device();
    let graph = build_planet_terrain_indirect_render_graph(
        extent,
        targets(),
        stage,
        frame,
        &[],
        PlanetTerrainGraphLimits::DEFAULT,
        PlanetTerrainIndirectArgs {
            buffer: imported(2, 64),
            offset: 0,
        },
    )
    .expect("a fully culled frame still lowers");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 0);
    assert!(recorded.commands().passes.is_empty());
    assert_eq!(
        plan.indirect_bytes(),
        0,
        "zero records means the indirect draw reads nothing"
    );
}

fn null_device() -> (NullDevice, NullQueue) {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("null adapter");
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("null device")
}

fn targets() -> PlanetTerrainTargets {
    let target = |texture: u32, depth: bool| {
        let format = if depth {
            TextureFormat::Depth32Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        PlanetTerrainTarget {
            descriptor: if depth {
                TextureDesc::depth(format)
            } else {
                TextureDesc::color(format)
            },
            imported: ImportedTexture {
                texture: TextureId::from_parts(texture, 1),
                default_view: TextureViewId::from_parts(texture, 1),
                entry_state: TextureState::initial(),
                exit_state: TextureState::initial(),
                mip_levels: 1,
                array_layers: 1,
            },
        }
    };
    PlanetTerrainTargets {
        color: target(0, false),
        depth: target(1, true),
    }
}

/// Keeps the imported-buffer helper honest: the renderer binds the records
/// buffer directly, so it must be an indirect buffer, not a staging one.
#[test]
fn the_record_buffer_is_usable_as_indirect_input() {
    let Some(context) = context() else {
        return;
    };
    let budget = TerrainCullBudget::for_candidates(4);
    let stage = GpuTerrainCull::new(&context, 4, 0, &budget).expect("stage");
    assert!(
        stage
            .records_buffer()
            .usage()
            .contains(wgpu::BufferUsages::INDIRECT),
        "multi_draw_indirect needs INDIRECT usage on the record buffer"
    );
    assert!(stage
        .records_buffer()
        .usage()
        .contains(wgpu::BufferUsages::STORAGE));
    assert_eq!(
        stage.records_buffer().size(),
        4 * TERRAIN_CULL_INDIRECT_BYTES,
        "the record window is exactly the candidate capacity"
    );
}
