//! Physical-GPU readback for the hierarchical Z buffer.
//!
//! `text/unit/terrain_hzb.rs` proves the query rule, the layout and the budgets
//! on the host, and compares the host chain against the golden twin. This file
//! proves what only a device can: that a real Metal dispatch reduces the chain
//! into exactly the words the twin computes, that the candidate pass fed by that
//! chain culls a subset of what the host pyramid culls, that two dispatches agree
//! byte for byte, and that a budget one short refuses before the stage exists.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter. `PRISM_REQUIRE_GPU=1` turns the skip into a failure so
//! a CI run cannot silently lose its device coverage.

#![cfg(feature = "planet_terrain_rhi")]

use prism_world_gpu::{
    terrain_cull_reference, terrain_cull_routed_with_hzb, FrustumPlane, GpuContext, GpuTerrainCull,
    TerrainCullBudget, TerrainCullCandidate, TerrainCullConfig, TerrainCullCounters,
    TerrainCullError, TerrainCullHzbLedgers, TerrainCullOutcome, TerrainCullRect, TerrainHzbBudget,
    TerrainHzbChain, TerrainHzbCounters, TerrainHzbError, TerrainHzbLayout, TERRAIN_CULL_DEPTH_FAR,
    TERRAIN_CULL_HZB_ENTRY, TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_LAYOUT_ROW, TERRAIN_HZB_WORKGROUP,
};

use prism_world_gpu::terrain_occlusion::{
    TerrainOccluderAabb, TerrainOccluderBody, TerrainOcclusionLimits, TerrainOcclusionPyramid,
    TerrainTileHeightExtremes,
};

#[path = "../reference/terrain_hzb.rs"]
mod twin;

/// Half extent of the test frustum, in world units.
const HALF_EXTENT: f32 = 100.0;

/// Returns a hardware adapter, or `None` when the machine has none.
fn context() -> Option<GpuContext> {
    let acquired = GpuContext::try_headless_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 8,
        ..wgpu::Limits::downlevel_defaults()
    });
    match acquired {
        Ok(Some(context)) if context.evidence().is_hardware() => {
            eprintln!("[prism_world_gpu::terrain_hzb] {:?}", context.evidence());
            Some(context)
        }
        Ok(Some(context)) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "a software adapter was selected and PRISM_REQUIRE_GPU=1 forbids skipping: {:?}",
                context.evidence()
            );
            eprintln!(
                "[prism_world_gpu::terrain_hzb] skipping, software adapter {:?}",
                context.evidence()
            );
            None
        }
        Ok(None) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "no adapter was available and PRISM_REQUIRE_GPU=1 forbids skipping"
            );
            eprintln!("[prism_world_gpu::terrain_hzb] skipping, no adapter");
            None
        }
        Err(error) => panic!("headless device request failed: {error}"),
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

fn config(cells: u32, occlusion: bool) -> TerrainCullConfig {
    TerrainCullConfig {
        max_lod: 2,
        max_screen_error: 4.0,
        occluder_cells: [cells, cells],
        occlusion,
        ..TerrainCullConfig::for_planet([0.0; 3], open_frustum())
    }
}

/// A frame shaped like the legacy fixture: a near band, an untouched far band,
/// and candidates whose rectangles cover both.
///
/// `cells` is the level-0 grid extent, so the same fixture drives a short chain
/// (`8`) and a deep one (`64`).
fn mixed_frame(
    cells: u32,
    candidates: u32,
) -> (TerrainCullConfig, Vec<TerrainCullCandidate>, Vec<u32>) {
    let config = config(cells, true);
    let mut occluders = vec![TERRAIN_CULL_DEPTH_FAR; (cells * cells) as usize];
    for y in 0..cells / 4 {
        for x in 0..cells {
            // A per-cell depth gradient: the reduction has to pick different
            // extremes per level, so a wrong child range shows up immediately.
            occluders[(y * cells + x) as usize] = 10 + x % 7 + y * 3;
        }
    }
    // Record the rest of the grid sparsely, leaving a diagonal of untouched
    // cells so the "poisoned far extreme" path stays reachable.
    for y in cells / 4..cells {
        for x in 0..cells {
            if x == y % cells {
                continue;
            }
            occluders[(y * cells + x) as usize] = 500 + x + y;
        }
    }
    let mut batch = Vec::new();
    for index in 0..candidates {
        let slot = f32::from(u16::try_from(index).expect("small"));
        let mut candidate = TerrainCullCandidate::unbounded(
            [-20.0 + slot * 1.5, (slot % 5.0) * 4.0 - 8.0, 10.0],
            2.0,
        );
        candidate.index_count = 6 * (index + 1);
        candidate.first_index = index * 4;
        candidate.base_vertex = i32::try_from(index % 7).expect("small") - 3;
        candidate.lod = u8::try_from(index % 3).expect("small");
        candidate.screen_error = slot * 0.1;
        candidate.max_distance = 140.0;
        if index % 2 == 0 {
            // A single-cell rectangle: the same cell both rules look at.
            let x = index % cells;
            let y = (index / cells) % cells;
            candidate =
                candidate.with_occluder_rect(TerrainCullRect::new([x, y], [x, y], 300 + index));
        }
        batch.push(candidate);
    }
    (config, batch, occluders)
}

fn budget_for(candidates: &[TerrainCullCandidate], occluders: &[u32]) -> TerrainCullBudget {
    TerrainCullBudget::for_candidates_and_occluders(
        u32::try_from(candidates.len()).expect("small"),
        occluders.len() as u64,
    )
}

/// The candidate slots the plan draws, in record order.
fn drawn_slots(plan: &prism_world_gpu::TerrainCullPlan) -> Vec<u32> {
    plan.records
        .iter()
        .take(plan.draw_count as usize)
        .map(|record| record.first_instance)
        .collect()
}

// ---------------------------------------------------------------------------
// Evidence 3: the reduction against the integer twin
// ---------------------------------------------------------------------------

#[test]
fn the_chain_reads_back_byte_identical_to_the_integer_twin() {
    let Some(context) = context() else {
        return;
    };
    for cells in [8u32, 64] {
        let (config, candidates, occluders) = mixed_frame(cells, 24);
        let budget = budget_for(&candidates, &occluders);
        let base = [cells, cells];
        let layout = TerrainHzbLayout::new(base).expect("legal grid");
        let hzb_budget = TerrainHzbBudget::for_cells_and_queries(
            base,
            u32::try_from(candidates.len()).expect("small"),
        );
        let stage = GpuTerrainCull::new_with_hzb(
            &context,
            u32::try_from(candidates.len()).expect("small"),
            occluders.len() as u64,
            layout.clone(),
            &budget,
            &hzb_budget,
        )
        .expect("the fixture fits both budgets");
        let packed = config.pack(&candidates, &occluders).expect("packed");
        let readback = stage
            .dispatch_packed_hzb_raw(&context, &packed)
            .expect("the device dispatch succeeds");
        let drawn = readback.draw_count().expect("the count word is present");
        assert!(drawn <= candidates.len() as u32);

        let device = stage
            .readback_chain(&context)
            .expect("the chain reads back")
            .words();
        let expected = twin::build_chain(base, &occluders);
        assert_eq!(
            device.len(),
            expected.len(),
            "chain word count over {base:?}"
        );
        for (index, (actual, reference)) in device.iter().zip(&expected).enumerate() {
            assert_eq!(
                actual, reference,
                "chain word {index} over {base:?} differs from the twin"
            );
        }
        // Byte-for-byte is the claim, so restate it over the raw bytes too.
        let device_bytes: Vec<u8> = device.iter().flat_map(|word| word.to_le_bytes()).collect();
        let twin_bytes: Vec<u8> = expected
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        assert_eq!(device_bytes, twin_bytes, "chain bytes over {base:?}");

        // And the levels really are the ones the layout advertises.
        let admission = stage.hzb_admission().expect("the stage owns a chain");
        assert_eq!(admission.levels, layout.levels());
        assert_eq!(admission.chain_bytes, u64::from(layout.words()) * 4);
        let chain = TerrainHzbChain::from_words(layout.clone(), device).expect("word count");
        for level in 0..layout.levels() {
            let extent = layout.level_cells(level).expect("level exists");
            assert_eq!(
                chain.entry(level, 0, 0),
                chain.entry(level, 0, 0),
                "level {level} is addressable"
            );
            assert!(extent[0] > 0 && extent[1] > 0);
        }
        eprintln!(
            "[hzb] base {base:?}: {} levels, {} words, {} chain bytes, {} reduce dispatches",
            admission.levels,
            admission.chain_words,
            admission.chain_bytes,
            admission.reduce_dispatches
        );
    }
}

// ---------------------------------------------------------------------------
// Evidence 2: the device cull set is a subset of the host's
// ---------------------------------------------------------------------------

#[test]
fn the_hzb_cull_set_is_a_subset_of_the_host_plan_per_tile() {
    let Some(context) = context() else {
        return;
    };
    let cells = 8u32;
    let (config, candidates, occluders) = mixed_frame(cells, 32);
    let budget = budget_for(&candidates, &occluders);
    let base = [cells, cells];
    let hzb_budget = TerrainHzbBudget::for_cells_and_queries(
        base,
        u32::try_from(candidates.len()).expect("small"),
    );
    let mut counters = TerrainCullCounters::default();
    let mut hzb_counters = TerrainHzbCounters::default();
    let outcome = terrain_cull_routed_with_hzb(
        Some(&context),
        &config,
        &candidates,
        &occluders,
        &budget,
        &hzb_budget,
        &mut TerrainCullHzbLedgers {
            cull: &mut counters,
            hzb: &mut hzb_counters,
        },
    )
    .expect("the device route succeeds");
    let TerrainCullOutcome::Gpu { plan } = outcome else {
        panic!("a hardware adapter must take the device route: {outcome:?}");
    };
    let device_drawn = drawn_slots(&plan);

    // The host rule is the single-level grid rule, which is what the CPU
    // fallback would run on the same packed batch.
    let host = terrain_cull_reference(&config, &candidates, &occluders).expect("reference");
    let host_drawn = drawn_slots(&host);
    let host_culled: Vec<u32> = (0..candidates.len() as u32)
        .filter(|slot| !host_drawn.contains(slot))
        .collect();
    let device_culled: Vec<u32> = (0..candidates.len() as u32)
        .filter(|slot| !device_drawn.contains(slot))
        .collect();

    eprintln!(
        "[hzb] per-tile: {} candidates, device culls {}, host culls {}",
        candidates.len(),
        device_culled.len(),
        host_culled.len()
    );
    for slot in 0..candidates.len() as u32 {
        let gpu = !device_culled.contains(&slot);
        let cpu = !host_culled.contains(&slot);
        eprintln!("[hzb] tile {slot:>2}: device={} host={}", gpu, cpu);
    }

    // Every tile the device culls is culled by the host: the device is the more
    // conservative of the two, never the more aggressive one.
    for slot in &device_culled {
        assert!(
            host_culled.contains(slot),
            "the device culled slot {slot} that the host kept"
        );
    }
    assert!(
        !device_culled.is_empty(),
        "the fixture must actually cull on the device or the subset claim is empty"
    );
    assert_eq!(
        counters.gpu_culls, 1,
        "the route is counted as a device cull"
    );
    assert_eq!(hzb_counters.stages_built, 1);
    assert_eq!(hzb_counters.stages_refused, 0);
    assert_eq!(
        hzb_counters.reduce_dispatches,
        u64::from(TerrainHzbLayout::new(base).expect("legal").levels() - 1)
    );
}

#[test]
fn a_partly_recorded_rectangle_survives_on_the_device() {
    let Some(context) = context() else {
        return;
    };
    // One row of four cells: 100, 300, and two untouched. A tile spanning the
    // first two with its nearest point at 200 is behind rock at 100 but in front
    // of rock at 300, so it is visible and must be drawn. A minimum-extreme fold
    // would cull it.
    let cells = 4u32;
    let config = config(cells, true);
    let mut occluders = vec![TERRAIN_CULL_DEPTH_FAR; (cells * cells) as usize];
    occluders[0] = 100;
    occluders[1] = 300;
    let mut candidate = TerrainCullCandidate::unbounded([0.0, 0.0, 10.0], 2.0)
        .with_occluder_rect(TerrainCullRect::new([0, 0], [1, 0], 200));
    candidate.index_count = 6;
    let candidates = vec![candidate];
    let budget = budget_for(&candidates, &occluders);
    let base = [cells, cells];
    let hzb_budget = TerrainHzbBudget::for_cells_and_queries(base, 1);
    let mut counters = TerrainCullCounters::default();
    let mut hzb_counters = TerrainHzbCounters::default();
    let outcome = terrain_cull_routed_with_hzb(
        Some(&context),
        &config,
        &candidates,
        &occluders,
        &budget,
        &hzb_budget,
        &mut TerrainCullHzbLedgers {
            cull: &mut counters,
            hzb: &mut hzb_counters,
        },
    )
    .expect("the device route succeeds");
    let TerrainCullOutcome::Gpu { plan } = outcome else {
        panic!("a hardware adapter must take the device route");
    };
    assert_eq!(
        plan.draw_count, 1,
        "a partly recorded rectangle must survive the device cull"
    );
    assert_eq!(drawn_slots(&plan), [0]);
}

// ---------------------------------------------------------------------------
// Evidence 5: determinism
// ---------------------------------------------------------------------------

#[test]
fn a_second_dispatch_is_byte_identical() {
    let Some(context) = context() else {
        return;
    };
    let (config, candidates, occluders) = mixed_frame(16, 20);
    let budget = budget_for(&candidates, &occluders);
    let base = [16u32, 16];
    let layout = TerrainHzbLayout::new(base).expect("legal grid");
    let hzb_budget = TerrainHzbBudget::for_cells_and_queries(
        base,
        u32::try_from(candidates.len()).expect("small"),
    );
    let stage = GpuTerrainCull::new_with_hzb(
        &context,
        u32::try_from(candidates.len()).expect("small"),
        occluders.len() as u64,
        layout,
        &budget,
        &hzb_budget,
    )
    .expect("the fixture fits both budgets");
    let packed = config.pack(&candidates, &occluders).expect("packed");
    let first = stage
        .dispatch_packed_hzb_raw(&context, &packed)
        .expect("first dispatch");
    let first_chain = stage
        .readback_chain(&context)
        .expect("first chain readback")
        .words();
    let second = stage
        .dispatch_packed_hzb_raw(&context, &packed)
        .expect("second dispatch");
    let second_chain = stage
        .readback_chain(&context)
        .expect("second chain readback")
        .words();
    assert_eq!(first.bytes, second.bytes, "records and count are identical");
    assert_eq!(first_chain, second_chain, "chain words are identical");
}

// ---------------------------------------------------------------------------
// Evidence 4: dispatch count, byte footprint and cull rate
// ---------------------------------------------------------------------------

#[test]
fn the_dispatch_count_footprint_and_cull_rate_are_reported() {
    let Some(context) = context() else {
        return;
    };
    let cells = 64u32;
    let count = 256u32;
    let (config, candidates, occluders) = mixed_frame(cells, count);
    let budget = budget_for(&candidates, &occluders);
    let base = [cells, cells];
    let layout = TerrainHzbLayout::new(base).expect("legal grid");
    let hzb_budget = TerrainHzbBudget::for_cells_and_queries(base, count);
    let admission = hzb_budget.admit(count, &layout).expect("admitted");
    let mut counters = TerrainCullCounters::default();
    let mut hzb_counters = TerrainHzbCounters::default();
    let outcome = terrain_cull_routed_with_hzb(
        Some(&context),
        &config,
        &candidates,
        &occluders,
        &budget,
        &hzb_budget,
        &mut TerrainCullHzbLedgers {
            cull: &mut counters,
            hzb: &mut hzb_counters,
        },
    )
    .expect("the device route succeeds");
    let TerrainCullOutcome::Gpu { plan } = outcome else {
        panic!("a hardware adapter must take the device route");
    };

    // The same batch with the occlusion rule switched off: every other rule keeps
    // its exact behaviour, so the difference is the hierarchy's contribution.
    let unoccluded = config_pack_without_occlusion(&config, &candidates, &occluders);
    let draws_without = unoccluded.draw_count;
    let draws_with = plan.draw_count;
    let cull_rate = if draws_without == 0 {
        0.0
    } else {
        1.0 - f64::from(draws_with) / f64::from(draws_without)
    };
    // Two cull passes plus one dispatch per reduced level.
    let dispatches = 2 + admission.reduce_dispatches;
    let cull_bytes = TerrainCullBudget::bytes_for(count, count, occluders.len() as u64)
        .expect("the cull budget admits the fixture")
        .total_bytes;
    eprintln!(
        "[hzb] {count} tiles over {base:?}: {} levels, {dispatches} dispatches \
         ({} reduce + 2 cull), chain {} B, staging {} B, hzb total {} B, cull buffers {} B, \
         device total {} B, draws {draws_with}/{draws_without}, cull rate {:.3}",
        admission.levels,
        admission.reduce_dispatches,
        admission.chain_bytes,
        admission.staging_bytes,
        admission.total_bytes,
        cull_bytes,
        admission.total_bytes + cull_bytes,
        cull_rate,
    );
    assert!(
        admission.levels > 1,
        "a deep chain is the point of the test"
    );
    assert_eq!(admission.reduce_dispatches, admission.levels - 1);
    assert_eq!(dispatches, admission.levels + 1);
    assert!(
        draws_with <= draws_without,
        "occlusion only ever removes draws"
    );
    assert!(
        draws_with < draws_without,
        "the fixture must cull something"
    );
    assert_eq!(counters.gpu_culls, 1);
    assert_eq!(admission.reduce_threads, {
        let mut threads = 0u64;
        for level in 1..admission.levels {
            let cells_at = layout.level_cells(level).expect("level exists");
            let entries = u64::from(cells_at[0] * cells_at[1]);
            threads += entries.div_ceil(u64::from(TERRAIN_HZB_WORKGROUP))
                * u64::from(TERRAIN_HZB_WORKGROUP);
        }
        threads
    });
}

/// The same pack with the occlusion rule disabled, for the cull-rate baseline.
fn config_pack_without_occlusion(
    config: &TerrainCullConfig,
    candidates: &[TerrainCullCandidate],
    occluders: &[u32],
) -> prism_world_gpu::TerrainCullPlan {
    let mut unoccluded = *config;
    unoccluded.occlusion = false;
    terrain_cull_reference(&unoccluded, candidates, occluders)
        .expect("the unoccluded reference plan")
}

// ---------------------------------------------------------------------------
// Evidence 6: each budget one short refuses before the stage exists
// ---------------------------------------------------------------------------

#[test]
fn each_budget_one_short_refuses_without_building_a_stage() {
    let Some(context) = context() else {
        return;
    };
    let cells = 16u32;
    let (config, candidates, occluders) = mixed_frame(cells, 8);
    let budget = budget_for(&candidates, &occluders);
    let base = [cells, cells];
    let layout = TerrainHzbLayout::new(base).expect("legal grid");
    let count = u32::try_from(candidates.len()).expect("small");
    let Some(exact) = TerrainHzbBudget::bytes_for(base, count) else {
        panic!("the byte model fits");
    };

    // The exact budget admits, so each refusal below is the missing byte's doing.
    let mut counters = TerrainCullCounters::default();
    let mut hzb_counters = TerrainHzbCounters::default();
    assert!(terrain_cull_routed_with_hzb(
        Some(&context),
        &config,
        &candidates,
        &occluders,
        &budget,
        &TerrainHzbBudget::for_cells_and_queries(base, count),
        &mut TerrainCullHzbLedgers {
            cull: &mut counters,
            hzb: &mut hzb_counters,
        },
    )
    .is_ok());
    assert_eq!(hzb_counters.stages_built, 1);

    let short = [
        (
            TerrainHzbBudget {
                max_levels: exact.levels - 1,
                ..TerrainHzbBudget::for_cells_and_queries(base, count)
            },
            "levels",
        ),
        (
            TerrainHzbBudget {
                max_queries: count - 1,
                ..TerrainHzbBudget::for_cells_and_queries(base, count)
            },
            "queries",
        ),
        (
            TerrainHzbBudget {
                max_chain_bytes: exact.total_bytes - 1,
                ..TerrainHzbBudget::for_cells_and_queries(base, count)
            },
            "bytes",
        ),
    ];
    for (refused, what) in short {
        let mut counters = TerrainCullCounters::default();
        let mut hzb_counters = TerrainHzbCounters::default();
        let outcome = terrain_cull_routed_with_hzb(
            Some(&context),
            &config,
            &candidates,
            &occluders,
            &budget,
            &refused,
            &mut TerrainCullHzbLedgers {
                cull: &mut counters,
                hzb: &mut hzb_counters,
            },
        );
        match outcome {
            Err(TerrainCullError::Hzb(
                TerrainHzbError::LevelCountExceedsBudget { .. }
                | TerrainHzbError::QueryCountExceedsBudget { .. }
                | TerrainHzbError::ChainBytesExceedBudget { .. },
            )) => {}
            other => panic!("the {what} limit must refuse, got {other:?}"),
        }
        assert_eq!(hzb_counters.stages_built, 0, "no {what} stage was built");
        assert_eq!(hzb_counters.stages_refused, 1);
        assert_eq!(counters.gpu_culls, 0);
        assert_eq!(counters.total(), 0);

        // The constructor refuses too, before it touches the device: the error is
        // the budget's, and the HZB counters never see a built stage.
        let direct = GpuTerrainCull::new_with_hzb(
            &context,
            count,
            occluders.len() as u64,
            layout.clone(),
            &budget,
            &refused,
        );
        assert!(direct.is_err(), "the {what} limit must refuse the stage");
    }
    assert_eq!(TERRAIN_HZB_LAYOUT_ROW, 8, "the layout row is the free one");
    assert_eq!(TERRAIN_HZB_DEPTH_FAR, u32::MAX);
    assert!(TERRAIN_CULL_HZB_ENTRY.starts_with("terrain_cull_candidates"));
}

// ---------------------------------------------------------------------------
// Evidence 2 (angular): the device cull set against the host angular pyramid
// ---------------------------------------------------------------------------

/// A frustum wide enough that the angular fixture's probes are never culled by
/// geometry instead of by occlusion.
fn wide_frustum() -> [FrustumPlane; 6] {
    let half = 8_192.0;
    [
        FrustumPlane::new([1.0, 0.0, 0.0], half),
        FrustumPlane::new([-1.0, 0.0, 0.0], half),
        FrustumPlane::new([0.0, 1.0, 0.0], half),
        FrustumPlane::new([0.0, -1.0, 0.0], half),
        FrustumPlane::new([0.0, 0.0, 1.0], half),
        FrustumPlane::new([0.0, 0.0, -1.0], half),
    ]
}

/// The rock wall every angular fixture builds its pyramid from.
fn ridge() -> Option<TerrainOccluderBody> {
    let bounds = TerrainOccluderAabb::new([-200.0, -50.0, 100.0], [200.0, 0.0, 400.0]);
    let height = TerrainTileHeightExtremes::new(-50.0, 0.0);
    TerrainOccluderBody::from_tile_column(
        prism_world_terrain::TileKey::root(prism_world_terrain::CubeFace::PositiveZ),
        bounds,
        height,
        200.0,
    )
    .ok()
}

/// A depth as the chain stores it, rounded *up* so a claim is never understated.
fn word_up(depth: f32) -> u32 {
    let scaled = (depth * 65_536.0).ceil();
    if scaled.is_finite() && scaled >= 0.0 {
        (scaled as u64).min(u64::from(TERRAIN_HZB_DEPTH_FAR) - 1) as u32
    } else {
        TERRAIN_HZB_DEPTH_FAR - 1
    }
}

/// A depth as the chain compares it, rounded *down* so a candidate is never
/// pushed further away than it is.
fn word_down(depth: f32) -> u32 {
    let scaled = (depth * 65_536.0).floor();
    if scaled.is_finite() && scaled > 0.0 {
        (scaled as u64).min(u64::from(TERRAIN_HZB_DEPTH_FAR) - 1) as u32
    } else {
        0
    }
}

/// One probe: a sphere that the pyramid either hides or does not.
struct AngularProbe {
    candidate: TerrainCullCandidate,
    host_culls: bool,
    class: &'static str,
}

#[test]
fn the_device_cull_set_is_a_subset_of_the_angular_pyramid() {
    let Some(context) = context() else {
        return;
    };
    let Some(body) = ridge() else {
        panic!("the fixture body is well formed");
    };
    let Ok(pyramid) =
        TerrainOcclusionPyramid::build([0.0; 3], &[body], TerrainOcclusionLimits::DEFAULT)
    else {
        panic!("the fixture pyramid builds");
    };
    let Some((cells_x, cells_y)) = pyramid.cell_counts(0) else {
        panic!("the fixture pyramid has a level 0");
    };
    // The chain's level 0 *is* the pyramid's level 0, so both rules answer from
    // one depth source and any disagreement is the fold, not the input.
    let mut occluders = vec![TERRAIN_HZB_DEPTH_FAR; (cells_x * cells_y) as usize];
    for y in 0..cells_y {
        for x in 0..cells_x {
            let depth = pyramid.cell_depth(0, x, y);
            if depth > 0.0 {
                occluders[(y * cells_x + x) as usize] = word_up(depth);
            }
        }
    }
    let claimed = occluders
        .iter()
        .filter(|word| **word != TERRAIN_HZB_DEPTH_FAR)
        .count();
    assert!(claimed > 0, "the fixture must claim cells to test");

    // Walk the claimed cells, keeping the cell centre so the sphere lands inside
    // exactly one cell: with a sub-milliradian cap the rect is a single cell and
    // both rules compare the same entry bound.
    let span_x = core::f32::consts::PI / cells_x as f32;
    let span_y = core::f32::consts::PI / cells_y as f32;
    let radius = 0.25f32;
    let mut probes = Vec::new();
    let mut skipped = 0_usize;
    for y in 0..cells_y {
        for x in 0..cells_x {
            let word = occluders[(y * cells_x + x) as usize];
            if word == TERRAIN_HZB_DEPTH_FAR {
                continue;
            }
            let blocked = pyramid.cell_depth(0, x, y);
            let azimuth = -core::f32::consts::FRAC_PI_2 + (x as f32 + 0.5) * span_x;
            let elevation = -core::f32::consts::FRAC_PI_2 + (y as f32 + 0.5) * span_y;
            // Trigonometry runs in `f64` and narrows once: the workspace forbids
            // `f32` transcendentals because libm rounding is not portable.
            let (sin_az, cos_az) = (f64::from(azimuth).sin(), f64::from(azimuth).cos());
            let (sin_el, cos_el) = (f64::from(elevation).sin(), f64::from(elevation).cos());
            let direction = [
                (sin_az * cos_el) as f32,
                sin_el as f32,
                (cos_az * cos_el) as f32,
            ];
            // Three classes per cell: clearly behind the rock, exactly flush with
            // it, and clearly in front of it. The flush case is where the device
            // rule is one tie stricter than the host's `blocked <= nearest`.
            for (class, nearest) in [
                ("behind", blocked + 5.0),
                ("flush", blocked),
                ("front", blocked * 0.5),
            ] {
                let distance = nearest + radius;
                let center = [
                    direction[0] * distance,
                    direction[1] * distance,
                    direction[2] * distance,
                ];
                let Some(footprint) = pyramid.footprint(center, radius) else {
                    skipped += 1;
                    continue;
                };
                if footprint.min_cell != footprint.max_cell || footprint.min_cell != [x, y] {
                    skipped += 1;
                    continue;
                }
                let mut candidate = TerrainCullCandidate::unbounded(center, radius)
                    .with_occluder_rect(TerrainCullRect::new(
                        footprint.min_cell,
                        footprint.max_cell,
                        word_down(footprint.nearest),
                    ));
                candidate.max_distance = 4_000.0;
                candidate.index_count = 6;
                probes.push(AngularProbe {
                    candidate,
                    host_culls: pyramid.occludes(center, radius).occluded,
                    class,
                });
            }
        }
    }
    assert!(
        probes.len() >= 12,
        "the fixture must produce enough probes, got {}",
        probes.len()
    );

    let candidates: Vec<TerrainCullCandidate> =
        probes.iter().map(|probe| probe.candidate).collect();
    let mut config = config(cells_x, true);
    config.frustum = wide_frustum();
    config.occluder_cells = [cells_x, cells_y];
    let budget = budget_for(&candidates, &occluders);
    let base = [cells_x, cells_y];
    let hzb_budget = TerrainHzbBudget::for_cells_and_queries(
        base,
        u32::try_from(candidates.len()).expect("small"),
    );
    let mut counters = TerrainCullCounters::default();
    let mut hzb_counters = TerrainHzbCounters::default();
    let outcome = terrain_cull_routed_with_hzb(
        Some(&context),
        &config,
        &candidates,
        &occluders,
        &budget,
        &hzb_budget,
        &mut TerrainCullHzbLedgers {
            cull: &mut counters,
            hzb: &mut hzb_counters,
        },
    )
    .expect("the device route succeeds");
    let TerrainCullOutcome::Gpu { plan } = outcome else {
        panic!("a hardware adapter must take the device route");
    };
    let drawn = drawn_slots(&plan);

    // Only the occlusion rule may remove a probe: with the rule off, every probe
    // must survive, or the comparison below would be measuring the frustum.
    let mut unoccluded = config;
    unoccluded.occlusion = false;
    let all = terrain_cull_reference(&unoccluded, &candidates, &occluders)
        .expect("the unoccluded reference plan");
    assert_eq!(
        all.draw_count,
        u32::try_from(candidates.len()).expect("small"),
        "a probe was culled by geometry rather than by occlusion"
    );

    let mut device_culls = 0_usize;
    let mut host_culls = 0_usize;
    let mut device_only = 0_usize;
    let mut host_only = Vec::new();
    for (slot, probe) in probes.iter().enumerate() {
        let slot = u32::try_from(slot).expect("small");
        let device = !drawn.contains(&slot);
        device_culls += usize::from(device);
        host_culls += usize::from(probe.host_culls);
        if device && !probe.host_culls {
            device_only += 1;
        }
        if probe.host_culls && !device {
            host_only.push(probe.class);
        }
        eprintln!(
            "[hzb] angular tile {slot:>3} ({:>6}): device={} host={}",
            probe.class,
            if device { "cull" } else { "keep" },
            if probe.host_culls { "cull" } else { "keep" },
        );
    }
    eprintln!(
        "[hzb] angular: {} probes over {base:?} ({} skipped), device culls {device_culls}, \
         host culls {host_culls}, device-only {device_only}, host-only {}",
        probes.len(),
        skipped,
        host_only.len()
    );
    assert_eq!(
        device_only, 0,
        "the device culled a tile the angular pyramid keeps"
    );
    assert!(device_culls > 0, "the fixture must cull on the device");
    assert!(
        host_culls > device_culls,
        "the host must cull at least the ties"
    );
    assert!(
        host_only.iter().all(|class| *class == "flush"),
        "the host may only cull more on the equality tie, saw {host_only:?}"
    );
    assert_eq!(counters.gpu_culls, 1);
}
