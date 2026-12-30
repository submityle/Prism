//! Physical-GPU evidence that the frame planner consumes a device chain.
//!
//! `text/unit/planet_terrain_hzb_frame.rs` proves the planning rule against a
//! host-built chain. This file proves the wiring that no host test can: that a
//! real Metal reduction produces words the frame planner then accepts, that
//! planning from the device words and planning from the integer twin choose the
//! same tiles, and that a chain the planner judges stale degrades the way the
//! unit test says instead of being trusted.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter. `PRISM_REQUIRE_GPU=1` turns the skip into a failure so
//! a CI run cannot silently lose its device coverage.

#![cfg(feature = "planet_terrain_rhi")]

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Extent3d, RenderPipelineId, TextureFormat, TextureId,
    TextureState, TextureViewId,
};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_gpu::planet_terrain_frame::{
    plan_planet_terrain_frame, plan_planet_terrain_frame_with_hzb, PlanetTerrainFrameCandidate,
    PlanetTerrainFrameLimits, PlanetTerrainFrameOutcome, PlanetTerrainFramePlanInput,
    PlanetTerrainSeamPolicy, PlanetTerrainSelectionPolicy,
};
use prism_world_gpu::planet_terrain_hzb::{
    PlanetTerrainHzbFeed, PlanetTerrainHzbTile, TerrainHzbDepthScale,
};
use prism_world_gpu::planet_terrain_render_graph::{
    PlanetTerrainDrawStage, PlanetTerrainFrame, PlanetTerrainImportedBuffer,
    PlanetTerrainPlanetBounds, PlanetTerrainTarget, PlanetTerrainTargets, PlanetTerrainTileDraw,
};
use prism_world_gpu::planet_terrain_rhi::PlanetTerrainDrawRange;
use prism_world_gpu::{
    FrustumPlane, GpuContext, GpuTerrainCull, TerrainCullBudget, TerrainCullCandidate,
    TerrainCullConfig, TerrainCullRect, TerrainHzbBudget, TerrainHzbChain, TerrainHzbLayout,
    TerrainLodMorphResidency, TerrainLodMorphResidencyBudget, TERRAIN_CULL_DEPTH_FAR,
};
use prism_world_terrain::{CubeFace, TileKey};

/// Level-0 cell extent of the fixture's chain.
const CELLS: u32 = 8;

/// Depth words of the near band the fixture records.
const NEAR_DEPTH: u32 = 10;

/// Depth words of the far band the fixture records.
const FAR_DEPTH: u32 = 900;

/// One word per metre: the fixture's declared metric rate.
const UNITS_PER_METER: f32 = 1.0;

/// Returns a hardware adapter, or `None` when the machine has none.
fn context() -> Option<GpuContext> {
    let acquired = GpuContext::try_headless_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 8,
        ..wgpu::Limits::downlevel_defaults()
    });
    match acquired {
        Ok(Some(context)) if context.evidence().is_hardware() => Some(context),
        Ok(Some(context)) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "a software adapter was selected and PRISM_REQUIRE_GPU=1 forbids skipping: {:?}",
                context.evidence()
            );
            None
        }
        Ok(None) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "no adapter was available and PRISM_REQUIRE_GPU=1 forbids skipping"
            );
            None
        }
        Err(error) => panic!("headless device request failed: {error}"),
    }
}

/// The fixture's level-0 occluder depths: two near rows, then a far band.
fn occluders() -> Vec<u32> {
    let mut words = vec![TERRAIN_CULL_DEPTH_FAR; (CELLS * CELLS) as usize];
    for y in 0..CELLS {
        for x in 0..CELLS {
            let word = if y == 0 { NEAR_DEPTH } else { FAR_DEPTH };
            words[(y * CELLS + x) as usize] = word;
        }
    }
    words
}

fn open_frustum() -> [FrustumPlane; 6] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([-1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, -1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 0.0, 1.0], 100.0),
        FrustumPlane::new([0.0, 0.0, -1.0], 100.0),
    ]
}

/// A distinct level-2 tile per fixture index; level 2 has a 4x4 grid per face,
/// so the four indices never collide.
fn key(index: u32) -> TileKey {
    let Ok(key) = TileKey::new(CubeFace::PositiveZ, 2, index, 0) else {
        return TileKey::root(CubeFace::PositiveZ);
    };
    key
}

/// The four candidates the fixture plans: two over the near row, two over the
/// far band, each with the single level-0 cell that covers it.
fn frame_candidates() -> Vec<PlanetTerrainFrameCandidate> {
    let mut candidates = Vec::new();
    for index in 0..4 {
        let x = f32::from(u16::try_from(index).expect("small"));
        candidates.push(PlanetTerrainFrameCandidate::new(
            key(index),
            [-20.0 + x * 1.5, 0.0, 10.0],
            2.0,
            1,
            1.0,
            f32::INFINITY,
        ));
    }
    candidates.sort_by_key(|candidate| candidate.tile);
    candidates
}

/// The chain rectangles the planner may query: one cell per tile, the near row
/// for the first two and the far band for the rest.
fn chain_rects() -> Vec<PlanetTerrainHzbTile> {
    let mut rects = Vec::new();
    for index in 0..4 {
        let row = if index < 2 { 0 } else { 1 };
        rects.push(PlanetTerrainHzbTile::new(
            key(index),
            [index, row],
            [index, row],
            300.0,
        ));
    }
    rects.sort_by_key(|rect| rect.tile);
    rects
}

/// The cull candidates the device dispatch reads: the same cells, with the
/// packed rect the kernel folds.
fn cull_candidates() -> Vec<TerrainCullCandidate> {
    let mut batch = Vec::new();
    for index in 0..4 {
        let row = if index < 2 { 0 } else { 1 };
        let mut candidate = TerrainCullCandidate::unbounded([0.0, 0.0, 10.0], 2.0);
        candidate.index_count = 6;
        candidate.lod = 1;
        candidate.max_distance = 140.0;
        candidate =
            candidate.with_occluder_rect(TerrainCullRect::new([index, row], [index, row], 300));
        batch.push(candidate);
    }
    batch
}

fn buffer(index: u32, bytes: u64) -> PlanetTerrainImportedBuffer {
    PlanetTerrainImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn target(texture: u32, depth: bool) -> PlanetTerrainTarget {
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
}

fn resident() -> Vec<PlanetTerrainTileDraw> {
    let mut draws = Vec::new();
    for index in 0..4 {
        draws.push(PlanetTerrainTileDraw {
            tile: key(index),
            vertex: buffer(10 + index, 128),
            index: buffer(20 + index, 24),
            range: PlanetTerrainDrawRange {
                key: key(index),
                indices: 0..6,
                vertices: 0..4,
                bytes: 0,
            },
        });
    }
    draws
}

fn plan_input<'a>(
    candidates: &'a [PlanetTerrainFrameCandidate],
    resident: &'a [PlanetTerrainTileDraw],
) -> PlanetTerrainFramePlanInput<'a> {
    PlanetTerrainFramePlanInput {
        extent: Extent3d::new_2d(320, 200),
        targets: PlanetTerrainTargets {
            color: target(30, false),
            depth: target(31, true),
        },
        stage: PlanetTerrainDrawStage {
            pipeline: RenderPipelineId::from_parts(0, 1),
            bind_group: BindGroupId::from_parts(0, 1),
        },
        frame: PlanetTerrainFrame {
            view_projection: buffer(0, 64),
            planet: buffer(1, 32),
            bounds: PlanetTerrainPlanetBounds {
                center: [0.0, 0.0, 0.0],
                radius: 10.0,
            },
            frustum: open_frustum(),
        },
        camera: [0.0, 0.0, 0.0],
        candidates,
        resident,
        selection: PlanetTerrainSelectionPolicy::UNLIMITED,
        limits: PlanetTerrainFrameLimits::DEFAULT,
        seam: PlanetTerrainSeamPolicy::RequireResidency,
    }
}

fn empty_residency() -> TerrainLodMorphResidency {
    TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8))
}

/// Reduces the fixture on the device and returns the words it wrote.
fn device_words(context: &GpuContext) -> Option<Vec<u32>> {
    let occluders = occluders();
    let candidates = cull_candidates();
    let base = [CELLS, CELLS];
    let layout = TerrainHzbLayout::new(base).ok()?;
    let config = TerrainCullConfig {
        max_lod: 2,
        max_screen_error: 4.0,
        occluder_cells: base,
        occlusion: true,
        ..TerrainCullConfig::for_planet([0.0; 3], open_frustum())
    };
    let count = u32::try_from(candidates.len()).ok()?;
    let budget = TerrainCullBudget::for_candidates_and_occluders(count, occluders.len() as u64);
    let hzb_budget = TerrainHzbBudget::for_cells_and_queries(base, count);
    let stage = GpuTerrainCull::new_with_hzb(
        context,
        count,
        occluders.len() as u64,
        layout,
        &budget,
        &hzb_budget,
    )
    .ok()?;
    let packed = config.pack(&candidates, &occluders).ok()?;
    stage.dispatch_packed_hzb_raw(context, &packed).ok()?;
    let readback = stage.readback_chain(context).ok()?;
    Some(readback.words())
}

fn feed<'a>(
    chain: &'a TerrainHzbChain,
    rects: &'a [PlanetTerrainHzbTile],
) -> PlanetTerrainHzbFeed<'a> {
    PlanetTerrainHzbFeed {
        chain,
        depth: TerrainHzbDepthScale::new(UNITS_PER_METER).expect("a positive rate"),
        rendered_frame: 0,
        rendered_camera: [0.0, 0.0, 0.0],
        tiles: rects,
        host: None,
    }
}

#[test]
fn the_frame_plan_consumes_the_words_a_device_reduction_wrote() {
    let Some(context) = context() else {
        return;
    };
    let Some(words) = device_words(&context) else {
        return;
    };
    let layout = TerrainHzbLayout::new([CELLS, CELLS]).expect("legal grid");
    let device = TerrainHzbChain::from_words(layout.clone(), words).expect("word count");
    let twin = TerrainHzbChain::build(layout, &occluders()).expect("host reduction");
    assert_eq!(device.words(), twin.words(), "the device and twin agree");

    let rects = chain_rects();
    let device_feed = feed(&device, &rects);
    let twin_feed = feed(&twin, &rects);
    let candidates = frame_candidates();
    let resident = resident();
    let residency = empty_residency();
    let plan_input = plan_input(&candidates, &resident);

    let planned =
        plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&device_feed));
    assert!(planned.is_ok(), "the device chain is accepted: {planned:?}");
    let Ok(plan) = planned else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Planned);
    assert_eq!(plan.stats.hzb.queries, 4);
    assert_eq!(plan.stats.hzb.answered, 4);
    assert_eq!(
        plan.stats.hzb.occluded, 2,
        "the two tiles over the near row are behind it"
    );
    assert_eq!(plan.stats.hzb.degraded, 0);
    assert_eq!(plan.stats.hzb.level, Some(0), "one cell per rectangle");
    assert_eq!(plan.stats.culled_occlusion, 2);
    assert_eq!(plan.stats.admitted, 2);
    assert!(plan.stats.partitions());

    // The words came from the device, so the plan must not depend on who reduced
    // them: the host twin decides exactly the same frame.
    let twinned = plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&twin_feed));
    assert!(twinned.is_ok(), "the twin chain is accepted: {twinned:?}");
    let Ok(twinned) = twinned else {
        return;
    };
    assert_eq!(plan.stats, twinned.stats);
    assert_eq!(
        plan.selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>(),
        twinned
            .selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_stale_device_chain_is_never_trusted() {
    let Some(context) = context() else {
        return;
    };
    let Some(words) = device_words(&context) else {
        return;
    };
    let layout = TerrainHzbLayout::new([CELLS, CELLS]).expect("legal grid");
    let device = TerrainHzbChain::from_words(layout, words).expect("word count");
    let rects = chain_rects();
    let device_feed = feed(&device, &rects);
    let candidates = frame_candidates();
    let resident = resident();
    let residency = empty_residency();
    let plan_input = plan_input(&candidates, &resident);

    // Frame zero rendered the chain; planning frame four may not reuse it.
    let planned =
        plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 4, Some(&device_feed));
    assert!(planned.is_ok(), "staleness degrades, it does not fail");
    let Ok(plan) = planned else {
        return;
    };
    assert_eq!(plan.stats.hzb.degraded, 4);
    assert_eq!(plan.stats.occlusion_queries, 4);
    assert_eq!(
        plan.stats.culled_occlusion, 0,
        "with no host prior, a stale chain keeps everything"
    );
    assert_eq!(plan.stats.admitted, 4);

    // Degrading is not the same as not asking: the frame still charges its four
    // queries, and everything the frame draws is what a source-free plan draws.
    let plain = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(plain.is_ok(), "the plain planner accepts the fixture");
    let Ok(plain) = plain else {
        return;
    };
    assert_eq!(plan.stats.admitted, plain.stats.admitted);
    assert_eq!(plan.stats.draws, plain.stats.draws);
    assert_eq!(plan.stats.command_count, plain.stats.command_count);
    assert_eq!(plan.stats.buffer_bytes, plain.stats.buffer_bytes);
    assert_eq!(
        plan.selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>(),
        plain
            .selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>()
    );
    assert_eq!(plain.stats.occlusion_queries, 0, "no source, no queries");
}

#[test]
fn two_plans_from_one_device_chain_are_identical() {
    let Some(context) = context() else {
        return;
    };
    let Some(words) = device_words(&context) else {
        return;
    };
    let layout = TerrainHzbLayout::new([CELLS, CELLS]).expect("legal grid");
    let device = TerrainHzbChain::from_words(layout, words).expect("word count");
    let rects = chain_rects();
    let device_feed = feed(&device, &rects);
    let candidates = frame_candidates();
    let resident = resident();
    let residency = empty_residency();
    let plan_input = plan_input(&candidates, &resident);
    let first = plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&device_feed));
    let second = plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&device_feed));
    assert!(first.is_ok() && second.is_ok(), "{first:?} {second:?}");
    let (Ok(first), Ok(second)) = (first, second) else {
        return;
    };
    assert_eq!(first.stats, second.stats);
    assert_eq!(first.outcome, second.outcome);
    assert_eq!(
        first
            .selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>(),
        second
            .selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>()
    );
}
