//! Host-only evidence for planning a frame against a device hierarchical Z chain.
//!
//! Every case here plans a real frame: same input type, same budgets, same
//! selection rules, same lowering. The only difference from
//! [`crate::planet_terrain_frame::plan_planet_terrain_frame_occluded`] is where
//! the occlusion answer comes from, so the cases that matter are the ones where
//! the two sources disagree — and there the chain must win, because a stale or
//! missing chain is the only thing allowed to fall back to the host prior.

use super::*;
use crate::planet_terrain_hzb::{PlanetTerrainHzbTile, TerrainHzbDepthScale};
use crate::planet_terrain_render_graph::{
    PlanetTerrainImportedBuffer, PlanetTerrainPlanetBounds, PlanetTerrainTarget,
};
use crate::planet_terrain_rhi::PlanetTerrainDrawRange;
use crate::terrain_hzb::{TerrainHzbChain, TerrainHzbLayout, TERRAIN_HZB_DEPTH_FAR};
use crate::terrain_lod_morph_residency::TerrainLodMorphResidencyBudget;
use crate::terrain_occlusion::{
    TerrainOccluderAabb, TerrainOccluderBody, TerrainOcclusionLimits, TerrainTileHeightExtremes,
};
use crate::FrustumPlane;
use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Extent3d, RenderPipelineId, TextureFormat, TextureId,
    TextureState, TextureViewId,
};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_terrain::CubeFace;

const EXTENT: Extent3d = Extent3d::new_2d(320, 200);
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);
const VERTEX_BYTES: u64 = 4 * 32;
const INDEX_BYTES: u64 = 6 * 4;

// ---------------------------------------------------------------------------
// Frame fixtures
// ---------------------------------------------------------------------------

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

fn targets() -> PlanetTerrainTargets {
    PlanetTerrainTargets {
        color: target(20, false),
        depth: target(21, true),
    }
}

fn stage() -> PlanetTerrainDrawStage {
    PlanetTerrainDrawStage {
        pipeline: PIPELINE,
        bind_group: BIND_GROUP,
    }
}

/// A frustum wide enough to contain the wall fixture, and shallow enough on `Z`
/// that a candidate beyond it is still a frustum rejection.
fn occlusion_frustum() -> [FrustumPlane; 6] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], 5000.0),
        FrustumPlane::new([-1.0, 0.0, 0.0], 5000.0),
        FrustumPlane::new([0.0, 1.0, 0.0], 5000.0),
        FrustumPlane::new([0.0, -1.0, 0.0], 5000.0),
        FrustumPlane::new([0.0, 0.0, 1.0], 1000.0),
        FrustumPlane::new([0.0, 0.0, -1.0], 1000.0),
    ]
}

fn occlusion_frame() -> PlanetTerrainFrame {
    PlanetTerrainFrame {
        view_projection: buffer(0, 64),
        planet: buffer(1, 32),
        bounds: PlanetTerrainPlanetBounds {
            center: [0.0, 0.0, 0.0],
            radius: 10.0,
        },
        frustum: occlusion_frustum(),
    }
}

fn key(level: u8, x: u32, y: u32) -> TileKey {
    let Ok(key) = TileKey::new(CubeFace::PositiveZ, level, x, y) else {
        return TileKey::root(CubeFace::PositiveZ);
    };
    key
}

fn draw(tile: TileKey, vertex: u32, index: u32) -> PlanetTerrainTileDraw {
    PlanetTerrainTileDraw {
        tile,
        vertex: buffer(vertex, VERTEX_BYTES),
        index: buffer(index, INDEX_BYTES),
        range: PlanetTerrainDrawRange {
            key: tile,
            indices: 0..6,
            vertices: 0..4,
            bytes: 0,
        },
    }
}

/// The hidden candidate: it sits behind the wall from the camera's point of view.
fn hidden_candidate(tile: TileKey) -> PlanetTerrainFrameCandidate {
    PlanetTerrainFrameCandidate::new(tile, [60.0, -240.0, 640.0], 1.0, 1, 1.0, f32::INFINITY)
}

/// The grazing candidate: its centre looks just *over* the wall.
fn grazing_candidate(tile: TileKey) -> PlanetTerrainFrameCandidate {
    PlanetTerrainFrameCandidate::new(tile, [60.0, -70.0, 700.0], 1.0, 1, 1.0, f32::INFINITY)
}

fn sorted(mut candidates: Vec<PlanetTerrainFrameCandidate>) -> Vec<PlanetTerrainFrameCandidate> {
    candidates.sort_by_key(|candidate| candidate.tile);
    candidates
}

fn empty_residency() -> TerrainLodMorphResidency {
    TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8))
}

fn input_with<'a>(
    candidates: &'a [PlanetTerrainFrameCandidate],
    resident: &'a [PlanetTerrainTileDraw],
    camera: [f32; 3],
    limits: PlanetTerrainFrameLimits,
) -> PlanetTerrainFramePlanInput<'a> {
    PlanetTerrainFramePlanInput {
        extent: EXTENT,
        targets: targets(),
        stage: stage(),
        frame: occlusion_frame(),
        camera,
        candidates,
        resident,
        selection: PlanetTerrainSelectionPolicy::UNLIMITED,
        limits,
        seam: PlanetTerrainSeamPolicy::RequireResidency,
    }
}

fn input<'a>(
    candidates: &'a [PlanetTerrainFrameCandidate],
    resident: &'a [PlanetTerrainTileDraw],
) -> PlanetTerrainFramePlanInput<'a> {
    input_with(
        candidates,
        resident,
        [0.0, 0.0, 0.0],
        PlanetTerrainFrameLimits::DEFAULT,
    )
}

fn must_plan(
    result: Result<PlanetTerrainFramePlan, PlanetTerrainFrameError>,
) -> Option<PlanetTerrainFramePlan> {
    assert!(result.is_ok(), "the planner rejected the frame: {result:?}");
    result.ok()
}

/// The wall fixture's pyramid, or `None` when a helper refuses the fixture.
fn occlusion_pyramid() -> Option<TerrainOcclusionPyramid> {
    let body = TerrainOccluderBody::from_tile_column(
        key(1, 0, 0),
        TerrainOccluderAabb::new([-200.0, -50.0, 100.0], [200.0, 0.0, 400.0]),
        TerrainTileHeightExtremes::new(-50.0, 0.0),
        200.0,
    )
    .ok()?;
    TerrainOcclusionPyramid::build([0.0, 0.0, 0.0], &[body], TerrainOcclusionLimits::DEFAULT).ok()
}

// ---------------------------------------------------------------------------
// Chain fixtures
// ---------------------------------------------------------------------------

/// Eight word per metre, the rate every case below declares.
fn scale() -> Option<TerrainHzbDepthScale> {
    TerrainHzbDepthScale::new(8.0)
}

/// A 2x2 chain whose four level-0 cells hold `depths`.
fn small_chain(depths: [u32; 4]) -> Option<TerrainHzbChain> {
    let layout = TerrainHzbLayout::new([2, 2]).ok()?;
    TerrainHzbChain::build(layout, &depths).ok()
}

/// An 8x8 chain whose every cell holds `depth`.
fn flat_chain(depth: u32) -> Option<TerrainHzbChain> {
    let layout = TerrainHzbLayout::new([8, 8]).ok()?;
    TerrainHzbChain::build(layout, &[depth; 64]).ok()
}

fn rect(tile: TileKey, min: [u32; 2], max: [u32; 2], nearest_meters: f32) -> PlanetTerrainHzbTile {
    PlanetTerrainHzbTile::new(tile, min, max, nearest_meters)
}

fn feed<'a>(
    chain: &'a TerrainHzbChain,
    tiles: &'a [PlanetTerrainHzbTile],
    host: Option<&'a TerrainOcclusionPyramid>,
    depth: TerrainHzbDepthScale,
) -> PlanetTerrainHzbFeed<'a> {
    PlanetTerrainHzbFeed {
        chain,
        depth,
        rendered_frame: 0,
        rendered_camera: [0.0, 0.0, 0.0],
        tiles,
        host,
    }
}

/// The two-tile fixture: a hidden tile over cell `[0, 0]` and a grazing tile over
/// cell `[1, 0]`, both from a chain rendered by frame zero.
fn wall_rects() -> [PlanetTerrainHzbTile; 2] {
    [
        rect(key(1, 0, 0), [0, 0], [0, 0], 680.0),
        rect(key(1, 0, 1), [1, 0], [1, 0], 700.0),
    ]
}

fn wall_candidates() -> Vec<PlanetTerrainFrameCandidate> {
    sorted(vec![
        hidden_candidate(key(1, 0, 0)),
        grazing_candidate(key(1, 0, 1)),
    ])
}

fn wall_resident() -> Vec<PlanetTerrainTileDraw> {
    vec![draw(key(1, 0, 0), 10, 11), draw(key(1, 0, 1), 12, 13)]
}

// ---------------------------------------------------------------------------
// Agreement and disagreement with the host prior
// ---------------------------------------------------------------------------

#[test]
fn hzb_and_host_prior_agree_on_the_hidden_and_grazing_tiles() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    // Cell [0, 0] holds the wall at 200 m, cell [1, 0] holds nothing.
    let Some(chain) = small_chain([
        1600,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Planned);
    assert_eq!(plan.stats.candidates, 2);
    assert_eq!(plan.stats.culled_occlusion, 1);
    assert_eq!(plan.stats.admitted, 1);
    assert_eq!(plan.stats.occluders, 1);
    assert_eq!(
        plan.stats.occlusion_queries, 2,
        "one query per candidate that survives every earlier rule"
    );
    assert_eq!(plan.stats.hzb.queries, 2);
    assert_eq!(plan.stats.hzb.answered, 2);
    assert_eq!(plan.stats.hzb.occluded, 1);
    assert_eq!(
        plan.stats.hzb.degraded, 0,
        "a fresh chain answers both tiles"
    );
    assert_eq!(
        plan.stats.hzb.level,
        Some(0),
        "a one-cell rectangle is answered at level zero"
    );
    assert!(plan.stats.partitions());
    assert_eq!(
        plan.selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>(),
        vec![key(1, 0, 1)],
        "the tile that looks over the wall must survive"
    );
    assert_eq!(plan.stats.command_count, 2 + 3);
}

#[test]
fn a_chain_that_rendered_nothing_keeps_the_tile_the_host_prior_culls() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    // The chain saw no geometry in either cell: the wall is simply not in the
    // previous frame's depth, so nothing can be proven behind it.
    let Some(chain) = small_chain([TERRAIN_HZB_DEPTH_FAR; 4]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(device) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(
        device.stats.culled_occlusion, 0,
        "the chain is authoritative: an empty cell proves nothing is hidden"
    );
    assert_eq!(device.stats.admitted, 2);
    assert_eq!(device.stats.hzb.answered, 2);
    assert_eq!(device.stats.hzb.occluded, 0);
    assert_eq!(
        device.stats.hzb.degraded, 0,
        "both tiles were answered, so nothing degraded"
    );
    assert!(device.stats.partitions());
    // The conservative counterexample: the host prior alone would have culled the
    // hidden tile. Only the chain's own answer is allowed to keep it.
    let Some(host) = must_plan(plan_planet_terrain_frame_occluded(
        &plan_input,
        &residency,
        Some(&pyramid),
    )) else {
        return;
    };
    assert_eq!(host.stats.culled_occlusion, 1);
    assert_eq!(host.stats.hzb, PlanetTerrainHzbStats::default());
    assert_eq!(host.stats.admitted, 1);
}

#[test]
fn a_stale_chain_degrades_to_the_host_prior() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([
        1600,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    // The chain was rendered by frame zero; frame five may not reuse it.
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        5,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.stats.hzb.queries, 0, "a stale chain is never queried");
    assert_eq!(plan.stats.hzb.answered, 0);
    assert_eq!(
        plan.stats.hzb.degraded, 2,
        "every candidate falls back to the host prior"
    );
    assert_eq!(plan.stats.hzb.occluded, 0, "the chain proved nothing");
    assert_eq!(
        plan.stats.culled_occlusion, 1,
        "the fallback still culls what the host prior proves"
    );
    assert_eq!(plan.stats.admitted, 1);
    assert!(plan.stats.partitions());
    assert_eq!(plan.stats.command_count, 2 + 3);
}

#[test]
fn a_chain_rendered_from_another_camera_degrades_instead_of_failing() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([1600, TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_DEPTH_FAR, 0]) else {
        return;
    };
    let rects = wall_rects();
    let mut feed = feed(&chain, &rects, Some(&pyramid), depth);
    feed.rendered_camera = [0.0, 0.0, 1.0];
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert!(
        plan.stats.hzb.degraded == 2,
        "a moved camera makes the chain stale, not wrong"
    );
    assert_eq!(plan.stats.hzb.queries, 0);
    assert_eq!(plan.stats.culled_occlusion, 1, "the host prior answers");
}

#[test]
fn a_stale_chain_without_a_host_prior_culls_nothing() {
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([
        1600,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, None, depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        2,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.stats.hzb.degraded, 2);
    assert_eq!(
        plan.stats.culled_occlusion, 0,
        "with no prior to fall back to, a stale chain keeps everything"
    );
    assert_eq!(plan.stats.admitted, 2);
    assert_eq!(plan.stats.command_count, 2 + 3 * 2);
    assert!(plan.stats.partitions());
}

#[test]
fn a_tile_without_a_rectangle_degrades_to_the_host_prior() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([
        1600,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    // Only the hidden tile has a rectangle: the grazing tile is not in the chain.
    let rects = [rect(key(1, 0, 0), [0, 0], [0, 0], 680.0)];
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.stats.hzb.queries, 1);
    assert_eq!(plan.stats.hzb.answered, 1);
    assert_eq!(plan.stats.hzb.degraded, 1);
    assert_eq!(plan.stats.hzb.occluded, 1);
    assert_eq!(plan.stats.culled_occlusion, 1);
    assert_eq!(plan.stats.admitted, 1);
}

// ---------------------------------------------------------------------------
// Level reporting and conversion conservation
// ---------------------------------------------------------------------------

#[test]
fn the_coarsest_rectangle_reports_the_level_that_answered_it() {
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = flat_chain(100) else {
        return;
    };
    // A 5x5 cell rectangle is 25 cells at level zero, 9 at level one and 4 at
    // level two, so only level two can answer it.
    let rects = [rect(key(1, 0, 0), [0, 0], [4, 4], 640.0)];
    let feed = feed(&chain, &rects, None, depth);
    let candidates = sorted(vec![hidden_candidate(key(1, 0, 0))]);
    let resident = vec![draw(key(1, 0, 0), 10, 11)];
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.stats.hzb.answered, 1);
    assert_eq!(plan.stats.hzb.occluded, 1);
    assert_eq!(plan.stats.hzb.level, Some(2));
    assert_eq!(plan.stats.culled_occlusion, 1);
}

#[test]
fn the_reported_level_is_the_finest_level_that_proved_anything() {
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = flat_chain(100) else {
        return;
    };
    let rects = [
        rect(key(1, 0, 0), [0, 0], [4, 4], 640.0),
        rect(key(1, 0, 1), [5, 5], [5, 5], 700.0),
    ];
    let feed = feed(&chain, &rects, None, depth);
    let candidates = sorted(vec![
        hidden_candidate(key(1, 0, 0)),
        grazing_candidate(key(1, 0, 1)),
    ]);
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.stats.hzb.answered, 2);
    assert_eq!(plan.stats.hzb.occluded, 2);
    assert_eq!(
        plan.stats.hzb.level,
        Some(0),
        "the finest level used in the frame is the one reported"
    );
}

#[test]
fn the_floored_depth_word_is_what_keeps_an_equally_near_tile() {
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([
        8,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    // A tile whose nearest surface is 1.1 m away: 8.8 words floor to 8, exactly
    // the depth the cell holds, so the cell is not strictly behind the tile.
    let rects = [rect(key(1, 0, 0), [0, 0], [0, 0], 1.1)];
    let feed = feed(&chain, &rects, None, depth);
    let near = PlanetTerrainFrameCandidate::new(
        key(1, 0, 0),
        [0.0, 0.0, 1.1],
        0.25,
        1,
        1.0,
        f32::INFINITY,
    );
    let candidates = sorted(vec![near]);
    let resident = vec![draw(key(1, 0, 0), 10, 11)];
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.stats.hzb.answered, 1);
    assert_eq!(
        plan.stats.culled_occlusion, 0,
        "an equally near surface must not be culled"
    );
    assert_eq!(plan.stats.admitted, 1);
    // The counterexample: had the conversion rounded up, the same cell would have
    // been proven strictly behind the tile and the tile would have vanished.
    assert!(
        chain
            .occludes([0, 0], [0, 0], depth.depth_word(1.1) + 1)
            .occluded,
        "one word of upward bias is enough to cull the tile"
    );
}

// ---------------------------------------------------------------------------
// Budgets, determinism, empty frames and malformed feeds
// ---------------------------------------------------------------------------

#[test]
fn the_query_budget_rejects_one_below_the_candidates_it_queries() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([
        1600,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    for limit in [1_usize, 0] {
        let limits = PlanetTerrainFrameLimits {
            max_occlusion_queries: limit,
            ..PlanetTerrainFrameLimits::DEFAULT
        };
        let plan_input = input_with(&candidates, &resident, [0.0, 0.0, 0.0], limits);
        let planned = plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&feed));
        let expected = PlanetTerrainFrameError::OcclusionQueryBudgetExceeded {
            queries: limit + 1,
            limit,
        };
        assert_eq!(
            planned.err(),
            Some(expected),
            "a budget of {limit} must reject the query it cannot afford"
        );
    }
}

#[test]
fn planning_the_same_hzb_frame_twice_is_field_for_field_identical() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([
        1600,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
        TERRAIN_HZB_DEPTH_FAR,
    ]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(first) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    let Some(second) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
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

#[test]
fn an_empty_frame_with_a_chain_is_pass_free() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([1600, TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_DEPTH_FAR, 0]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates: Vec<PlanetTerrainFrameCandidate> = Vec::new();
    let resident: Vec<PlanetTerrainTileDraw> = Vec::new();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        Some(&feed),
    )) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Empty);
    assert_eq!(plan.stats.command_count, 0);
    assert_eq!(plan.stats.hzb, PlanetTerrainHzbStats::default());
    assert_eq!(plan.stats.occlusion_queries, 0);
    assert!(plan.stats.partitions());
}

#[test]
fn without_a_feed_the_hzb_entry_point_is_the_plain_planner() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);
    let Some(plain) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    let Some(none) = must_plan(plan_planet_terrain_frame_with_hzb(
        &plan_input,
        &residency,
        1,
        None,
    )) else {
        return;
    };
    assert_eq!(plain.stats, none.stats);
    assert_eq!(plain.stats.occlusion_queries, 0);
    assert_eq!(plain.stats.occluders, 0);
    assert_eq!(none.stats.admitted, 2, "nothing is culled without a source");
    assert_eq!(pyramid.occluders(), 1);
}

#[test]
fn malformed_feeds_fail_closed() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([1600, 800, TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_DEPTH_FAR]) else {
        return;
    };
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input(&candidates, &resident);

    let unsorted = [
        rect(key(1, 0, 1), [1, 0], [1, 0], 700.0),
        rect(key(1, 0, 0), [0, 0], [0, 0], 680.0),
    ];
    let feed_unsorted = feed(&chain, &unsorted, Some(&pyramid), depth);
    assert_eq!(
        plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&feed_unsorted)).err(),
        Some(PlanetTerrainFrameError::UnsortedHzbTiles { index: 1 })
    );

    let duplicate = [
        rect(key(1, 0, 0), [0, 0], [0, 0], 680.0),
        rect(key(1, 0, 0), [1, 0], [1, 0], 700.0),
    ];
    let feed_duplicate = feed(&chain, &duplicate, Some(&pyramid), depth);
    assert_eq!(
        plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&feed_duplicate)).err(),
        Some(PlanetTerrainFrameError::DuplicateHzbTile { tile: key(1, 0, 0) })
    );

    let reversed = [PlanetTerrainHzbTile::new(
        key(1, 0, 0),
        [2, 0],
        [1, 0],
        680.0,
    )];
    let feed_reversed = feed(&chain, &reversed, Some(&pyramid), depth);
    assert_eq!(
        plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&feed_reversed)).err(),
        Some(PlanetTerrainFrameError::InvalidHzbTile { tile: key(1, 0, 0) })
    );

    let not_a_number = [PlanetTerrainHzbTile::new(
        key(1, 0, 0),
        [0, 0],
        [0, 0],
        f32::NAN,
    )];
    let feed_nan = feed(&chain, &not_a_number, Some(&pyramid), depth);
    assert_eq!(
        plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&feed_nan)).err(),
        Some(PlanetTerrainFrameError::InvalidHzbTile { tile: key(1, 0, 0) })
    );
}

#[test]
fn a_host_prior_built_for_another_camera_is_still_rejected() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let Some(depth) = scale() else {
        return;
    };
    let Some(chain) = small_chain([1600, TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_DEPTH_FAR, 0]) else {
        return;
    };
    let rects = wall_rects();
    let feed = feed(&chain, &rects, Some(&pyramid), depth);
    let candidates = wall_candidates();
    let resident = wall_resident();
    let residency = empty_residency();
    let plan_input = input_with(
        &candidates,
        &resident,
        [0.0, 0.0, 1.0],
        PlanetTerrainFrameLimits::DEFAULT,
    );
    assert_eq!(
        plan_planet_terrain_frame_with_hzb(&plan_input, &residency, 1, Some(&feed)).err(),
        Some(PlanetTerrainFrameError::OcclusionCameraMismatch {
            pyramid: [0.0, 0.0, 0.0],
            camera: [0.0, 0.0, 1.0],
        }),
        "a prior built for another camera is a contradiction, not staleness"
    );
}
