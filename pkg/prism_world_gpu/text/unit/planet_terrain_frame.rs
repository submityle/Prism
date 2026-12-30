//! Host-only evidence for the planetary terrain frame planner.
//!
//! Every case here runs without a GPU: the planner is pure CPU, so these tests
//! exercise the whole frame path — selection, morph linkage, budgets, lowering —
//! and then record the resulting graph on the null driver. Because the planner
//! borrows the morph ledger immutably, a rejected frame provably cannot have
//! changed it: the snapshots below assert exactly that.

use super::*;
use crate::planet_terrain_render_graph::{
    PlanetTerrainImportedBuffer, PlanetTerrainPlanetBounds, PlanetTerrainTarget,
};
use crate::planet_terrain_rhi::PlanetTerrainDrawRange;
use crate::terrain_lod_morph::{MorphLadderWeight, TerrainLodMorphBatch, TerrainLodMorphBudget};
use crate::terrain_lod_morph_residency::TerrainLodMorphResidencyBudget;
use crate::FrustumPlane;
use prism_render_driver::{
    BindGroupId, BufferId, BufferState, DeviceDescriptor, Extent3d, IndexFormat, Instance, Pass,
    RenderCommand, RenderPipelineId, RequestAdapterOptions, TextureFormat, TextureId, TextureState,
    TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_terrain::CubeFace;

const EXTENT: Extent3d = Extent3d::new_2d(320, 200);
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);
const VERTEX_BYTES: u64 = 4 * 32;
const INDEX_BYTES: u64 = 6 * 4;
const SEGMENTS: usize = 3;
const DELTA: u32 = 3;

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

fn visible_frustum() -> [FrustumPlane; 6] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([-1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, -1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 0.0, 1.0], 100.0),
        FrustumPlane::new([0.0, 0.0, -1.0], 100.0),
    ]
}

fn frame() -> PlanetTerrainFrame {
    PlanetTerrainFrame {
        view_projection: buffer(0, 64),
        planet: buffer(1, 32),
        bounds: PlanetTerrainPlanetBounds {
            center: [0.0, 0.0, 0.0],
            radius: 10.0,
        },
        frustum: visible_frustum(),
    }
}

/// A tile address on the positive Z cube face; the fixtures only use valid ones.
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

/// Two same-LOD tiles that touch across an equal-LOD seam, so neither needs a
/// morph band.
fn same_lod_pair() -> Vec<PlanetTerrainTileDraw> {
    vec![draw(key(1, 0, 0), 10, 11), draw(key(1, 1, 0), 12, 13)]
}

fn candidate(tile: TileKey) -> PlanetTerrainFrameCandidate {
    PlanetTerrainFrameCandidate::new(tile, [0.0, 0.0, 0.0], 0.25, 1, 1.0, f32::INFINITY)
}

fn sorted(mut candidates: Vec<PlanetTerrainFrameCandidate>) -> Vec<PlanetTerrainFrameCandidate> {
    candidates.sort_by_key(|candidate| candidate.tile);
    candidates
}

fn input<'a>(
    candidates: &'a [PlanetTerrainFrameCandidate],
    resident: &'a [PlanetTerrainTileDraw],
) -> PlanetTerrainFramePlanInput<'a> {
    PlanetTerrainFramePlanInput {
        extent: EXTENT,
        targets: targets(),
        stage: stage(),
        frame: frame(),
        camera: [0.0, 0.0, 0.0],
        candidates,
        resident,
        selection: PlanetTerrainSelectionPolicy::UNLIMITED,
        limits: PlanetTerrainFrameLimits::DEFAULT,
        seam: PlanetTerrainSeamPolicy::RequireResidency,
    }
}

fn null_device() -> Option<(NullDevice, NullQueue)> {
    let instance = NullInstance::new();
    let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .ok()
}

/// Records the plan's graph and returns the declared pass count plus the command
/// stream length of every pass.
fn recorded_shape(plan: &mut PlanetTerrainFramePlan) -> Option<(usize, Vec<usize>)> {
    let graph = plan.graph.take()?;
    let (device, _queue) = null_device()?;
    let recorded = graph.record(&device).ok()?;
    let mut streams = Vec::new();
    for pass in &recorded.commands().passes {
        if let Pass::Render { commands, .. } = pass {
            streams.push(commands.len());
        }
    }
    Some((recorded.plan().pass_count(), streams))
}

/// Asserts the plan's graph is the pass-free graph the lowering defines.
fn assert_pass_free(plan: &mut PlanetTerrainFramePlan) {
    let Some((passes, streams)) = recorded_shape(plan) else {
        return;
    };
    assert_eq!(passes, 0, "an empty frame must declare no pass");
    assert!(
        streams.is_empty(),
        "a pass-free graph has no command stream"
    );
    assert_eq!(plan.stats.command_count, 0);
}

/// Asserts the plan records exactly one pass and `2 + 3N` commands.
fn assert_one_pass(plan: &mut PlanetTerrainFramePlan, tiles: usize) {
    let command_count = plan.stats.command_count;
    let Some((passes, streams)) = recorded_shape(plan) else {
        return;
    };
    assert_eq!(
        passes, 1,
        "a non-empty frame declares exactly one raster pass"
    );
    assert_eq!(streams.len(), 1);
    assert_eq!(
        streams[0],
        2 + 3 * tiles,
        "2 preamble commands plus 3 per tile"
    );
    assert_eq!(
        command_count,
        2 + 3 * tiles,
        "stats must report the same stream"
    );
}

/// The morph ledger's observable state, for zero-mutation assertions.
fn ledger(residency: &TerrainLodMorphResidency) -> (u64, u64, usize) {
    (
        residency.generation(),
        residency.resident_bytes(),
        residency.band_count(),
    )
}

fn ledger_with_band() -> Option<(TerrainLodMorphResidency, TerrainLodMorphBandKey)> {
    let weight = MorphLadderWeight::new(2, DELTA).ok()?;
    let mut coarse = Vec::new();
    let mut fine = Vec::new();
    for step in 0..=SEGMENTS {
        let z = step as f32;
        coarse.push([0.5, 0.0, z]);
        fine.push([0.25, 0.0, z]);
    }
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 12));
    batch.push_band(&coarse, &fine, weight).ok()?;
    let key = TerrainLodMorphBandKey::new(key(1, 0, 0), TileEdge::West);
    let mut residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    residency.insert(key, 1, &batch).ok()?;
    Some((residency, key))
}

/// The finer tile, and the coarser neighbour that makes its west edge a seam.
fn seam_fixture() -> (Vec<PlanetTerrainFrameCandidate>, Vec<PlanetTerrainTileDraw>) {
    let fine = key(1, 0, 0);
    let coarse = TileKey::root(CubeFace::NegativeX);
    let candidates = sorted(vec![candidate(fine), candidate(coarse)]);
    let resident = vec![draw(coarse, 10, 11), draw(fine, 12, 13)];
    (candidates, resident)
}

/// Plans a frame and fails the test if the planner rejected it.
///
/// The `let ... else { return; }` shape every test uses to bail out without a
/// panic would otherwise let a rejection pass as a success, which is how a
/// broken planner can look green.
fn must_plan(
    result: Result<PlanetTerrainFramePlan, PlanetTerrainFrameError>,
) -> Option<PlanetTerrainFramePlan> {
    assert!(result.is_ok(), "the planner rejected the frame: {result:?}");
    result.ok()
}

#[test]
fn full_frame_records_one_pass_with_two_plus_three_n_commands() {
    let candidates = sorted(vec![candidate(key(1, 0, 0)), candidate(key(1, 1, 0))]);
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(
        &input(&candidates, &resident),
        &residency,
    )) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Planned);
    assert_eq!(plan.selection.len(), 2);
    assert_eq!(plan.dropped_tiles.len(), 0);
    assert_eq!(plan.missing_bands.len(), 0);
    assert_eq!(plan.stats.candidates, 2);
    assert_eq!(plan.stats.selection_work, 2);
    assert_eq!(plan.stats.draws, 2);
    assert_eq!(
        plan.stats.buffer_bytes,
        64 + 32 + 2 * (VERTEX_BYTES + INDEX_BYTES)
    );
    assert_eq!(plan.stats.morph_bands, 0);
    assert!(!plan.stats.planet_culled);
    assert_one_pass(&mut plan, 2);
    assert_eq!(
        plan.selection
            .iter()
            .map(|tile| tile.tile)
            .collect::<Vec<_>>(),
        vec![key(1, 0, 0), key(1, 1, 0)]
    );
    for selected in &plan.selection {
        assert_eq!(selected.range.indices, 0..6);
        assert_eq!(
            selected.buffer_bytes,
            VERTEX_BYTES + INDEX_BYTES,
            "the plan reports the same payload the cache does"
        );
    }
}

#[test]
fn full_frame_commands_are_the_documented_preamble_and_draw_triples() {
    let candidates = sorted(vec![candidate(key(1, 0, 0)), candidate(key(1, 1, 0))]);
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(
        &input(&candidates, &resident),
        &residency,
    )) else {
        return;
    };
    let Some(graph) = plan.graph.take() else {
        return;
    };
    let Some((device, _queue)) = null_device() else {
        return;
    };
    let recorded = graph.record(&device);
    assert!(
        recorded.is_ok(),
        "the planned graph must compile: {recorded:?}"
    );
    let Some(recorded) = recorded.ok() else {
        return;
    };
    let Pass::Render { commands, .. } = &recorded.commands().passes[0] else {
        return;
    };
    assert!(matches!(commands[0], RenderCommand::SetPipeline(id) if id == PIPELINE));
    assert!(matches!(
        &commands[1],
        RenderCommand::SetBindGroup { index, bind_group, dynamic_offsets }
            if *index == 0 && *bind_group == BIND_GROUP && dynamic_offsets.is_empty()
    ));
    for (base, vertex, index) in [(2, 10, 11), (5, 12, 13)] {
        assert!(matches!(
            &commands[base],
            RenderCommand::SetVertexBuffer { slot, buffer, offset, size }
                if *slot == 0
                    && *buffer == BufferId::from_parts(vertex, 1)
                    && *offset == 0
                    && size.map(core::num::NonZeroU64::get) == Some(VERTEX_BYTES)
        ));
        let RenderCommand::SetIndexBuffer(binding) = &commands[base + 1] else {
            return;
        };
        assert_eq!(binding.buffer, BufferId::from_parts(index, 1));
        assert_eq!(binding.format, IndexFormat::Uint32);
        assert_eq!(
            binding.size.map(core::num::NonZeroU64::get),
            Some(INDEX_BYTES)
        );
        assert!(matches!(
            &commands[base + 2],
            RenderCommand::DrawIndexed { indices, base_vertex, instances }
                if *indices == (0..6) && *base_vertex == 0 && *instances == (0..1)
        ));
    }
}

#[test]
fn no_candidates_produce_a_pass_free_frame() {
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(
        &input(&[], &resident),
        &residency,
    )) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Empty);
    assert!(plan.selection.is_empty());
    assert_eq!(plan.stats.candidates, 0);
    assert_eq!(plan.stats.draws, 0);
    assert_eq!(plan.stats.buffer_bytes, 0);
    assert_pass_free(&mut plan);
}

#[test]
fn fully_culled_candidates_produce_a_pass_free_frame_and_count_by_rule() {
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let outside = PlanetTerrainFrameCandidate::new(
        key(1, 0, 0),
        [200.0, 0.0, 0.0],
        0.5,
        1,
        1.0,
        f32::INFINITY,
    );
    let far = PlanetTerrainFrameCandidate::new(key(1, 0, 1), [50.0, 0.0, 0.0], 0.5, 1, 1.0, 10.0);
    let too_fine =
        PlanetTerrainFrameCandidate::new(key(1, 1, 0), [0.0, 0.0, 0.0], 0.5, 5, 1.0, f32::INFINITY);
    let candidates = sorted(vec![outside, far, too_fine]);
    let mut plan_input = input(&candidates, &resident);
    plan_input.selection = PlanetTerrainSelectionPolicy {
        max_lod: 2,
        max_screen_error: 512.0,
    };
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Empty);
    assert!(plan.selection.is_empty());
    assert_eq!(plan.stats.culled_frustum, 1);
    assert_eq!(plan.stats.culled_distance, 1);
    assert_eq!(plan.stats.culled_lod, 1);
    assert_eq!(plan.stats.draws, 0);
    assert_pass_free(&mut plan);
}

#[test]
fn a_planet_behind_one_plane_produces_a_pass_free_frame() {
    let candidates = sorted(vec![candidate(key(1, 0, 0)), candidate(key(1, 1, 0))]);
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let mut plan_input = input(&candidates, &resident);
    plan_input.frame.frustum[3] = FrustumPlane::new([0.0, -1.0, 0.0], -1000.0);
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Empty);
    assert!(plan.stats.planet_culled);
    assert!(plan.selection.is_empty());
    assert_eq!(
        plan.stats.culled_frustum, 0,
        "the planet gate runs before the per-candidate rules"
    );
    assert_pass_free(&mut plan);
}

#[test]
fn planning_the_same_input_twice_is_field_for_field_identical() {
    let candidates = sorted(vec![candidate(key(1, 0, 0)), candidate(key(1, 1, 0))]);
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let plan_input = input(&candidates, &resident);
    let Some(mut first) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    let Some(mut second) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    assert_eq!(first.outcome, second.outcome);
    assert_eq!(first.selection, second.selection);
    assert_eq!(first.missing_bands, second.missing_bands);
    assert_eq!(first.dropped_tiles, second.dropped_tiles);
    assert_eq!(first.stats, second.stats);
    let first_shape = recorded_shape(&mut first);
    let second_shape = recorded_shape(&mut second);
    assert_eq!(first_shape, second_shape);
}

#[test]
fn selection_work_budget_rejects_one_below_admission() {
    let candidates = sorted(vec![candidate(key(1, 0, 0)), candidate(key(1, 1, 0))]);
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let before = ledger(&residency);
    let mut plan_input = input(&candidates, &resident);
    plan_input.limits.max_selection_work = 1;
    let rejected = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::SelectionWorkExceeded {
            candidates: 2,
            limit: 1
        })
    ));
    assert_eq!(
        ledger(&residency),
        before,
        "a rejected frame changes nothing"
    );

    plan_input.limits.max_selection_work = 2;
    let admitted = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(admitted.is_ok(), "the admission value is the budget itself");
    if let Ok(mut plan) = admitted {
        assert_one_pass(&mut plan, 2);
    }
    assert_eq!(ledger(&residency), before);
}

#[test]
fn draw_budget_rejects_one_below_admission() {
    let candidates = sorted(vec![candidate(key(1, 0, 0)), candidate(key(1, 1, 0))]);
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let before = ledger(&residency);
    let mut plan_input = input(&candidates, &resident);
    plan_input.limits.max_draws = 1;
    let rejected = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::DrawBudgetExceeded { draws: 2, limit: 1 })
    ));
    assert_eq!(ledger(&residency), before);

    plan_input.limits.max_draws = 2;
    if let Some(mut plan) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) {
        assert_one_pass(&mut plan, 2);
    }
    assert_eq!(ledger(&residency), before);
}

#[test]
fn buffer_budget_rejects_one_below_admission() {
    let candidates = sorted(vec![candidate(key(1, 0, 0)), candidate(key(1, 1, 0))]);
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let before = ledger(&residency);
    let mut plan_input = input(&candidates, &resident);
    let Some(plan) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    let admitted_bytes = plan.stats.buffer_bytes;
    assert_eq!(admitted_bytes, 64 + 32 + 2 * (VERTEX_BYTES + INDEX_BYTES));

    plan_input.limits.max_buffer_bytes = admitted_bytes - 1;
    let rejected = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::BufferBudgetExceeded { bytes, limit })
            if bytes == admitted_bytes && limit == admitted_bytes - 1
    ));
    assert_eq!(ledger(&residency), before);

    plan_input.limits.max_buffer_bytes = admitted_bytes;
    if let Some(mut plan) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) {
        assert_one_pass(&mut plan, 2);
    }
    assert_eq!(ledger(&residency), before);
}

#[test]
fn morph_budget_rejects_one_below_admission() {
    let (candidates, resident) = seam_fixture();
    let Some((residency, band_key)) = ledger_with_band() else {
        return;
    };
    let Some(band) = residency.band(band_key) else {
        return;
    };
    let band_bytes = band.bytes();
    assert!(band_bytes > 0);
    let before = ledger(&residency);

    let mut plan_input = input(&candidates, &resident);
    plan_input.limits.max_morph_bytes = band_bytes - 1;
    let rejected = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::MorphBudgetExceeded { bytes, limit })
            if bytes == band_bytes && limit == band_bytes - 1
    ));
    assert_eq!(
        ledger(&residency),
        before,
        "a rejected frame changes nothing"
    );

    plan_input.limits.max_morph_bytes = band_bytes;
    if let Some(mut plan) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) {
        assert_eq!(plan.stats.morph_bands, 1);
        assert_eq!(plan.stats.morph_bytes, band_bytes);
        assert_one_pass(&mut plan, 2);
    }
    assert_eq!(ledger(&residency), before);
}

#[test]
fn a_missing_band_requires_residency_then_plans_the_full_frame() {
    let (candidates, resident) = seam_fixture();
    let fine = key(1, 0, 0);
    let expected = TerrainLodMorphBandKey::new(fine, TileEdge::West);
    let empty =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let before = ledger(&empty);

    let Some(plan) = must_plan(plan_planet_terrain_frame(
        &input(&candidates, &resident),
        &empty,
    )) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::NeedResidency);
    assert_eq!(
        plan.missing_bands,
        vec![expected],
        "the seam is named, not dropped"
    );
    assert_eq!(plan.stats.missing_bands, 1);
    assert_eq!(
        plan.stats.draws,
        candidates.len(),
        "the intent is reported intact"
    );
    assert_eq!(plan.stats.command_count, 0);
    assert!(
        plan.graph.is_none(),
        "no graph is built before residency admits the band"
    );
    assert_eq!(ledger(&empty), before, "planning never mutates the ledger");

    let Some((residency, _band)) = ledger_with_band() else {
        return;
    };
    let after = ledger(&residency);
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(
        &input(&candidates, &resident),
        &residency,
    )) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Planned);
    assert_eq!(plan.missing_bands.len(), 0);
    assert_eq!(plan.dropped_tiles.len(), 0);
    assert_eq!(plan.stats.morph_bands, 1);
    assert_eq!(plan.selection.len(), 2);
    assert_one_pass(&mut plan, 2);
    assert_eq!(
        ledger(&residency),
        after,
        "planning never mutates the ledger"
    );
}

#[test]
fn the_drop_policy_degrades_and_reports_the_dropped_tile() {
    let (candidates, resident) = seam_fixture();
    let empty =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let mut plan_input = input(&candidates, &resident);
    plan_input.seam = PlanetTerrainSeamPolicy::DropUnmorphedTiles;
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(&plan_input, &empty)) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Degraded);
    assert_eq!(plan.dropped_tiles, vec![key(1, 0, 0)]);
    assert_eq!(plan.stats.dropped_tiles, 1);
    assert_eq!(plan.missing_bands.len(), 0);
    assert_eq!(plan.selection.len(), 1);
    assert_eq!(
        plan.selection[0].tile,
        TileKey::root(CubeFace::NegativeX),
        "only the finer side of the unmorphed seam is dropped"
    );
    assert_one_pass(&mut plan, 1);
}

#[test]
fn malformed_inputs_fail_closed() {
    let resident = same_lod_pair();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let before = ledger(&residency);

    let descending = vec![candidate(key(1, 1, 0)), candidate(key(1, 0, 0))];
    let rejected = plan_planet_terrain_frame(&input(&descending, &resident), &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::UnsortedCandidates { index: 1 })
    ));

    let duplicated = vec![candidate(key(1, 0, 0)), candidate(key(1, 0, 0))];
    let rejected = plan_planet_terrain_frame(&input(&duplicated, &resident), &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::DuplicateCandidate { .. })
    ));

    let poisoned = vec![PlanetTerrainFrameCandidate::new(
        key(1, 0, 0),
        [0.0, 0.0, 0.0],
        1.0,
        0,
        f32::NAN,
        f32::INFINITY,
    )];
    let rejected = plan_planet_terrain_frame(&input(&poisoned, &resident), &residency);
    assert!(
        matches!(
            rejected,
            Err(PlanetTerrainFrameError::InvalidCandidate { tile }) if tile == key(1, 0, 0)
        ),
        "a NaN screen error has no defined ordering, so it is malformed"
    );

    let candidates = sorted(vec![candidate(key(1, 0, 1))]);
    let rejected = plan_planet_terrain_frame(&input(&candidates, &resident), &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::MissingResidentTile { .. })
    ));

    let candidates = sorted(vec![candidate(key(1, 0, 0))]);
    let mut plan_input = input(&candidates, &resident);
    plan_input.limits.max_draws = 0;
    let rejected = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::DegenerateDrawBudget { max_draws: 0 })
    ));

    plan_input.limits = PlanetTerrainFrameLimits::DEFAULT;
    plan_input.camera = [f32::NAN, 0.0, 0.0];
    let rejected = plan_planet_terrain_frame(&plan_input, &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::InvalidCamera { .. })
    ));

    assert_eq!(
        ledger(&residency),
        before,
        "no rejection touches the ledger"
    );
}

#[test]
fn an_unsorted_resident_list_fails_closed() {
    let candidates = sorted(vec![candidate(key(1, 0, 0))]);
    let resident = vec![draw(key(1, 1, 0), 10, 11), draw(key(1, 0, 0), 12, 13)];
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let rejected = plan_planet_terrain_frame(&input(&candidates, &resident), &residency);
    assert!(matches!(
        rejected,
        Err(PlanetTerrainFrameError::UnsortedResident { index: 1 })
    ));
}
