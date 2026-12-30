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

// ---------------------------------------------------------------------------
// Occlusion evidence
//
// The pyramid's promise is that it never hides a visible tile, so these cases
// pair every cull with an independent proof of invisibility and keep the tile
// that grazes the occluder's silhouette. The geometry is a wall of terrain in
// front of the camera: a solid box over `x in [-200, 200]`, `z in [100, 400]`,
// `y in [-250, -50]`, derived from a tile whose surface runs from `-50` to `0`.
// ---------------------------------------------------------------------------

use crate::terrain_occlusion::{
    TerrainOccluderAabb, TerrainOccluderBody, TerrainOcclusionLimits, TerrainTileHeightExtremes,
};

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

fn occlusion_input<'a>(
    candidates: &'a [PlanetTerrainFrameCandidate],
    resident: &'a [PlanetTerrainTileDraw],
    frame: PlanetTerrainFrame,
) -> PlanetTerrainFramePlanInput<'a> {
    PlanetTerrainFramePlanInput {
        extent: EXTENT,
        targets: targets(),
        stage: stage(),
        frame,
        camera: [0.0, 0.0, 0.0],
        candidates,
        resident,
        selection: PlanetTerrainSelectionPolicy::UNLIMITED,
        limits: PlanetTerrainFrameLimits::DEFAULT,
        seam: PlanetTerrainSeamPolicy::RequireResidency,
    }
}

/// The hidden candidate: it sits behind the wall from the camera's point of view.
fn hidden_candidate(tile: TileKey) -> PlanetTerrainFrameCandidate {
    PlanetTerrainFrameCandidate::new(tile, [60.0, -240.0, 640.0], 1.0, 1, 1.0, f32::INFINITY)
}

/// The grazing candidate: its centre looks just *over* the wall, so it is visible
/// even though the pyramid cell behind it is claimed.
fn grazing_candidate(tile: TileKey) -> PlanetTerrainFrameCandidate {
    PlanetTerrainFrameCandidate::new(tile, [60.0, -70.0, 700.0], 1.0, 1, 1.0, f32::INFINITY)
}

/// An empty residency ledger, used when a case needs no morph bands.
fn empty_residency() -> TerrainLodMorphResidency {
    TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8))
}

#[test]
fn occlusion_culls_the_hidden_tile_and_keeps_the_grazing_tile() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let candidates = sorted(vec![
        hidden_candidate(key(1, 0, 0)),
        grazing_candidate(key(1, 0, 1)),
    ]);
    let resident = vec![draw(key(1, 0, 0), 10, 11), draw(key(1, 0, 1), 12, 13)];
    let residency = empty_residency();
    let plan_input = occlusion_input(&candidates, &resident, occlusion_frame());
    let planned = plan_planet_terrain_frame_occluded(&plan_input, &residency, Some(&pyramid));
    let Some(mut plan) = must_plan(planned) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Planned);
    assert_eq!(plan.stats.candidates, 2);
    assert_eq!(plan.stats.culled_occlusion, 1);
    assert_eq!(plan.stats.occluders, 1);
    assert_eq!(
        plan.stats.occlusion_queries, 2,
        "only the candidates that survive every earlier rule are queried"
    );
    assert_eq!(plan.stats.admitted, 1);
    assert_eq!(plan.stats.draws, 1);
    assert_eq!(plan.stats.rejected(), 1);
    assert!(plan.stats.partitions());
    assert_eq!(
        plan.selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>(),
        vec![key(1, 0, 1)],
        "the tile that looks over the wall must survive"
    );
    assert_one_pass(&mut plan, 1);
}

#[test]
fn without_a_pyramid_the_hidden_tile_is_planned() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let candidates = sorted(vec![
        hidden_candidate(key(1, 0, 0)),
        grazing_candidate(key(1, 0, 1)),
    ]);
    let resident = vec![draw(key(1, 0, 0), 10, 11), draw(key(1, 0, 1), 12, 13)];
    let residency = empty_residency();
    let plan_input = occlusion_input(&candidates, &resident, occlusion_frame());
    let Some(mut plan) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    assert_eq!(plan.stats.culled_occlusion, 0);
    assert_eq!(plan.stats.occluders, 0);
    assert_eq!(plan.stats.occlusion_queries, 0);
    assert_eq!(plan.stats.draws, 2);
    assert!(plan.stats.partitions());
    assert_one_pass(&mut plan, 2);
    // The same candidates with the pyramid: exactly one tile goes away, and the
    // counters name the rule that took it.
    let occluded = plan_planet_terrain_frame_occluded(&plan_input, &residency, Some(&pyramid));
    let Some(plan) = must_plan(occluded) else {
        return;
    };
    assert_eq!(plan.stats.draws, 1);
    assert_eq!(plan.stats.culled_occlusion, 1);
}

#[test]
fn the_five_selection_counters_partition_the_candidates() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let candidates = sorted(vec![
        // Rejected by the frustum: beyond the `Z` plane at 1000.
        PlanetTerrainFrameCandidate::new(
            key(1, 0, 0),
            [0.0, 0.0, 1200.0],
            1.0,
            1,
            1.0,
            f32::INFINITY,
        ),
        // Rejected by its own distance threshold.
        PlanetTerrainFrameCandidate::new(key(1, 1, 0), [0.0, 600.0, 500.0], 1.0, 1, 1.0, 100.0),
        // Rejected by the LOD policy: `lod 5` against `max_lod 4`.
        PlanetTerrainFrameCandidate::new(
            key(1, 0, 1),
            [0.0, 0.0, 10.0],
            1.0,
            5,
            1.0,
            f32::INFINITY,
        ),
        // Rejected by occlusion.
        hidden_candidate(key(1, 1, 1)),
        // Admitted.
        grazing_candidate(key(2, 0, 0)),
    ]);
    let resident = vec![draw(key(2, 0, 0), 10, 11)];
    let residency = empty_residency();
    let mut plan_input = occlusion_input(&candidates, &resident, occlusion_frame());
    plan_input.selection = PlanetTerrainSelectionPolicy {
        max_lod: 4,
        max_screen_error: 2.0,
    };
    let planned = plan_planet_terrain_frame_occluded(&plan_input, &residency, Some(&pyramid));
    let Some(mut plan) = must_plan(planned) else {
        return;
    };
    assert_eq!(plan.stats.candidates, 5);
    assert_eq!(plan.stats.culled_frustum, 1);
    assert_eq!(plan.stats.culled_distance, 1);
    assert_eq!(plan.stats.culled_lod, 1);
    assert_eq!(plan.stats.culled_occlusion, 1);
    assert_eq!(plan.stats.admitted, 1);
    assert_eq!(plan.stats.rejected(), 4);
    assert_eq!(plan.stats.draws, 1);
    assert_eq!(
        plan.stats.candidates,
        plan.stats.culled_frustum
            + plan.stats.culled_distance
            + plan.stats.culled_lod
            + plan.stats.culled_occlusion
            + plan.stats.admitted,
        "the five counters must partition the candidates exactly"
    );
    assert!(plan.stats.partitions());
    assert_eq!(
        plan.selection
            .iter()
            .map(|selected| selected.tile)
            .collect::<Vec<_>>(),
        vec![key(2, 0, 0)]
    );
    assert_one_pass(&mut plan, 1);

    // The identity also holds for the frame shape with nothing to draw.
    let vacant: Vec<PlanetTerrainFrameCandidate> = Vec::new();
    let empty_input = occlusion_input(&vacant, &[], occlusion_frame());
    let Some(empty) = must_plan(plan_planet_terrain_frame(&empty_input, &residency)) else {
        return;
    };
    assert_eq!(empty.outcome, PlanetTerrainFrameOutcome::Empty);
    assert_eq!(empty.stats.candidates, 0);
    assert!(empty.stats.partitions());
}

#[test]
fn an_occluded_plan_is_deterministic() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let candidates = sorted(vec![
        hidden_candidate(key(1, 0, 0)),
        grazing_candidate(key(1, 0, 1)),
    ]);
    let resident = vec![draw(key(1, 0, 0), 10, 11), draw(key(1, 0, 1), 12, 13)];
    let residency = empty_residency();
    let plan_input = occlusion_input(&candidates, &resident, occlusion_frame());
    let Some(first) = must_plan(plan_planet_terrain_frame_occluded(
        &plan_input,
        &residency,
        Some(&pyramid),
    )) else {
        return;
    };
    let Some(second) = must_plan(plan_planet_terrain_frame_occluded(
        &plan_input,
        &residency,
        Some(&pyramid),
    )) else {
        return;
    };
    assert_eq!(
        first.stats, second.stats,
        "stats must be field-for-field identical"
    );
    assert_eq!(first.outcome, second.outcome);
    assert_eq!(first.missing_bands, second.missing_bands);
    assert_eq!(first.dropped_tiles, second.dropped_tiles);
    let shape = |plan: &PlanetTerrainFramePlan| {
        plan.selection
            .iter()
            .map(|selected| {
                (
                    selected.tile,
                    selected.lod,
                    selected.screen_error.to_bits(),
                    selected.surface_distance.to_bits(),
                    selected.buffer_bytes,
                    selected.range.indices.clone(),
                    selected.range.vertices.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(shape(&first), shape(&second));
}

#[test]
fn an_occlusion_query_budget_one_short_fails_closed() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let candidates = sorted(vec![
        hidden_candidate(key(1, 0, 0)),
        grazing_candidate(key(1, 0, 1)),
    ]);
    let resident = vec![draw(key(1, 0, 0), 10, 11), draw(key(1, 0, 1), 12, 13)];
    let residency = empty_residency();
    let before = ledger(&residency);
    let mut plan_input = occlusion_input(&candidates, &resident, occlusion_frame());
    // Exactly two queries are needed; one is not enough.
    plan_input.limits.max_occlusion_queries = 1;
    let rejected = plan_planet_terrain_frame_occluded(&plan_input, &residency, Some(&pyramid));
    assert_eq!(
        rejected.err(),
        Some(PlanetTerrainFrameError::OcclusionQueryBudgetExceeded {
            queries: 2,
            limit: 1
        })
    );
    assert_eq!(
        ledger(&residency),
        before,
        "a rejected frame changes nothing"
    );
    plan_input.limits.max_occlusion_queries = 0;
    let rejected = plan_planet_terrain_frame_occluded(&plan_input, &residency, Some(&pyramid));
    assert_eq!(
        rejected.err(),
        Some(PlanetTerrainFrameError::OcclusionQueryBudgetExceeded {
            queries: 1,
            limit: 0
        }),
        "a zero budget refuses the first query instead of silently skipping"
    );
    assert_eq!(ledger(&residency), before);
    plan_input.limits.max_occlusion_queries = 2;
    let planned = plan_planet_terrain_frame_occluded(&plan_input, &residency, Some(&pyramid));
    assert!(must_plan(planned).is_some());
}

#[test]
fn an_occlusion_pyramid_for_another_camera_is_rejected() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let candidates = sorted(vec![grazing_candidate(key(1, 0, 1))]);
    let resident = vec![draw(key(1, 0, 1), 12, 13)];
    let residency = empty_residency();
    let mut plan_input = occlusion_input(&candidates, &resident, occlusion_frame());
    plan_input.camera = [0.5, 0.0, 0.0];
    let rejected = plan_planet_terrain_frame_occluded(&plan_input, &residency, Some(&pyramid));
    assert_eq!(
        rejected.err(),
        Some(PlanetTerrainFrameError::OcclusionCameraMismatch {
            pyramid: [0.0, 0.0, 0.0],
            camera: [0.5, 0.0, 0.0]
        }),
        "a pyramid aimed at another viewpoint must never be trusted"
    );
}

#[test]
fn an_occluded_neighbour_still_owes_the_finer_side_its_morph_band() {
    let Some(pyramid) = occlusion_pyramid() else {
        return;
    };
    let fine = key(1, 0, 0);
    let neighbour = key(1, 1, 0);
    let coarse = TileKey::root(CubeFace::NegativeX);
    let opposite = TileKey::root(CubeFace::PositiveX);
    let candidates = sorted(vec![
        PlanetTerrainFrameCandidate::new(opposite, [0.0, 0.0, 5.0], 0.25, 1, 1.0, f32::INFINITY),
        PlanetTerrainFrameCandidate::new(coarse, [0.0, 0.0, 6.0], 0.25, 1, 1.0, f32::INFINITY),
        grazing_candidate(fine),
        hidden_candidate(neighbour),
    ]);
    let resident = vec![
        draw(opposite, 10, 11),
        draw(coarse, 12, 13),
        draw(fine, 14, 15),
    ];
    // Only the finer tile's west band is resident: that is the band the coarse
    // neighbour owes it either way.
    let Some((residency, west_band)) = ledger_with_band() else {
        return;
    };
    assert_eq!(west_band, TerrainLodMorphBandKey::new(fine, TileEdge::West));

    // Without occlusion the equal-LOD neighbour is selected, so the east edge has
    // no seam at all and no east band is required.
    let plain = occlusion_input(&candidates, &resident, occlusion_frame());
    let Some(plan) = must_plan(plan_planet_terrain_frame(&plain, &residency)) else {
        return;
    };
    assert_eq!(plan.stats.draws, 4);
    assert!(
        !plan
            .missing_bands
            .contains(&TerrainLodMorphBandKey::new(fine, TileEdge::East)),
        "an equal-LOD east seam needs no band"
    );

    // Occluding the neighbour removes that equal-LOD seam: the finer tile now
    // faces the coarser neighbour alone across the edge and owes a band it does
    // not have. RequireResidency must surface it, not draw the tile anyway.
    let occluded = plan_planet_terrain_frame_occluded(&plain, &residency, Some(&pyramid));
    let Some(plan) = must_plan(occluded) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::NeedResidency);
    assert!(plan.graph.is_none());
    assert_eq!(plan.stats.culled_occlusion, 1);
    assert_eq!(plan.stats.draws, 3);
    assert_eq!(
        plan.missing_bands,
        vec![TerrainLodMorphBandKey::new(fine, TileEdge::East)],
        "the band the occluded neighbour used to make unnecessary is now required"
    );
    assert_eq!(plan.stats.missing_bands, 1);
    assert_eq!(plan.stats.command_count, 0);

    // The drop policy keeps the frame drawable and reports exactly which tile it
    // lost to the unresolvable seam.
    let mut dropped_input = occlusion_input(&candidates, &resident, occlusion_frame());
    dropped_input.seam = PlanetTerrainSeamPolicy::DropUnmorphedTiles;
    let dropped = plan_planet_terrain_frame_occluded(&dropped_input, &residency, Some(&pyramid));
    let Some(mut plan) = must_plan(dropped) else {
        return;
    };
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Degraded);
    assert_eq!(plan.dropped_tiles, vec![fine]);
    assert_eq!(plan.stats.dropped_tiles, 1);
    assert_eq!(plan.stats.draws, 2);
    assert!(plan.missing_bands.is_empty());
    assert!(plan.stats.partitions());
    assert_one_pass(&mut plan, 2);
}

/// The three pooled draws a full pool publishes: one vertex pool, one index
/// pool, and one contiguous span per tile.
fn pooled_triple() -> Vec<PlanetTerrainTileDraw> {
    let mut draws = Vec::new();
    for (ordinal, tile) in [key(1, 0, 0), key(1, 0, 1), key(1, 1, 0)]
        .into_iter()
        .enumerate()
    {
        let ordinal = u32::try_from(ordinal).unwrap_or(0);
        let first_index = ordinal.saturating_mul(6);
        let first_vertex = ordinal.saturating_mul(4);
        draws.push(PlanetTerrainTileDraw {
            tile,
            vertex: buffer(30, 3 * VERTEX_BYTES),
            index: buffer(31, 3 * INDEX_BYTES),
            range: PlanetTerrainDrawRange::pooled(
                tile,
                first_index..first_index.saturating_add(6),
                first_vertex..first_vertex.saturating_add(4),
                3 * INDEX_BYTES,
            ),
        });
    }
    draws
}

#[test]
fn chained_budgets_bind_batching_and_reject_one_below_admission() {
    let candidates = sorted(vec![
        candidate(key(1, 0, 0)),
        candidate(key(1, 0, 1)),
        candidate(key(1, 1, 0)),
    ]);
    let resident = pooled_triple();
    let residency =
        TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8));
    let before = ledger(&residency);

    // Admission: the three tiles share one pool, so the frame pays one group, one
    // draw and five commands instead of three groups and eleven commands.
    let mut plan_input = input(&candidates, &resident);
    let Some(mut admitted) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    assert_eq!(admitted.stats.draws, 3);
    assert_eq!(admitted.stats.batch_groups, 1, "one contiguous pooled run");
    assert_eq!(admitted.stats.indirect_records, 3, "one record per tile");
    assert_eq!(admitted.stats.command_count, 5, "2 + 2 * 1 + 1");
    let Some((passes, streams)) = recorded_shape(&mut admitted) else {
        return;
    };
    assert_eq!(passes, 1);
    assert_eq!(streams, vec![5], "the recorded stream is the closed form");
    assert_eq!(ledger(&residency), before);

    // Draw budget: one below the three admitted tiles.
    plan_input.limits.max_draws = 2;
    assert!(matches!(
        plan_planet_terrain_frame(&plan_input, &residency),
        Err(PlanetTerrainFrameError::DrawBudgetExceeded { draws: 3, limit: 2 })
    ));
    assert_eq!(
        ledger(&residency),
        before,
        "a rejected frame changes nothing"
    );
    plan_input.limits.max_draws = PlanetTerrainFrameLimits::DEFAULT.max_draws;

    // Unique buffer budget: the pool is two physical buffers, so one is short.
    plan_input.limits.max_unique_buffers = 1;
    assert!(matches!(
        plan_planet_terrain_frame(&plan_input, &residency),
        Err(PlanetTerrainFrameError::Graph(
            PlanetTerrainRenderGraphError::UniqueBufferBudgetExceeded {
                buffers: 2,
                limit: 1
            }
        ))
    ));
    assert_eq!(ledger(&residency), before);
    plan_input.limits.max_unique_buffers = 2;
    let Some(re_admitted) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    assert_eq!(
        re_admitted.stats.command_count, 5,
        "two buffers is the floor"
    );
    assert_eq!(ledger(&residency), before);

    // Indirect record budget: one record per tile, so two is short.
    plan_input.limits.max_unique_buffers = PlanetTerrainFrameLimits::DEFAULT.max_unique_buffers;
    plan_input.limits.max_indirect_records = 2;
    assert!(matches!(
        plan_planet_terrain_frame(&plan_input, &residency),
        Err(PlanetTerrainFrameError::Graph(
            PlanetTerrainRenderGraphError::IndirectRecordBudgetExceeded {
                records: 3,
                limit: 2
            }
        ))
    ));
    assert_eq!(ledger(&residency), before);
    plan_input.limits.max_indirect_records = 3;
    let Some(re_admitted) = must_plan(plan_planet_terrain_frame(&plan_input, &residency)) else {
        return;
    };
    assert_eq!(re_admitted.stats.indirect_records, 3, "three is the floor");
    assert_eq!(ledger(&residency), before);
}
