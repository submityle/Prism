//! Host-only proofs for the plan-driven terrain frame graph.
//!
//! `text/integration/planet_terrain_plan_graph.rs` records the graph through the
//! null driver and pins the command stream. This file needs no driver at all: it
//! covers the arithmetic the lowering rests on (the record stride, the closed
//! form, the budget arithmetic) and the rejections, which by design happen before
//! the graph is touched.
//!
//! The properties here are the ones a reviewer should ask about:
//!
//! * the plan's tile record stride *is* the driver's indirect argument stride,
//!   which is what makes binding the plan buffer without re-packing legal,
//! * the closed form is five commands for any survivor count, against `2 + 3 * N`
//!   for the unbatched per-tile form and `N + 4` for the pooled but unmerged one,
//! * a budget equal to the frame it admits passes and one less is rejected, for
//!   all three limits,
//! * a frame stages zero host bytes, so "zero copy" is an assertion rather than a
//!   claim.

#![cfg(feature = "planet_terrain_rhi")]

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Color, Extent3d, RenderPipelineId, TextureFormat,
    TextureId, TextureState, TextureViewId,
};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_gpu::planet_terrain_render_graph::{
    PlanetTerrainDrawStage, PlanetTerrainFrame, PlanetTerrainImportedBuffer,
    PlanetTerrainPlanetBounds, PlanetTerrainTarget, PlanetTerrainTargets,
};
use prism_world_gpu::{
    build_planet_terrain_frame_graph, planet_terrain_plan_command_count, FrameDrawLayout,
    FrameDrawPlan, FrameDrawRecord, FrustumPlane, PlanetTerrainPlanBudget,
    PlanetTerrainPlanBuffers, PlanetTerrainPlanCaps, PlanetTerrainPlanFrame,
    PlanetTerrainPlanGraphError, PlanetTerrainPlanRecords, FRAME_DRAW_PLAN_INDIRECT_BYTES,
    PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW, PLANET_TERRAIN_PLAN_RECORD_STRIDE,
};

/// Extent every fixture frame uses.
const EXTENT: Extent3d = Extent3d::new_2d(320, 200);

/// Pipeline every fixture frame binds.
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);

/// Bind group every fixture frame binds.
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);

// ---------------------------------------------------------------------------
// Fixtures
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

fn records(tile_capacity: u32, draws: u32) -> PlanetTerrainPlanRecords {
    PlanetTerrainPlanRecords {
        records: buffer(
            40,
            u64::from(tile_capacity) * FRAME_DRAW_PLAN_INDIRECT_BYTES,
        ),
        tile_capacity,
        plan_counts: [draws, 0, 0, 0, 0, 0, 0, 0],
    }
}

fn plan(tile_capacity: u32, draws: u32) -> PlanetTerrainPlanFrame {
    PlanetTerrainPlanFrame {
        records: records(tile_capacity, draws),
        buffers: PlanetTerrainPlanBuffers {
            vertex: buffer(41, 4 * 32),
            index: buffer(42, 6 * 4),
        },
        clear: None,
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

fn capable() -> PlanetTerrainPlanCaps {
    PlanetTerrainPlanCaps {
        multi_draw_indirect: true,
        indirect_first_instance: true,
        multi_draw_indirect_count: false,
    }
}

fn build_full(
    targets: PlanetTerrainTargets,
    plan: PlanetTerrainPlanFrame,
    caps: PlanetTerrainPlanCaps,
    budget: PlanetTerrainPlanBudget,
) -> Result<(), PlanetTerrainPlanGraphError> {
    build_planet_terrain_frame_graph(EXTENT, targets, stage(), frame(), plan, caps, budget)
        .map(|_| ())
}

fn build(
    plan: PlanetTerrainPlanFrame,
    caps: PlanetTerrainPlanCaps,
    budget: PlanetTerrainPlanBudget,
) -> Result<(), PlanetTerrainPlanGraphError> {
    build_full(targets(), plan, caps, budget)
}

/// A `FrameDrawPlan` whose tile segment publishes `draws` survivors.
fn decoded_plan(capacity: u32, draws: u32) -> FrameDrawPlan {
    let layout = FrameDrawLayout::for_frame(capacity, 0, 0);
    let tiles: Vec<FrameDrawRecord> = (0..capacity)
        .map(|slot| FrameDrawRecord {
            index_count: 6,
            instance_count: u32::from(slot < draws),
            first_index: 0,
            base_vertex: 0,
            first_instance: slot,
        })
        .collect();
    FrameDrawPlan {
        frame_index: 11,
        layout,
        tiles,
        tile_draw_count: draws,
        scatter_records: Vec::new(),
        scatter_record_count: 0,
        verdicts: Vec::new(),
        instances: Vec::new(),
        visible_instances: 0,
    }
}

// ---------------------------------------------------------------------------
// The stride that makes zero copy legal
// ---------------------------------------------------------------------------

/// The plan's record stride is the driver's indirect argument stride.
///
/// This is the whole licence for binding the plan buffer in place: a record the
/// compute kernel wrote is already a `draw_indexed_indirect` argument. If wgpu
/// or the plan ever changes the size, the compile-time assertion in the module
/// stops the build, and this test states the same fact as a readable number.
#[test]
fn the_plan_stride_is_the_driver_indirect_abi() {
    assert_eq!(PLANET_TERRAIN_PLAN_RECORD_STRIDE, 20);
    assert_eq!(
        u64::from(PLANET_TERRAIN_PLAN_RECORD_STRIDE),
        FRAME_DRAW_PLAN_INDIRECT_BYTES
    );
    assert_eq!(PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW, 5);
}

// ---------------------------------------------------------------------------
// Describing a published plan
// ---------------------------------------------------------------------------

#[test]
fn from_plan_carries_the_published_counts_and_the_zero_offset() {
    let plan = decoded_plan(4, 3);
    let described =
        PlanetTerrainPlanRecords::from_plan(&plan, buffer(40, plan.layout.total_record_bytes()))
            .expect("the record buffer holds the tile segment");

    assert_eq!(described.tile_capacity, 4);
    assert_eq!(described.plan_counts, plan.count_words());
    assert_eq!(described.tile_draw_count(), 3);
    assert_eq!(
        described.tile_segment_offset(),
        0,
        "the tile segment is first, so the indirect source needs no base offset"
    );
    assert_eq!(described.tile_segment_bytes(), 80);
    assert_eq!(described.indirect_bytes(), 60);
}

#[test]
fn from_plan_rejects_a_buffer_shorter_than_its_segment() {
    let plan = decoded_plan(4, 3);
    let error = PlanetTerrainPlanRecords::from_plan(&plan, buffer(40, 79))
        .expect_err("79 bytes cannot hold a four-slot tile segment");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::RecordBufferTooSmall {
            bytes: 79,
            needed: 80
        }
    ));
}

// ---------------------------------------------------------------------------
// The closed form
// ---------------------------------------------------------------------------

/// Five commands for any survivor count, against a stream that grows with tiles.
#[test]
fn the_command_count_is_flat_in_the_survivor_count() {
    assert_eq!(planet_terrain_plan_command_count(0), 0);
    for draws in [1_u32, 2, 8, 64, 1024, 1 << 14] {
        assert_eq!(
            planet_terrain_plan_command_count(draws),
            PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW,
            "{draws} survivors must still record five commands"
        );
    }

    // The two per-tile forms the sibling entry point prices: `2 + 3N` when no two
    // tiles share buffers, `N + 4` for one pooled pair whose spans do not merge.
    for tiles in [2_u32, 8, 64, 1024] {
        let unshared = 2 + 3 * tiles;
        let pooled_unmerged = tiles + 4;
        let plan = planet_terrain_plan_command_count(tiles);
        assert!(
            plan < pooled_unmerged && pooled_unmerged < unshared,
            "{tiles} tiles: plan {plan}, pooled {pooled_unmerged}, unshared {unshared}"
        );
    }

    // The degenerate case where the per-tile form is already minimal: one tile
    // costs the same five commands either way, and the plan path does not regress.
    assert_eq!(planet_terrain_plan_command_count(1), 2 + 3);
}

// ---------------------------------------------------------------------------
// The capability gate
// ---------------------------------------------------------------------------

#[test]
fn caps_require_both_capabilities() {
    assert!(!PlanetTerrainPlanCaps::NONE.admits_plan_draw());
    for caps in [
        PlanetTerrainPlanCaps {
            multi_draw_indirect: true,
            ..PlanetTerrainPlanCaps::NONE
        },
        PlanetTerrainPlanCaps {
            indirect_first_instance: true,
            ..PlanetTerrainPlanCaps::NONE
        },
    ] {
        assert!(
            !caps.admits_plan_draw(),
            "one capability alone must not admit a plan draw"
        );
    }
    assert!(capable().admits_plan_draw());
}

#[test]
fn from_features_reports_what_wgpu_actually_supports() {
    // `multi_draw_indirect` is core in wgpu, so it is always available; the
    // per-record `first_instance` is the real gate.
    let bare = PlanetTerrainPlanCaps::from_features(wgpu::Features::empty());
    assert!(bare.multi_draw_indirect);
    assert!(!bare.indirect_first_instance);
    assert!(!bare.multi_draw_indirect_count);

    let native = PlanetTerrainPlanCaps::from_features(
        wgpu::Features::INDIRECT_FIRST_INSTANCE | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
    );
    assert!(native.admits_plan_draw());
    assert!(native.multi_draw_indirect_count);
}

#[test]
fn build_rejects_an_adapter_without_multi_draw_indirect() {
    let error = build(
        plan(4, 2),
        PlanetTerrainPlanCaps {
            multi_draw_indirect: false,
            ..capable()
        },
        PlanetTerrainPlanBudget::DEFAULT,
    )
    .expect_err("a device without multi-draw cannot run this path");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::MultiDrawIndirectUnsupported
    ));
}

#[test]
fn build_rejects_an_adapter_without_indirect_first_instance() {
    // The kernel stores the candidate slot in every record's `first_instance`, so
    // a device that ignores the field would draw the wrong instances. Refusing is
    // the only honest answer; falling back would change the pixels.
    let error = build(
        plan(4, 2),
        PlanetTerrainPlanCaps {
            indirect_first_instance: false,
            ..capable()
        },
        PlanetTerrainPlanBudget::DEFAULT,
    )
    .expect_err("a device that ignores first_instance cannot run this path");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::IndirectFirstInstanceUnsupported
    ));
}

// ---------------------------------------------------------------------------
// Fail-closed budgets
// ---------------------------------------------------------------------------

#[test]
fn a_budget_equal_to_the_frame_is_admitted() {
    let frame = frame();
    let plan = plan(64, 40);
    let budget = PlanetTerrainPlanBudget {
        max_tile_records: 64,
        max_indirect_bytes: 40 * 20,
        max_total_bytes: 64 * 20 + 128 + 24 + 96,
    };
    let admission = budget.admit(&plan, &frame).expect("exact fit");
    assert_eq!(admission.tile_records, 64);
    assert_eq!(admission.draws, 40);
    assert_eq!(admission.indirect_bytes, 800);
    assert_eq!(admission.total_bytes, 64 * 20 + 128 + 24 + 96);
    assert_eq!(admission.command_count(), 5);
}

#[test]
fn zero_copy_is_an_assertion_not_a_claim() {
    let admission = PlanetTerrainPlanBudget::DEFAULT
        .admit(&plan(64, 40), &frame())
        .expect("default budget");
    assert_eq!(
        admission.staged_bytes, 0,
        "the plan's record buffer is bound in place, so nothing is staged or read back"
    );
}

#[test]
fn each_budget_rejects_one_byte_or_record_short() {
    let frame = frame();
    let plan = plan(64, 40);
    let exact = PlanetTerrainPlanBudget {
        max_tile_records: 64,
        max_indirect_bytes: 800,
        max_total_bytes: 64 * 20 + 128 + 24 + 96,
    };

    for budget in [
        PlanetTerrainPlanBudget {
            max_tile_records: 63,
            ..exact
        },
        PlanetTerrainPlanBudget {
            max_indirect_bytes: 799,
            ..exact
        },
        PlanetTerrainPlanBudget {
            max_total_bytes: 64 * 20 + 128 + 24 + 95,
            ..exact
        },
    ] {
        let error = budget
            .admit(&plan, &frame)
            .expect_err("one short must be refused");
        assert!(matches!(
            error,
            PlanetTerrainPlanGraphError::RecordBudgetExceeded { .. }
                | PlanetTerrainPlanGraphError::IndirectBudgetExceeded { .. }
                | PlanetTerrainPlanGraphError::TotalBudgetExceeded { .. }
        ));
    }
}

#[test]
fn a_zero_budget_is_degenerate() {
    for budget in [
        PlanetTerrainPlanBudget {
            max_tile_records: 0,
            ..PlanetTerrainPlanBudget::DEFAULT
        },
        PlanetTerrainPlanBudget {
            max_indirect_bytes: 0,
            ..PlanetTerrainPlanBudget::DEFAULT
        },
        PlanetTerrainPlanBudget {
            max_total_bytes: 0,
            ..PlanetTerrainPlanBudget::DEFAULT
        },
    ] {
        assert!(matches!(
            budget.admit(&plan(4, 2), &frame()),
            Err(PlanetTerrainPlanGraphError::DegenerateRecordBudget)
                | Err(PlanetTerrainPlanGraphError::DegenerateIndirectBudget)
                | Err(PlanetTerrainPlanGraphError::DegenerateTotalBudget)
        ));
    }
}

#[test]
fn build_refuses_a_budget_one_record_short() {
    let error = build(
        plan(64, 64),
        capable(),
        PlanetTerrainPlanBudget {
            max_tile_records: 63,
            ..PlanetTerrainPlanBudget::DEFAULT
        },
    )
    .expect_err("a 63-record budget cannot admit a 64-slot segment");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::RecordBudgetExceeded {
            records: 64,
            max_tile_records: 63
        }
    ));
}

// ---------------------------------------------------------------------------
// Malformed plans
// ---------------------------------------------------------------------------

#[test]
fn build_rejects_survivors_past_the_record_capacity() {
    let mut plan = plan(4, 2);
    plan.records.plan_counts[0] = 5;
    let error = build(plan, capable(), PlanetTerrainPlanBudget::DEFAULT)
        .expect_err("five survivors cannot live in four slots");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::PlanCountsExceedCapacity {
            published: 5,
            tile_capacity: 4
        }
    ));
}

#[test]
fn build_rejects_a_record_buffer_shorter_than_its_segment() {
    let mut plan = plan(4, 2);
    plan.records.records.bytes = 79;
    let error = build(plan, capable(), PlanetTerrainPlanBudget::DEFAULT)
        .expect_err("the buffer cannot hold its own tile segment");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::RecordBufferTooSmall { bytes: 79, .. }
    ));
}

#[test]
fn build_rejects_an_empty_geometry_pool() {
    let mut plan = plan(4, 2);
    plan.buffers.vertex.bytes = 0;
    let error = build(plan, capable(), PlanetTerrainPlanBudget::DEFAULT)
        .expect_err("a zero-sized vertex pool cannot be bound");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::EmptyBuffer {
            resource: "tile vertex pool"
        }
    ));
}

#[test]
fn build_rejects_aliased_attachments() {
    let mut targets = targets();
    targets.depth.imported.texture = targets.color.imported.texture;
    targets.depth.imported.default_view = targets.color.imported.default_view;
    let error = build_full(
        targets,
        plan(4, 2),
        capable(),
        PlanetTerrainPlanBudget::DEFAULT,
    )
    .expect_err("colour and depth cannot be the same texture");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::Invalid {
            source: prism_world_gpu::planet_terrain_render_graph::PlanetTerrainRenderGraphError::AliasedTexture
        }
    ));
}

// ---------------------------------------------------------------------------
// Empty plans
// ---------------------------------------------------------------------------

#[test]
fn an_empty_plan_is_never_an_error() {
    for clear in [None, Some(Color::BLACK)] {
        let mut empty = plan(4, 0);
        empty.clear = clear;
        build(empty, capable(), PlanetTerrainPlanBudget::DEFAULT)
            .expect("an empty plan is a valid product frame");
    }
}

#[test]
fn an_empty_plan_needs_no_geometry_pool() {
    // The pools are only bound when something draws, so an empty plan with
    // unbound pools is legal and must not trip the empty-buffer rejection.
    let mut empty = plan(4, 0);
    empty.buffers.vertex.bytes = 0;
    empty.buffers.index.bytes = 0;
    build(empty, capable(), PlanetTerrainPlanBudget::DEFAULT).expect("nothing draws");
}

#[test]
fn an_empty_plan_still_checks_its_counters_before_anything_else() {
    // The counter check precedes the empty fast path: a plan that publishes zero
    // survivors but more capacity than the buffer holds is malformed either way.
    let mut plan = plan(4, 0);
    plan.records.records.bytes = 0;
    let error = build(plan, capable(), PlanetTerrainPlanBudget::DEFAULT)
        .expect_err("a zero-byte record buffer cannot hold a four-slot segment");
    assert!(matches!(
        error,
        PlanetTerrainPlanGraphError::RecordBufferTooSmall { bytes: 0, .. }
    ));
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn two_builds_of_one_frame_agree_on_their_rejection() {
    let error = |plan| {
        build(
            plan,
            PlanetTerrainPlanCaps::NONE,
            PlanetTerrainPlanBudget::DEFAULT,
        )
        .expect_err("caps gate")
    };
    assert_eq!(
        format!("{}", error(plan(4, 2))),
        format!("{}", error(plan(8, 8)))
    );
}
