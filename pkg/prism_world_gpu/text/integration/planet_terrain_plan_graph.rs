//! Null-driver proofs for the plan-driven terrain frame graph.
//!
//! These run without a GPU. They pin the recorded command stream — the part a
//! budget test cannot see — and the two empty-plan shapes, which are pure graph
//! structure:
//!
//! * a plan with survivors records exactly five commands and one
//!   `MultiDrawIndirect` whose source is the plan's own record buffer at byte
//!   zero, so the draw list never leaves the buffer the kernel wrote;
//! * that count does not move when the survivor count does;
//! * an empty composing plan declares no pass at all, and an empty clearing plan
//!   declares one pass whose colour attachment clears and whose command list is
//!   empty — zero draws, which is the structure the real-device test then proves
//!   is actually a cleared target;
//! * a `Some` clear applies to a non-empty plan too, before the same single
//!   indirect draw;
//! * two recordings of one frame are byte-identical command lists.

#![cfg(feature = "planet_terrain_rhi")]

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Color, DepthLoadOp, DeviceDescriptor, Extent3d,
    IndexFormat, Instance, LoadOp, Pass, RenderCommand, RenderPipelineId, RequestAdapterOptions,
    TextureFormat, TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_graph::{ImportedBuffer, ImportedTexture, RenderGraph, TextureDesc};
use prism_world_gpu::planet_terrain_render_graph::{
    PlanetTerrainDrawStage, PlanetTerrainFrame, PlanetTerrainImportedBuffer,
    PlanetTerrainPlanetBounds, PlanetTerrainTarget, PlanetTerrainTargets,
};
use prism_world_gpu::{
    build_planet_terrain_frame_graph, FrustumPlane, PlanetTerrainPlanBudget,
    PlanetTerrainPlanBuffers, PlanetTerrainPlanCaps, PlanetTerrainPlanFrame,
    PlanetTerrainPlanGraphError, PlanetTerrainPlanRecords, PLANET_TERRAIN_PLAN_RECORD_STRIDE,
};

const EXTENT: Extent3d = Extent3d::new_2d(320, 200);
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);
const RECORDS: u32 = 40;
const VERTEX: u32 = 41;
const INDEX: u32 = 42;
const COLOR: u32 = 20;
const DEPTH: u32 = 21;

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

fn plan(tile_capacity: u32, draws: u32, clear: Option<Color>) -> PlanetTerrainPlanFrame {
    PlanetTerrainPlanFrame {
        records: PlanetTerrainPlanRecords {
            records: buffer(
                RECORDS,
                u64::from(tile_capacity) * u64::from(PLANET_TERRAIN_PLAN_RECORD_STRIDE),
            ),
            tile_capacity,
            plan_counts: [draws, 0, 0, 0, 0, 0, 0, 0],
        },
        buffers: PlanetTerrainPlanBuffers {
            vertex: buffer(VERTEX, 4 * 32),
            index: buffer(INDEX, 6 * 4),
        },
        clear,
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

fn frame() -> PlanetTerrainFrame {
    PlanetTerrainFrame {
        view_projection: buffer(0, 64),
        planet: buffer(1, 32),
        bounds: PlanetTerrainPlanetBounds {
            center: [0.0, 0.0, 0.0],
            radius: 10.0,
        },
        frustum: [
            FrustumPlane::new([1.0, 0.0, 0.0], 100.0),
            FrustumPlane::new([-1.0, 0.0, 0.0], 100.0),
            FrustumPlane::new([0.0, 1.0, 0.0], 100.0),
            FrustumPlane::new([0.0, -1.0, 0.0], 100.0),
            FrustumPlane::new([0.0, 0.0, 1.0], 100.0),
            FrustumPlane::new([0.0, 0.0, -1.0], 100.0),
        ],
    }
}

fn targets() -> PlanetTerrainTargets {
    PlanetTerrainTargets {
        color: target(COLOR, false),
        depth: target(DEPTH, true),
    }
}

fn caps() -> PlanetTerrainPlanCaps {
    PlanetTerrainPlanCaps {
        multi_draw_indirect: true,
        indirect_first_instance: true,
        multi_draw_indirect_count: false,
    }
}

fn build(plan: PlanetTerrainPlanFrame) -> Result<RenderGraph, PlanetTerrainPlanGraphError> {
    build_planet_terrain_frame_graph(
        EXTENT,
        targets(),
        PlanetTerrainDrawStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        frame(),
        plan,
        caps(),
        PlanetTerrainPlanBudget::DEFAULT,
    )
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

/// Records `graph` and returns the terrain pass's command list.
///
/// `RenderGraph::record` consumes the graph, so every helper here takes one.
fn commands(graph: RenderGraph, device: &NullDevice) -> Vec<RenderCommand> {
    let recorded = graph.record(device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1, "exactly one terrain pass");
    let Pass::Render { commands, .. } = &recorded.commands().passes[0] else {
        panic!("terrain lowering must declare a raster pass");
    };
    commands.clone()
}

// ---------------------------------------------------------------------------
// The consumed plan
// ---------------------------------------------------------------------------

#[test]
fn records_five_commands_over_the_plan_segment() {
    let (device, _queue) = null_device();
    let graph = build(plan(64, 64, None)).expect("graph");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1);

    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("terrain lowering must declare a raster pass");
    };
    assert_eq!(recorded.commands().passes.len(), 1);

    // Attachments: the caller's colour target composed into, the caller's depth
    // loaded so earlier opaque occlusion survives.
    assert_eq!(descriptor.color_attachments.len(), 1);
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    assert_eq!(color.view, TextureViewId::from_parts(COLOR, 1));
    assert_eq!(
        color.load,
        LoadOp::Load,
        "a composing plan must not repaint earlier passes"
    );
    let depth = descriptor
        .depth_stencil_attachment
        .as_ref()
        .expect("depth attachment");
    assert_eq!(depth.view, TextureViewId::from_parts(DEPTH, 1));
    assert_eq!(
        depth.depth.expect("depth operations").load,
        DepthLoadOp::Load,
        "terrain must preserve depth recorded by earlier opaque passes"
    );

    // Five commands, whatever the survivor count.
    assert_eq!(commands.len(), 5, "preamble plus one indirect draw");
    assert!(matches!(commands[0], RenderCommand::SetPipeline(id) if id == PIPELINE));
    assert!(matches!(
        &commands[1],
        RenderCommand::SetBindGroup { index, bind_group, dynamic_offsets }
            if *index == 0 && *bind_group == BIND_GROUP && dynamic_offsets.is_empty()
    ));
    assert!(matches!(
        &commands[2],
        RenderCommand::SetVertexBuffer { slot, buffer, offset, size }
            if *slot == 0
                && *buffer == BufferId::from_parts(VERTEX, 1)
                && *offset == 0
                && size.map(core::num::NonZeroU64::get) == Some(128)
    ));
    let RenderCommand::SetIndexBuffer(binding) = &commands[3] else {
        panic!("expected an index buffer binding");
    };
    assert_eq!(binding.buffer, BufferId::from_parts(INDEX, 1));
    assert_eq!(binding.format, IndexFormat::Uint32);
    assert_eq!(
        binding.size.map(core::num::NonZeroU64::get),
        Some(24),
        "the whole six-index pool, not one tile's range"
    );

    // The draw itself: the plan's buffer, at its tile segment's offset zero, over
    // exactly the records the plan published.
    assert!(matches!(
        &commands[4],
        RenderCommand::MultiDrawIndirect { buffer, offset, count, stride }
            if *buffer == BufferId::from_parts(RECORDS, 1)
                && *offset == 0
                && *count == 64
                && *stride == PLANET_TERRAIN_PLAN_RECORD_STRIDE
    ));
}

#[test]
fn the_indirect_source_is_the_plan_buffer_itself() {
    // No upload, no second argument buffer: the imported handle *is* the source.
    let (device, _queue) = null_device();
    let graph = build(plan(64, 7, None)).expect("graph");
    let drawn = commands(graph, &device);
    let RenderCommand::MultiDrawIndirect { buffer, count, .. } = drawn[4] else {
        panic!("the last command must be the indirect draw");
    };
    assert_eq!(buffer, BufferId::from_parts(RECORDS, 1));
    assert_eq!(
        count, 7,
        "the count is the plan's published header, not a buffer readback"
    );
}

#[test]
fn the_command_stream_does_not_grow_with_the_survivor_count() {
    let (device, _queue) = null_device();
    for draws in [1_u32, 2, 8, 63, 64] {
        let graph = build(plan(64, draws, None)).expect("graph");
        let drawn = commands(graph, &device);
        assert_eq!(
            drawn.len(),
            5,
            "{draws} survivors must still record five commands"
        );
        assert!(matches!(
            drawn[4],
            RenderCommand::MultiDrawIndirect { count, .. } if count == draws
        ));
    }
}

// ---------------------------------------------------------------------------
// Empty plans
// ---------------------------------------------------------------------------

#[test]
fn an_empty_composing_plan_declares_no_pass() {
    let (device, _queue) = null_device();
    let graph = build(plan(64, 0, None)).expect("an empty frame is not an error");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 0);
    assert!(recorded.commands().passes.is_empty());
}

#[test]
fn an_empty_clearing_plan_declares_one_pass_and_no_command() {
    let (device, _queue) = null_device();
    let graph = build(plan(64, 0, Some(Color::BLACK))).expect("an empty frame is not an error");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1);
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("the clearing frame must still declare a raster pass");
    };
    assert!(
        commands.is_empty(),
        "clearing is an attachment operation, so the pass records no command"
    );
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    assert_eq!(color.view, TextureViewId::from_parts(COLOR, 1));
    let LoadOp::Clear(clear) = color.load else {
        panic!("the dedicated target must be cleared, not composed into");
    };
    assert_eq!((clear.r, clear.g, clear.b, clear.a), (0.0, 0.0, 0.0, 1.0));
}

#[test]
fn a_clear_applies_to_a_non_empty_plan_too() {
    let (device, _queue) = null_device();
    let graph = build(plan(64, 3, Some(Color::WHITE))).expect("graph");
    let recorded = graph.record(&device).expect("null recording");
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("terrain lowering must declare a raster pass");
    };
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    let LoadOp::Clear(clear) = color.load else {
        panic!("a dedicated target is cleared before the draw");
    };
    assert_eq!((clear.r, clear.g, clear.b, clear.a), (1.0, 1.0, 1.0, 1.0));

    assert_eq!(commands.len(), 5);
    assert!(matches!(
        commands[4],
        RenderCommand::MultiDrawIndirect { count, .. } if count == 3
    ));
}

#[test]
fn an_empty_plan_never_draws_the_previous_frames_records() {
    // The stale-survivor hazard in graph-structure terms: the record buffer still
    // holds a full frame's worth of records, and the published count is the only
    // thing that changed. Nothing may be recorded against it.
    let (device, _queue) = null_device();
    let full = plan(64, 64, None);
    let mut empty = full;
    empty.records.plan_counts[0] = 0;

    let drawn_full = commands(build(full).expect("full frame"), &device);
    assert!(matches!(
        drawn_full[4],
        RenderCommand::MultiDrawIndirect { count: 64, .. }
    ));

    let graph = build(empty).expect("empty frame");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 0);
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn two_recordings_of_one_frame_are_identical() {
    let (device, _queue) = null_device();
    let first = build(plan(64, 17, Some(Color::BLACK)))
        .expect("graph")
        .record(&device)
        .expect("null recording");
    let second = build(plan(64, 17, Some(Color::BLACK)))
        .expect("graph")
        .record(&device)
        .expect("null recording");
    assert_eq!(
        format!("{:?}", first.commands().passes),
        format!("{:?}", second.commands().passes),
        "recording must be a pure function of the graph"
    );
}
