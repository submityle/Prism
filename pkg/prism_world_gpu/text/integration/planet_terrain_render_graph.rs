//! Null-driver tests for the planetary terrain render-graph lowering.
//!
//! These run without a GPU. They prove that the declared pass, its imported
//! resources, and the recorded command stream are exactly what the cache
//! reports, and that every malformed frame fails closed before the graph is
//! mutated.

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, DepthLoadOp, DeviceDescriptor, Extent3d, IndexFormat,
    Instance, Pass, RenderCommand, RenderPipelineId, RequestAdapterOptions, TextureFormat,
    TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_graph::{ImportedBuffer, ImportedTexture, RenderGraph, TextureDesc};
use prism_world_gpu::planet_terrain_render_graph::{
    build_planet_terrain_render_graph, PlanetTerrainDrawStage, PlanetTerrainFrame,
    PlanetTerrainGraphLimits, PlanetTerrainImportedBuffer, PlanetTerrainPlanetBounds,
    PlanetTerrainRenderGraphError, PlanetTerrainTarget, PlanetTerrainTargets,
    PlanetTerrainTileDraw,
};
use prism_world_gpu::FrustumPlane;
use prism_world_terrain::{CubeFace, TileKey};

const EXTENT: Extent3d = Extent3d::new_2d(320, 200);
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);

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

fn key(x: u32) -> TileKey {
    TileKey::new(CubeFace::PositiveZ, 1, x, 0).expect("tile key")
}

fn draw(key: TileKey, vertex: u32, index: u32) -> PlanetTerrainTileDraw {
    PlanetTerrainTileDraw {
        tile: key,
        vertex: buffer(vertex, 4 * 32),
        index: buffer(index, 6 * 4),
        range: prism_world_gpu::planet_terrain_rhi::PlanetTerrainDrawRange {
            key,
            indices: 0..6,
            vertices: 0..4,
            bytes: 0,
        },
    }
}

fn two_tiles() -> Vec<PlanetTerrainTileDraw> {
    vec![draw(key(0), 10, 11), draw(key(1), 12, 13)]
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

fn build_with(
    tiles: &[PlanetTerrainTileDraw],
    limits: PlanetTerrainGraphLimits,
) -> Result<RenderGraph, PlanetTerrainRenderGraphError> {
    build_planet_terrain_render_graph(
        EXTENT,
        targets(),
        PlanetTerrainDrawStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        frame(),
        tiles,
        limits,
    )
}

fn build(tiles: &[PlanetTerrainTileDraw]) -> Result<RenderGraph, PlanetTerrainRenderGraphError> {
    build_with(tiles, PlanetTerrainGraphLimits::default())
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

#[test]
fn records_one_pass_over_the_cache_draw_ranges() {
    let (device, _queue) = null_device();
    let graph = build(&two_tiles()).expect("graph");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1);
    assert_eq!(recorded.commands().passes.len(), 1);

    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("terrain lowering must declare a raster pass");
    };
    assert_eq!(descriptor.color_attachments.len(), 1);
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    assert_eq!(color.view, TextureViewId::from_parts(20, 1));
    assert_eq!(
        color.load,
        prism_render_driver::LoadOp::Load,
        "terrain composes into the frame colour target; clearing here would wipe every pass before it"
    );
    let depth = descriptor
        .depth_stencil_attachment
        .as_ref()
        .expect("depth attachment");
    assert_eq!(depth.view, TextureViewId::from_parts(21, 1));
    assert_eq!(
        depth.depth.expect("depth operations").load,
        DepthLoadOp::Load,
        "terrain must preserve depth recorded by earlier opaque passes"
    );

    assert_eq!(commands.len(), 8, "2 preamble commands plus 3 per tile");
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
                    && size.map(core::num::NonZeroU64::get) == Some(128)
        ));
        let RenderCommand::SetIndexBuffer(binding) = &commands[base + 1] else {
            panic!("expected an index buffer binding");
        };
        assert_eq!(binding.buffer, BufferId::from_parts(index, 1));
        assert_eq!(binding.format, IndexFormat::Uint32);
        assert_eq!(binding.offset, 0);
        assert_eq!(
            binding.size.map(core::num::NonZeroU64::get),
            Some(24),
            "the binding must be narrowed to the tile's own index payload"
        );
        assert!(matches!(
            &commands[base + 2],
            RenderCommand::DrawIndexed { indices, base_vertex, instances }
                if indices.start == 0 && indices.end == 6 && *base_vertex == 0
                    && instances.start == 0 && instances.end == 1
        ));
    }
}

#[test]
fn empty_visible_set_declares_no_pass() {
    let (device, _queue) = null_device();
    let graph = build(&[]).expect("an empty frame is not an error");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 0);
    assert!(recorded.commands().passes.is_empty());
}

#[test]
fn planet_behind_a_frustum_plane_declares_no_pass() {
    let (device, _queue) = null_device();
    let mut frustum = visible_frustum();
    frustum[3] = FrustumPlane::new([0.0, -1.0, 0.0], -1000.0);
    let graph = build_planet_terrain_render_graph(
        EXTENT,
        targets(),
        PlanetTerrainDrawStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        PlanetTerrainFrame { frustum, ..frame() },
        &two_tiles(),
        PlanetTerrainGraphLimits::default(),
    )
    .expect("culled planet is not an error");
    let recorded = graph.record(&device).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 0);
}

#[test]
fn rejects_unsorted_and_duplicate_tiles() {
    let mut tiles = two_tiles();
    tiles.reverse();
    assert!(matches!(
        build(&tiles),
        Err(PlanetTerrainRenderGraphError::UnsortedTiles { index: 1 })
    ));

    let mut tiles = two_tiles();
    tiles[1].tile = tiles[0].tile;
    tiles[1].range.key = tiles[0].tile;
    assert!(matches!(
        build(&tiles),
        Err(PlanetTerrainRenderGraphError::DuplicateTile { .. })
    ));
}

#[test]
fn rejects_index_range_past_the_imported_buffer() {
    let mut tiles = two_tiles();
    tiles[0].range.indices = 0..7;
    tiles[0].index.bytes = 24;
    assert!(matches!(
        build(&tiles),
        Err(PlanetTerrainRenderGraphError::IndexRangeOutOfBounds {
            end: 7,
            available: 6,
            ..
        })
    ));
}

#[test]
fn rejects_empty_index_range_and_unsupported_start() {
    let mut tiles = two_tiles();
    tiles[0].range.indices = 0..0;
    assert!(matches!(
        build(&tiles),
        Err(PlanetTerrainRenderGraphError::EmptyIndexRange { .. })
    ));

    let mut tiles = two_tiles();
    tiles[0].range.indices = 2..6;
    assert!(matches!(
        build(&tiles),
        Err(PlanetTerrainRenderGraphError::UnsupportedIndexStart { start: 2, .. })
    ));
}

#[test]
fn rejects_zero_length_buffers() {
    let mut frame = frame();
    frame.view_projection.bytes = 0;
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            PlanetTerrainDrawStage {
                pipeline: PIPELINE,
                bind_group: BIND_GROUP,
            },
            frame,
            &two_tiles(),
            PlanetTerrainGraphLimits::default(),
        ),
        Err(PlanetTerrainRenderGraphError::EmptyBuffer {
            resource: "view-projection uniform"
        })
    ));
}

#[test]
fn rejects_aliased_physical_buffers() {
    let mut tiles = two_tiles();
    tiles[1].index.imported.buffer = tiles[0].index.imported.buffer;
    assert!(matches!(
        build(&tiles),
        Err(PlanetTerrainRenderGraphError::AliasedBuffer { .. })
    ));

    let mut frame = frame();
    frame.planet.imported.buffer = frame.view_projection.imported.buffer;
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            PlanetTerrainDrawStage {
                pipeline: PIPELINE,
                bind_group: BIND_GROUP,
            },
            frame,
            &two_tiles(),
            PlanetTerrainGraphLimits::default(),
        ),
        Err(PlanetTerrainRenderGraphError::AliasedBuffer { .. })
    ));
}

#[test]
fn rejects_degenerate_extent_and_budgets() {
    assert!(matches!(
        build_planet_terrain_render_graph(
            Extent3d::new_2d(0, 200),
            targets(),
            PlanetTerrainDrawStage {
                pipeline: PIPELINE,
                bind_group: BIND_GROUP,
            },
            frame(),
            &two_tiles(),
            PlanetTerrainGraphLimits::default(),
        ),
        Err(PlanetTerrainRenderGraphError::InvalidExtent { width: 0, .. })
    ));

    assert!(matches!(
        build_with(
            &two_tiles(),
            PlanetTerrainGraphLimits {
                max_draws: 0,
                ..PlanetTerrainGraphLimits::default()
            }
        ),
        Err(PlanetTerrainRenderGraphError::DegenerateBudget { max_draws: 0 })
    ));

    assert!(matches!(
        build_with(
            &two_tiles(),
            PlanetTerrainGraphLimits {
                max_draws: 1,
                ..PlanetTerrainGraphLimits::default()
            }
        ),
        Err(PlanetTerrainRenderGraphError::DrawBudgetExceeded { tiles: 2, .. })
    ));

    assert!(matches!(
        build_with(
            &two_tiles(),
            PlanetTerrainGraphLimits {
                max_buffer_bytes: 1,
                ..PlanetTerrainGraphLimits::default()
            }
        ),
        Err(PlanetTerrainRenderGraphError::BufferBudgetExceeded { .. })
    ));
}

#[test]
fn rejects_non_finite_planet_bounds() {
    let planet = PlanetTerrainPlanetBounds {
        center: [f32::NAN, 0.0, 0.0],
        radius: 10.0,
    };
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            PlanetTerrainDrawStage {
                pipeline: PIPELINE,
                bind_group: BIND_GROUP,
            },
            PlanetTerrainFrame {
                bounds: planet,
                ..frame()
            },
            &two_tiles(),
            PlanetTerrainGraphLimits::default(),
        ),
        Err(PlanetTerrainRenderGraphError::InvalidPlanetBounds { .. })
    ));
}

/// Three tiles that share one vertex pool and one index pool, with one
/// contiguous span per tile.
///
/// This is the shape the mesh cache publishes once it stops giving every tile
/// its own pair of buffers: the lowering sees three draws whose buffers are
/// identical and whose index spans touch.
fn pooled_triple() -> Result<Vec<PlanetTerrainTileDraw>, String> {
    use prism_world_gpu::planet_terrain_rhi::PlanetTerrainDrawRange;

    let mut tiles = Vec::new();
    for (ordinal, tile) in [
        key(0),
        TileKey::new(CubeFace::PositiveZ, 1, 0, 1)
            .map_err(|error| format!("tile key: {error:?}"))?,
        key(1),
    ]
    .into_iter()
    .enumerate()
    {
        let ordinal = u32::try_from(ordinal).unwrap_or(0);
        let first_index = ordinal * 6;
        let first_vertex = ordinal * 4;
        tiles.push(PlanetTerrainTileDraw {
            tile,
            vertex: buffer(30, 384),
            index: buffer(31, 72),
            range: PlanetTerrainDrawRange::pooled(
                tile,
                first_index..first_index + 6,
                first_vertex..first_vertex + 4,
                72,
            ),
        });
    }
    Ok(tiles)
}

/// The `(buffer, first, count)` triples a per-tile stream would draw for the
/// same tile list, ascending, with touching spans coalesced.
fn declared_draws(tiles: &[PlanetTerrainTileDraw]) -> Vec<(BufferId, u32, u32)> {
    let mut triples: Vec<(BufferId, u32, u32)> = tiles
        .iter()
        .map(|tile| {
            (
                tile.index.imported.buffer,
                tile.range.indices.start,
                tile.range.indices.end - tile.range.indices.start,
            )
        })
        .collect();
    triples.sort_unstable();
    let mut merged: Vec<(BufferId, u32, u32)> = Vec::new();
    for (buffer, first, count) in triples {
        match merged.last_mut() {
            Some(last) if last.0 == buffer && last.1 + last.2 == first => last.2 += count,
            _ => merged.push((buffer, first, count)),
        }
    }
    merged
}

#[test]
fn pooled_tiles_batch_one_binding_and_one_draw_with_an_identical_union() -> Result<(), String> {
    use prism_world_gpu::planet_terrain_render_graph::{
        build_planet_terrain_indirect_render_graph, planet_terrain_batch_plan,
        PlanetTerrainIndirectArgs,
    };

    let tiles = pooled_triple()?;
    let plan = planet_terrain_batch_plan(&tiles)
        .map_err(|error| format!("batch plan rejected the frame: {error}"))?;
    assert_eq!(plan.tiles, 3);
    assert_eq!(plan.unique_buffers, 2, "one vertex pool, one index pool");
    assert_eq!(plan.groups, 1, "the three tiles name the same buffers");
    assert_eq!(plan.draws, 1, "contiguous spans merge into one draw");
    assert_eq!(plan.indirect_records, 3, "one record per tile");
    assert_eq!(plan.command_count, 2 + 2 * plan.groups + plan.draws);
    assert_eq!(plan.command_count, 5);
    assert_eq!(plan.indirect_command_count, 2 + 3 * plan.groups);
    assert_eq!(plan.indirect_command_count, 5);

    let (device, _queue) = null_device();
    let graph = build(&tiles).map_err(|error| format!("batched graph: {error}"))?;
    let recorded = graph
        .record(&device)
        .map_err(|error| format!("null recording: {error:?}"))?;
    let Some(Pass::Render { commands, .. }) = recorded.commands().passes.first() else {
        return Err("expected one raster pass".to_string());
    };
    assert_eq!(
        commands.len(),
        plan.command_count,
        "the stream must be exactly the closed form 2 + 2G + D"
    );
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
                && *buffer == BufferId::from_parts(30, 1)
                && *offset == 0
                && size.map(core::num::NonZeroU64::get) == Some(384)
    ));
    let Some(RenderCommand::SetIndexBuffer(binding)) = commands.get(3) else {
        return Err("expected one index buffer binding".to_string());
    };
    assert_eq!(binding.buffer, BufferId::from_parts(31, 1));
    assert_eq!(binding.format, IndexFormat::Uint32);
    assert_eq!(binding.size.map(core::num::NonZeroU64::get), Some(72));
    assert!(
        matches!(
            &commands[4],
            RenderCommand::DrawIndexed { indices, base_vertex, instances }
                if indices.start == 0 && indices.end == 18 && *base_vertex == 0
                    && instances.start == 0 && instances.end == 1
        ),
        "the merged draw must cover all three spans in one command, got {:?}",
        commands[4]
    );

    // The union of what the batched stream draws is the union of the per-tile
    // spans: no index is drawn twice and none goes missing.
    assert_eq!(
        declared_draws(&tiles),
        vec![(BufferId::from_parts(31, 1), 0, 18)]
    );

    // The per-tile reference stream over the same tile keys but per-tile buffers
    // keeps its own bindings and pays 2 + 3N.
    let per_tile = two_tiles();
    let graph = build(&per_tile).map_err(|error| format!("per-tile graph: {error}"))?;
    let recorded = graph
        .record(&device)
        .map_err(|error| format!("null recording: {error:?}"))?;
    let Some(Pass::Render { commands, .. }) = recorded.commands().passes.first() else {
        return Err("expected one raster pass".to_string());
    };
    assert_eq!(commands.len(), 8, "2 + 3 * 2 tiles");

    // The indirect form turns the same group into one multi-draw record list.
    let args = PlanetTerrainIndirectArgs {
        buffer: buffer(40, 3 * 20),
        offset: 0,
    };
    let graph = build_planet_terrain_indirect_render_graph(
        EXTENT,
        targets(),
        PlanetTerrainDrawStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        frame(),
        &tiles,
        PlanetTerrainGraphLimits::default(),
        args,
    )
    .map_err(|error| format!("indirect graph: {error}"))?;
    let recorded = graph
        .record(&device)
        .map_err(|error| format!("null recording: {error:?}"))?;
    let Some(Pass::Render { commands, .. }) = recorded.commands().passes.first() else {
        return Err("expected one raster pass".to_string());
    };
    assert_eq!(commands.len(), plan.indirect_command_count);
    let indirect: Vec<&RenderCommand> = commands
        .iter()
        .filter(|command| matches!(command, RenderCommand::MultiDrawIndirect { .. }))
        .collect();
    assert_eq!(indirect.len(), 1, "one record list for the whole group");
    assert!(matches!(
        indirect[0],
        RenderCommand::MultiDrawIndirect { buffer, offset, count, stride }
            if *buffer == BufferId::from_parts(40, 1)
                && *offset == 0
                && *count == 3
                && *stride == 20
    ));

    Ok(())
}
