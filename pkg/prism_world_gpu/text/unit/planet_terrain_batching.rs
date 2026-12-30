//! Host-only evidence that multi-tile batching preserves the drawn result.
//!
//! These tests record the lowering into the null driver, so they prove three
//! things without a GPU: the command stream is exactly the closed form
//! `2 + 2 * groups + draws` (and `2 + 3 * groups` for the indirect form), the
//! index coverage of the batched stream is the same union the per-tile stream
//! draws for the same tile list, and every budget rejects a frame it cannot
//! admit before the graph is touched.
//!
//! Failures are reported as strings because the driver's error types belong to
//! `no_std` crates and need not implement `std::error::Error`.

use super::*;

use prism_render_driver::{
    BufferState, DeviceDescriptor, Extent3d, Instance, Pass, RenderCommand, RequestAdapterOptions,
    TextureFormat, TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_terrain::{CubeFace, TileKey};

use crate::FrustumPlane;

/// Render target extent; any non-zero extent works, the stream never scales.
const EXTENT: Extent3d = Extent3d::new_2d(320, 200);
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);

/// One tile's own payload: four vertices and six indices.
const TILE_VERTEX_BYTES: u64 = 4 * PLANET_TERRAIN_VERTEX_STRIDE;
const TILE_INDEX_BYTES: u64 = 6 * 4;
/// A pool serving three tiles; the index pool carries twice the minimum so a
/// sparse span layout still fits.
const POOL_VERTEX_BYTES: u64 = 3 * TILE_VERTEX_BYTES;
const POOL_INDEX_BYTES: u64 = 6 * TILE_INDEX_BYTES;
/// Indirect records for three tiles.
const ARGS_BYTES: u64 = 3 * DRAW_INDEXED_INDIRECT_ARGS_SIZE as u64;

const POOL_VERTEX: u32 = 30;
const POOL_INDEX: u32 = 31;
const ARGS_BUFFER: u32 = 40;

type TestResult = Result<(), String>;

fn buffer(index: u32, bytes: u64) -> PlanetTerrainImportedBuffer {
    PlanetTerrainImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn key(x: u32) -> TileKey {
    // Level two gives a four-tile face edge, enough for every span these tests
    // build while keeping the keys strictly ascending in `x`.
    let Ok(key) = TileKey::new(CubeFace::PositiveZ, 2, x, 0) else {
        return TileKey::root(CubeFace::PositiveZ);
    };
    key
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

/// One tile with its own pair of buffers, the classic per-tile shape.
fn sole_draw(tile: TileKey, vertex: u32, index: u32) -> PlanetTerrainTileDraw {
    PlanetTerrainTileDraw {
        tile,
        vertex: buffer(vertex, TILE_VERTEX_BYTES),
        index: buffer(index, TILE_INDEX_BYTES),
        range: PlanetTerrainDrawRange {
            key: tile,
            indices: 0..6,
            vertices: 0..4,
            bytes: 0,
        },
    }
}

/// Tiles sharing one vertex and one index pool, one span per tile.
///
/// The spans are given in pool-absolute indices, so a caller can describe both a
/// contiguous pool (merged into one draw) and a sparse one (kept per tile).
fn pooled_draws(spans: &[(u32, u32)]) -> Vec<PlanetTerrainTileDraw> {
    let mut tiles = Vec::new();
    for (ordinal, (start, end)) in spans.iter().enumerate() {
        let ordinal = u32::try_from(ordinal).unwrap_or(0);
        let first_vertex = ordinal.saturating_mul(4);
        let vertex_end = first_vertex.saturating_add(4);
        let tile = key(ordinal);
        tiles.push(PlanetTerrainTileDraw {
            tile,
            vertex: buffer(POOL_VERTEX, POOL_VERTEX_BYTES),
            index: buffer(POOL_INDEX, POOL_INDEX_BYTES),
            range: PlanetTerrainDrawRange::pooled(
                tile,
                *start..*end,
                first_vertex..vertex_end,
                POOL_INDEX_BYTES,
            ),
        });
    }
    tiles
}

/// One recorded draw, reduced to the binding it ran against and its span.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RecordedDraw {
    vertex: BufferId,
    index: BufferId,
    first: u32,
    count: u32,
}

/// The recorded stream, reduced to what the batching contract promises.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Stream {
    commands: usize,
    pass_count: usize,
    draws: Vec<RecordedDraw>,
    vertex_bindings: Vec<(BufferId, u64)>,
    index_bindings: Vec<(BufferId, u64)>,
    indirect: Vec<(BufferId, u64, u32, u32)>,
}

fn null_device() -> Result<(NullDevice, NullQueue), String> {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .ok_or_else(|| "null driver exposes no adapter".to_string())?;
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .map_err(|error| format!("null device: {error}"))
}

fn summarize(
    tiles: &[PlanetTerrainTileDraw],
    limits: PlanetTerrainGraphLimits,
    args: Option<PlanetTerrainIndirectArgs>,
) -> Result<Stream, String> {
    let graph = match args {
        Some(args) => build_planet_terrain_indirect_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            tiles,
            limits,
            args,
        ),
        None => {
            build_planet_terrain_render_graph(EXTENT, targets(), stage(), frame(), tiles, limits)
        }
    }
    .map_err(|error| format!("lowering rejected the frame: {error}"))?;
    let (device, _queue) = null_device()?;
    let recorded = graph
        .record(&device)
        .map_err(|error| format!("recording failed: {error}"))?;
    let mut stream = Stream {
        pass_count: recorded.plan().pass_count(),
        ..Stream::default()
    };
    for pass in &recorded.commands().passes {
        let Pass::Render { commands, .. } = pass else {
            continue;
        };
        stream.commands = stream.commands.saturating_add(commands.len());
        let mut vertex: Option<BufferId> = None;
        let mut index: Option<BufferId> = None;
        for command in commands {
            match command {
                RenderCommand::SetVertexBuffer { buffer, size, .. } => {
                    stream
                        .vertex_bindings
                        .push((*buffer, size.map(core::num::NonZeroU64::get).unwrap_or(0)));
                    vertex = Some(*buffer);
                }
                RenderCommand::SetIndexBuffer(binding) => {
                    stream.index_bindings.push((
                        binding.buffer,
                        binding.size.map(core::num::NonZeroU64::get).unwrap_or(0),
                    ));
                    index = Some(binding.buffer);
                }
                RenderCommand::DrawIndexed { indices, .. } => {
                    if let (Some(vertex), Some(index)) = (vertex, index) {
                        stream.draws.push(RecordedDraw {
                            vertex,
                            index,
                            first: indices.start,
                            count: indices.end.saturating_sub(indices.start),
                        });
                    }
                }
                RenderCommand::MultiDrawIndirect {
                    buffer,
                    offset,
                    count,
                    stride,
                } => stream.indirect.push((*buffer, *offset, *count, *stride)),
                _ => {}
            }
        }
    }
    Ok(stream)
}

fn direct(
    tiles: &[PlanetTerrainTileDraw],
    limits: PlanetTerrainGraphLimits,
) -> Result<Stream, String> {
    summarize(tiles, limits, None)
}

fn plane_bits(frame: &PlanetTerrainFrame) -> Vec<[u32; 4]> {
    frame
        .frustum
        .iter()
        .map(|plane| {
            [
                plane.normal[0].to_bits(),
                plane.normal[1].to_bits(),
                plane.normal[2].to_bits(),
                plane.distance.to_bits(),
            ]
        })
        .collect()
}

/// Coalesces spans into ascending, touching-or-disjoint runs.
fn coalesce(spans: &mut Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    spans.sort_unstable();
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (first, count) in spans.drain(..) {
        match runs.last_mut() {
            Some(last) if last.0.saturating_add(last.1) == first => {
                last.1 = last.1.saturating_add(count);
            }
            _ => runs.push((first, count)),
        }
    }
    runs
}

/// Index coverage per physical index buffer, ascending by buffer.
fn index_coverage(stream: &Stream) -> Vec<(BufferId, Vec<(u32, u32)>)> {
    let mut buffers: Vec<(BufferId, Vec<(u32, u32)>)> = Vec::new();
    for draw in &stream.draws {
        match buffers.last_mut() {
            Some((buffer, spans)) if *buffer == draw.index => spans.push((draw.first, draw.count)),
            _ => buffers.push((draw.index, vec![(draw.first, draw.count)])),
        }
    }
    buffers
        .into_iter()
        .map(|(buffer, mut spans)| (buffer, coalesce(&mut spans)))
        .collect()
}

/// The same coverage derived from the tile list: what a per-tile stream draws.
fn declared_coverage(tiles: &[PlanetTerrainTileDraw]) -> Vec<(BufferId, Vec<(u32, u32)>)> {
    let mut buffers: Vec<(BufferId, Vec<(u32, u32)>)> = Vec::new();
    for tile in tiles {
        let span = (
            tile.range.indices.start,
            tile.range
                .indices
                .end
                .saturating_sub(tile.range.indices.start),
        );
        match buffers.last_mut() {
            Some((buffer, spans)) if *buffer == tile.index.imported.buffer => spans.push(span),
            _ => buffers.push((tile.index.imported.buffer, vec![span])),
        }
    }
    buffers
        .into_iter()
        .map(|(buffer, mut spans)| (buffer, coalesce(&mut spans)))
        .collect()
}

#[test]
fn pooled_tiles_fold_into_one_binding_and_one_draw() -> TestResult {
    let tiles = pooled_draws(&[(0, 6), (6, 12), (12, 18)]);
    let plan = planet_terrain_batch_plan(&tiles)
        .map_err(|error| format!("batch plan rejected the tiles: {error}"))?;
    assert_eq!(plan.tiles, 3);
    assert_eq!(plan.unique_buffers, 2, "one vertex pool and one index pool");
    assert_eq!(plan.groups, 1, "one contiguous run names the same buffers");
    assert_eq!(plan.draws, 1, "contiguous spans merge into one draw");
    assert_eq!(plan.indirect_records, 3);
    assert_eq!(plan.command_count, 2 + 2 * plan.groups + plan.draws);
    assert_eq!(plan.command_count, 5);

    let stream = direct(&tiles, PlanetTerrainGraphLimits::default())?;
    assert_eq!(stream.pass_count, 1);
    assert_eq!(
        stream.commands, plan.command_count,
        "the recorded stream must be exactly the closed form"
    );
    assert_eq!(stream.draws.len(), 1);
    assert_eq!(
        stream.vertex_bindings,
        vec![(BufferId::from_parts(POOL_VERTEX, 1), POOL_VERTEX_BYTES)],
        "the pool is bound once, at its full size"
    );
    assert_eq!(
        stream.index_bindings,
        vec![(BufferId::from_parts(POOL_INDEX, 1), POOL_INDEX_BYTES)]
    );
    assert_eq!(
        index_coverage(&stream),
        declared_coverage(&tiles),
        "the merged draw covers exactly the union of the per-tile spans"
    );
    assert_eq!(stream.draws[0].first, 0);
    assert_eq!(stream.draws[0].count, 18);
    Ok(())
}

#[test]
fn unshared_tiles_keep_the_per_tile_stream() -> TestResult {
    let tiles = vec![sole_draw(key(0), 10, 11), sole_draw(key(1), 12, 13)];
    let plan = planet_terrain_batch_plan(&tiles)
        .map_err(|error| format!("batch plan rejected the tiles: {error}"))?;
    assert_eq!(plan.groups, 2, "distinct buffers must not be merged");
    assert_eq!(plan.draws, 2);
    assert_eq!(plan.unique_buffers, 4);
    assert_eq!(plan.indirect_records, 0, "a lone tile needs no record");

    let stream = direct(&tiles, PlanetTerrainGraphLimits::default())?;
    assert_eq!(stream.commands, 8, "2 preamble commands plus 3 per tile");
    assert_eq!(stream.commands, 2 + 3 * tiles.len());
    assert_eq!(stream.commands, plan.command_count);
    assert_eq!(
        stream.draws,
        vec![
            RecordedDraw {
                vertex: BufferId::from_parts(10, 1),
                index: BufferId::from_parts(11, 1),
                first: 0,
                count: 6,
            },
            RecordedDraw {
                vertex: BufferId::from_parts(12, 1),
                index: BufferId::from_parts(13, 1),
                first: 0,
                count: 6,
            },
        ],
        "each tile keeps its own binding and its own six indices"
    );
    assert_eq!(stream.vertex_bindings.len(), 2);
    assert_eq!(stream.index_bindings.len(), 2);
    assert_eq!(index_coverage(&stream), declared_coverage(&tiles));
    Ok(())
}

#[test]
fn partial_pool_sharing_fails_closed() {
    // A shared vertex pool with per-tile index buffers cannot be expressed as one
    // group, and binding the pool into two groups would draw the same memory in
    // two roles: the lowering rejects it instead of guessing.
    let mut tiles = vec![
        sole_draw(key(0), POOL_VERTEX, 11),
        sole_draw(key(1), POOL_VERTEX, 13),
    ];
    for tile in &mut tiles {
        tile.vertex.bytes = POOL_VERTEX_BYTES;
    }
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            &tiles,
            PlanetTerrainGraphLimits::default(),
        ),
        Err(PlanetTerrainRenderGraphError::AliasedBuffer { .. })
    ));
}

#[test]
fn batched_stream_is_reproducible() -> TestResult {
    let tiles = pooled_draws(&[(0, 6), (6, 12), (12, 18)]);
    let first = direct(&tiles, PlanetTerrainGraphLimits::default())?;
    let second = direct(&tiles, PlanetTerrainGraphLimits::default())?;
    assert_eq!(first, second, "two recordings must agree field by field");

    let first_plan = planet_terrain_batch_plan(&tiles)
        .map_err(|error| format!("batch plan rejected the tiles: {error}"))?;
    let second_plan = planet_terrain_batch_plan(&tiles)
        .map_err(|error| format!("batch plan rejected the tiles: {error}"))?;
    assert_eq!(first_plan, second_plan);

    // The frame's float inputs are compared by bits, so a rebuild cannot hide a
    // sign-of-zero or NaN-payload difference behind `==`.
    let source = frame();
    let rebuilt = frame();
    assert_eq!(
        (
            source.bounds.center.map(f32::to_bits),
            source.bounds.radius.to_bits(),
        ),
        (
            rebuilt.bounds.center.map(f32::to_bits),
            rebuilt.bounds.radius.to_bits(),
        )
    );
    assert_eq!(plane_bits(&source), plane_bits(&rebuilt));
    Ok(())
}

#[test]
fn budgets_bind_draws_buffers_and_records() {
    let tiles = pooled_draws(&[(0, 6), (6, 12), (12, 18)]);

    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            &tiles,
            PlanetTerrainGraphLimits {
                max_draws: 2,
                ..PlanetTerrainGraphLimits::default()
            },
        ),
        Err(PlanetTerrainRenderGraphError::DrawBudgetExceeded {
            tiles: 3,
            max_draws: 2,
        })
    ));
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            &tiles,
            PlanetTerrainGraphLimits {
                max_unique_buffers: 1,
                ..PlanetTerrainGraphLimits::default()
            },
        ),
        Err(PlanetTerrainRenderGraphError::UniqueBufferBudgetExceeded {
            buffers: 2,
            limit: 1,
        })
    ));
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            &tiles,
            PlanetTerrainGraphLimits {
                max_indirect_records: 2,
                ..PlanetTerrainGraphLimits::default()
            },
        ),
        Err(
            PlanetTerrainRenderGraphError::IndirectRecordBudgetExceeded {
                records: 3,
                limit: 2,
            }
        )
    ));

    // A zero ceiling can never admit a frame, so it is rejected as degenerate
    // rather than as a frame-specific overflow.
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            &tiles,
            PlanetTerrainGraphLimits {
                max_unique_buffers: 0,
                ..PlanetTerrainGraphLimits::default()
            },
        ),
        Err(PlanetTerrainRenderGraphError::DegenerateBufferBudget {
            max_unique_buffers: 0,
        })
    ));
    assert!(matches!(
        build_planet_terrain_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            &tiles,
            PlanetTerrainGraphLimits {
                max_indirect_records: 0,
                ..PlanetTerrainGraphLimits::default()
            },
        ),
        Err(PlanetTerrainRenderGraphError::DegenerateIndirectBudget {
            max_indirect_records: 0,
        })
    ));
}

#[test]
fn indirect_records_batch_a_group_into_one_command() -> TestResult {
    // Sparse spans: no merge is possible, so the direct form pays one draw per
    // tile while the indirect form pays one command for the whole group.
    let tiles = pooled_draws(&[(0, 6), (8, 14), (16, 22)]);
    let plan = planet_terrain_batch_plan(&tiles)
        .map_err(|error| format!("batch plan rejected the tiles: {error}"))?;
    assert_eq!(plan.groups, 1);
    assert_eq!(plan.draws, 3);
    assert_eq!(plan.command_count, 2 + 2 + 3);
    assert_eq!(plan.indirect_command_count, 2 + 3);

    let direct_stream = direct(&tiles, PlanetTerrainGraphLimits::default())?;
    assert_eq!(direct_stream.commands, plan.command_count);
    assert_eq!(direct_stream.draws.len(), 3);
    assert!(direct_stream.indirect.is_empty());

    let args = PlanetTerrainIndirectArgs {
        buffer: buffer(ARGS_BUFFER, ARGS_BYTES),
        offset: 0,
    };
    let indirect_stream = summarize(&tiles, PlanetTerrainGraphLimits::default(), Some(args))?;
    assert_eq!(
        indirect_stream.commands, plan.indirect_command_count,
        "one group binds twice and records one multi-draw"
    );
    assert_eq!(
        indirect_stream.indirect,
        vec![(
            BufferId::from_parts(ARGS_BUFFER, 1),
            0,
            3,
            DRAW_INDEXED_INDIRECT_ARGS_SIZE
        )],
        "records are packed one per tile in tile order"
    );
    assert!(indirect_stream.draws.is_empty());
    assert_eq!(
        indirect_stream.index_bindings,
        vec![(BufferId::from_parts(POOL_INDEX, 1), POOL_INDEX_BYTES)]
    );

    // A single tile needs no record, so it stays a direct draw in both forms.
    let lonely = pooled_draws(&[(0, 6)]);
    let lonely_plan = planet_terrain_batch_plan(&lonely)
        .map_err(|error| format!("batch plan rejected the tiles: {error}"))?;
    assert_eq!(lonely_plan.indirect_records, 0);
    let lonely_stream = summarize(
        &lonely,
        PlanetTerrainGraphLimits::default(),
        Some(PlanetTerrainIndirectArgs {
            buffer: buffer(ARGS_BUFFER, ARGS_BYTES),
            offset: 0,
        }),
    )?;
    assert_eq!(lonely_stream.draws.len(), 1);
    assert!(lonely_stream.indirect.is_empty());
    assert_eq!(lonely_stream.commands, lonely_plan.indirect_command_count);

    // The argument buffer must cover every record the frame reads.
    let short = PlanetTerrainIndirectArgs {
        buffer: buffer(ARGS_BUFFER, ARGS_BYTES.saturating_sub(1)),
        offset: 0,
    };
    assert!(matches!(
        build_planet_terrain_indirect_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            &tiles,
            PlanetTerrainGraphLimits::default(),
            short,
        ),
        Err(PlanetTerrainRenderGraphError::IndirectArgsOutOfBounds {
            offset: 0,
            bytes,
            needed,
        }) if bytes == ARGS_BYTES - 1 && needed == ARGS_BYTES
    ));
    Ok(())
}
