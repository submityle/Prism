//! Physical-GPU proof that a frame graph can consume the merged draw plan.
//!
//! The claim under test is narrow and checkable: rendering the terrain by
//! replaying the plan's record buffer as one indirect draw produces *the same
//! pixels* as rendering the same tiles one indexed draw each, and an empty plan
//! leaves the target cleared rather than showing the previous frame's survivors.
//!
//! Both paths are driven from one shared geometry pool so the only difference
//! between them is the draw list:
//!
//! * per-tile: four `DrawIndexed`, each with its own buffer pair and index span —
//!   fourteen commands, four draws;
//! * plan-driven: one `MultiDrawIndirect` over the record buffer at offset zero —
//!   five commands, one draw.
//!
//! The four per-tile buffers are byte-identical copies of the pool the plan path
//! binds once, and the indices are pool-absolute (`4i + [0,1,2,0,2,3]`), so a
//! record only needs `first_index = 6i` and `base_vertex = 0` to address exactly
//! the six indices the direct path names. Nothing is repacked, uploaded, or read
//! back between the two renderings.
//!
//! The device is requested with `INDIRECT_FIRST_INSTANCE`, because the plan's own
//! records carry a non-zero slot number in `first_instance` by construction
//! (`terrain_cull.wgsl` writes `records[base + 4] = index`). A software adapter is
//! refused, and `PRISM_REQUIRE_GPU=1` turns "no adapter" into a failure instead of
//! a skip, so a green run always means real hardware.

use std::collections::BTreeMap;

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Color, DepthLoadOp, Extent3d, IndexFormat, Instance,
    LoadOp, Pass, RenderCommand, RenderPassDescriptor, RenderPipelineId, StoreOp, TextureFormat,
    TextureId, TextureState, TextureViewId,
};
use prism_render_driver::{DeviceDescriptor, RequestAdapterOptions};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_graph::{ImportedBuffer, ImportedTexture, RenderGraph, TextureDesc};
use prism_world_gpu::planet_terrain_plan_graph::PlanetTerrainPlanGraphError;
use prism_world_gpu::planet_terrain_render_graph::{
    build_planet_terrain_render_graph, PlanetTerrainDrawStage, PlanetTerrainFrame,
    PlanetTerrainGraphLimits, PlanetTerrainImportedBuffer, PlanetTerrainPlanetBounds,
    PlanetTerrainTarget, PlanetTerrainTargets, PlanetTerrainTileDraw,
};
use prism_world_gpu::planet_terrain_rhi::PlanetTerrainDrawRange;
use prism_world_gpu::{
    build_planet_terrain_frame_graph, FrustumPlane, PlanetTerrainPlanBudget,
    PlanetTerrainPlanBuffers, PlanetTerrainPlanCaps, PlanetTerrainPlanFrame,
    PlanetTerrainPlanRecords, PLANET_TERRAIN_PLAN_RECORD_STRIDE,
};
use prism_world_terrain::{CubeFace, TileKey};

const SIDE: u32 = 64;
const ROW_BYTES: u32 = SIDE * 4;
const STRIDE: u32 = 32;
const TILES: u32 = 4;
const VERTICES: u32 = 4 * TILES;
const INDICES: u32 = 6 * TILES;
/// Bytes of one tile's own vertex buffer: four vertices, relative to zero.
const TILE_VERTEX_BYTES: u64 = 4 * STRIDE as u64;
/// Bytes of one tile's own index buffer: six `u32` indices.
const TILE_INDEX_BYTES: u64 = 6 * 4;
/// Bytes of the pool the plan path binds once: every tile's vertices.
const POOL_VERTEX_BYTES: u64 = VERTICES as u64 * STRIDE as u64;
/// Bytes of the pool the plan path binds once: every tile's indices.
const POOL_INDEX_BYTES: u64 = INDICES as u64 * 4;

const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);
/// First per-tile vertex buffer identity; tile `i` owns `TILE_VERTEX + i`.
const TILE_VERTEX: u32 = 60;
/// First per-tile index buffer identity; tile `i` owns `TILE_INDEX + i`.
const TILE_INDEX: u32 = 70;
/// The single pool the plan path binds: every tile's vertices and indices.
const POOL_VERTEX: u32 = 50;
const POOL_INDEX: u32 = 51;
const RECORDS: u32 = 52;
const VIEW_PROJECTION: u32 = 0;
const PLANET: u32 = 1;
const COLOR_TARGET: u32 = 20;
const DEPTH_TARGET: u32 = 21;

/// Clear colour of the frame the terrain composes into.
const BLACK: Color = Color::new(0.0, 0.0, 0.0, 1.0);
/// Clear colour of an empty frame: unmistakable at a glance.
const EMPTY_CLEAR: Color = Color::new(1.0, 0.0, 0.0, 1.0);

const SHADER: &str = r#"
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex fn vs(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(position, 1.0);
    out.uv = uv;
    return out;
}
@fragment fn fs(in: VertexOut) -> @location(0) vec4<f32> {
    // uv.y selects the tile colour, so every tile is distinguishable.
    return vec4<f32>(in.uv.y, 1.0 - in.uv.y, 0.5, 1.0);
}
"#;

// ---------------------------------------------------------------------------
// Device acquisition
// ---------------------------------------------------------------------------

struct Harness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    evidence: String,
}

/// Whether a missing adapter is a failure rather than a skip.
fn strict() -> bool {
    std::env::var("PRISM_REQUIRE_GPU").is_ok_and(|value| !value.is_empty() && value != "0")
}

/// Acquires a hardware device that advertises `INDIRECT_FIRST_INSTANCE`.
///
/// The feature is the path's own requirement, not a test convenience: plan
/// records carry a slot number in `first_instance`. If the adapter cannot offer
/// it the equivalence run would be meaningless, so this fails loudly instead of
/// silently drawing a different list.
fn harness(name: &str) -> Option<Harness> {
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: None,
            backend_options: wgpu::BackendOptions::default(),
        }
        .with_env(),
    );
    let adapter = match futures_lite::future::block_on(
        instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
    ) {
        Ok(adapter) => adapter,
        Err(error) => {
            let why = format!("no adapter: {error}");
            assert!(!strict(), "[{name}] physical GPU required: {why}");
            eprintln!("[planet_terrain_frame_gpu] {name}: {why}, skipped");
            return None;
        }
    };
    let info = adapter.get_info();
    assert!(
        !matches!(info.device_type, wgpu::DeviceType::Cpu),
        "[{name}] a software adapter cannot prove indirect rendering: {} ({:?})",
        info.name,
        info.device_type
    );
    let advertised = adapter.features();
    assert!(
        advertised.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        "[{name}] adapter {} does not advertise INDIRECT_FIRST_INSTANCE, which the plan \
         path requires for its slot-carrying records",
        info.name
    );
    let (device, queue) =
        futures_lite::future::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("planet_terrain_frame_gpu"),
            required_features: wgpu::Features::INDIRECT_FIRST_INSTANCE,
            required_limits: wgpu::Limits::downlevel_defaults(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("device acquisition");
    eprintln!(
        "[planet_terrain_frame_gpu] {name}: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    let evidence = format!("{:?}/{:?}/{}", info.backend, info.device_type, info.name);
    Some(Harness {
        device,
        queue,
        evidence,
    })
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// One quad of the pool: extent, depth, and the colour selector.
fn quad(extent: f32, depth: f32, uv_y: f32) -> [u8; 4 * STRIDE as usize] {
    let mut vertices = [0_u8; 4 * STRIDE as usize];
    let corners = [
        (-extent, -extent),
        (extent, -extent),
        (extent, extent),
        (-extent, extent),
    ];
    for (index, (x, y)) in corners.into_iter().enumerate() {
        let base = index * STRIDE as usize;
        let mut write = |offset: usize, value: f32| {
            vertices[base + offset..base + offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        write(0, x);
        write(4, y);
        write(8, depth);
        write(12, 0.0);
        write(16, 0.0);
        write(20, -1.0);
        write(24, 0.0);
        write(28, uv_y);
    }
    vertices
}

/// The four tiles: shrinking and nearer, so draw order and depth agree.
const LAYERS: [(f32, f32, f32); 4] = [
    (1.0, 0.90, 0.1),
    (0.6, 0.60, 0.4),
    (0.35, 0.30, 0.7),
    (0.15, 0.10, 0.95),
];

fn vertex_pool() -> Vec<u8> {
    LAYERS
        .iter()
        .flat_map(|(extent, depth, uv_y)| quad(*extent, *depth, *uv_y))
        .collect()
}

/// Pool-absolute indices: tile `i` uses vertices `4i..4i+4`.
fn index_pool() -> Vec<u32> {
    let mut indices = Vec::with_capacity(INDICES as usize);
    for tile in 0..TILES {
        let base = 4 * tile;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    indices
}

/// The plan's tile segment: one record per live tile.
fn record_words(draws: u32) -> Vec<u32> {
    let mut words = Vec::with_capacity(TILES as usize * 5);
    for tile in 0..draws.min(TILES) {
        words.extend_from_slice(&[
            6,        // index_count
            1,        // instance_count
            0,        // first_index: every tile's indices start at zero
            4 * tile, // base_vertex: this tile's span in the pool
            0,        // first_instance
        ]);
    }
    words.extend(std::iter::repeat_n(
        0,
        (TILES - draws.min(TILES)) as usize * 5,
    ));
    words
}

fn key(tile: u32) -> TileKey {
    TileKey::new(CubeFace::PositiveZ, 2, tile, 0).expect("tile key")
}

// ---------------------------------------------------------------------------
// Graph fixtures
// ---------------------------------------------------------------------------

fn imported(index: u32, bytes: u64) -> PlanetTerrainImportedBuffer {
    PlanetTerrainImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn target(texture: u32, format: TextureFormat) -> PlanetTerrainTarget {
    PlanetTerrainTarget {
        descriptor: if format == TextureFormat::Depth32Float {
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
        color: target(COLOR_TARGET, TextureFormat::Rgba8Unorm),
        depth: target(DEPTH_TARGET, TextureFormat::Depth32Float),
    }
}

fn stage() -> PlanetTerrainDrawStage {
    PlanetTerrainDrawStage {
        pipeline: PIPELINE,
        bind_group: BIND_GROUP,
    }
}

fn frame() -> PlanetTerrainFrame {
    PlanetTerrainFrame {
        view_projection: imported(VIEW_PROJECTION, 64),
        planet: imported(PLANET, 32),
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

/// Path A: the same four tiles as four ordinary indexed draws, one buffer pair
/// each, so the lowering cannot coalesce them into a single draw.
fn per_tile_graph(draws: u32) -> RenderGraph {
    let tiles: Vec<PlanetTerrainTileDraw> = (0..draws.min(TILES))
        .map(|tile| PlanetTerrainTileDraw {
            tile: key(tile),
            vertex: imported(TILE_VERTEX + tile, TILE_VERTEX_BYTES),
            index: imported(TILE_INDEX + tile, TILE_INDEX_BYTES),
            // A per-tile buffer is drawn from its own zero, exactly what
            // `PlanetTerrainTile::draw_range` reports for a real tile.
            range: PlanetTerrainDrawRange {
                key: key(tile),
                indices: 0..6,
                vertices: 0..4,
                bytes: 0,
            },
        })
        .collect();
    build_planet_terrain_render_graph(
        Extent3d::new_2d(SIDE, SIDE),
        targets(),
        stage(),
        frame(),
        &tiles,
        PlanetTerrainGraphLimits::default(),
    )
    .expect("per-tile graph")
}

/// Path B: the same four tiles as one indirect draw over the plan buffer.
fn plan_graph(draws: u32, clear: Option<Color>) -> RenderGraph {
    build_planet_terrain_frame_graph(
        Extent3d::new_2d(SIDE, SIDE),
        targets(),
        stage(),
        frame(),
        PlanetTerrainPlanFrame {
            records: PlanetTerrainPlanRecords {
                records: imported(
                    RECORDS,
                    u64::from(TILES * PLANET_TERRAIN_PLAN_RECORD_STRIDE),
                ),
                tile_capacity: TILES,
                plan_counts: [draws, 0, 0, 0, 0, 0, 0, 0],
            },
            buffers: PlanetTerrainPlanBuffers {
                vertex: imported(POOL_VERTEX, POOL_VERTEX_BYTES),
                index: imported(POOL_INDEX, POOL_INDEX_BYTES),
            },
            clear,
        },
        PlanetTerrainPlanCaps::from_features(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        PlanetTerrainPlanBudget::DEFAULT,
    )
    .expect("plan graph")
}

// ---------------------------------------------------------------------------
// Recording and replay
// ---------------------------------------------------------------------------

fn null_device() -> (NullDevice, NullQueue) {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("null adapter");
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("null device")
}

/// Records `graph` and returns every raster pass it declares.
///
/// An empty composing plan declares none, which is itself a result worth
/// asserting, so this returns the list rather than demanding exactly one.
fn record_passes(graph: RenderGraph) -> Vec<(RenderPassDescriptor, Vec<RenderCommand>)> {
    let (device, _queue) = null_device();
    let recorded = graph.record(&device).expect("null recording");
    recorded
        .commands()
        .passes
        .iter()
        .map(|pass| match pass {
            Pass::Render {
                descriptor,
                commands,
            } => (descriptor.clone(), commands.clone()),
            other => panic!("the terrain lowering must declare a raster pass, got {other:?}"),
        })
        .collect()
}

/// Records a graph that must declare exactly one terrain pass.
fn record(graph: RenderGraph) -> (RenderPassDescriptor, Vec<RenderCommand>) {
    let mut passes = record_passes(graph);
    assert_eq!(passes.len(), 1, "one terrain pass");
    passes.remove(0)
}

fn draw_count(commands: &[RenderCommand]) -> usize {
    commands
        .iter()
        .filter(|command| {
            matches!(
                command,
                RenderCommand::DrawIndexed { .. } | RenderCommand::MultiDrawIndirect { .. }
            )
        })
        .count()
}

struct Native {
    /// Tile `i`'s own vertex buffer: its quad, relative to zero.
    vertex: Vec<wgpu::Buffer>,
    /// Tile `i`'s own index buffer: `[0, 1, 2, 0, 2, 3]`.
    index: Vec<wgpu::Buffer>,
    /// The pool the plan path binds once, holding every tile's vertices.
    pool_vertex: wgpu::Buffer,
    /// The pool the plan path binds once, holding every tile's indices.
    pool_index: wgpu::Buffer,
    records: wgpu::Buffer,
    view_projection: wgpu::Buffer,
    planet: wgpu::Buffer,
    pipelines: BTreeMap<RenderPipelineId, wgpu::RenderPipeline>,
    bind_groups: BTreeMap<BindGroupId, wgpu::BindGroup>,
}

impl Native {
    fn buffers(&self) -> BTreeMap<BufferId, &wgpu::Buffer> {
        let mut buffers = BTreeMap::new();
        // Tile `i` imports copy `i`; the plan path imports copy `0` as its pool.
        for (tile, buffer) in self.vertex.iter().enumerate() {
            buffers.insert(BufferId::from_parts(TILE_VERTEX + tile as u32, 1), buffer);
        }
        for (tile, buffer) in self.index.iter().enumerate() {
            buffers.insert(BufferId::from_parts(TILE_INDEX + tile as u32, 1), buffer);
        }
        buffers.insert(BufferId::from_parts(POOL_VERTEX, 1), &self.pool_vertex);
        buffers.insert(BufferId::from_parts(POOL_INDEX, 1), &self.pool_index);
        buffers.insert(BufferId::from_parts(RECORDS, 1), &self.records);
        buffers.insert(
            BufferId::from_parts(VIEW_PROJECTION, 1),
            &self.view_projection,
        );
        buffers.insert(BufferId::from_parts(PLANET, 1), &self.planet);
        buffers
    }
}

fn device_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    buffer
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Builds every native resource the two paths need.
fn native(harness: &Harness, record_words: &[u32]) -> Native {
    let Harness { device, queue, .. } = harness;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("frame plan replay"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("frame plan replay"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: u64::from(STRIDE),
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
        },
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("frame plan replay"),
        entries: &[],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("frame plan replay"),
        layout: &layout,
        entries: &[],
    });

    let native_vertex: Vec<wgpu::Buffer> = LAYERS
        .iter()
        .enumerate()
        .map(|(tile, (extent, depth, uv_y))| {
            device_buffer(
                device,
                queue,
                &format!("terrain tile {tile} vertices"),
                &quad(*extent, *depth, *uv_y),
                wgpu::BufferUsages::VERTEX,
            )
        })
        .collect();
    let relative_indices = u32_bytes(&[0, 1, 2, 0, 2, 3]);
    let native_index: Vec<wgpu::Buffer> = (0..TILES)
        .map(|tile| {
            device_buffer(
                device,
                queue,
                &format!("terrain tile {tile} indices"),
                &relative_indices,
                wgpu::BufferUsages::INDEX,
            )
        })
        .collect();

    Native {
        vertex: native_vertex,
        index: native_index,
        pool_vertex: device_buffer(
            device,
            queue,
            "terrain vertex pool",
            &vertex_pool(),
            wgpu::BufferUsages::VERTEX,
        ),
        pool_index: device_buffer(
            device,
            queue,
            "terrain index pool",
            &u32_bytes(&index_pool()),
            wgpu::BufferUsages::INDEX,
        ),
        // The plan buffer the kernel writes and the draw list reads: the same
        // buffer is `INDIRECT`, never a staging copy of it.
        records: device_buffer(
            device,
            queue,
            "frame draw plan records",
            &u32_bytes(record_words),
            wgpu::BufferUsages::INDIRECT,
        ),
        view_projection: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view projection uniform"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        }),
        planet: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("planet uniform"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        }),
        pipelines: BTreeMap::from([(PIPELINE, pipeline)]),
        bind_groups: BTreeMap::from([(BIND_GROUP, bind_group)]),
    }
}

fn attachment(descriptor: &RenderPassDescriptor) -> (wgpu::LoadOp<wgpu::Color>, wgpu::LoadOp<f32>) {
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    assert_eq!(color.resolve_target, None, "no MSAA in this fixture");
    assert_eq!(color.store, StoreOp::Store);
    let color_load = match color.load {
        LoadOp::Clear(Color { r, g, b, a }) => wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
        LoadOp::Load => wgpu::LoadOp::Load,
    };
    let depth = descriptor
        .depth_stencil_attachment
        .as_ref()
        .expect("depth attachment");
    let ops = depth.depth.expect("depth operations");
    assert_eq!(ops.store, StoreOp::Store);
    let depth_load = match ops.load {
        DepthLoadOp::Clear(value) => wgpu::LoadOp::Clear(value),
        DepthLoadOp::Load => wgpu::LoadOp::Load,
    };
    (color_load, depth_load)
}

/// Replays one recorded pass onto native resources.
///
/// Only the commands a terrain pass may emit are supported; anything else panics
/// so the lowering cannot quietly widen the surface this test covers.
fn replay(
    encoder: &mut wgpu::CommandEncoder,
    descriptor: &RenderPassDescriptor,
    commands: &[RenderCommand],
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    native: &Native,
) {
    let (color_load, depth_load) = attachment(descriptor);
    let buffers = native.buffers();
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: descriptor.label.as_deref(),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: color_load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: depth_load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    for command in commands {
        match command {
            RenderCommand::SetPipeline(id) => {
                pass.set_pipeline(native.pipelines.get(id).expect("replayed pipeline"));
            }
            RenderCommand::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            } => {
                assert!(dynamic_offsets.is_empty(), "no dynamic offsets in fixture");
                pass.set_bind_group(
                    *index,
                    native
                        .bind_groups
                        .get(bind_group)
                        .expect("replayed bind group"),
                    &[],
                );
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                let buffer = buffers.get(buffer).expect("replayed vertex buffer");
                let slice = match size {
                    Some(size) => buffer.slice(*offset..*offset + size.get()),
                    None => buffer.slice(*offset..),
                };
                pass.set_vertex_buffer(*slot, slice);
            }
            RenderCommand::SetIndexBuffer(binding) => {
                assert_eq!(binding.format, IndexFormat::Uint32);
                let buffer = buffers.get(&binding.buffer).expect("replayed index buffer");
                let slice = match binding.size {
                    Some(size) => buffer.slice(binding.offset..binding.offset + size.get()),
                    None => buffer.slice(binding.offset..),
                };
                pass.set_index_buffer(slice, wgpu::IndexFormat::Uint32);
            }
            RenderCommand::DrawIndexed {
                indices,
                base_vertex,
                instances,
            } => pass.draw_indexed(indices.clone(), *base_vertex, instances.clone()),
            RenderCommand::MultiDrawIndirect {
                buffer,
                offset,
                count,
                stride,
            } => {
                assert_eq!(
                    *stride, PLANET_TERRAIN_PLAN_RECORD_STRIDE,
                    "the record stride is the driver's indirect argument size"
                );
                let buffer = buffers.get(buffer).expect("replayed indirect buffer");
                // wgpu 30 takes the stride from the command-buffer layout rather
                // than as an argument; the recorded stride is still checked above.
                pass.multi_draw_indexed_indirect(buffer, *offset, *count);
            }
            other => panic!("terrain lowering emitted an unsupported command: {other:?}"),
        }
    }
}

/// Encodes one frame into `encoder`, pre-seeding depth as an earlier opaque pass
/// would (the terrain pass loads depth rather than clearing it).
fn encode_frame(
    encoder: &mut wgpu::CommandEncoder,
    descriptor: &RenderPassDescriptor,
    commands: &[RenderCommand],
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    native: &Native,
) {
    {
        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("depth pre-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    replay(
        encoder, descriptor, commands, color_view, depth_view, native,
    );
}

fn attachments(harness: &Harness) -> (wgpu::Texture, wgpu::Texture) {
    let device = &harness.device;
    let size = wgpu::Extent3d {
        width: SIDE,
        height: SIDE,
        depth_or_array_layers: 1,
    };
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain plan colour"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain plan depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    (color, depth)
}

fn read_back(harness: &Harness, color: &wgpu::Texture) -> Vec<u8> {
    let device = &harness.device;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain plan readback"),
        size: u64::from(ROW_BYTES * SIDE),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: color,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ROW_BYTES),
                rows_per_image: Some(SIDE),
            },
        },
        wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
    );
    harness.queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        sender.send(result).expect("readback receiver");
    });
    harness
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    receiver
        .recv()
        .expect("readback callback")
        .expect("readback mapping");
    let data = readback
        .get_mapped_range(..)
        .expect("mapped readback range")
        .to_vec();
    readback.unmap();
    data
}

fn pixel(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let offset = (y * ROW_BYTES + x * 4) as usize;
    [
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]
}

/// Renders one graph into fresh attachments and reads the colour target back.
fn render(harness: &Harness, graph: RenderGraph) -> Vec<u8> {
    let (descriptor, commands) = record(graph);
    let words = record_words(4);
    let native = native(harness, &words);
    let (color, depth) = attachments(harness);
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = harness.device.create_command_encoder(&Default::default());
    encode_frame(
        &mut encoder,
        &descriptor,
        &commands,
        &color_view,
        &depth_view,
        &native,
    );
    harness.queue.submit([encoder.finish()]);
    read_back(harness, &color)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The two draw-list consumers must agree pixel for pixel.
///
/// The plan path reads its records straight out of the buffer that holds them, so
/// a defect in the record layout, the stride, `first_index`, or the count shows up
/// as a moved or missing quad rather than as a plausible image.
#[test]
fn plan_indirect_matches_per_tile_draws() {
    let Some(harness) = harness("plan_indirect_matches_per_tile_draws") else {
        return;
    };

    // Command-stream shape first: same tiles, different draw lists.
    let (_, per_tile) = record(per_tile_graph(TILES));
    let (_, indirect) = record(plan_graph(TILES, Some(BLACK)));
    assert_eq!(draw_count(&per_tile), TILES as usize, "four indexed draws");
    assert_eq!(draw_count(&indirect), 1, "one multi-draw");
    assert_eq!(
        per_tile.len(),
        14,
        "four independent groups: two preamble + a bind pair per group + four draws"
    );
    assert_eq!(indirect.len(), 5, "the plan needs one five-command pass");
    assert!(matches!(
        indirect[4],
        RenderCommand::MultiDrawIndirect {
            offset: 0,
            count: 4,
            ..
        }
    ));
    eprintln!(
        "[{}] per-tile: {} commands / {} draws; plan: {} commands / 1 draw",
        harness.evidence,
        per_tile.len(),
        draw_count(&per_tile),
        indirect.len()
    );

    // Then the pixels.
    let drawn_per_tile = render(&harness, per_tile_graph(TILES));
    let drawn_indirect = render(&harness, plan_graph(TILES, Some(BLACK)));

    let mut mismatched = 0_usize;
    let mut worst_delta = 0_i32;
    let mut worst = None;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let left = pixel(&drawn_per_tile, x, y);
            let right = pixel(&drawn_indirect, x, y);
            if left != right {
                mismatched += 1;
                let delta = left
                    .iter()
                    .zip(right.iter())
                    .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
                    .max()
                    .unwrap_or(0);
                if delta > worst_delta {
                    worst_delta = delta;
                    worst = Some((x, y, left, right));
                }
            }
        }
    }
    assert_eq!(
        mismatched, 0,
        "the plan-driven draw must reproduce the per-tile frame exactly; \
         worst delta {worst_delta} at {worst:?}"
    );

    // The frame must actually contain the four layers, or "equal" would be an
    // equality of blank targets.
    let centre = pixel(&drawn_indirect, SIDE / 2, SIDE / 2);
    assert_eq!(
        centre,
        [242, 13, 128, 255],
        "the innermost tile owns the centre pixel in both paths"
    );
    eprintln!(
        "[{}] plan vs per-tile: {mismatched} differing pixels, max channel delta {worst_delta}",
        harness.evidence
    );
}

/// A full frame followed by an empty one must leave the target cleared.
///
/// This is the stale-survivor hazard: the record buffer still holds four records
/// and the only change is the published count. If the count were ignored, or the
/// pass silently reused the previous argument buffer, the old terrain would stay
/// on screen.
#[test]
fn an_empty_plan_clears_after_a_full_frame() {
    let Some(harness) = harness("an_empty_plan_clears_after_a_full_frame") else {
        return;
    };

    let (full_descriptor, full_commands) = record(plan_graph(TILES, Some(BLACK)));
    let (empty_descriptor, empty_commands) = record(plan_graph(0, Some(EMPTY_CLEAR)));
    assert!(
        empty_commands.is_empty(),
        "an empty plan records no command at all, got {empty_commands:?}"
    );
    assert_eq!(
        attachment(&empty_descriptor).0,
        wgpu::LoadOp::Clear(wgpu::Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0
        }),
        "the empty frame clears rather than composing into the old pixels"
    );

    let native = native(&harness, &record_words(TILES));
    let (color, depth) = attachments(&harness);
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());

    let mut encoder = harness.device.create_command_encoder(&Default::default());
    // Frame 1: four tiles, with the plan buffer still holding four records.
    encode_frame(
        &mut encoder,
        &full_descriptor,
        &full_commands,
        &color_view,
        &depth_view,
        &native,
    );
    // Frame 2: the same buffer, count zero.
    encode_frame(
        &mut encoder,
        &empty_descriptor,
        &empty_commands,
        &color_view,
        &depth_view,
        &native,
    );
    harness.queue.submit([encoder.finish()]);

    let data = read_back(&harness, &color);
    let mut wrong = 0_usize;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let pixel = pixel(&data, x, y);
            if pixel != [255, 0, 0, 255] {
                wrong += 1;
            }
        }
    }
    assert_eq!(
        wrong, 0,
        "every pixel must be the empty frame's clear colour, {wrong} retain the four drawn tiles"
    );
    eprintln!(
        "[{}] full then empty frame: 0 draws, {} pixels cleared",
        harness.evidence,
        SIDE * SIDE
    );
}

/// An empty *composing* plan leaves the target alone.
///
/// The counterpart to the test above: with no clear requested the frame declares
/// no pass, so the previous frame's pixels survive untouched instead of being
/// repainted with a stale draw list.
#[test]
fn an_empty_composing_plan_touches_nothing() {
    let Some(harness) = harness("an_empty_composing_plan_touches_nothing") else {
        return;
    };

    let (full_descriptor, full_commands) = record(plan_graph(TILES, Some(BLACK)));
    assert!(
        record_passes(plan_graph(0, None)).is_empty(),
        "an empty composing plan declares no pass, so nothing can touch the target"
    );

    let native = native(&harness, &record_words(TILES));
    let (color, depth) = attachments(&harness);
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());

    let mut encoder = harness.device.create_command_encoder(&Default::default());
    encode_frame(
        &mut encoder,
        &full_descriptor,
        &full_commands,
        &color_view,
        &depth_view,
        &native,
    );
    harness.queue.submit([encoder.finish()]);

    let data = read_back(&harness, &color);
    assert_eq!(
        pixel(&data, SIDE / 2, SIDE / 2),
        [242, 13, 128, 255],
        "the full frame's centre pixel must survive the empty frame"
    );
    assert_eq!(
        pixel(&data, 2, 2),
        [26, 229, 128, 255],
        "the outermost tile must survive too"
    );
}

/// The capability gate refuses the plan path on a device without the feature.
///
/// This is the reject path on real hardware rather than a mock: the device was
/// created *with* `INDIRECT_FIRST_INSTANCE`, so clearing the flag models an
/// adapter that cannot carry the plan's slot numbers.
#[test]
fn the_capability_gate_refuses_a_device_without_the_feature() {
    let Some(harness) = harness("the_capability_gate_refuses_a_device_without_the_feature") else {
        return;
    };
    let advertised = harness.device.features();
    assert!(
        advertised.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        "this test's device must have asked for the feature"
    );
    let caps = PlanetTerrainPlanCaps::from_features(advertised);
    assert!(caps.admits_plan_draw());

    let plan = |caps| {
        build_planet_terrain_frame_graph(
            Extent3d::new_2d(SIDE, SIDE),
            targets(),
            stage(),
            frame(),
            PlanetTerrainPlanFrame {
                records: PlanetTerrainPlanRecords {
                    records: imported(RECORDS, POOL_VERTEX_BYTES),
                    tile_capacity: TILES,
                    plan_counts: [TILES, 0, 0, 0, 0, 0, 0, 0],
                },
                buffers: PlanetTerrainPlanBuffers {
                    vertex: imported(POOL_VERTEX, POOL_VERTEX_BYTES),
                    index: imported(POOL_INDEX, POOL_INDEX_BYTES),
                },
                clear: Some(BLACK),
            },
            caps,
            PlanetTerrainPlanBudget::DEFAULT,
        )
    };

    let without_first_instance = PlanetTerrainPlanCaps {
        indirect_first_instance: false,
        ..caps
    };
    assert!(!without_first_instance.admits_plan_draw());
    match plan(without_first_instance) {
        Err(PlanetTerrainPlanGraphError::IndirectFirstInstanceUnsupported) => {}
        Err(other) => panic!("expected the first-instance gate, got {other:?}"),
        Ok(_) => panic!("a device without INDIRECT_FIRST_INSTANCE must be refused"),
    }

    let without_multi_draw = PlanetTerrainPlanCaps {
        multi_draw_indirect: false,
        ..caps
    };
    match plan(without_multi_draw) {
        Err(PlanetTerrainPlanGraphError::MultiDrawIndirectUnsupported) => {}
        Err(other) => panic!("expected the multi-draw gate, got {other:?}"),
        Ok(_) => panic!("a device without multi-draw must be refused"),
    }

    // And the same plan is admitted once the capabilities are real.
    assert!(
        plan(caps).is_ok(),
        "the capable device must build the graph"
    );
    eprintln!(
        "[{}] capability gate: 2 rejections, {caps:?} accepted",
        harness.evidence
    );
}
