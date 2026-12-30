//! Physical-GPU evidence for the planetary terrain frame plan.
//!
//! The plan is CPU-only, so the interesting question on a device is whether the
//! graph it produces actually renders the frame the selection promised. These
//! tests therefore take the plan's own [`prism_render_graph::RenderGraph`], record
//! it, replay the recorded command stream through Metal with real geometry and a
//! real depth buffer, and read the colour attachment back.
//!
//! The second test proves the fail-closed property against the objects that could
//! have been mutated: a real [`PlanetTerrainRhiCache`] and a real morph residency
//! ledger must be byte-for-byte unchanged by a rejected frame.
//!
//! Both tests skip when the machine has no adapter and refuse a software adapter,
//! so a passing run always means real hardware.

use std::{collections::BTreeMap, convert::Infallible, sync::Arc};

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Color, DepthLoadOp, DeviceDescriptor, Extent3d,
    IndexFormat, Instance, LoadOp, Pass, RenderCommand, RenderPassDescriptor, RenderPipelineId,
    RequestAdapterOptions, StoreOp, TextureFormat, TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_gpu::planet_terrain_frame::{
    plan_planet_terrain_frame, PlanetTerrainFrameCandidate, PlanetTerrainFrameError,
    PlanetTerrainFrameLimits, PlanetTerrainFrameOutcome, PlanetTerrainFramePlan,
    PlanetTerrainFramePlanInput, PlanetTerrainSeamPolicy, PlanetTerrainSelectionPolicy,
};
use prism_world_gpu::planet_terrain_render_graph::{
    PlanetTerrainDrawStage, PlanetTerrainFrame, PlanetTerrainImportedBuffer,
    PlanetTerrainPlanetBounds, PlanetTerrainTarget, PlanetTerrainTargets, PlanetTerrainTileDraw,
};
use prism_world_gpu::planet_terrain_rhi::{
    PlanetTerrainRhiCache, PlanetTerrainRhiLimits, PlanetTerrainRhiStats,
};
use prism_world_gpu::{FrustumPlane, GpuContext};
use prism_world_gpu::{TerrainLodMorphResidency, TerrainLodMorphResidencyBudget};
use prism_world_terrain::{
    BakeLimits, CubeFace, HeightSample, HeightSampleValue, HeightSampler, HeightfieldSpec,
    PlanetHeightfieldNormalNeighborhood, PlanetMeshConfig, PlanetMeshPublication,
    PlanetMeshPublicationLimits, TileKey,
};

const SIDE: u32 = 64;
const ROW_BYTES: u32 = SIDE * 4;
const STRIDE: u32 = 32;
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);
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
    // uv.y selects the tile colour: the near tile is green, the far tile red.
    return mix(vec4<f32>(1.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 1.0, 0.0, 1.0), in.uv.y);
}
"#;

struct Flat(i64);

impl HeightSampler for Flat {
    type Error = Infallible;

    fn sample_height(&self, _: HeightSample) -> Result<HeightSampleValue, Self::Error> {
        Ok(HeightSampleValue::from_millimetres(self.0))
    }
}

/// Acquires a hardware adapter, or `None` when this machine has no adapter.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => {
            eprintln!("[planet_terrain_frame_gpu] {name}: no adapter, skipped");
            return None;
        }
        Err(error) => panic!("planet terrain frame adapter acquisition failed: {error:?}"),
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the terrain frame readback"
    );
    eprintln!(
        "[planet_terrain_frame_gpu] {name}: {:?}",
        context.evidence()
    );
    Some(context)
}

fn imported(index: u32, bytes: u64) -> PlanetTerrainImportedBuffer {
    PlanetTerrainImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn color_target(view: u32) -> PlanetTerrainTarget {
    PlanetTerrainTarget {
        descriptor: TextureDesc::color(TextureFormat::Rgba8Unorm),
        imported: ImportedTexture {
            texture: TextureId::from_parts(view, 1),
            default_view: TextureViewId::from_parts(view, 1),
            entry_state: TextureState::initial(),
            exit_state: TextureState::initial(),
            mip_levels: 1,
            array_layers: 1,
        },
    }
}

fn depth_target(view: u32) -> PlanetTerrainTarget {
    PlanetTerrainTarget {
        descriptor: TextureDesc::depth(TextureFormat::Depth32Float),
        imported: ImportedTexture {
            texture: TextureId::from_parts(view, 1),
            default_view: TextureViewId::from_parts(view, 1),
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

fn frame(bounds_radius: f32) -> PlanetTerrainFrame {
    PlanetTerrainFrame {
        view_projection: imported(0, 64),
        planet: imported(1, 32),
        bounds: PlanetTerrainPlanetBounds {
            center: [0.0, 0.0, 0.0],
            radius: bounds_radius,
        },
        frustum: visible_frustum(),
    }
}

fn null_device() -> NullDevice {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("null adapter");
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("null device")
        .0
}

fn key(x: u32) -> TileKey {
    TileKey::new(CubeFace::PositiveZ, 1, x, 0).expect("tile key")
}

fn candidate(tile: TileKey) -> PlanetTerrainFrameCandidate {
    PlanetTerrainFrameCandidate::new(tile, [0.0, 0.0, 0.0], 0.25, 1, 1.0, f32::INFINITY)
}

fn empty_residency() -> TerrainLodMorphResidency {
    TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8))
}

/// One 32-byte-stride quad in the planet-terrain vertex ABI.
fn quad(extent: f32, depth: f32, uv_y: f32) -> ([u8; 4 * STRIDE as usize], [u32; 6]) {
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
    (vertices, [0, 1, 2, 0, 2, 3])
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

/// Everything a replay needs besides the encoder itself.
struct ReplayFixture<'a> {
    descriptor: &'a RenderPassDescriptor,
    commands: &'a [RenderCommand],
    color_view: &'a wgpu::TextureView,
    depth_view: &'a wgpu::TextureView,
    pipelines: &'a BTreeMap<RenderPipelineId, wgpu::RenderPipeline>,
    bind_groups: &'a BTreeMap<BindGroupId, wgpu::BindGroup>,
    buffers: &'a BTreeMap<BufferId, wgpu::Buffer>,
}

/// Replays one recorded pass through the native device.
fn replay(encoder: &mut wgpu::CommandEncoder, fixture: &ReplayFixture<'_>) {
    let ReplayFixture {
        descriptor,
        commands,
        color_view,
        depth_view,
        pipelines,
        bind_groups,
        buffers,
    } = *fixture;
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
    let depth_ops = depth.depth.expect("depth operations");
    assert_eq!(depth_ops.store, StoreOp::Store);
    let depth_load = match depth_ops.load {
        DepthLoadOp::Clear(value) => wgpu::LoadOp::Clear(value),
        DepthLoadOp::Load => wgpu::LoadOp::Load,
    };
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
                pass.set_pipeline(pipelines.get(id).expect("replayed pipeline"));
            }
            RenderCommand::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            } => {
                assert!(dynamic_offsets.is_empty(), "no dynamic offsets in fixture");
                pass.set_bind_group(
                    *index,
                    bind_groups.get(bind_group).expect("replayed bind group"),
                    &[],
                );
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                let native = buffers.get(buffer).expect("replayed vertex buffer");
                let slice = match size {
                    Some(size) => native.slice(*offset..*offset + size.get()),
                    None => native.slice(*offset..),
                };
                pass.set_vertex_buffer(*slot, slice);
            }
            RenderCommand::SetIndexBuffer(binding) => {
                assert_eq!(binding.format, IndexFormat::Uint32);
                let native = buffers.get(&binding.buffer).expect("replayed index buffer");
                let slice = match binding.size {
                    Some(size) => native.slice(binding.offset..binding.offset + size.get()),
                    None => native.slice(binding.offset..),
                };
                pass.set_index_buffer(slice, wgpu::IndexFormat::Uint32);
            }
            RenderCommand::DrawIndexed {
                indices,
                base_vertex,
                instances,
            } => pass.draw_indexed(indices.clone(), *base_vertex, instances.clone()),
            other => panic!("terrain lowering emitted an unsupported command: {other:?}"),
        }
    }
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

/// The single raster pass a non-empty plan records.
fn single_pass(
    plan: &mut PlanetTerrainFramePlan,
) -> Option<(RenderPassDescriptor, Vec<RenderCommand>)> {
    let graph = plan.graph.take()?;
    let recorded = graph.record(&null_device()).ok()?;
    assert_eq!(recorded.plan().pass_count(), 1, "a planned frame draws");
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        return None;
    };
    Some((descriptor.clone(), commands.clone()))
}

#[test]
fn the_plan_replays_on_metal_and_the_near_tile_wins_the_centre() {
    let Some(gpu) = gpu_or_skip("the_plan_replays_on_metal_and_the_near_tile_wins_the_centre")
    else {
        return;
    };
    let device = gpu.device();
    let queue = gpu.queue();

    // Near tile first (green, centre half), far tile second (red, full screen).
    // The plan orders the selection by ascending tile key, so this fixture also
    // proves the plan's own ordering is the draw order.
    let (near_vertices, near_indices) = quad(0.5, 0.25, 1.0);
    let (far_vertices, far_indices) = quad(1.0, 0.75, 0.0);
    let near_vertex = device_buffer(
        device,
        queue,
        "near terrain vertices",
        &near_vertices,
        wgpu::BufferUsages::VERTEX,
    );
    let near_index = device_buffer(
        device,
        queue,
        "near terrain indices",
        &u32_bytes(&near_indices),
        wgpu::BufferUsages::INDEX,
    );
    let far_vertex = device_buffer(
        device,
        queue,
        "far terrain vertices",
        &far_vertices,
        wgpu::BufferUsages::VERTEX,
    );
    let far_index = device_buffer(
        device,
        queue,
        "far terrain indices",
        &u32_bytes(&far_indices),
        wgpu::BufferUsages::INDEX,
    );

    let near_key = key(0);
    let far_key = key(1);
    let resident = vec![
        PlanetTerrainTileDraw {
            tile: near_key,
            vertex: imported(10, near_vertex.size()),
            index: imported(11, near_index.size()),
            range: prism_world_gpu::planet_terrain_rhi::PlanetTerrainDrawRange {
                key: near_key,
                indices: 0..6,
                vertices: 0..4,
                bytes: 0,
            },
        },
        PlanetTerrainTileDraw {
            tile: far_key,
            vertex: imported(12, far_vertex.size()),
            index: imported(13, far_index.size()),
            range: prism_world_gpu::planet_terrain_rhi::PlanetTerrainDrawRange {
                key: far_key,
                indices: 0..6,
                vertices: 0..4,
                bytes: 0,
            },
        },
    ];
    let candidates = vec![candidate(near_key), candidate(far_key)];
    let residency = empty_residency();
    let input = PlanetTerrainFramePlanInput {
        extent: Extent3d::new_2d(SIDE, SIDE),
        targets: PlanetTerrainTargets {
            color: color_target(20),
            depth: depth_target(21),
        },
        stage: PlanetTerrainDrawStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        frame: frame(10.0),
        camera: [0.0, 0.0, 0.0],
        candidates: &candidates,
        resident: &resident,
        selection: PlanetTerrainSelectionPolicy::UNLIMITED,
        limits: PlanetTerrainFrameLimits::DEFAULT,
        seam: PlanetTerrainSeamPolicy::RequireResidency,
    };
    let mut plan = plan_planet_terrain_frame(&input, &residency).expect("frame plan");
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Planned);
    assert_eq!(plan.selection.len(), 2);
    assert_eq!(plan.stats.command_count, 8);
    let Some((descriptor, commands)) = single_pass(&mut plan) else {
        return;
    };
    assert_eq!(commands.len(), 8);

    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain frame colour"),
        size: wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain frame depth"),
        size: wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain frame readback"),
        size: u64::from(ROW_BYTES * SIDE),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("terrain frame replay"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("terrain frame replay"),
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
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("terrain frame replay"),
        layout: &device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain frame replay"),
            entries: &[],
        }),
        entries: &[],
    });

    let frame_view_projection = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("view projection uniform"),
        size: 64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let frame_planet = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("planet uniform"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    // Pre-seed depth exactly as an earlier opaque pass would: load semantics on
    // the terrain pass mean the depth plane must already hold the far plane.
    {
        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("depth pre-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    let mut pipelines = BTreeMap::new();
    pipelines.insert(PIPELINE, pipeline);
    let mut bind_groups = BTreeMap::new();
    bind_groups.insert(BIND_GROUP, bind_group);
    let mut buffers = BTreeMap::new();
    buffers.insert(BufferId::from_parts(10, 1), near_vertex);
    buffers.insert(BufferId::from_parts(11, 1), near_index);
    buffers.insert(BufferId::from_parts(12, 1), far_vertex);
    buffers.insert(BufferId::from_parts(13, 1), far_index);
    buffers.insert(BufferId::from_parts(0, 1), frame_view_projection);
    buffers.insert(BufferId::from_parts(1, 1), frame_planet);
    replay(
        &mut encoder,
        &ReplayFixture {
            descriptor: &descriptor,
            commands: &commands,
            color_view: &color_view,
            depth_view: &depth_view,
            pipelines: &pipelines,
            bind_groups: &bind_groups,
            buffers: &buffers,
        },
    );
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color,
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
    queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        sender.send(result).expect("readback receiver");
    });
    gpu.wait();
    receiver
        .recv()
        .expect("readback callback")
        .expect("readback mapping");
    let data = readback
        .get_mapped_range(..)
        .expect("mapped readback range")
        .to_vec();
    readback.unmap();

    let centre = pixel(&data, SIDE / 2, SIDE / 2);
    assert!(
        centre[1] > 200 && centre[0] < 60,
        "the planned near tile must win the overlapping centre pixels, got {centre:?}"
    );
    for (x, y) in [(2, 2), (SIDE - 3, 2), (2, SIDE - 3), (SIDE - 3, SIDE - 3)] {
        let corner = pixel(&data, x, y);
        assert!(
            corner[0] > 200 && corner[1] < 60,
            "the planned far tile must cover the corners, got {corner:?} at ({x},{y})"
        );
    }
    assert_eq!(centre[3], 255, "colour alpha must be written");
}

#[test]
fn a_rejected_frame_leaves_the_rhi_cache_and_the_morph_ledger_untouched() {
    let Some(gpu) =
        gpu_or_skip("a_rejected_frame_leaves_the_rhi_cache_and_the_morph_ledger_untouched")
    else {
        return;
    };
    let tile = key(0);
    let mut publication = PlanetMeshPublication::new(PlanetMeshPublicationLimits {
        max_tiles: 2,
        max_mesh_bytes: 16_384,
        max_neighbor_comparisons: 32,
    });
    let mut builder = publication.begin();
    builder
        .stage_build(
            Arc::new(
                prism_world_terrain::HeightfieldTile::bake(
                    tile,
                    HeightfieldSpec::new(3, 1).expect("spec"),
                    &Flat(0),
                    BakeLimits {
                        max_samples: 9,
                        max_bytes: 18,
                    },
                )
                .expect("heightfield"),
            ),
            PlanetMeshConfig::new(6_371_000_000, [0; 3], 10_000.0).expect("config"),
            BakeLimits {
                max_samples: 9,
                max_bytes: 4096,
            },
            PlanetHeightfieldNormalNeighborhood::empty(),
        )
        .expect("stage");
    publication.commit_with_delta(builder).expect("commit");

    let mut cache = PlanetTerrainRhiCache::new(
        &gpu,
        PlanetTerrainRhiLimits {
            max_tiles: 1,
            max_buffers: 2,
            max_transaction_buffers: 4,
            max_buffer_bytes: 4096,
            max_transaction_buffer_bytes: 8192,
        },
    );
    cache.apply_snapshot(&gpu, &publication).expect("snapshot");
    let resident = cache.tile(tile).expect("resident tile");
    let vertex_bytes = resident.vertex_buffer().size();
    let index_bytes = resident.index_buffer().size();
    let draw = PlanetTerrainTileDraw::from_cache_tile(
        resident,
        ImportedBuffer {
            buffer: BufferId::from_parts(30, 1),
            entry_state: BufferState::initial(),
        },
        ImportedBuffer {
            buffer: BufferId::from_parts(31, 1),
            entry_state: BufferState::initial(),
        },
    );
    let cache_before: PlanetTerrainRhiStats = cache.stats();
    let residency = empty_residency();
    let ledger_before = (
        residency.generation(),
        residency.resident_bytes(),
        residency.band_count(),
    );

    let index_end = draw.range.indices.end;
    let candidates = vec![candidate(tile)];
    let resident_draws = vec![draw];
    let mut input = PlanetTerrainFramePlanInput {
        extent: Extent3d::new_2d(128, 96),
        targets: PlanetTerrainTargets {
            color: color_target(40),
            depth: depth_target(41),
        },
        stage: PlanetTerrainDrawStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        frame: frame(6_371_000_000.0),
        camera: [0.0, 0.0, 0.0],
        candidates: &candidates,
        resident: &resident_draws,
        selection: PlanetTerrainSelectionPolicy::UNLIMITED,
        limits: PlanetTerrainFrameLimits::DEFAULT,
        seam: PlanetTerrainSeamPolicy::RequireResidency,
    };
    input.limits.max_buffer_bytes = 1;
    let rejected = plan_planet_terrain_frame(&input, &residency);
    assert!(
        matches!(
            rejected,
            Err(PlanetTerrainFrameError::BufferBudgetExceeded { limit: 1, .. })
        ),
        "the frame must be rejected by the byte budget"
    );
    assert_eq!(
        cache.stats(),
        cache_before,
        "a rejected frame must not touch the mesh cache"
    );
    assert_eq!(cache.tile_count(), 1);
    assert_eq!(
        (
            residency.generation(),
            residency.resident_bytes(),
            residency.band_count(),
        ),
        ledger_before,
        "a rejected frame must not touch the morph ledger"
    );

    input.limits = PlanetTerrainFrameLimits::DEFAULT;
    let mut plan = plan_planet_terrain_frame(&input, &residency).expect("admitted frame");
    assert_eq!(plan.outcome, PlanetTerrainFrameOutcome::Planned);
    assert_eq!(plan.selection.len(), 1);
    assert_eq!(
        plan.stats.buffer_bytes,
        64 + 32 + vertex_bytes + index_bytes,
        "the plan prices the cache's own payload"
    );
    assert_eq!(plan.selection[0].range.indices.end, index_end);
    let Some((_, commands)) = single_pass(&mut plan) else {
        return;
    };
    assert_eq!(commands.len(), 5, "2 preamble commands plus 3 for one tile");
    let mut bindings = 0;
    for command in &commands {
        match command {
            RenderCommand::SetVertexBuffer { size, .. } => {
                assert_eq!(size.map(core::num::NonZeroU64::get), Some(vertex_bytes));
                bindings += 1;
            }
            RenderCommand::SetIndexBuffer(binding) => {
                assert_eq!(
                    binding.size.map(core::num::NonZeroU64::get),
                    Some(index_bytes)
                );
                assert_eq!(binding.format, IndexFormat::Uint32);
                bindings += 1;
            }
            _ => {}
        }
    }
    assert_eq!(bindings, 2, "one vertex and one index binding per tile");
    assert_eq!(
        cache.stats(),
        cache_before,
        "an admitted frame is read-only over the cache"
    );
}
