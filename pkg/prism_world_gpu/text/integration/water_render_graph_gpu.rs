//! Physical-GPU coverage for the water-surface render-graph lowering.
//!
//! The null-driver twin proves the recorded stream is the one we declared; these
//! tests prove that stream actually paints. Both record the real graph with the
//! null driver and then replay the recorded pass through Metal against real
//! buffers, a real colour target and a real depth buffer, so a broken lowering
//! cannot hide behind a plausible-looking command list.
//!
//! The water pass is an overlay: an earlier opaque pass owns the colour and
//! depth planes, and the water pass loads both. That is exactly what the
//! fixtures below arrange — a pre-pass clears the colour target to red and the
//! depth plane to the far value, and either draws nothing (proving the water
//! pass composes instead of clearing) or a nearer "land" quad (proving depth
//! testing against previously written terrain). Without the pre-pass a
//! clear-instead-of-load lowering, or a missing depth test, would be invisible.
//!
//! Both tests skip cleanly when the machine has no adapter, and refuse a
//! software-only adapter so a passing run always means real hardware.

use std::collections::BTreeMap;

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, Color, DepthLoadOp, DeviceDescriptor, Extent3d,
    IndexFormat, Instance, LoadOp, Pass, RenderCommand, RenderPassDescriptor, RenderPipelineId,
    RequestAdapterOptions, StoreOp, TextureFormat, TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance};
use prism_render_graph::{ImportedBuffer, ImportedTexture, TextureDesc};
use prism_world_gpu::water_render_graph::{
    build_water_surface_render_graph, WaterSurfaceDrawStage, WaterSurfaceFrame,
    WaterSurfaceGeometry, WaterSurfaceGraphLimits, WaterSurfaceImportedBuffer, WaterSurfaceTarget,
    WaterSurfaceTargets,
};
use prism_world_gpu::{
    GpuContext, WaterCellCoord, WaterCellSample, WaterSurfaceBudget, WaterSurfaceMesh,
    WaterSurfaceProfile, WaterSurfaceWorld,
};

const SIDE: u32 = 64;
const ROW_BYTES: u32 = SIDE * 4;
/// One vertex of the water-surface ABI: three little-endian millimetre words.
const STRIDE: u64 = 16;
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);

/// The mapping the test shader applies, mirrored here to place probes:
/// `ndc.x = x_mm / 4000`, `ndc.y = z_mm / 4000`, `ndc.z = 0.5 - height_mm / 10000`.
const MM_PER_NDC: f32 = 4_000.0;

/// Vertex input `@location(0)` is `vec3<i32>`, so `Sint32x3` at the ABI's
/// `(x_mm, height_mm, z_mm)` triple describes it without a packing shim.
const SHADER: &str = r#"
@vertex fn vs(@location(0) position: vec3<i32>) -> @builtin(position) vec4<f32> {
    // Millimetre ABI straight to clip space: a flat orthographic projection
    // whose depth grows as the water gets lower.
    return vec4<f32>(
        f32(position.x) / 4000.0,
        f32(position.z) / 4000.0,
        0.5 - f32(position.y) / 10000.0,
        1.0,
    );
}
@fragment fn fs_water() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 1.0, 1.0);
}
@fragment fn fs_land() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// Acquires a hardware adapter, or `None` when this machine has no adapter.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => {
            eprintln!("[water_render_graph_gpu] {name}: no adapter, skipped");
            return None;
        }
        Err(error) => panic!("water graph adapter acquisition failed: {error:?}"),
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the water graph readback"
    );
    eprintln!("[water_render_graph_gpu] {name}: {:?}", context.evidence());
    Some(context)
}

fn sample(x: i32, z: i32) -> WaterCellSample {
    WaterCellSample::new(WaterCellCoord::new(x, z), 4, 512, 0, 1_024, 0)
}

/// A two-by-two block of wet cells: contiguous rows so both reaches are legal.
fn water_world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_reach(vec![WaterCellCoord::new(0, 1), WaterCellCoord::new(1, 1)])
        .with_sample(sample(0, 0))
        .with_sample(sample(1, 0))
        .with_sample(sample(0, 1))
        .with_sample(sample(1, 1))
}

fn water_mesh() -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(
        &water_world(),
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("water surface mesh")
}

/// Millimetre extent of the mesh, so probes never encode a lattice convention.
#[derive(Clone, Copy)]
struct Bounds {
    x_lo: i32,
    x_hi: i32,
    z_lo: i32,
    z_hi: i32,
    height_hi: i32,
}

fn bounds(mesh: &WaterSurfaceMesh) -> Bounds {
    let mut out = Bounds {
        x_lo: i32::MAX,
        x_hi: i32::MIN,
        z_lo: i32::MAX,
        z_hi: i32::MIN,
        height_hi: i32::MIN,
    };
    for vertex in mesh.vertices() {
        out.x_lo = out.x_lo.min(vertex.x_mm);
        out.x_hi = out.x_hi.max(vertex.x_mm);
        out.z_lo = out.z_lo.min(vertex.z_mm);
        out.z_hi = out.z_hi.max(vertex.z_mm);
        out.height_hi = out.height_hi.max(vertex.height_mm);
    }
    out
}

fn imported(index: u32, bytes: u64) -> WaterSurfaceImportedBuffer {
    WaterSurfaceImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn target(texture: u32, depth: bool) -> WaterSurfaceTarget {
    WaterSurfaceTarget {
        descriptor: if depth {
            TextureDesc::depth(TextureFormat::Depth32Float)
        } else {
            TextureDesc::color(TextureFormat::Rgba8Unorm)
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

/// One 16-byte-stride quad in the water-surface vertex ABI.
fn quad_bytes(corners: [(i32, i32); 4], height: i32) -> (Vec<u8>, Vec<u8>) {
    let mut vertices = Vec::with_capacity(corners.len() * STRIDE as usize);
    for (x, z) in corners {
        vertices.extend_from_slice(&x.to_le_bytes());
        vertices.extend_from_slice(&height.to_le_bytes());
        vertices.extend_from_slice(&z.to_le_bytes());
        vertices.extend_from_slice(&0_u32.to_le_bytes());
    }
    let indices = [0_u32, 1, 2, 0, 2, 3]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    (vertices, indices)
}

fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    label: &str,
    fragment: &str,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
) -> wgpu::RenderPipeline {
    let attributes = wgpu::vertex_attr_array![0 => Sint32x3];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: STRIDE,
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
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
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
            other => panic!("water lowering emitted an unsupported command: {other:?}"),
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

/// Clip-space probe to framebuffer pixel, matching the shader's orthographic map.
fn probe(ndc_x: f32, ndc_y: f32) -> (u32, u32) {
    let x = (ndc_x * 0.5 + 0.5) * SIDE as f32;
    let y = (0.5 - ndc_y * 0.5) * SIDE as f32;
    (
        (x.floor() as u32).min(SIDE - 1),
        (y.floor() as u32).min(SIDE - 1),
    )
}

fn read_back(gpu: &GpuContext, encoder: wgpu::CommandEncoder, color: &wgpu::Texture) -> Vec<u8> {
    let device = gpu.device();
    let mut encoder = encoder;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("water graph readback"),
        size: u64::from(ROW_BYTES * SIDE),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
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
    gpu.queue().submit([encoder.finish()]);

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
    data
}

/// The device resources one water frame needs, shared by both tests.
struct Fixture {
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    water_pipeline: wgpu::RenderPipeline,
    land_pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    view_projection: wgpu::Buffer,
    params: wgpu::Buffer,
    mesh: WaterSurfaceMesh,
}

fn fixture(gpu: &GpuContext, mesh: WaterSurfaceMesh) -> Fixture {
    let device = gpu.device();
    let queue = gpu.queue();
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("water graph colour"),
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
        label: Some("water graph depth"),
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
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water graph replay"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let water_pipeline = pipeline(
        device,
        &shader,
        "water graph replay",
        "fs_water",
        // Water never writes depth: it must not hide the next overlay, and the
        // terrain below it already owns the plane.
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let land_pipeline = pipeline(
        device,
        &shader,
        "water graph occluder",
        "fs_land",
        true,
        wgpu::CompareFunction::Less,
    );
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("water graph replay"),
        layout: &device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water graph replay"),
            entries: &[],
        }),
        entries: &[],
    });
    let view_projection = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("water view projection uniform"),
        size: 64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("water parameters uniform"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let vertices = device_buffer(
        device,
        queue,
        "water surface vertices",
        &mesh.vertices_bytes(),
        wgpu::BufferUsages::VERTEX,
    );
    let indices = device_buffer(
        device,
        queue,
        "water surface indices",
        &mesh.indices_bytes(),
        wgpu::BufferUsages::INDEX,
    );
    Fixture {
        color,
        color_view,
        depth_view,
        water_pipeline,
        land_pipeline,
        bind_group,
        vertices,
        indices,
        view_projection,
        params,
        mesh,
    }
}

/// Declares the real graph against the fixture's declared buffer sizes.
fn declare(fixture: &Fixture) -> prism_render_graph::RenderGraph {
    build_water_surface_render_graph(
        Extent3d::new_2d(SIDE, SIDE),
        WaterSurfaceTargets {
            color: target(20, false),
            depth: target(21, true),
        },
        WaterSurfaceDrawStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        WaterSurfaceFrame {
            view_projection: imported(0, 64),
            params: imported(1, 32),
        },
        WaterSurfaceGeometry {
            mesh: &fixture.mesh,
            vertices: imported(10, fixture.vertices.size()),
            indices: imported(11, fixture.indices.size()),
        },
        WaterSurfaceGraphLimits::DEFAULT,
    )
    .expect("water graph declaration")
}

/// Native buffers for every driver identity the recorded stream mentions.
fn native_buffers(fixture: &Fixture) -> BTreeMap<BufferId, wgpu::Buffer> {
    let mut buffers = BTreeMap::new();
    buffers.insert(BufferId::from_parts(10, 1), fixture.vertices.clone());
    buffers.insert(BufferId::from_parts(11, 1), fixture.indices.clone());
    buffers.insert(BufferId::from_parts(0, 1), fixture.view_projection.clone());
    buffers.insert(BufferId::from_parts(1, 1), fixture.params.clone());
    buffers
}

#[test]
fn recorded_water_commands_paint_only_the_surface() {
    let Some(gpu) = gpu_or_skip("recorded_water_commands_paint_only_the_surface") else {
        return;
    };
    let device = gpu.device();
    let fixture = fixture(&gpu, water_mesh());
    let bounds = bounds(&fixture.mesh);
    eprintln!(
        "[water_render_graph_gpu] surface x {}..{} z {}..{} height {} vertices {} indices {} strips {}",
        bounds.x_lo,
        bounds.x_hi,
        bounds.z_lo,
        bounds.z_hi,
        bounds.height_hi,
        fixture.mesh.vertices().len(),
        fixture.mesh.indices().len(),
        fixture.mesh.strips().len()
    );
    let graph = declare(&fixture);
    let recorded = graph.record(&null_device()).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1);
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("expected a single raster pass");
    };
    let buffers = native_buffers(&fixture);

    let mut pipelines = BTreeMap::new();
    pipelines.insert(PIPELINE, fixture.water_pipeline.clone());
    let mut bind_groups = BTreeMap::new();
    bind_groups.insert(BIND_GROUP, fixture.bind_group.clone());

    let mut encoder = device.create_command_encoder(&Default::default());
    // An earlier opaque pass owns the colour target: red everywhere. If the
    // water pass cleared instead of loading, every red pixel would disappear.
    {
        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("terrain colour pre-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &fixture.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &fixture.depth_view,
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
        &mut encoder,
        &ReplayFixture {
            descriptor,
            commands,
            color_view: &fixture.color_view,
            depth_view: &fixture.depth_view,
            pipelines: &pipelines,
            bind_groups: &bind_groups,
            buffers: &buffers,
        },
    );
    let data = read_back(&gpu, encoder, &fixture.color);

    let mid_x = ((bounds.x_lo + bounds.x_hi) / 2) as f32 / MM_PER_NDC;
    let mid_z = ((bounds.z_lo + bounds.z_hi) / 2) as f32 / MM_PER_NDC;
    let (inside_x, inside_y) = probe(mid_x, mid_z);
    let inside = pixel(&data, inside_x, inside_y);
    eprintln!("[water_render_graph_gpu] surface probe ({inside_x},{inside_y}) = {inside:?}");
    assert!(
        inside[2] > 200 && inside[0] < 60,
        "water must colour the middle of the surface, got {inside:?} at ({inside_x},{inside_y})"
    );
    assert_eq!(inside[3], 255, "water writes opaque pixels");

    for (x, y) in [(2, 2), (SIDE - 3, 2), (2, SIDE - 3), (SIDE - 3, SIDE - 3)] {
        let corner = pixel(&data, x, y);
        assert!(
            corner[0] > 200 && corner[2] < 60,
            "the earlier pass colour must survive outside the surface, got {corner:?} at ({x},{y})"
        );
    }
}

#[test]
fn water_respects_depth_written_before_it() {
    let Some(gpu) = gpu_or_skip("water_respects_depth_written_before_it") else {
        return;
    };
    let device = gpu.device();
    let fixture = fixture(&gpu, water_mesh());
    let bounds = bounds(&fixture.mesh);
    let mid_x_mm = bounds.x_lo + (bounds.x_hi - bounds.x_lo) / 2;
    // A "land" quad raised well above the water surface and covering the left
    // half of the surface. Deeper (smaller z) than every water vertex, so a
    // working depth test keeps it in front.
    let occluder_height = bounds.height_hi + 2_000;
    let (occluder_vertices, occluder_indices) = quad_bytes(
        [
            (bounds.x_lo - 8_000, bounds.z_lo - 8_000),
            (mid_x_mm, bounds.z_lo - 8_000),
            (mid_x_mm, bounds.z_hi + 8_000),
            (bounds.x_lo - 8_000, bounds.z_hi + 8_000),
        ],
        occluder_height,
    );
    let occluder_vertex = device_buffer(
        device,
        gpu.queue(),
        "occluding land vertices",
        &occluder_vertices,
        wgpu::BufferUsages::VERTEX,
    );
    let occluder_index = device_buffer(
        device,
        gpu.queue(),
        "occluding land indices",
        &occluder_indices,
        wgpu::BufferUsages::INDEX,
    );

    let graph = declare(&fixture);
    let recorded = graph.record(&null_device()).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1);
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("expected a single raster pass");
    };
    let buffers = native_buffers(&fixture);
    let mut pipelines = BTreeMap::new();
    pipelines.insert(PIPELINE, fixture.water_pipeline.clone());
    let mut bind_groups = BTreeMap::new();
    bind_groups.insert(BIND_GROUP, fixture.bind_group.clone());

    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("terrain colour and depth pre-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &fixture.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &fixture.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&fixture.land_pipeline);
        pass.set_vertex_buffer(0, occluder_vertex.slice(..));
        pass.set_index_buffer(occluder_index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..6, 0, 0..1);
    }
    replay(
        &mut encoder,
        &ReplayFixture {
            descriptor,
            commands,
            color_view: &fixture.color_view,
            depth_view: &fixture.depth_view,
            pipelines: &pipelines,
            bind_groups: &bind_groups,
            buffers: &buffers,
        },
    );
    let data = read_back(&gpu, encoder, &fixture.color);

    let width_mm = (bounds.x_hi - bounds.x_lo) as f32;
    let mid_z = ((bounds.z_lo + bounds.z_hi) / 2) as f32 / MM_PER_NDC;
    let left_ndc = (bounds.x_lo as f32 + width_mm * 0.25) / MM_PER_NDC;
    let right_ndc = (bounds.x_lo as f32 + width_mm * 0.75) / MM_PER_NDC;
    let (left_x, left_y) = probe(left_ndc, mid_z);
    let (right_x, right_y) = probe(right_ndc, mid_z);
    let left = pixel(&data, left_x, left_y);
    let right = pixel(&data, right_x, right_y);
    eprintln!(
        "[water_render_graph_gpu] occluded probe ({left_x},{left_y}) = {left:?}, open probe ({right_x},{right_y}) = {right:?}"
    );
    assert!(
        left[0] > 200 && left[2] < 60,
        "terrain written before the water pass must still occlude it, got {left:?}"
    );
    assert!(
        right[2] > 200 && right[0] < 60,
        "water must still paint where no terrain is in front, got {right:?}"
    );
}
