//! Physical-GPU coverage for the water-shading composite pass.
//!
//! The null-driver tests prove the recorded stream and the ABI; these tests prove
//! the stream *paints*, and that what it paints is exactly what the host twin in
//! `text/reference/water_shading_pass.rs` computes from the same uploaded bytes.
//!
//! Three properties are asserted on real hardware:
//!
//! * a wet cell is painted with the colour the twin derives from its record's
//!   normal and Fresnel term, and cells with different records get different
//!   colours — so the attributes really do modulate the image;
//! * a dry lattice slot inside the grid's bounding box keeps the colour of the
//!   earlier pass, because the fragment discards instead of painting there;
//! * an empty frame adds no pass, binds no buffer and leaves the previous frame's
//!   pixels byte-identical.
//!
//! Every test skips cleanly without an adapter and refuses a software adapter, so
//! a passing run always means physical hardware.

use std::collections::BTreeMap;

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, DepthLoadOp, DeviceDescriptor, Extent3d, IndexFormat,
    Instance, LoadOp, Pass, RenderCommand, RenderPipelineId, RequestAdapterOptions, TextureFormat,
    TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance};
use prism_render_graph::{ImportedBuffer, ImportedTexture, RecordedGraph, TextureDesc};
use prism_world_gpu::{
    build_water_shading_render_graph, GpuContext, WaterCellCoord, WaterCellSample,
    WaterShadingCellGrid, WaterShadingField, WaterShadingPassBudget, WaterShadingPassFrame,
    WaterShadingPassStage, WaterShadingPassStyle, WaterShadingPassTargets, WaterShadingPassUniform,
    WaterShadingSource, WaterShadingTarget, WaterShadingView, WaterSurfaceBudget, WaterSurfaceMesh,
    WaterSurfaceProfile, WaterSurfaceWorld, WATER_SHADING_DEFAULT_F0_Q16,
    WATER_SHADING_PASS_UNIFORM_BYTES,
};

#[path = "../reference/water_shading_pass.rs"]
mod twin;

/// The fixture cell edge, in millimetres.
const CELL_MM: i32 = 1_000;

const SIDE: u32 = 64;
const ROW_BYTES: u32 = SIDE * 4;
/// One vertex of the water-surface ABI: three little-endian millimetre words.
const STRIDE: u64 = 16;
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);

/// Millimetres covered by the fixture's orthographic projection, chosen so the
/// whole `5 x 5` fixture grid fits with margin.
const WORLD_SPAN_MM: f32 = 6_000.0;
/// Millimetres at the centre of the projection (the middle of the fixture grid).
const WORLD_CENTRE_MM: f32 = 2_500.0;
/// Millimetres per clip-space unit of depth.
const HEIGHT_SCALE_MM: f32 = 10_000.0;

/// The colour the pre-pass writes: nothing the shading pass can produce by
/// accident, so "the earlier pass survived" is unambiguous.
const SENTINEL: [u8; 4] = [255, 0, 0, 255];

/// Acquires a hardware adapter, or `None` when this machine has no adapter.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => {
            eprintln!("[water_shading_pass_gpu] {name}: no adapter, skipped");
            return None;
        }
        Err(error) => panic!("water shading adapter acquisition failed: {error:?}"),
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the water shading readback"
    );
    eprintln!("[water_shading_pass_gpu] {name}: {:?}", context.evidence());
    Some(context)
}

fn sample(x: i32, z: i32, elevation: i32) -> WaterCellSample {
    WaterCellSample::new(WaterCellCoord::new(x, z), elevation, 512, 0, 1_024, 0)
}

/// Two two-cell reaches at rising elevations plus an isolated pond, so the frame
/// has sloped normals and dry holes inside the grid's bounding box.
fn water_world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_reach(vec![WaterCellCoord::new(0, 1), WaterCellCoord::new(1, 1)])
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(0, 0, 0))
        .with_sample(sample(1, 0, 2))
        .with_sample(sample(0, 1, 4))
        .with_sample(sample(1, 1, 8))
        .with_sample(sample(4, 4, 0))
}

fn empty_world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
}

fn mesh_of(world: &WaterSurfaceWorld) -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(
        world,
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("the fixture is inside every admitted domain")
}

fn field_of(mesh: &WaterSurfaceMesh, view: WaterShadingView) -> WaterShadingField {
    WaterShadingField::build(
        mesh,
        CELL_MM,
        view,
        WATER_SHADING_DEFAULT_F0_Q16,
        &prism_world_gpu::WaterShadingBudget::unlimited(),
    )
    .expect("the fixture is inside every admitted domain")
}

/// Row-major view-projection: `x_ndc = (x - centre) / span`, `y_ndc` from `z`,
/// `z_ndc = 0.5 - height / 10 000`. Row `i` is lane `i`, as the shader documents.
fn view_projection() -> [[f32; 4]; 4] {
    let scale = 1.0 / WORLD_SPAN_MM;
    let offset = -WORLD_CENTRE_MM / WORLD_SPAN_MM;
    [
        [scale, 0.0, 0.0, offset],
        [0.0, 0.0, scale, offset],
        [0.0, -1.0 / HEIGHT_SCALE_MM, 0.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// World position (x, z) to the pixel the rasteriser samples at its centre.
fn probe(world_mm: [f32; 2]) -> (u32, u32) {
    let ndc = [
        world_mm[0] / WORLD_SPAN_MM - WORLD_CENTRE_MM / WORLD_SPAN_MM,
        world_mm[1] / WORLD_SPAN_MM - WORLD_CENTRE_MM / WORLD_SPAN_MM,
    ];
    let x = (ndc[0] * 0.5 + 0.5) * SIDE as f32;
    let y = (0.5 - ndc[1] * 0.5) * SIDE as f32;
    (
        x.floor().clamp(0.0, (SIDE - 1) as f32) as u32,
        y.floor().clamp(0.0, (SIDE - 1) as f32) as u32,
    )
}

/// The world position the rasteriser samples at the centre of one pixel: the
/// inverse of [`probe`], in `f64` so the probe and its inverse cannot round apart.
fn pixel_world(x: u32, y: u32) -> [f32; 2] {
    let half = f64::from(SIDE) / 2.0;
    let ndc_x = (f64::from(x) + 0.5 - half) / half;
    let ndc_y = (half - (f64::from(y) + 0.5)) / half;
    let span = f64::from(WORLD_SPAN_MM);
    let centre = f64::from(WORLD_CENTRE_MM);
    [
        (ndc_x * span + centre) as f32,
        (ndc_y * span + centre) as f32,
    ]
}

fn imported(index: u32, bytes: u64) -> prism_world_gpu::WaterShadingImportedBuffer {
    prism_world_gpu::WaterShadingImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn target(texture: u32, depth: bool) -> WaterShadingTarget {
    WaterShadingTarget {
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
    let size = u64::try_from(bytes.len()).expect("buffer size").max(4);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buffer, 0, bytes);
    }
    buffer
}

/// The colour and depth planes one frame composites into.
struct Resources {
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
}

fn resources(gpu: &GpuContext) -> Resources {
    let device = gpu.device();
    let size = wgpu::Extent3d {
        width: SIDE,
        height: SIDE,
        depth_or_array_layers: 1,
    };
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("water shading colour"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("water shading depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    Resources {
        color,
        color_view,
        depth_view,
    }
}

fn pipeline(device: &wgpu::Device, shader: &wgpu::ShaderModule) -> wgpu::RenderPipeline {
    let attributes = wgpu::vertex_attr_array![0 => Sint32x3];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("water shading replay"),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(prism_world_gpu::WATER_SHADING_PASS_VERTEX_ENTRY),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
        },
        primitive: wgpu::PrimitiveState {
            // A surface seen from below still shades: the pass culls no face.
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            // The pass tests against the depth the earlier passes wrote but never
            // writes its own: it is an overlay, not an occluder.
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(prism_world_gpu::WATER_SHADING_PASS_FRAGMENT_ENTRY),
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

/// One declared frame plus the native resources behind its driver identities.
struct Scene {
    field: WaterShadingField,
    grid: WaterShadingCellGrid,
    uniform_bytes: [u8; WATER_SHADING_PASS_UNIFORM_BYTES as usize],
    records: Vec<u8>,
    grid_bytes: Vec<u8>,
    recorded: RecordedGraph,
    buffers: BTreeMap<BufferId, wgpu::Buffer>,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
}

fn scene(gpu: &GpuContext, world: &WaterSurfaceWorld, view: WaterShadingView) -> Scene {
    let device = gpu.device();
    let queue = gpu.queue();
    let mesh = mesh_of(world);
    let field = field_of(&mesh, view);
    let grid = WaterShadingCellGrid::build(&field).expect("cell grid");
    let uniform = WaterShadingPassUniform::try_new(
        view_projection(),
        WaterShadingPassStyle::DEFAULT,
        u32::try_from(CELL_MM).expect("cell size"),
        &grid,
        u32::try_from(field.attributes().len()).expect("record count"),
    )
    .expect("fixture uniform");
    let uniform_bytes = uniform.to_bytes();
    let records = field.attributes_bytes();
    let grid_bytes = grid.to_bytes();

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
    let records_buffer = device_buffer(
        device,
        queue,
        "water shading records",
        &records,
        wgpu::BufferUsages::STORAGE,
    );
    let grid_buffer = device_buffer(
        device,
        queue,
        "water shading cell grid",
        &grid_bytes,
        wgpu::BufferUsages::STORAGE,
    );
    let uniform_buffer = device_buffer(
        device,
        queue,
        "water shading uniform",
        &uniform_bytes,
        wgpu::BufferUsages::UNIFORM,
    );

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water shading replay"),
        source: wgpu::ShaderSource::Wgsl(prism_world_gpu::WATER_SHADING_PASS_WGSL.into()),
    });
    let render_pipeline = pipeline(device, &shader);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("water shading replay"),
        layout: &render_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: records_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: grid_buffer.as_entire_binding(),
            },
        ],
    });

    let graph = build_water_shading_render_graph(
        Extent3d::new_2d(SIDE, SIDE),
        WaterShadingPassTargets {
            color: target(20, false),
            depth: target(21, true),
        },
        WaterShadingPassStage {
            pipeline: PIPELINE,
            bind_group: BIND_GROUP,
        },
        WaterShadingPassFrame {
            uniforms: imported(
                14,
                u64::try_from(uniform_bytes.len()).expect("uniform bytes"),
            ),
        },
        WaterShadingSource {
            field: &field,
            grid: &grid,
            mesh: &mesh,
            vertices: imported(10, vertices.size()),
            indices: imported(11, indices.size()),
            records: imported(12, records_buffer.size()),
            grid_buffer: imported(13, grid_buffer.size()),
        },
        WaterShadingPassBudget::unlimited(),
    )
    .expect("water shading graph declaration");
    let recorded = graph.record(&null_device()).expect("null recording");

    let mut buffers = BTreeMap::new();
    buffers.insert(BufferId::from_parts(10, 1), vertices);
    buffers.insert(BufferId::from_parts(11, 1), indices);
    buffers.insert(BufferId::from_parts(12, 1), records_buffer);
    buffers.insert(BufferId::from_parts(13, 1), grid_buffer);
    buffers.insert(BufferId::from_parts(14, 1), uniform_buffer);
    Scene {
        field,
        grid,
        uniform_bytes,
        records,
        grid_bytes,
        recorded,
        buffers,
        pipeline: render_pipeline,
        bind_group,
    }
}

/// Clears the colour plane to [`SENTINEL`] and the depth plane to the far value,
/// standing in for the terrain and water passes that ran before this one.
fn clear(resources: &Resources, encoder: &mut wgpu::CommandEncoder) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("terrain pre-pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &resources.color_view,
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
            view: &resources.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
}

/// Replays the recorded pass through the native device.
///
/// An empty recording replays as nothing at all: no pass, no bind, no draw.
fn replay(encoder: &mut wgpu::CommandEncoder, scene: &Scene, resources: &Resources) {
    let recorded = &scene.recorded;
    if recorded.plan().pass_count() == 0 {
        assert!(
            recorded.commands().passes.is_empty(),
            "an empty frame records no pass at all"
        );
        return;
    }
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("expected a single raster pass");
    };
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    assert_eq!(
        color.load,
        LoadOp::Load,
        "the lowering must load, and this replay asserts it"
    );
    let depth = descriptor
        .depth_stencil_attachment
        .as_ref()
        .expect("depth attachment");
    let depth_ops = depth.depth.expect("depth operations");
    assert_eq!(
        depth_ops.load,
        DepthLoadOp::Load,
        "the lowering must load depth, and this replay asserts it"
    );

    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("water shading replay"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &resources.color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &resources.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    for command in commands {
        match command {
            RenderCommand::SetPipeline(id) => {
                assert_eq!(id, &PIPELINE);
                pass.set_pipeline(&scene.pipeline);
            }
            RenderCommand::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            } => {
                assert_eq!(*index, 0);
                assert_eq!(bind_group, &BIND_GROUP);
                assert!(dynamic_offsets.is_empty(), "no dynamic offsets");
                pass.set_bind_group(0, &scene.bind_group, &[]);
            }
            RenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                let native = scene.buffers.get(buffer).expect("replayed vertex buffer");
                let slice = match size {
                    Some(size) => native.slice(*offset..*offset + size.get()),
                    None => native.slice(*offset..),
                };
                pass.set_vertex_buffer(*slot, slice);
            }
            RenderCommand::SetIndexBuffer(binding) => {
                assert_eq!(binding.format, IndexFormat::Uint32);
                let native = scene.buffers.get(&binding.buffer).expect("replayed index");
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
            other => panic!("water shading lowering emitted an unsupported command: {other:?}"),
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

fn read_back(gpu: &GpuContext, encoder: wgpu::CommandEncoder, color: &wgpu::Texture) -> Vec<u8> {
    let device = gpu.device();
    let mut encoder = encoder;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("water shading readback"),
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

/// Runs one frame against fresh colour/depth planes and returns the pixels.
fn run_frame(gpu: &GpuContext, resources: &Resources, scene: &Scene) -> Vec<u8> {
    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    clear(resources, &mut encoder);
    replay(&mut encoder, scene, resources);
    read_back(gpu, encoder, &resources.color)
}

/// The centre of one cell, in millimetres.
fn cell_centre(x: i32, z: i32) -> [f32; 2] {
    let edge = CELL_MM as f32;
    [(x as f32 + 0.5) * edge, (z as f32 + 0.5) * edge]
}

#[test]
fn the_attributes_modulate_the_pixel_and_the_host_twin_agrees() {
    let Some(gpu) = gpu_or_skip("the_attributes_modulate_the_pixel_and_the_host_twin_agrees")
    else {
        return;
    };
    let resources = resources(&gpu);
    let scene = scene(&gpu, &water_world(), WaterShadingView::UP);
    assert_eq!(scene.recorded.plan().pass_count(), 1);
    let data = run_frame(&gpu, &resources, &scene);

    let mut produced: Vec<[u8; 4]> = Vec::new();
    for cell in scene.field.cells() {
        let centre = cell_centre(cell.x, cell.z);
        let (px, py) = probe(centre);
        let world = pixel_world(px, py);
        // The probe must still resolve to this very cell, or the comparison is
        // between two different records.
        let sampled = scene.grid.record_index(
            (world[0] / CELL_MM as f32).floor() as i32,
            (world[1] / CELL_MM as f32).floor() as i32,
        );
        assert_eq!(
            sampled,
            scene.grid.record_index(cell.x, cell.z),
            "probe ({px},{py}) at {world:?} mm must sample cell ({},{})",
            cell.x,
            cell.z,
        );
        let expected = twin::shade_world(
            &scene.uniform_bytes,
            &scene.records,
            &scene.grid_bytes,
            world,
        )
        .expect("a wet cell has a record");
        let got = pixel(&data, px, py);
        let index = usize::try_from(scene.grid.record_index(cell.x, cell.z).expect("record"))
            .expect("record index");
        let record = twin::shade_record(
            &scene.records[index * twin::RECORD_BYTES..(index + 1) * twin::RECORD_BYTES],
            &twin::Palette::decode(&scene.uniform_bytes),
        );
        eprintln!(
            "[water_shading_pass_gpu] cell ({},{}) px ({px},{py}) world {:.1?} mm record {record:?} device {got:?} twin {expected:?}",
            cell.x,
            cell.z,
            world,
        );
        assert_eq!(
            got, expected,
            "cell ({},{}) must match the host twin bit for bit",
            cell.x, cell.z
        );
        assert_eq!(got[3], 255, "the pass writes an opaque pixel");
        produced.push(expected);
    }

    // Five wet cells, three distinct colours at least: the fixture's normals and
    // Fresnel terms differ, and that difference must reach the screen.
    let mut distinct = produced.clone();
    distinct.sort_unstable();
    distinct.dedup();
    eprintln!(
        "[water_shading_pass_gpu] {} wet cells produced {} distinct colours: {distinct:?}",
        produced.len(),
        distinct.len()
    );
    assert!(
        distinct.len() >= 3,
        "different normals and Fresnel terms must produce different colours, got {distinct:?}"
    );
    assert!(
        !distinct.contains(&SENTINEL),
        "no water pixel may be the pre-pass colour"
    );

    // A dry slot inside the grid's bounding box keeps the earlier pass's colour:
    // the fragment discards there rather than painting the water body.
    let dry = cell_centre(2, 2);
    let (dx, dy) = probe(dry);
    let dry_pixel = pixel(&data, dx, dy);
    eprintln!("[water_shading_pass_gpu] dry slot ({dx},{dy}) = {dry_pixel:?}");
    assert_eq!(
        dry_pixel, SENTINEL,
        "a dry lattice slot must keep the earlier pass's colour"
    );
    assert!(
        scene.grid.record_index(2, 2).is_none(),
        "the fixture really does leave cell (2,2) dry"
    );
}

#[test]
fn a_different_fresnel_changes_the_same_cell_and_still_matches_the_twin() {
    let Some(gpu) =
        gpu_or_skip("a_different_fresnel_changes_the_same_cell_and_still_matches_the_twin")
    else {
        return;
    };
    let resources = resources(&gpu);
    let oblique = WaterShadingView::from_mm([1, 1, 0]).expect("oblique view");
    let upright = scene(&gpu, &water_world(), WaterShadingView::UP);
    let slanted = scene(&gpu, &water_world(), oblique);
    assert_ne!(
        upright.records, slanted.records,
        "the view direction must actually move the Fresnel term"
    );

    let upright_pixels = run_frame(&gpu, &resources, &upright);
    let slanted_pixels = run_frame(&gpu, &resources, &slanted);

    let mut changed = 0_usize;
    for cell in slanted.field.cells() {
        let (px, py) = probe(cell_centre(cell.x, cell.z));
        let world = pixel_world(px, py);
        let expected = twin::shade_world(
            &slanted.uniform_bytes,
            &slanted.records,
            &slanted.grid_bytes,
            world,
        )
        .expect("a wet cell has a record");
        let before = pixel(&upright_pixels, px, py);
        let after = pixel(&slanted_pixels, px, py);
        assert_eq!(
            after, expected,
            "cell ({},{}) must still match the twin under the oblique view",
            cell.x, cell.z
        );
        if before != after {
            changed += 1;
        }
        eprintln!(
            "[water_shading_pass_gpu] cell ({},{}) px ({px},{py}) upright {before:?} oblique {after:?}",
            cell.x, cell.z
        );
    }
    eprintln!(
        "[water_shading_pass_gpu] {changed} of {} cells changed colour",
        slanted.field.cells().len()
    );
    assert!(
        changed >= 3,
        "the Fresnel term must move at least three cells' colour, moved {changed}"
    );
}

#[test]
fn an_empty_frame_adds_no_pass_and_leaves_the_previous_frame_untouched() {
    let Some(gpu) =
        gpu_or_skip("an_empty_frame_adds_no_pass_and_leaves_the_previous_frame_untouched")
    else {
        return;
    };
    let resources = resources(&gpu);
    let full = scene(&gpu, &water_world(), WaterShadingView::UP);
    let empty = scene(&gpu, &empty_world(), WaterShadingView::UP);
    assert_eq!(full.recorded.plan().pass_count(), 1);
    assert_eq!(
        empty.recorded.plan().pass_count(),
        0,
        "no record and no strip is a legal, pass-free frame"
    );
    assert!(empty.field.attributes().is_empty());
    assert!(empty.grid.cells() == 0);

    // One frame of water, then the empty frame on the same attachments without
    // clearing: a lowering that bound an empty buffer, or cleared, would show.
    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    clear(&resources, &mut encoder);
    replay(&mut encoder, &full, &resources);
    let after_full = read_back(&gpu, encoder, &resources.color);

    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    replay(&mut encoder, &empty, &resources);
    let after_empty = read_back(&gpu, encoder, &resources.color);

    assert_eq!(
        after_full, after_empty,
        "an empty frame must not touch one byte of the previous frame"
    );
    assert!(
        after_empty.chunks_exact(4).any(|p| p != SENTINEL),
        "the full frame really did paint something first"
    );
}
