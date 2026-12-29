use prism_render_architecture::particle::indirect_draw::RendererGeometry;
use prism_render_architecture::particle::renderers::RendererKind;
use prism_render_architecture::particle::SortStrategy;
use prism_render_driver::{self as rhi, RenderDevice, RenderQueue};
use prism_render_driver::{DeviceDescriptor, Instance, Pass, RequestAdapterOptions};
use prism_render_driver_null::NullInstance;
use prism_render_driver_wgpu::{
    require_hardware_gpu, HardwareDeviceError, WgpuInstance, WgpuQueue,
};
use prism_render_gpudriven::particle::renderer_matrix::{
    ParticleAuxiliaryGpu, ParticleCamera, ParticleCullView, ParticleEmitterGpuSource,
    ParticleEmitterRendererConfig, ParticleEmitterRendererGpu, ParticleMeshVertex,
    ParticleRenderInput, ParticleRendererGpu, ParticleRendererRoute, ParticleStripSettings,
    ParticleStripTessellation, ParticleSurfaceMaterial, PARTICLE_RENDER_INPUT_BYTES,
    RENDERER_MATRIX_TARGET_SIZE,
};
use prism_render_gpudriven::{
    gpu_simulation::GPU_PARTICLE_STRIDE, GpuParticle, GpuSimulationParams, GpuSimulationStage,
    ParticleEmitterRenderRoute, ParticleSimulationRendererBridge,
};
use prism_render_graph::{
    BufferDesc, ImportedBuffer, ImportedTexture, PassFlags, RenderGraph, SizeClass, TextureDesc,
};

fn read_buffer(queue: &WgpuQueue, buffer: rhi::BufferId, size: u64) -> Vec<u8> {
    queue
        .read_buffer(buffer, size)
        .expect("GPU buffer readback")
}

fn read_texture_rgba16f(
    queue: &WgpuQueue,
    texture: rhi::TextureId,
    width: u32,
    height: u32,
) -> Vec<[f32; 4]> {
    queue
        .read_texture_rgba16f(texture, width, height)
        .expect("GPU texture readback")
}

fn read_texture_rgba8(
    queue: &WgpuQueue,
    texture: rhi::TextureId,
    width: u32,
    height: u32,
) -> Vec<u8> {
    queue
        .read_texture_rgba8(texture, width, height)
        .expect("GPU texture readback")
}

fn route(kind: RendererKind) -> ParticleRendererRoute {
    let geometry = match kind {
        RendererKind::Sprite => RendererGeometry::Sprite {
            alive_count: 1,
            first_instance: 0,
        },
        RendererKind::Mesh => RendererGeometry::Mesh {
            alive_count: 1,
            index_count: 6,
            first_instance: 0,
        },
        RendererKind::Ribbon => RendererGeometry::Ribbon {
            chain_count: 1,
            segments_per_chain: 2,
            first_instance: 0,
        },
        RendererKind::Beam => RendererGeometry::Beam {
            chain_count: 1,
            segments_per_chain: 2,
            first_instance: 0,
        },
        RendererKind::Light | RendererKind::Decal | RendererKind::Volume => unreachable!(),
    };
    ParticleRendererRoute::new(kind, SortStrategy::ViewDepthBitonic, geometry)
        .expect("valid renderer route")
}

fn inputs() -> [ParticleRenderInput; 3] {
    [
        ParticleRenderInput::new([-0.15, 0.0, 0.0], 0.35, 0.2, 0).with_ribbon_topology(0, 0),
        ParticleRenderInput::new([0.0, 0.05, 0.0], 0.35, 0.4, 1).with_ribbon_topology(0, 1),
        ParticleRenderInput::new([0.15, 0.1, 0.0], 0.35, 0.6, 2).with_ribbon_topology(0, 2),
    ]
}

#[test]
fn null_rhi_records_independent_emitter_routes_and_material_draws() {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&Default::default())
        .expect("null adapter");
    let (device, queue) = instance
        .create_device(&adapter, &Default::default())
        .expect("null device");
    exercise_gpu_emitter_routes(&device, &queue, None);
}

#[test]
fn physical_gpu_emitter_routes_have_independent_ranges_sort_indirect_and_materials() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED per-emitter route test: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for per-emitter route test: {error}"),
    };
    exercise_gpu_emitter_routes(&device, &queue, Some((&device, &queue)));
}

fn exercise_gpu_emitter_routes<D: RenderDevice, Q: RenderQueue>(
    device: &D,
    queue: &Q,
    readback: Option<(
        &prism_render_driver_wgpu::WgpuDevice,
        &prism_render_driver_wgpu::WgpuQueue,
    )>,
) {
    let mut sprite_route = route(RendererKind::Sprite);
    sprite_route.geometry = RendererGeometry::Sprite {
        alive_count: 0,
        first_instance: 3,
    };
    sprite_route.sort = SortStrategy::None;
    let mut mesh_route = route(RendererKind::Mesh);
    mesh_route.geometry = RendererGeometry::Mesh {
        alive_count: 0,
        index_count: 6,
        first_instance: 5,
    };
    // CPU alive_count is deliberately zero: only the GPU table may drive draws.
    let owner = ParticleRendererGpu::new(device, 8, sprite_route).expect("source owner");
    let mut records = [
        ParticleRenderInput::new([-0.5, 0.0, 0.0], 0.22, 0.3, 97),
        ParticleRenderInput::new([-0.5, 0.0, 0.0], 0.22, 0.1, 13),
        ParticleRenderInput::new([0.5, 0.0, 0.0], 0.22, 0.7, 31),
        ParticleRenderInput::new([0.5, 0.0, 0.0], 0.22, 0.2, 4),
        // Same identity outside the registered range must not leak into draw.
        ParticleRenderInput::new([0.0, 0.0, 0.0], 0.22, 0.2, 1),
        ParticleRenderInput::new([0.0, 0.0, 0.0], 0.22, 0.2, 2),
        ParticleRenderInput::new([0.5, 0.0, 0.0], 0.22, 0.7, 31),
        ParticleRenderInput::new([0.5, 0.0, 0.0], 0.22, 0.2, 4),
    ];
    for (index, record) in records.iter_mut().enumerate() {
        record.emitter_id = if (2..4).contains(&index) || index >= 6 {
            7
        } else {
            42
        };
    }
    owner
        .set_inputs(queue, &records, ParticleCullView::unrestricted())
        .expect("source input");
    let table = device.create_buffer(&rhi::BufferDescriptor::new(
        48,
        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_SRC,
    ));
    let upload = device.create_buffer(&rhi::BufferDescriptor::new(
        48,
        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
    ));
    // The graph's producer really writes the table on the GPU. Consumers must
    // depend on its final SSA, not the import or CPU diagnostic range fields.
    let shader = device.create_shader_module(&rhi::ShaderModuleDescriptor::wgsl(
        r#"
        @group(0) @binding(0) var<storage, read_write> table: array<vec4<u32>>;
        @group(0) @binding(1) var<storage, read> uploaded: array<vec4<u32>>;
        @compute @workgroup_size(1) fn publish() {
            for (var i = 0u; i < 3u; i += 1u) { table[i] = uploaded[i]; }
        }
    "#,
    ));
    let layout = device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
        label: None,
        entries: (0..2)
            .map(|binding| rhi::BindGroupLayoutEntry {
                binding,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage {
                        read_only: binding == 1,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect(),
    });
    let pipeline_layout = device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: vec![layout],
        push_constant_ranges: vec![],
    });
    let pipeline = device.create_compute_pipeline(&rhi::ComputePipelineDescriptor {
        label: None,
        layout: Some(pipeline_layout),
        module: shader,
        entry_point: "publish".into(),
    });
    let bindings = device.create_bind_group(&rhi::BindGroupDescriptor {
        label: None,
        layout: Some(layout),
        entries: [table, upload]
            .into_iter()
            .enumerate()
            .map(|(binding, buffer)| rhi::BindGroupEntry {
                binding: binding as u32,
                resource: rhi::BindingResource::Buffer {
                    buffer,
                    offset: 0,
                    size: None,
                },
            })
            .collect(),
    });
    let red = ParticleSurfaceMaterial {
        scale: [1.0; 2],
        softness: 0.0,
        depth_fade_distance: 0.0,
        tint: [1.0, 0.0, 0.0, 1.0],
        ribbon_width: 0.08,
        strip: ParticleStripSettings::default(),
    };
    let green = ParticleSurfaceMaterial {
        tint: [0.0, 1.0, 0.0, 1.0],
        ..red
    };
    let renderer = ParticleEmitterRendererGpu::new_with_budgets(
        device,
        8,
        ParticleEmitterGpuSource {
            input: owner.input_buffer(),
            input_count: owner.input_count_buffer(),
            route_table: table,
            route_capacity: 2,
            route_index: 0,
            emitter_id: 0,
        },
        &[
            ParticleEmitterRendererConfig {
                emitter_id: 42,
                route_index: 0,
                renderer: sprite_route,
                material: red,
            },
            ParticleEmitterRendererConfig {
                emitter_id: 7,
                route_index: 1,
                renderer: mesh_route,
                material: green,
            },
        ],
        &[2, 2],
    )
    .expect("independent emitter resources");
    for stage in renderer.emitters() {
        assert_eq!(stage.capacity(), 8, "shared source capacity remains global");
        assert_eq!(
            stage.work_capacity(),
            2,
            "local work follows emitter budget"
        );
    }
    assert_ne!(
        renderer.emitters()[0].control(),
        renderer.emitters()[1].control()
    );
    assert_ne!(
        renderer.emitters()[0].sorted_output(),
        renderer.emitters()[1].sorted_output()
    );
    assert_ne!(
        renderer.emitters()[0].visible_indices(),
        renderer.emitters()[1].visible_indices()
    );
    assert_ne!(
        renderer.emitters()[0].sprite_args(),
        renderer.emitters()[1].sprite_args()
    );
    renderer
        .set_view(queue, ParticleCullView::unrestricted())
        .expect("view and independent material uploads");
    let size = 64;
    let extent = rhi::Extent3d::new_2d(size, size);
    let color = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::COPY_SRC,
    ));
    let depth = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Depth32Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::TEXTURE_BINDING,
    ));
    let color_view = device.create_texture_view(color, &Default::default());
    let depth_view = device.create_texture_view(depth, &Default::default());
    // Valid, changed counts, zero-count, corrupt identity/index/header, and
    // overflowed source ranges. Registry order is deliberately not ID order.
    let cases = [
        ([2, 0, 0, 0], [0, 2, 42, 0], [2, 2, 7, 1], [2, 2]),
        ([2, 0, 0, 0], [1, 1, 42, 0], [2, 0, 7, 1], [1, 0]),
        ([2, 0, 0, 0], [0, 0, 42, 0], [2, 2, 7, 1], [0, 2]),
        ([2, 0, 0, 0], [0, 2, 7, 0], [2, 2, 7, 1], [0, 2]),
        ([2, 0, 0, 0], [u32::MAX, 2, 42, 0], [2, 2, 7, 1], [0, 2]),
        ([2, 0, 0, 0], [0, u32::MAX, 42, 0], [2, 2, 7, 1], [0, 2]),
        ([2, 0, 0, 0], [0, 2, 42, 1], [2, 2, 7, 1], [0, 2]),
        ([0, 0, 0, 0], [0, 2, 42, 0], [2, 2, 7, 1], [0, 0]),
        ([3, 0, 0, 0], [0, 2, 42, 0], [2, 2, 7, 1], [0, 0]),
        // The ABI reserves header words 1..3 and rejects nonzero extensions.
        ([2, 1, 0, 0], [0, 2, 42, 0], [2, 2, 7, 1], [0, 0]),
        ([2, 0, 1, 0], [0, 2, 42, 0], [2, 2, 7, 1], [0, 0]),
        ([2, 0, 0, 1], [0, 2, 42, 0], [2, 2, 7, 1], [0, 0]),
        // Valid range but wrong source identity: cull must still reject it.
        ([2, 0, 0, 0], [2, 2, 42, 0], [2, 2, 7, 1], [0, 2]),
        // Global offsets may exceed local work capacity without being clamped.
        ([2, 0, 0, 0], [0, 2, 42, 0], [6, 2, 7, 1], [2, 2]),
        // Valid global ranges exceeding a local budget fail closed, not partially.
        ([2, 0, 0, 0], [0, 3, 42, 0], [2, 2, 7, 1], [0, 2]),
        ([2, 0, 0, 0], [0, 2, 42, 0], [2, 3, 7, 1], [2, 0]),
    ];
    for (case_index, (header, first, second, expected)) in cases.into_iter().enumerate() {
        let bytes: Vec<u8> = [header, first, second]
            .into_iter()
            .flatten()
            .flat_map(u32::to_le_bytes)
            .collect();
        queue.write_buffer(upload, 0, &bytes);
        let mut graph = RenderGraph::new(extent);
        let mut import = |label, buffer, bytes, usages| {
            graph.import_buffer(
                label,
                BufferDesc::new(bytes, usages),
                ImportedBuffer {
                    buffer,
                    entry_state: rhi::BufferState::storage_read(
                        rhi::PipelineStages::COMPUTE_SHADER,
                    ),
                },
            )
        };
        let input = import(
            "shared source",
            owner.input_buffer(),
            8 * PARTICLE_RENDER_INPUT_BYTES,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        );
        let count = import(
            "shared count",
            owner.input_count_buffer(),
            4,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        );
        let table_handle = import(
            "GPU route table",
            table,
            48,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_SRC,
        );
        let uploaded = import(
            "route producer input",
            upload,
            48,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
        );
        let mut table_written = table_handle;
        graph.add_compute_pass(
            "publish GPU emitter ranges",
            PassFlags::SIDE_EFFECT,
            |builder| {
                builder.read_storage_buffer(uploaded);
                table_written = builder.write_storage_buffer(table_handle);
                move |context| {
                    context
                        .set_compute_pipeline(pipeline)
                        .set_compute_bind_group(0, bindings, vec![])
                        .dispatch(1, 1, 1);
                }
            },
        );
        let color_handle = graph.import_texture(
            "emitter HDR",
            TextureDesc::color(rhi::TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(size, size))
                .with_usage(rhi::TextureUsages::COPY_SRC),
            ImportedTexture {
                texture: color,
                default_view: color_view,
                entry_state: rhi::TextureState::initial(),
                exit_state: rhi::TextureState::copy_src(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let depth_handle = graph.import_texture(
            "emitter depth",
            TextureDesc::depth(rhi::TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(size, size)),
            ImportedTexture {
                texture: depth,
                default_view: depth_view,
                entry_state: rhi::TextureState::initial(),
                exit_state: rhi::TextureState::depth_read(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let (mut initialized_color, mut initialized_depth) = (color_handle, depth_handle);
        graph.add_raster_pass("clear external scene", PassFlags::SIDE_EFFECT, |builder| {
            initialized_color = builder.color_attachment(color_handle);
            initialized_depth = builder.depth_attachment(depth_handle);
            |_| {}
        });
        let outputs = renderer
            .append_to_graph(
                &mut graph,
                input,
                count,
                table_written,
                initialized_color,
                initialized_depth,
            )
            .expect("per-emitter graph wiring");
        assert_eq!(outputs.emitters.len(), 2);
        assert_eq!(outputs.color.version(), initialized_color.version() + 2);
        assert_eq!(outputs.depth, initialized_depth);
        let recorded = graph
            .execute(device, queue)
            .expect("independent emitter graph executes");
        if let Some((gpu_device, _)) = readback {
            assert!(gpu_device.poll_wait());
        }
        let draws: Vec<_> = recorded
            .commands()
            .passes
            .iter()
            .filter_map(|pass| match pass {
                Pass::Render { commands, .. } => {
                    commands.iter().find_map(|command| match command {
                        rhi::RenderCommand::DrawIndirect { buffer, .. }
                        | rhi::RenderCommand::DrawIndexedIndirect { buffer, .. } => Some(*buffer),
                        _ => None,
                    })
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            draws,
            [
                renderer.emitters()[0].sprite_args(),
                renderer.emitters()[1].indexed_args()
            ]
        );
        let material_groups: Vec<_> = recorded
            .commands()
            .passes
            .iter()
            .filter_map(|pass| match pass {
                Pass::Render { commands, .. } => {
                    commands.iter().find_map(|command| match command {
                        rhi::RenderCommand::SetBindGroup { bind_group, .. } => Some(*bind_group),
                        _ => None,
                    })
                }
                _ => None,
            })
            .collect();
        assert_eq!(material_groups.len(), 2);
        assert_ne!(material_groups[0], material_groups[1]);
        if let Some((_, gpu_queue)) = readback {
            for (index, stage) in renderer.emitters().iter().enumerate() {
                let control = read_buffer(gpu_queue, stage.control(), 16);
                let visible_count = u32::from_le_bytes(control[..4].try_into().unwrap());
                assert_eq!(
                    visible_count, expected[index],
                    "case {case_index}, emitter {index}"
                );
                let args = read_buffer(
                    gpu_queue,
                    if index == 0 {
                        stage.sprite_args()
                    } else {
                        stage.indexed_args()
                    },
                    if index == 0 { 16 } else { 20 },
                );
                assert_eq!(
                    u32::from_le_bytes(args[4..8].try_into().unwrap()),
                    expected[index]
                );
                let base_offset = if index == 0 { 12 } else { 16 };
                assert_eq!(
                    u32::from_le_bytes(args[base_offset..base_offset + 4].try_into().unwrap()),
                    0,
                    "emitter-local draw must not require INDIRECT_FIRST_INSTANCE"
                );
                if visible_count > 0 {
                    let visible = read_buffer(
                        gpu_queue,
                        stage.visible_indices(),
                        u64::from(visible_count) * 4,
                    );
                    let mut offsets: Vec<u32> = visible
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                        .collect();
                    if index == 0 {
                        offsets.sort_unstable();
                    }
                    let expected_offsets: Vec<u32> = if index == 1 {
                        vec![second[0] + 1, second[0]]
                    } else if case_index == 1 {
                        vec![1]
                    } else {
                        vec![0, 1]
                    };
                    assert_eq!(
                        offsets, expected_offsets,
                        "local sort/source offsets case {case_index}"
                    );
                }
            }
            let pixels = read_texture_rgba16f(gpu_queue, color, size, size);
            for (index, x) in [size / 4, 3 * size / 4].into_iter().enumerate() {
                let pixel = pixels[(size / 2 * size + x) as usize];
                let wanted = if expected[index] == 0 {
                    [0.0, 0.0, 0.0, 1.0]
                } else if index == 0 {
                    red.tint
                } else {
                    green.tint
                };
                assert_eq!(
                    pixel, wanted,
                    "independent material case {case_index}, emitter {index}"
                );
            }
            assert_eq!(
                pixels[(size / 2 * size + size / 2) as usize],
                [0.0, 0.0, 0.0, 1.0],
                "tail outside route must not draw"
            );
        }
        recorded.release(device);
    }
    renderer.destroy(device);
    // Destroying borrowed consumers must leave producer buffers usable.
    owner
        .set_inputs(queue, &records[..1], ParticleCullView::unrestricted())
        .expect("producer survives consumers");
    owner.destroy(device);
    device.destroy_bind_group(bindings);
    device.destroy_compute_pipeline(pipeline);
    device.destroy_pipeline_layout(pipeline_layout);
    device.destroy_bind_group_layout(layout);
    device.destroy_shader_module(shader);
    device.destroy_buffer(table);
    device.destroy_buffer(upload);
    device.destroy_texture_view(color_view);
    device.destroy_texture_view(depth_view);
    device.destroy_texture(color);
    device.destroy_texture(depth);
}

#[test]
fn null_rhi_records_each_surface_raster_and_auxiliary_phase() {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("null adapter");
    let (device, queue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("null device");

    for kind in [
        RendererKind::Sprite,
        RendererKind::Mesh,
        RendererKind::Ribbon,
        RendererKind::Beam,
    ] {
        let stage = ParticleRendererGpu::new(&device, 8, route(kind)).expect("surface resources");
        stage
            .set_inputs(&queue, &inputs(), ParticleCullView::unrestricted())
            .expect("surface inputs");
        let recorded = stage
            .execute(&device, &queue)
            .expect("surface graph executes");
        assert!(recorded.commands().passes.iter().any(|pass| matches!(pass,
            Pass::Render { descriptor, commands } if descriptor.label.as_deref().is_some_and(|label| label.contains("particle-renderer-raster"))
                && commands.iter().any(|command| matches!(command, prism_render_driver::RenderCommand::DrawIndirect { .. } | prism_render_driver::RenderCommand::DrawIndexedIndirect { .. }))
        )), "{kind:?} records a raster indirect consumer");
        recorded.release(&device);
        stage.destroy(&device);
    }

    for kind in [
        RendererKind::Light,
        RendererKind::Decal,
        RendererKind::Volume,
    ] {
        let stage = ParticleAuxiliaryGpu::new(&device, kind, 8).expect("auxiliary resources");
        stage
            .set_inputs(&queue, &inputs(), 1.25)
            .expect("auxiliary inputs");
        let recorded = stage
            .execute(&device, &queue)
            .expect("auxiliary graph executes");
        let dispatches = recorded
            .commands()
            .passes
            .iter()
            .filter(|pass| matches!(pass, Pass::Compute { .. }))
            .count();
        assert_eq!(
            dispatches, 1,
            "{kind:?} has its own executable phase dispatch"
        );
        recorded.release(&device);
        stage.destroy(&device);
    }
}

#[test]
fn physical_gpu_rasterizes_mesh_ribbon_and_beam_shader_paths() {
    let pair = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter) if !require_hardware_gpu() => return,
        Err(HardwareDeviceError::NonHardware(_)) if !require_hardware_gpu() => return,
        Err(error) => panic!("physical GPU required for renderer matrix test: {error}"),
    };
    let (device, queue) = pair;
    for kind in [RendererKind::Mesh, RendererKind::Ribbon, RendererKind::Beam] {
        let mut stage =
            ParticleRendererGpu::new(&device, 8, route(kind)).expect("GPU raster stage");
        if kind == RendererKind::Mesh {
            stage
                .set_mesh_geometry(
                    &queue,
                    &[
                        ParticleMeshVertex::new([-0.48, -0.40, 0.0], [0.0, 0.0]),
                        ParticleMeshVertex::new([0.48, -0.40, 0.0], [1.0, 0.0]),
                        ParticleMeshVertex::new([0.48, 0.40, 0.0], [1.0, 1.0]),
                        ParticleMeshVertex::new([-0.48, 0.40, 0.0], [0.0, 1.0]),
                    ],
                    &[0, 1, 2, 0, 2, 3],
                )
                .expect("custom mesh geometry uploads");
        }
        stage
            .set_inputs(&queue, &inputs(), ParticleCullView::unrestricted())
            .expect("GPU inputs");
        let recorded = stage.execute(&device, &queue).expect("GPU graph execution");
        assert!(device.poll_wait(), "{kind:?} render completes on hardware");
        let pixels = read_texture_rgba8(
            &queue,
            stage.raster_target(),
            RENDERER_MATRIX_TARGET_SIZE,
            RENDERER_MATRIX_TARGET_SIZE,
        );
        assert!(
            pixels
                .chunks_exact(4)
                .any(|pixel| pixel[..3].iter().any(|channel| *channel > 8)),
            "{kind:?} paints pixels"
        );
        recorded.release(&device);
        stage.destroy(&device);
    }
}

#[test]
fn physical_gpu_executes_auxiliary_renderer_compute_phases() {
    let pair = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter) if !require_hardware_gpu() => return,
        Err(HardwareDeviceError::NonHardware(_)) if !require_hardware_gpu() => return,
        Err(error) => panic!("physical GPU required for auxiliary renderer test: {error}"),
    };
    let (device, queue) = pair;
    for kind in [
        RendererKind::Light,
        RendererKind::Decal,
        RendererKind::Volume,
    ] {
        let stage = ParticleAuxiliaryGpu::new(&device, kind, 8).expect("GPU auxiliary stage");
        stage
            .set_inputs(&queue, &inputs(), 1.25)
            .expect("GPU inputs");
        let recorded = stage.execute(&device, &queue).expect("GPU phase dispatch");
        assert!(device.poll_wait(), "{kind:?} phase completes on hardware");
        assert_eq!(read_buffer(&queue, stage.output(), 16).len(), 16);
        recorded.release(&device);
        stage.destroy(&device);
    }
}

#[test]
fn renderer_shaders_validate_including_compaction_and_surface_count_binding() {
    for source in [
        include_str!("../src/shaders/particle_renderer_cull.wgsl"),
        include_str!("../src/shaders/particle_renderer_sort.wgsl"),
        include_str!("../src/shaders/particle_renderer_compact.wgsl"),
        include_str!("../src/shaders/particle_renderer_args.wgsl"),
        include_str!("../src/shaders/particle_renderer_surface.wgsl"),
        include_str!("../src/shaders/particle_renderer_strip.wgsl"),
        include_str!("../src/shaders/particle_renderer_tessellate.wgsl"),
        include_str!("../src/shaders/particle_renderer_auxiliary.wgsl"),
    ] {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        for (_, ty) in module.types.iter() {
            if ty.name.as_deref() == Some("StripVertex") {
                let naga::TypeInner::Struct { members, span } = &ty.inner else {
                    panic!("StripVertex must be a struct");
                };
                assert_eq!(*span, 16);
                assert_eq!(
                    members
                        .iter()
                        .map(|member| member.offset)
                        .collect::<Vec<_>>(),
                    [0, 4, 8, 12],
                    "strip scan output must match the vertex reader"
                );
            }
            if ty.name.as_deref() == Some("ParticleInput") {
                let naga::TypeInner::Struct { members, span } = &ty.inner else {
                    panic!("ParticleInput must be a struct");
                };
                assert_eq!(*span as u64, PARTICLE_RENDER_INPUT_BYTES);
                assert_eq!(
                    members
                        .iter()
                        .map(|member| member.offset)
                        .collect::<Vec<_>>(),
                    [0, 16, 20, 24, 28, 32, 36, 40, 44],
                    "all renderer readers must match the bridge input ABI"
                );
            }
        }
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("renderer shader validates");
    }
}

#[test]
fn physical_gpu_composites_external_hdr_with_read_only_reversed_depth() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED external HDR/depth renderer test: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for external HDR/depth test: {error}"),
    };
    let size = 64;
    let extent = rhi::Extent3d::new_2d(size, size);
    let color = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::COPY_SRC,
    ));
    let depth = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Depth32Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::TEXTURE_BINDING,
    ));
    let color_view = device.create_texture_view(color, &Default::default());
    let depth_view = device.create_texture_view(depth, &Default::default());
    // A real pre-existing HDR scene with depth 0.5. Far particles must be
    // occluded and untouched pixels must retain the blue channel above 1.0.
    let scene_shader = device.create_shader_module(&rhi::ShaderModuleDescriptor::wgsl(
        r#"
        @vertex fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
            let points = array<vec2<f32>, 3>(
                vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
            return vec4<f32>(points[vertex], 0.5, 1.0);
        }
        @fragment fn fs() -> @location(0) vec4<f32> {
            return vec4<f32>(0.125, 0.25, 2.0, 1.0);
        }
        "#,
    ));
    let scene_layout = device.create_pipeline_layout(&Default::default());
    let mut scene_descriptor = rhi::RenderPipelineDescriptor {
        label: Some("external-particle-scene-fixture".into()),
        layout: Some(scene_layout),
        vertex: rhi::VertexState {
            module: scene_shader,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: rhi::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(rhi::DepthStencilState::reverse_z(
            rhi::TextureFormat::Depth32Float,
        )),
        multisample: Default::default(),
        fragment: Some(rhi::FragmentState {
            module: scene_shader,
            entry_point: "fs".into(),
            targets: vec![Some(rhi::ColorTargetState::opaque(
                rhi::TextureFormat::Rgba16Float,
            ))],
        }),
    };
    let scene_pipeline = device.create_render_pipeline(&scene_descriptor);
    scene_descriptor.label = Some("external-particle-depth-preservation-probe".into());
    scene_descriptor.depth_stencil = Some(rhi::DepthStencilState::read_only(
        rhi::TextureFormat::Depth32Float,
        rhi::CompareFunction::Equal,
    ));
    let depth_probe_pipeline = device.create_render_pipeline(&scene_descriptor);

    for sort in [
        SortStrategy::ViewDepthBitonic,
        SortStrategy::None,
        SortStrategy::SharedOit,
    ] {
        let route = ParticleRendererRoute::new(
            RendererKind::Sprite,
            sort,
            RendererGeometry::Sprite {
                alive_count: 3,
                first_instance: 0,
            },
        )
        .expect("sprite route");
        // Capacity four has an odd number of sort steps, catching unsorted
        // compaction accidentally binding the unused sort-ping-pong output.
        let stage = ParticleRendererGpu::new(&device, 4, route).expect("HDR renderer");
        stage
            .set_inputs(
                &queue,
                &[
                    ParticleRenderInput::new([-0.5, 0.0, 0.0], 0.3, 2.0, 97),
                    ParticleRenderInput::new([0.5, 0.0, 0.0], 0.3, 8.0, 41),
                    ParticleRenderInput::new([-0.5, 0.0, 0.0], 0.3, 2.0, 13),
                ],
                ParticleCullView {
                    far_depth: 10.0,
                    ..ParticleCullView::unrestricted()
                },
            )
            .expect("non-identity pool IDs and view-space depths upload");
        let mut graph = RenderGraph::new(extent);
        let input = graph.import_buffer(
            "external-renderer-input",
            BufferDesc::new(
                4 * PARTICLE_RENDER_INPUT_BYTES,
                rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
            ),
            ImportedBuffer {
                buffer: stage.input_buffer(),
                entry_state: rhi::BufferState::storage_read(rhi::PipelineStages::COMPUTE_SHADER),
            },
        );
        let outputs = stage
            .append_compute_to_graph_with_input(&mut graph, input)
            .expect("embedded renderer compute");
        let color_handle = graph.import_texture(
            "external-hdr",
            TextureDesc::color(rhi::TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(size, size))
                .with_usage(rhi::TextureUsages::COPY_SRC),
            ImportedTexture {
                texture: color,
                default_view: color_view,
                entry_state: rhi::TextureState::initial(),
                exit_state: rhi::TextureState::copy_src(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let depth_handle = graph.import_texture(
            "external-depth",
            TextureDesc::depth(rhi::TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(size, size)),
            ImportedTexture {
                texture: depth,
                default_view: depth_view,
                entry_state: rhi::TextureState::initial(),
                exit_state: rhi::TextureState::depth_read(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let (mut scene_color, mut scene_depth) = (color_handle, depth_handle);
        graph.add_raster_pass("existing HDR scene", PassFlags::SIDE_EFFECT, |builder| {
            scene_color = builder.color_attachment(color_handle);
            scene_depth = builder.depth_attachment(depth_handle);
            move |context| {
                context.set_render_pipeline(scene_pipeline).draw(0..3, 0..1);
            }
        });
        let (after_color, after_depth) = stage
            .append_raster_to_graph(&mut graph, &outputs, scene_color, scene_depth)
            .expect("external HDR raster pass");
        assert_eq!(after_color.version(), scene_color.version() + 1);
        assert_eq!(
            after_depth, scene_depth,
            "particle raster must not write depth"
        );
        let plan = graph.compile().expect("external HDR graph compiles");
        let raster = plan
            .attachments
            .iter()
            .flatten()
            .last()
            .expect("particle attachments");
        assert_eq!(raster.colors[0].load, rhi::LoadOp::Load);
        let depth_attachment = raster.depth.expect("read-only depth attachment");
        assert!(!depth_attachment.writes);
        assert_eq!(depth_attachment.depth_load, rhi::DepthLoadOp::Load);

        let recorded = graph
            .execute(&device, &queue)
            .expect("external HDR graph executes");
        assert!(device.poll_wait(), "HDR renderer finishes on physical GPU");
        let visible_bytes = read_buffer(&queue, stage.visible_indices(), 12);
        let mut visible: Vec<u32> = visible_bytes
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("source offset")))
            .collect();
        if sort.is_explicit_sort() {
            assert_eq!(
                visible,
                [2, 0, 1],
                "stable pool-ID tie-break returns source offsets"
            );
        } else {
            visible.sort_unstable();
            assert_eq!(
                visible,
                [0, 1, 2],
                "unsorted source offsets form a permutation"
            );
        }
        let pixels = read_texture_rgba16f(&queue, color, size, size);
        assert!(pixels.iter().flatten().all(|channel| channel.is_finite()));
        let front = pixels[(size / 2 * size + size / 4) as usize];
        let behind = pixels[(size / 2 * size + 3 * size / 4) as usize];
        assert!(
            front[0] > 0.8 && front[2] < 0.4,
            "near particle composites: {front:?}"
        );
        assert_eq!(
            behind,
            [0.125, 0.25, 2.0, 1.0],
            "far particle is occluded; HDR scene survives"
        );
        recorded.release(&device);

        // Equal-depth repaint succeeds only if the scene's original 0.5
        // survived the particle pass. A particle depth write or a depth clear
        // leaves the probe target black and fails this GPU probe.
        let mut probe = RenderGraph::new(extent);
        let probe_color = probe.import_texture(
            "depth-probe-hdr",
            TextureDesc::color(rhi::TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(size, size))
                .with_usage(rhi::TextureUsages::COPY_SRC),
            ImportedTexture {
                texture: color,
                default_view: color_view,
                entry_state: rhi::TextureState::copy_src(),
                exit_state: rhi::TextureState::copy_src(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let probe_depth = probe.import_texture(
            "depth-probe-scene-depth",
            TextureDesc::depth(rhi::TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(size, size)),
            ImportedTexture {
                texture: depth,
                default_view: depth_view,
                entry_state: rhi::TextureState::depth_read(),
                exit_state: rhi::TextureState::depth_read(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        probe.add_raster_pass("probe preserved depth", PassFlags::SIDE_EFFECT, |builder| {
            builder.color_attachment(probe_color);
            builder.read_depth_attachment(probe_depth);
            move |context| {
                context
                    .set_render_pipeline(depth_probe_pipeline)
                    .draw(0..3, 0..1);
            }
        });
        let probe_plan = probe.compile().expect("depth probe graph compiles");
        let probe_attachments = probe_plan.attachments.iter().flatten().next().unwrap();
        assert_eq!(
            probe_attachments.colors[0].load,
            rhi::LoadOp::Clear(rhi::Color::BLACK)
        );
        assert_eq!(
            probe_attachments.depth.unwrap().depth_load,
            rhi::DepthLoadOp::Load
        );
        let probe_recorded = probe
            .execute(&device, &queue)
            .expect("depth probe executes");
        assert!(device.poll_wait(), "depth probe finishes on physical GPU");
        let probe_pixels = read_texture_rgba16f(&queue, color, size, size);
        assert!(
            probe_pixels
                .iter()
                .all(|pixel| *pixel == [0.125, 0.25, 2.0, 1.0]),
            "original scene depth survives across the entire particle footprint"
        );
        probe_recorded.release(&device);
        stage.destroy(&device);
    }
    device.destroy_render_pipeline(scene_pipeline);
    device.destroy_render_pipeline(depth_probe_pipeline);
    device.destroy_pipeline_layout(scene_layout);
    device.destroy_shader_module(scene_shader);
    device.destroy_texture_view(color_view);
    device.destroy_texture_view(depth_view);
    device.destroy_texture(color);
    device.destroy_texture(depth);
}

#[test]
fn physical_gpu_soft_particles_fade_against_read_only_scene_depth_for_all_surfaces() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED soft-particle HDR/depth matrix: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for soft-particle matrix: {error}"),
    };
    let size = 80;
    let extent = rhi::Extent3d::new_2d(size, size);
    let background = [0.125_f32, 0.25, 2.0, 0.375];
    let tint = [8.0_f32, 2.0, 0.5, 0.5];
    let color = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::COPY_SRC,
    ));
    let depth = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Depth32Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::TEXTURE_BINDING,
    ));
    let color_view = device.create_texture_view(color, &Default::default());
    let depth_view = device.create_texture_view(depth, &Default::default());
    // Five vertical bands: contact, partial, separated, behind, and an actual
    // reversed-Z clear. The probe also paints the clear band at depth zero.
    let scene_shader = device.create_shader_module(&rhi::ShaderModuleDescriptor::wgsl(
        r#"
        struct SceneOutput {
            @location(0) color: vec4<f32>,
            @builtin(frag_depth) depth: f32,
        }
        @vertex fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
            let points = array<vec2<f32>, 3>(
                vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
            return vec4<f32>(points[vertex], 0.5, 1.0);
        }
        fn scene_at(position: vec4<f32>) -> SceneOutput {
            let depths = array<f32, 5>(0.75, 0.6875, 0.25, 0.875, 0.0);
            return SceneOutput(vec4<f32>(0.125, 0.25, 2.0, 0.375),
                depths[min(u32(position.x) / 16u, 4u)]);
        }
        @fragment fn fs_scene(@builtin(position) position: vec4<f32>) -> SceneOutput {
            if position.x >= 64.0 { discard; }
            return scene_at(position);
        }
        @fragment fn fs_probe(@builtin(position) position: vec4<f32>) -> SceneOutput {
            return scene_at(position);
        }
        "#,
    ));
    let scene_layout = device.create_pipeline_layout(&Default::default());
    let mut scene_descriptor = rhi::RenderPipelineDescriptor {
        label: Some("soft-particle-scene-fixture".into()),
        layout: Some(scene_layout),
        vertex: rhi::VertexState {
            module: scene_shader,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: rhi::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(rhi::DepthStencilState::reverse_z(
            rhi::TextureFormat::Depth32Float,
        )),
        multisample: Default::default(),
        fragment: Some(rhi::FragmentState {
            module: scene_shader,
            entry_point: "fs_scene".into(),
            targets: vec![Some(rhi::ColorTargetState::opaque(
                rhi::TextureFormat::Rgba16Float,
            ))],
        }),
    };
    let scene_pipeline = device.create_render_pipeline(&scene_descriptor);
    scene_descriptor.label = Some("soft-particle-depth-preservation-probe".into());
    scene_descriptor.depth_stencil = Some(rhi::DepthStencilState::read_only(
        rhi::TextureFormat::Depth32Float,
        rhi::CompareFunction::Equal,
    ));
    scene_descriptor.fragment.as_mut().unwrap().entry_point = "fs_probe".into();
    let depth_probe_pipeline = device.create_render_pipeline(&scene_descriptor);
    let import_targets = |graph: &mut RenderGraph, probe: bool| {
        let color_handle = graph.import_texture(
            "soft-particle-hdr",
            TextureDesc::color(rhi::TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(size, size))
                .with_usage(rhi::TextureUsages::COPY_SRC),
            ImportedTexture {
                texture: color,
                default_view: color_view,
                entry_state: if probe {
                    rhi::TextureState::copy_src()
                } else {
                    rhi::TextureState::initial()
                },
                exit_state: rhi::TextureState::copy_src(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let depth_handle = graph.import_texture(
            "soft-particle-scene-depth",
            TextureDesc::depth(rhi::TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(size, size))
                .with_usage(rhi::TextureUsages::TEXTURE_BINDING),
            ImportedTexture {
                texture: depth,
                default_view: depth_view,
                entry_state: if probe {
                    rhi::TextureState::depth_read()
                } else {
                    rhi::TextureState::initial()
                },
                exit_state: rhi::TextureState::depth_read(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        (color_handle, depth_handle)
    };

    for kind in [
        RendererKind::Sprite,
        RendererKind::Mesh,
        RendererKind::Ribbon,
        RendererKind::Beam,
    ] {
        let geometry = match kind {
            RendererKind::Sprite => RendererGeometry::Sprite {
                alive_count: 5,
                first_instance: 0,
            },
            RendererKind::Mesh => RendererGeometry::Mesh {
                alive_count: 5,
                index_count: 6,
                first_instance: 0,
            },
            RendererKind::Ribbon => RendererGeometry::Ribbon {
                chain_count: 10,
                segments_per_chain: 1,
                first_instance: 0,
            },
            RendererKind::Beam => RendererGeometry::Beam {
                chain_count: 10,
                segments_per_chain: 1,
                first_instance: 0,
            },
            _ => unreachable!(),
        };
        let route = ParticleRendererRoute::new(kind, SortStrategy::ViewDepthBitonic, geometry)
            .expect("soft-particle surface route");
        let mut stage =
            ParticleRendererGpu::new(&device, 16, route).expect("soft-particle surface renderer");
        let default_material = ParticleSurfaceMaterial::for_route(route);
        assert_eq!(default_material.depth_fade_distance, 0.0);
        if kind == RendererKind::Mesh {
            // A single quad avoids the default mesh's overlapping triangles,
            // which would blend the same translucent sample more than once.
            stage
                .set_mesh_geometry(
                    &queue,
                    &[
                        ParticleMeshVertex::new([-0.5, -0.5, 0.0], [0.0, 0.0]),
                        ParticleMeshVertex::new([0.5, -0.5, 0.0], [1.0, 0.0]),
                        ParticleMeshVertex::new([0.5, 0.5, 0.0], [1.0, 1.0]),
                        ParticleMeshVertex::new([-0.5, 0.5, 0.0], [0.0, 1.0]),
                    ],
                    &[0, 1, 2, 0, 2, 3],
                )
                .expect("nonoverlapping soft-particle mesh");
        }
        let mut records = Vec::new();
        for band in 0..5 {
            let center = -0.8 + band as f32 * 0.4;
            // near=2, far=18: depth 6 maps to 0.75. The clear-band
            // particle is close to far: treating clear=0 as geometry would
            // incorrectly fade it to 0.125 instead of leaving it unfaded.
            let particle_depth = if band == 4 { 17.5 } else { 6.0 };
            if matches!(kind, RendererKind::Ribbon | RendererKind::Beam) {
                for endpoint in 0..2 {
                    records.push(
                        ParticleRenderInput::new(
                            [center + if endpoint == 0 { -0.14 } else { 0.14 }, 0.0, 0.0],
                            0.1,
                            particle_depth,
                            97 - (band * 2 + endpoint),
                        )
                        .with_ribbon_topology(band, u64::from(endpoint)),
                    );
                }
            } else {
                records.push(ParticleRenderInput::new(
                    [center, 0.0, 0.0],
                    0.14,
                    particle_depth,
                    97 - band,
                ));
            }
        }
        // Toggle on the same stage, also checking that the material upload
        // really disables fading after a previous enabled frame.
        for distance in [4.0, default_material.depth_fade_distance] {
            stage
                .set_material(ParticleSurfaceMaterial {
                    softness: 0.0,
                    depth_fade_distance: distance,
                    tint,
                    ..default_material
                })
                .expect("soft-particle material");
            stage
                .set_inputs(
                    &queue,
                    &records,
                    ParticleCullView {
                        near_depth: 2.0,
                        far_depth: 18.0,
                        ..ParticleCullView::unrestricted()
                    },
                )
                .expect("soft-particle inputs and non-unit depth interval");
            let mut graph = RenderGraph::new(extent);
            let (color_handle, depth_handle) = import_targets(&mut graph, false);
            let (mut scene_color, mut scene_depth) = (color_handle, depth_handle);
            graph.add_raster_pass("soft-particle scene", PassFlags::SIDE_EFFECT, |builder| {
                scene_color = builder
                    .clear_color_attachment(color_handle, rhi::Color::new(0.125, 0.25, 2.0, 0.375));
                scene_depth = builder.depth_attachment(depth_handle);
                move |context| {
                    context.set_render_pipeline(scene_pipeline).draw(0..3, 0..1);
                }
            });
            let input = graph.import_buffer(
                "soft-particle-input",
                BufferDesc::new(
                    16 * PARTICLE_RENDER_INPUT_BYTES,
                    rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
                ),
                ImportedBuffer {
                    buffer: stage.input_buffer(),
                    entry_state: rhi::BufferState::storage_read(
                        rhi::PipelineStages::COMPUTE_SHADER,
                    ),
                },
            );
            let outputs = stage
                .append_compute_to_graph_with_input(&mut graph, input)
                .expect("soft-particle compute");
            let (after_color, after_depth) = stage
                .append_raster_to_graph(&mut graph, &outputs, scene_color, scene_depth)
                .expect("soft-particle HDR raster");
            assert_eq!(after_color.version(), scene_color.version() + 1);
            assert_eq!(
                after_depth, scene_depth,
                "soft particles cannot write depth"
            );
            let plan = graph.compile().expect("soft-particle graph compiles");
            let attachments: Vec<_> = plan.attachments.iter().flatten().collect();
            assert_eq!(
                attachments[0].depth.unwrap().depth_load,
                rhi::DepthLoadOp::Clear(0.0)
            );
            let raster = attachments.last().expect("soft-particle attachments");
            assert_eq!(raster.colors[0].load, rhi::LoadOp::Load);
            assert!(!raster.depth.unwrap().writes);
            assert_eq!(raster.depth.unwrap().depth_load, rhi::DepthLoadOp::Load);
            let recorded = graph
                .execute(&device, &queue)
                .expect("soft-particle graph executes");
            assert!(device.poll_wait(), "soft-particle GPU work completes");
            let pixels = read_texture_rgba16f(&queue, color, size, size);
            assert!(pixels.iter().flatten().all(|channel| channel.is_finite()));
            for (band, (name, fade)) in [
                ("contact", 0.0),
                ("partial", 0.25),
                ("separated", 1.0),
                ("behind", 0.0),
                ("clear", 1.0),
            ]
            .into_iter()
            .enumerate()
            {
                let expected = if name == "behind" {
                    background
                } else {
                    let alpha = tint[3] * if distance == 0.0 { 1.0 } else { fade };
                    // RHI straight-alpha blending replaces destination alpha.
                    // Do not fade HDR RGB a second time or clamp it to [0, 1].
                    [
                        tint[0] * alpha + background[0] * (1.0 - alpha),
                        tint[1] * alpha + background[1] * (1.0 - alpha),
                        tint[2] * alpha + background[2] * (1.0 - alpha),
                        alpha,
                    ]
                };
                for y in [size / 2 - 1, size / 2 + 1] {
                    let pixel = pixels[(y * size + band as u32 * 16 + 8) as usize];
                    for channel in 0..4 {
                        assert!(
                            (pixel[channel] - expected[channel]).abs() <= 0.004,
                            "{kind:?}/{name}/distance={distance}, channel {channel}: got {pixel:?}, expected {expected:?}"
                        );
                    }
                }
                assert_eq!(
                    pixels[(2 * size + band as u32 * 16 + 8) as usize],
                    background,
                    "{kind:?}/{name}/distance={distance}: untouched HDR and alpha survive"
                );
            }
            recorded.release(&device);

            // Equal-depth repaint checks every pixel, including the zero-clear
            // band, without needing COPY_SRC support on the depth attachment.
            let mut probe = RenderGraph::new(extent);
            let (probe_color, probe_depth) = import_targets(&mut probe, true);
            probe.add_raster_pass(
                "soft-particle depth probe",
                PassFlags::SIDE_EFFECT,
                |builder| {
                    builder.color_attachment(probe_color);
                    builder.read_depth_attachment(probe_depth);
                    move |context| {
                        context
                            .set_render_pipeline(depth_probe_pipeline)
                            .draw(0..3, 0..1);
                    }
                },
            );
            let probe_recorded = probe
                .execute(&device, &queue)
                .expect("soft-particle depth probe executes");
            assert!(device.poll_wait(), "soft-particle depth probe completes");
            let probe_pixels = read_texture_rgba16f(&queue, color, size, size);
            assert!(
                probe_pixels.iter().all(|pixel| *pixel == background),
                "{kind:?}/distance={distance}: scene depth must remain unchanged in every band"
            );
            probe_recorded.release(&device);
        }
        stage.destroy(&device);
    }
    device.destroy_render_pipeline(scene_pipeline);
    device.destroy_render_pipeline(depth_probe_pipeline);
    device.destroy_pipeline_layout(scene_layout);
    device.destroy_shader_module(scene_shader);
    device.destroy_texture_view(color_view);
    device.destroy_texture_view(depth_view);
    device.destroy_texture(color);
    device.destroy_texture(depth);
}

#[test]
fn native_depth_key_reference_preserves_signed_order_precision_and_padding() {
    let depths = [
        -f32::MAX,
        -4096.0,
        -1.0,
        -0.0,
        0.0,
        1.0,
        1024.0,
        f32::from_bits(1024.0_f32.to_bits() + 1),
        4096.0,
        f32::MAX,
    ];
    for back_to_front in [false, true] {
        let keys = depths.map(|depth| native_depth_key_reference(depth, back_to_front));
        for index in 0..depths.len() - 1 {
            if depths[index] == depths[index + 1] {
                assert_eq!(keys[index], keys[index + 1], "signed zero is one tie");
            } else if back_to_front {
                assert!(keys[index] > keys[index + 1]);
            } else {
                assert!(keys[index] < keys[index + 1]);
            }
        }
        assert!(keys.into_iter().all(|key| key != u32::MAX));
    }
}

// Independent CPU oracle for the native shader's signed-float ordering. The
// hardware regression below compares both the actual keys and visible order.
fn native_depth_key_reference(depth: f32, back_to_front: bool) -> u32 {
    let bits = if depth == 0.0 { 0 } else { depth.to_bits() };
    let ordered = if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    };
    if back_to_front {
        !ordered
    } else {
        ordered
    }
}

#[test]
fn physical_gpu_native_camera_depth_sort_preserves_far_precision_and_fixture_keys() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED native particle depth-sort precision: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for native depth-sort precision: {error}"),
    };
    // The standalone route bounds indirect instances independently of culling.
    // Admit the whole pool so the draw count tests visibility, not a one-item
    // fixture geometry limit.
    let mut sprite_route = route(RendererKind::Sprite);
    sprite_route.geometry = RendererGeometry::Sprite {
        alive_count: 16,
        first_instance: 0,
    };
    let stage =
        ParticleRendererGpu::new(&device, 16, sprite_route).expect("native depth-sort renderer");
    // Adjacent representable depths must not tie, even far beyond the supplied
    // sort interval. Equal depths alone retain the stable particle-ID tie break.
    let depths = [
        2048.0_f32,
        1024.0,
        f32::from_bits(1024.0_f32.to_bits() + 1),
        2048.0,
        4096.0,
        2.0,
        f32::from_bits(2.0_f32.to_bits() + 1),
        8192.0,
    ];
    let ids = [90, 80, 1, 7, 4, 70, 2, 0];
    // Fixtures deliberately clamp into two groups, ordered by pool identity.
    // Native cameras must ignore these synthetic depths entirely.
    let synthetic = [80.0, 70.0, 75.0, 80.0, 100.0, -2.0, -1.0, 0.0];
    let mut records: Vec<_> = (0..depths.len())
        .map(|index| {
            ParticleRenderInput::new(
                [0.0, 0.0, -depths[index]],
                0.25,
                synthetic[index],
                ids[index],
            )
        })
        .collect();
    records[7].flags = 1; // Excluded lifetime plus unused capacity exercise padding.
    let perspective = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let orthographic = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0 / 8192.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ];
    for (name, projection) in [
        ("perspective", Some(perspective)),
        ("orthographic", Some(orthographic)),
        ("explicit fixture", None),
    ] {
        for back_to_front in [false, true] {
            let view = if let Some(projection) = projection {
                let camera = ParticleCamera::new(
                    projection,
                    [0.0; 3],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0, 0, 16, 16],
                )
                .expect("depth-sort camera");
                ParticleCullView::from_camera(camera, 1.0, 65.0, back_to_front)
                    .expect("depth-sort view")
            } else {
                ParticleCullView {
                    near_depth: 1.0,
                    far_depth: 65.0,
                    back_to_front,
                    ..ParticleCullView::unrestricted()
                }
            };
            stage
                .set_inputs(&queue, &records, view)
                .expect("sort inputs");
            let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(16, 16));
            let input = graph.import_buffer(
                "depth-sort-input",
                BufferDesc::new(
                    16 * PARTICLE_RENDER_INPUT_BYTES,
                    rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
                ),
                ImportedBuffer {
                    buffer: stage.input_buffer(),
                    entry_state: rhi::BufferState::storage_read(
                        rhi::PipelineStages::COMPUTE_SHADER,
                    ),
                },
            );
            stage
                .append_compute_to_graph_with_input(&mut graph, input)
                .expect("depth-sort compute");
            let recorded = graph.execute(&device, &queue).expect("depth-sort graph");
            assert!(device.poll_wait(), "depth-sort GPU completes");
            let words = |buffer, size| {
                read_buffer(&queue, buffer, size)
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let expected = if projection.is_some() {
                if back_to_front {
                    [4, 3, 0, 2, 1, 6, 5]
                } else {
                    [5, 6, 1, 2, 3, 0, 4]
                }
            } else if back_to_front {
                [2, 4, 3, 1, 0, 6, 5]
            } else {
                [6, 5, 2, 4, 3, 1, 0]
            };
            assert_eq!(words(stage.control(), 16)[0], 7, "{name}");
            assert_eq!(
                words(stage.visible_indices(), 28),
                expected,
                "{name}/back_to_front={back_to_front}"
            );
            let sorted = words(stage.sorted_output(), 16 * 8);
            for (item, source) in sorted.chunks_exact(2).zip(expected) {
                let index = source as usize;
                let key = if projection.is_some() {
                    native_depth_key_reference(depths[index], back_to_front)
                } else {
                    u32::from(prism_render_architecture::particle::sort_cull::sort_key(
                        synthetic[index],
                        1.0,
                        65.0,
                        back_to_front,
                    ))
                };
                assert_eq!(item, [source, key], "{name}: source and key ABI");
            }
            assert!(
                sorted[14..]
                    .chunks_exact(2)
                    .all(|item| item == [u32::MAX; 2]),
                "{name}: every padding sentinel remains last and unchanged"
            );
            assert_eq!(
                words(stage.sprite_args(), 16),
                [6, 7, 0, 0],
                "{name}: six vertices per visible sprite, no fixture instance cap"
            );
            recorded.release(&device);
        }
    }
    stage.destroy(&device);
}

#[test]
fn physical_gpu_native_camera_projects_sorts_and_softens_sprite_and_3d_mesh() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED native particle camera matrix: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for native particle camera matrix: {error}"),
    };
    let (width, height) = (112, 88);
    let viewport = [16, 8, 80, 64];
    let extent = rhi::Extent3d::new_2d(width, height);
    let background = [0.125_f32, 0.25, 2.0, 0.375];
    let tint = [8.0_f32, 2.0, 0.5, 0.5];
    let color = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::COPY_SRC,
    ));
    let depth = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Depth32Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::TEXTURE_BINDING,
    ));
    let color_view = device.create_texture_view(color, &Default::default());
    let depth_view = device.create_texture_view(depth, &Default::default());
    let import_targets = |graph: &mut RenderGraph, probe: bool| {
        let color_handle = graph.import_texture(
            "native-camera-hdr",
            TextureDesc::color(rhi::TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(width, height))
                .with_usage(rhi::TextureUsages::COPY_SRC),
            ImportedTexture {
                texture: color,
                default_view: color_view,
                entry_state: if probe {
                    rhi::TextureState::copy_src()
                } else {
                    rhi::TextureState::initial()
                },
                exit_state: rhi::TextureState::copy_src(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let depth_handle = graph.import_texture(
            "native-camera-scene-depth",
            TextureDesc::depth(rhi::TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(width, height))
                .with_usage(rhi::TextureUsages::TEXTURE_BINDING),
            ImportedTexture {
                texture: depth,
                default_view: depth_view,
                entry_state: if probe {
                    rhi::TextureState::depth_read()
                } else {
                    rhi::TextureState::initial()
                },
                exit_state: rhi::TextureState::depth_read(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        (color_handle, depth_handle)
    };

    for perspective in [true, false] {
        let projection = if perspective {
            "perspective"
        } else {
            "orthographic"
        };
        let clip_from_world = if perspective {
            // Infinite reversed-Z, near=1: clip.w=-world.z, ndc.z=1/-world.z.
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        } else {
            // Orthographic XY span [-4,4], reversed-Z distance interval [0,16].
            [
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                [0.0, 0.0, 0.0625, 0.0],
                [0.0, 0.0, 1.0, 1.0],
            ]
        };
        let camera = ParticleCamera::new(
            clip_from_world,
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            viewport,
        )
        .expect("native camera fixture");
        // Particle surface distances are 4,6,8,10,12. Scene distances produce
        // contact, one-unit separation, full separation, occlusion and clear.
        let scene_depths = [4.0_f32, 7.0, 12.0, 9.0].map(|distance| {
            if perspective {
                1.0 / distance
            } else {
                1.0 - distance / 16.0
            }
        });
        let scene_source = format!(
            "const DEPTHS = array<f32, 5>({:?}, {:?}, {:?}, {:?}, 0.0);\n{}",
            scene_depths[0],
            scene_depths[1],
            scene_depths[2],
            scene_depths[3],
            r#"
            struct SceneOutput {
                @location(0) color: vec4<f32>,
                @builtin(frag_depth) depth: f32,
            }
            @vertex fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
                let points = array<vec2<f32>, 3>(
                    vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
                return vec4<f32>(points[vertex], 0.5, 1.0);
            }
            fn scene_at(position: vec4<f32>) -> SceneOutput {
                var depth = 0.0;
                // Match viewport [16,8,80,64], five 16-pixel vertical bands.
                if position.x >= 16.0 && position.x < 96.0
                    && position.y >= 8.0 && position.y < 72.0 {
                    depth = DEPTHS[min(u32(position.x - 16.0) / 16u, 4u)];
                }
                return SceneOutput(vec4<f32>(0.125, 0.25, 2.0, 0.375), depth);
            }
            @fragment fn fs_scene(@builtin(position) position: vec4<f32>) -> SceneOutput {
                let scene = scene_at(position);
                // Leave actual clear=0, not a fictitious far scene surface.
                if scene.depth == 0.0 { discard; }
                return scene;
            }
            @fragment fn fs_probe(@builtin(position) position: vec4<f32>) -> SceneOutput {
                return scene_at(position);
            }
            "#,
        );
        let scene_shader = device.create_shader_module(&rhi::ShaderModuleDescriptor {
            label: Some("native-camera-scene-shader".into()),
            source: rhi::ShaderSource::Wgsl(scene_source.into()),
        });
        let scene_layout = device.create_pipeline_layout(&Default::default());
        let mut scene_descriptor = rhi::RenderPipelineDescriptor {
            label: Some("native-camera-scene-fixture".into()),
            layout: Some(scene_layout),
            vertex: rhi::VertexState {
                module: scene_shader,
                entry_point: "vs".into(),
                buffers: vec![],
            },
            primitive: rhi::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(rhi::DepthStencilState::reverse_z(
                rhi::TextureFormat::Depth32Float,
            )),
            multisample: Default::default(),
            fragment: Some(rhi::FragmentState {
                module: scene_shader,
                entry_point: "fs_scene".into(),
                targets: vec![Some(rhi::ColorTargetState::opaque(
                    rhi::TextureFormat::Rgba16Float,
                ))],
            }),
        };
        let scene_pipeline = device.create_render_pipeline(&scene_descriptor);
        scene_descriptor.label = Some("native-camera-depth-preservation-probe".into());
        scene_descriptor.depth_stencil = Some(rhi::DepthStencilState::read_only(
            rhi::TextureFormat::Depth32Float,
            rhi::CompareFunction::Equal,
        ));
        scene_descriptor.fragment.as_mut().unwrap().entry_point = "fs_probe".into();
        let depth_probe_pipeline = device.create_render_pipeline(&scene_descriptor);

        for kind in [RendererKind::Sprite, RendererKind::Mesh] {
            let geometry = match kind {
                RendererKind::Sprite => RendererGeometry::Sprite {
                    alive_count: 5,
                    first_instance: 0,
                },
                RendererKind::Mesh => RendererGeometry::Mesh {
                    alive_count: 5,
                    index_count: 6,
                    first_instance: 0,
                },
                _ => unreachable!(),
            };
            let route = ParticleRendererRoute::new(kind, SortStrategy::ViewDepthBitonic, geometry)
                .expect("native camera route");
            let mut stage =
                ParticleRendererGpu::new(&device, 8, route).expect("native camera renderer");
            if kind == RendererKind::Mesh {
                // At radius=0.5, local Z=1 moves this quad one world unit
                // towards the eye. Dropping Z changes both depth and projected
                // footprint; it makes the partial band contact/occluded.
                stage
                    .set_mesh_geometry(
                        &queue,
                        &[
                            ParticleMeshVertex::new([-0.5, -0.5, 1.0], [0.0, 0.0]),
                            ParticleMeshVertex::new([0.5, -0.5, 1.0], [1.0, 0.0]),
                            ParticleMeshVertex::new([0.5, 0.5, 1.0], [1.0, 1.0]),
                            ParticleMeshVertex::new([-0.5, 0.5, 1.0], [0.0, 1.0]),
                        ],
                        &[0, 1, 2, 0, 2, 3],
                    )
                    .expect("mesh fixture with nonzero local Z");
            }
            let records: Vec<_> = (0..5)
                .map(|band| {
                    let surface_distance = 4.0 + band as f32 * 2.0;
                    let ndc_x = -0.8 + band as f32 * 0.4;
                    let x = ndc_x * if perspective { surface_distance } else { 4.0 };
                    let center_distance =
                        surface_distance + if kind == RendererKind::Mesh { 1.0 } else { 0.0 };
                    // Synthetic depths order the exact opposite way to world Z.
                    // Pool identities also differ from compact source offsets.
                    ParticleRenderInput::new(
                        [x, 0.0, -center_distance],
                        0.5,
                        30.0 - band as f32 * 5.0,
                        97 - band,
                    )
                })
                .collect();
            // Also toggle the same stage from enabled to disabled fade and
            // back-to-front to front-to-back ordering (both oppose input.depth).
            for (distance, back_to_front) in [(2.0, true), (0.0, false)] {
                stage
                    .set_material(ParticleSurfaceMaterial {
                        scale: [1.0; 2],
                        softness: 0.0,
                        depth_fade_distance: distance,
                        tint,
                        ..ParticleSurfaceMaterial::for_route(route)
                    })
                    .expect("native camera material");
                // Deliberately unrelated to either projection's depth range:
                // using the old linear fade formula would give the wrong alpha.
                stage
                    .set_inputs(
                        &queue,
                        &records,
                        ParticleCullView::from_camera(camera, 1.0, 65.0, back_to_front)
                            .expect("native camera cull view"),
                    )
                    .expect("native camera inputs");
                let mut graph = RenderGraph::new(extent);
                let (color_handle, depth_handle) = import_targets(&mut graph, false);
                let (mut scene_color, mut scene_depth) = (color_handle, depth_handle);
                graph.add_raster_pass("native camera scene", PassFlags::SIDE_EFFECT, |builder| {
                    scene_color = builder.clear_color_attachment(
                        color_handle,
                        rhi::Color::new(0.125, 0.25, 2.0, 0.375),
                    );
                    scene_depth = builder.depth_attachment(depth_handle);
                    move |context| {
                        context.set_render_pipeline(scene_pipeline).draw(0..3, 0..1);
                    }
                });
                let input = graph.import_buffer(
                    "native-camera-input",
                    BufferDesc::new(
                        8 * PARTICLE_RENDER_INPUT_BYTES,
                        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
                    ),
                    ImportedBuffer {
                        buffer: stage.input_buffer(),
                        entry_state: rhi::BufferState::storage_read(
                            rhi::PipelineStages::COMPUTE_SHADER,
                        ),
                    },
                );
                let outputs = stage
                    .append_compute_to_graph_with_input(&mut graph, input)
                    .expect("native camera compute");
                let (after_color, after_depth) = stage
                    .append_raster_to_graph(&mut graph, &outputs, scene_color, scene_depth)
                    .expect("native camera HDR raster");
                assert_eq!(after_color.version(), scene_color.version() + 1);
                assert_eq!(
                    after_depth, scene_depth,
                    "native camera cannot write scene depth"
                );
                let plan = graph.compile().expect("native camera graph compiles");
                let raster = plan.attachments.iter().flatten().last().unwrap();
                assert_eq!(raster.colors[0].load, rhi::LoadOp::Load);
                assert!(!raster.depth.unwrap().writes);
                assert_eq!(raster.depth.unwrap().depth_load, rhi::DepthLoadOp::Load);
                let recorded = graph
                    .execute(&device, &queue)
                    .expect("native camera graph executes");
                assert!(device.poll_wait(), "native camera GPU work completes");
                let visible: Vec<_> = read_buffer(&queue, stage.visible_indices(), 20)
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                    .collect();
                assert_eq!(
                    visible,
                    if back_to_front {
                        [4, 3, 2, 1, 0]
                    } else {
                        [0, 1, 2, 3, 4]
                    },
                    "{projection}/{kind:?}: real world-Z sort overrides synthetic depth"
                );
                let args = if kind == RendererKind::Sprite {
                    read_buffer(&queue, stage.sprite_args(), 16)
                } else {
                    read_buffer(&queue, stage.indexed_args(), 20)
                };
                assert_eq!(u32::from_le_bytes(args[0..4].try_into().unwrap()), 6);
                assert_eq!(u32::from_le_bytes(args[4..8].try_into().unwrap()), 5);
                let pixels = read_texture_rgba16f(&queue, color, width, height);
                assert_eq!(pixels.len(), (width * height) as usize);
                assert!(pixels.iter().flatten().all(|value| value.is_finite()));
                for (band, (name, fade)) in [
                    ("contact", 0.0),
                    ("partial", 0.5),
                    ("separated", 1.0),
                    ("behind", 0.0),
                    ("clear", 1.0),
                ]
                .into_iter()
                .enumerate()
                {
                    let alpha = tint[3] * if distance == 0.0 { 1.0 } else { fade };
                    // Straight-alpha HDR RGB, destination alpha is REPLACE.
                    let expected = if name == "behind" {
                        background
                    } else {
                        [
                            tint[0] * alpha + background[0] * (1.0 - alpha),
                            tint[1] * alpha + background[1] * (1.0 - alpha),
                            tint[2] * alpha + background[2] * (1.0 - alpha),
                            alpha,
                        ]
                    };
                    for y in [39, 40] {
                        for x in [23 + band as u32 * 16, 24 + band as u32 * 16] {
                            let pixel = pixels[(y * width + x) as usize];
                            for channel in 0..4 {
                                assert!(
                                    (pixel[channel] - expected[channel]).abs() <= 0.004,
                                    "{projection}/{kind:?}/{name}/distance={distance} at ({x},{y}), channel {channel}: got {pixel:?}, expected {expected:?}"
                                );
                            }
                        }
                    }
                }
                for y in 0..height {
                    for x in 0..width {
                        if x < viewport[0]
                            || x >= viewport[0] + viewport[2]
                            || y < viewport[1]
                            || y >= viewport[1] + viewport[3]
                        {
                            assert_eq!(
                                pixels[(y * width + x) as usize],
                                background,
                                "{projection}/{kind:?}: nonzero viewport must preserve ({x},{y})"
                            );
                        }
                    }
                }
                recorded.release(&device);

                // Full-attachment Equal-depth repaint verifies untouched scene
                // depth at every pixel, including the actual zero-clear band.
                let mut probe = RenderGraph::new(extent);
                let (probe_color, probe_depth) = import_targets(&mut probe, true);
                probe.add_raster_pass(
                    "native camera depth probe",
                    PassFlags::SIDE_EFFECT,
                    |builder| {
                        builder.clear_color_attachment(probe_color, rhi::Color::BLACK);
                        builder.read_depth_attachment(probe_depth);
                        move |context| {
                            context
                                .set_render_pipeline(depth_probe_pipeline)
                                .draw(0..3, 0..1);
                        }
                    },
                );
                let probe_recorded = probe
                    .execute(&device, &queue)
                    .expect("native camera depth probe executes");
                assert!(device.poll_wait(), "native camera depth probe completes");
                let probe_pixels = read_texture_rgba16f(&queue, color, width, height);
                assert_eq!(probe_pixels.len(), (width * height) as usize);
                assert!(
                    probe_pixels.iter().all(|pixel| *pixel == background),
                    "{projection}/{kind:?}/distance={distance}: scene depth must remain unchanged"
                );
                probe_recorded.release(&device);
            }
            stage.destroy(&device);
        }
        device.destroy_render_pipeline(scene_pipeline);
        device.destroy_render_pipeline(depth_probe_pipeline);
        device.destroy_pipeline_layout(scene_layout);
        device.destroy_shader_module(scene_shader);
    }
    device.destroy_texture_view(color_view);
    device.destroy_texture_view(depth_view);
    device.destroy_texture(color);
    device.destroy_texture(depth);
}

#[test]
fn physical_gpu_emitter_strips_preserve_particle_order_across_scatter_permutations() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED stable emitter strip test: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for stable emitter strip test: {error}"),
    };
    let owner = ParticleRendererGpu::new(&device, 16, route(RendererKind::Sprite))
        .expect("strip source owner");
    let table = device.create_buffer(&rhi::BufferDescriptor::new(
        32,
        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
    ));
    let source = ParticleEmitterGpuSource {
        input: owner.input_buffer(),
        input_count: owner.input_count_buffer(),
        route_table: table,
        route_capacity: 1,
        route_index: 0,
        emitter_id: 17,
    };
    let mut points = [
        ParticleRenderInput::new([-0.7, -0.4, 0.0], 0.06, 0.8, 30),
        ParticleRenderInput::new([-0.2, 0.4, 0.0], 0.06, 0.1, 10),
        ParticleRenderInput::new([0.2, -0.4, 0.0], 0.06, 0.6, 40),
        ParticleRenderInput::new([0.7, 0.4, 0.0], 0.06, 0.3, 20),
    ];
    for point in &mut points {
        point.emitter_id = 17;
    }
    let tail = ParticleRenderInput {
        emitter_id: 17,
        ..ParticleRenderInput::new([0.0, 0.8, 0.0], 0.1, 0.0, 0)
    };
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        // Stable topology must also work when the material requests no depth sort.
        for sort in [SortStrategy::None, SortStrategy::ViewDepthBitonic] {
            let geometry = match kind {
                RendererKind::Ribbon => RendererGeometry::Ribbon {
                    chain_count: 0,
                    segments_per_chain: 1,
                    first_instance: 3,
                },
                RendererKind::Beam => RendererGeometry::Beam {
                    chain_count: 0,
                    segments_per_chain: 1,
                    first_instance: 3,
                },
                _ => unreachable!(),
            };
            let stage = ParticleRendererGpu::new_emitter_with_budget(
                &device,
                16,
                4,
                ParticleRendererRoute::new(kind, sort, geometry).expect("strip route"),
                source,
            )
            .expect("independent strip consumer");
            assert_eq!(
                stage.route().geometry,
                geometry,
                "retain logical draw metadata"
            );
            let mut baseline = None;
            for (iteration, permutation) in [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]]
                .into_iter()
                .enumerate()
            {
                // Each frame represents a new generation reusing the same pool
                // slots in a different order. Only actual births define topology;
                // the first frame also crosses the low-word rollover boundary.
                let pool_slots = [[30, 10, 40, 20], [20, 40, 10, 30], [40, 30, 20, 10]];
                for (index, point) in points.iter_mut().enumerate() {
                    point.particle_index = pool_slots[iteration][index];
                    *point = point.with_ribbon_topology(
                        9,
                        u32::MAX as u64 - 1 + index as u64 + iteration as u64 * 16,
                    );
                }
                let mut records = vec![tail; 16];
                for (local, index) in permutation.into_iter().enumerate() {
                    records[10 + local] = points[index];
                }
                owner
                    .set_inputs(&queue, &records, ParticleCullView::unrestricted())
                    .expect("permuted packed input");
                let table_bytes: Vec<u8> = [1u32, 0, 0, 0, 10, 4, 17, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                queue.write_buffer(table, 0, &table_bytes);
                stage
                    .set_view(
                        &queue,
                        ParticleCullView {
                            back_to_front: iteration % 2 != 0,
                            ..ParticleCullView::unrestricted()
                        },
                    )
                    .expect("strip constants");
                let recorded = stage.execute(&device, &queue).expect("strip graph");
                assert!(device.poll_wait());
                let visible = read_buffer(&queue, stage.visible_indices(), 16);
                let identities: Vec<_> = visible
                    .chunks_exact(4)
                    .map(|word| {
                        let offset = u32::from_le_bytes(word.try_into().unwrap()) as usize;
                        assert!((10..14).contains(&offset), "strip stays in emitter range");
                        records[offset].particle_index
                    })
                    .collect();
                assert_eq!(identities, pool_slots[iteration]);
                let args = read_buffer(&queue, stage.indexed_args(), 20);
                assert_eq!(u32::from_le_bytes(args[4..8].try_into().unwrap()), 4);
                // The logical base remains 3, but the local visibility buffer is
                // zero-based. Nonzero indirect bases need an optional GPU feature.
                assert_eq!(u32::from_le_bytes(args[16..20].try_into().unwrap()), 0);
                let pixels = read_texture_rgba8(
                    &queue,
                    stage.raster_target(),
                    RENDERER_MATRIX_TARGET_SIZE,
                    RENDERER_MATRIX_TARGET_SIZE,
                );
                assert!(pixels.chunks_exact(4).any(|pixel| pixel[0] > 8));
                // Probe both sides of every segment, not merely one lit pixel.
                // With interleaved strip corners the sprite index pattern leaves
                // the positive-side midpoint unfilled (and overlaps the other half).
                for segment in points.windows(2) {
                    let a = segment[0].center_radius;
                    let b = segment[1].center_radius;
                    let dx = b[0] - a[0];
                    let dy = b[1] - a[1];
                    let length = dx.hypot(dy);
                    for side in [-1.0_f32, 1.0] {
                        let x = (a[0] + b[0]) * 0.5 - dy / length * side * 0.028;
                        let y = (a[1] + b[1]) * 0.5 + dx / length * side * 0.028;
                        let size = RENDERER_MATRIX_TARGET_SIZE;
                        let px = ((x + 1.0) * 0.5 * size as f32) as u32;
                        let py = ((1.0 - y) * 0.5 * size as f32) as u32;
                        let offset = ((py * size + px) * 4) as usize;
                        assert!(
                            pixels[offset] > 8,
                            "{kind:?}/{sort:?}: missing strip half at ({x}, {y})"
                        );
                    }
                }
                if let Some(expected) = &baseline {
                    assert_eq!(
                        &pixels, expected,
                        "{kind:?}/{sort:?}: scatter changed topology"
                    );
                } else {
                    baseline = Some(pixels);
                }
                recorded.release(&device);
            }
            // A subsequent zero-count frame must not render the previous chain.
            queue.write_buffer(table, 20, &0u32.to_le_bytes());
            let recorded = stage.execute(&device, &queue).expect("empty strip graph");
            assert!(device.poll_wait());
            let args = read_buffer(&queue, stage.indexed_args(), 20);
            assert_eq!(u32::from_le_bytes(args[4..8].try_into().unwrap()), 0);
            let pixels = read_texture_rgba8(
                &queue,
                stage.raster_target(),
                RENDERER_MATRIX_TARGET_SIZE,
                RENDERER_MATRIX_TARGET_SIZE,
            );
            assert!(pixels.chunks_exact(4).all(|pixel| pixel[..3] == [0, 0, 0]));
            recorded.release(&device);
            stage.destroy(&device);
        }
    }
    device.destroy_buffer(table);
    owner.destroy(&device);
}

#[test]
fn physical_gpu_simulation_births_feed_emitter_ribbons_across_slot_reuse() {
    exercise_gpu_simulation_births_feed_emitter_strips_across_slot_reuse(RendererKind::Ribbon);
}

#[test]
fn physical_gpu_simulation_births_feed_emitter_beams_across_slot_reuse() {
    exercise_gpu_simulation_births_feed_emitter_strips_across_slot_reuse(RendererKind::Beam);
}

fn exercise_gpu_simulation_births_feed_emitter_strips_across_slot_reuse(kind: RendererKind) {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            return
        }
        Err(error) => panic!("physical GPU required for simulation {kind:?} test: {error}"),
    };
    let simulation = GpuSimulationStage::new(&device, 4, 16).expect("simulation resources");
    let mut free = GpuParticle::dead_for_emitter(91, 7, 11);
    free.radius = 0.06;
    simulation.initialize_particles(
        &queue,
        &[
            free,
            GpuParticle::live([-0.6, 0.45, 0.5], [0.0; 3], 0.0, 0.06, 3, 7)
                .with_ribbon_topology(29, 10),
            GpuParticle::live([0.6, 0.45, 0.5], [0.0; 3], 0.0, 0.06, 77, 7)
                .with_ribbon_topology(29, 11),
            GpuParticle::live([-0.6, -0.45, 0.5], [0.0; 3], 0.25, 0.06, 8, 7)
                .with_ribbon_topology(11, u64::from(u32::MAX) - 1),
        ],
    );
    let owner = ParticleRendererGpu::new(&device, 4, route(RendererKind::Sprite))
        .expect("shared bridge destination");
    let geometry = match kind {
        RendererKind::Ribbon => RendererGeometry::Ribbon {
            chain_count: 0,
            segments_per_chain: 1,
            first_instance: 3,
        },
        RendererKind::Beam => RendererGeometry::Beam {
            chain_count: 0,
            segments_per_chain: 1,
            first_instance: 3,
        },
        _ => unreachable!("strip integration requires Ribbon or Beam"),
    };
    let strip_route = ParticleRendererRoute::new(kind, SortStrategy::None, geometry)
        .expect("simulation strip route");
    let mut bridge = ParticleSimulationRendererBridge::new(
        &device,
        &simulation,
        &owner,
        &[ParticleEmitterRenderRoute {
            emitter_id: 7,
            active_start: 0,
            particle_count: 0,
            renderer: strip_route,
        }],
    )
    .expect("simulation bridge");
    bridge
        .upload_routes(&queue)
        .expect("registry only, no CPU live ranges");
    let mut renderer = ParticleRendererGpu::new_emitter_with_budget(
        &device,
        4,
        4,
        strip_route,
        ParticleEmitterGpuSource {
            input: owner.input_buffer(),
            input_count: owner.input_count_buffer(),
            route_table: bridge.emitter_route_table_buffer(),
            route_capacity: bridge.emitter_route_capacity(),
            route_index: 0,
            emitter_id: 7,
        },
    )
    .expect("emitter-local strip consumer");
    let mut material = ParticleSurfaceMaterial::for_route(strip_route);
    material.tint = [1.0, 0.0, 0.0, 1.0];
    material.softness = 0.0;
    material.ribbon_width = 0.06;
    material.strip = ParticleStripSettings {
        uv_units_per_world_unit: 2.0,
        max_segment_length: Some(2.0),
        max_birth_gap: Some(2),
    };
    renderer.set_material(material).expect("strip material");
    renderer
        .set_view(&queue, ParticleCullView::unrestricted())
        .expect("strip view");
    let size = RENDERER_MATRIX_TARGET_SIZE;
    let extent = rhi::Extent3d::new_2d(size, size);
    let color = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::COPY_SRC,
    ));
    let depth = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Depth32Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::TEXTURE_BINDING,
    ));
    let color_view = device.create_texture_view(color, &rhi::TextureViewDescriptor::default());
    let depth_view = device.create_texture_view(depth, &rhi::TextureViewDescriptor::default());
    let mut baseline: Option<Vec<[f32; 4]>> = None;
    // Only simulation inputs change: no CPU pool/range/scatter rewrite occurs
    // between frames. The low slot and then high slot die and are born again.
    for (frame, dt, spawn_count, expected_slots) in [
        (0, 0.0, 1, vec![3, 0, 1, 2]),
        (1, 0.125, 0, vec![3, 1, 2]),
        (2, 0.0, 1, vec![3, 0, 1, 2]),
        (3, 0.125, 0, vec![0, 1, 2]),
        (4, 0.0, 1, vec![0, 3, 1, 2]),
    ] {
        simulation.upload_inputs(
            &queue,
            &[],
            &[],
            GpuSimulationParams {
                dt,
                spawn_count,
                spawn_position: [if frame == 4 { -0.6 } else { 0.6 }, -0.45, 0.5],
                spawn_lifetime: if frame == 0 { 0.125 } else { 2.0 },
                ..GpuSimulationParams::default()
            },
        );
        let mut graph = RenderGraph::new(extent);
        let color_handle = graph.import_texture(
            "strip-hdr",
            TextureDesc::color(rhi::TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(size, size))
                .with_usage(rhi::TextureUsages::COPY_SRC),
            ImportedTexture {
                texture: color,
                default_view: color_view,
                entry_state: rhi::TextureState::initial(),
                exit_state: rhi::TextureState::copy_src(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let depth_handle = graph.import_texture(
            "strip-depth",
            TextureDesc::depth(rhi::TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(size, size)),
            ImportedTexture {
                texture: depth,
                default_view: depth_view,
                entry_state: rhi::TextureState::initial(),
                exit_state: rhi::TextureState::depth_read(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let (mut initialized_color, mut initialized_depth) = (color_handle, depth_handle);
        graph.add_raster_pass("clear strip scene", PassFlags::SIDE_EFFECT, |builder| {
            initialized_color = builder.color_attachment(color_handle);
            initialized_depth = builder.depth_attachment(depth_handle);
            |_| {}
        });
        let simulation_outputs = simulation
            .append_to_graph(&mut graph)
            .expect("simulation graph");
        let bridge_outputs = bridge
            .append_to_graph(&mut graph, &simulation_outputs)
            .expect("bridge graph");
        let outputs = renderer
            .append_compute_to_graph_with_emitter_routes(
                &mut graph,
                bridge_outputs.renderer_input,
                bridge_outputs.renderer_input_count,
                bridge_outputs.emitter_route_table,
            )
            .expect("per-emitter compute");
        renderer
            .append_raster_to_graph(&mut graph, &outputs, initialized_color, initialized_depth)
            .expect("HDR strip raster");
        let recorded = graph
            .execute(&device, &queue)
            .expect("simulation to strip GPU graph");
        assert!(device.poll_wait());
        let count = expected_slots.len();
        let words = |bytes: &[u8]| {
            bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            words(&read_buffer(&queue, owner.input_count_buffer(), 4)),
            [count as u32],
            "{kind:?} frame {frame}: live count comes from simulation, not CPU route metadata"
        );
        assert_eq!(
            words(&read_buffer(
                &queue,
                bridge.emitter_route_table_buffer(),
                32
            )),
            [1, 0, 0, 0, 0, count as u32, 7, 0],
            "{kind:?} frame {frame}: GPU prefix publishes the emitter range"
        );
        assert_eq!(
            words(&read_buffer(&queue, renderer.control(), 16)),
            [count as u32, 0, count as u32, 7],
            "{kind:?} frame {frame}: emitter cull consumes that exact GPU range"
        );
        let input = read_buffer(
            &queue,
            owner.input_buffer(),
            4 * PARTICLE_RENDER_INPUT_BYTES,
        );
        let pool = read_buffer(&queue, simulation.particles(), 4 * GPU_PARTICLE_STRIDE);
        let pool_stride = GPU_PARTICLE_STRIDE as usize;
        let input_stride = PARTICLE_RENDER_INPUT_BYTES as usize;
        for (slot, (particle_id, ribbon_id)) in [(91, 11), (3, 29), (77, 29), (8, 11)]
            .into_iter()
            .enumerate()
        {
            let particle = &pool[slot * pool_stride..(slot + 1) * pool_stride];
            assert_eq!(
                words(&particle[36..52]),
                [u32::from(expected_slots.contains(&slot)), particle_id, 7, ribbon_id],
                "{kind:?} frame {frame}: death/spawn must preserve emitter and authored RibbonId in slot {slot}"
            );
            assert_eq!(words(&particle[60..64]), [1]);
        }
        let visible = read_buffer(&queue, renderer.visible_indices(), count as u64 * 4);
        let mut actual_slots = Vec::new();
        for word in visible.chunks_exact(4) {
            let source = u32::from_le_bytes(word.try_into().unwrap()) as usize;
            assert!(
                source < count,
                "visible offset must address packed live range"
            );
            let record = &input[source * input_stride..(source + 1) * input_stride];
            let slot = u32::from_le_bytes(record[20..24].try_into().unwrap()) as usize;
            assert!(slot < 4);
            assert_eq!(words(&record[28..32]), [7]);
            assert_eq!(
                &record[32..48],
                &pool[slot * pool_stride + 48..slot * pool_stride + 64],
                "bridge must preserve actual simulation RibbonId/birth/flags"
            );
            assert_eq!(u32::from_le_bytes(record[44..48].try_into().unwrap()), 1);
            actual_slots.push(slot);
        }
        assert_eq!(
            actual_slots, expected_slots,
            "{kind:?} frame {frame}: sort by birth, not recycled slot"
        );
        let (expected_u, expected_heads): (&[f32], &[u32]) = if count == 4 {
            (&[0.0, 2.4, 0.0, 2.4], &[1, 1, 3, 3])
        } else {
            (&[0.0, 0.0, 2.4], &[1, 2, 2])
        };
        assert_strip_prefix(
            &read_strip_vertices(&queue, &renderer),
            expected_u,
            expected_heads,
            &format!("{kind:?} frame {frame}: simulation/bridge/HDR arc length"),
        );
        let birth = |slot: usize| {
            u64::from_le_bytes(
                pool[slot * pool_stride + 52..slot * pool_stride + 60]
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!(birth(1), 10, "untouched live particle keeps its birth");
        assert_eq!(birth(2), 11, "untouched live particle keeps its birth");
        assert_eq!(
            birth(0),
            if frame < 2 {
                u64::from(u32::MAX)
            } else {
                1u64 << 32
            }
        );
        assert_eq!(
            birth(3),
            if frame < 4 {
                u64::from(u32::MAX) - 1
            } else {
                (1u64 << 32) + 1
            }
        );
        assert_eq!(
            words(&read_buffer(&queue, renderer.indexed_args(), 20)),
            [6, count as u32, 0, 0, 0],
            "{kind:?} frame {frame}: GPU indirect count and local first_instance"
        );
        let draw_buffers: Vec<_> = recorded
            .commands()
            .passes
            .iter()
            .filter_map(|pass| match pass {
                Pass::Render { commands, .. } => {
                    commands.iter().find_map(|command| match command {
                        rhi::RenderCommand::DrawIndexedIndirect { buffer, .. } => Some(*buffer),
                        _ => None,
                    })
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            draw_buffers,
            [renderer.indexed_args()],
            "the surface pass must draw the emitter's generated indexed arguments"
        );
        let pixels = read_texture_rgba16f(&queue, color, size, size);
        assert!(pixels.iter().flatten().all(|channel| channel.is_finite()));
        for center_y in [-0.45_f32, 0.45] {
            for side in [-1.0_f32, 1.0] {
                let x = 0.25;
                let y = center_y + side * 0.025;
                let px = ((x + 1.0) * 0.5 * size as f32) as u32;
                let py = ((1.0 - y) * 0.5 * size as f32) as u32;
                let pixel = pixels[(py * size + px) as usize];
                let paints = center_y > 0.0 || count == 4;
                assert_eq!(
                    pixel[0] > 0.8,
                    paints,
                    "{kind:?} frame {frame}: correct strip half {center_y}/{side}: {pixel:?}"
                );
            }
        }
        for py in (size / 2 - 8)..(size / 2 + 8) {
            for px in (size / 2 - 24)..(size / 2 + 24) {
                assert_eq!(
                    &pixels[(py * size + px) as usize][..3],
                    &[0.0; 3],
                    "{kind:?} frame {frame}: distinct RibbonIds cannot join"
                );
            }
        }
        if count == 4 {
            // At this row the sample is inside the wide end (0.06) and
            // outside the tapered end (0.039). Reusing slot 3 reverses the
            // bottom strip's true birth direction, so only Beam flips sides.
            for x in [-0.4_f32, 0.4] {
                let px = ((x + 1.0) * 0.5 * size as f32) as u32;
                let py = ((1.0 - (-0.40)) * 0.5 * size as f32) as u32;
                let pixel = pixels[(py * size + px) as usize];
                let paints = kind == RendererKind::Ribbon || (x < 0.0) == (frame < 4);
                if paints {
                    assert!(
                        pixel[0] > 0.8,
                        "{kind:?} frame {frame}: wide strip end at {x}: {pixel:?}"
                    );
                } else {
                    assert_eq!(
                        &pixel[..3],
                        &[0.0; 3],
                        "{kind:?} frame {frame}: tapered strip end at {x}: {pixel:?}"
                    );
                }
            }
            if let Some(expected) = &baseline {
                if kind == RendererKind::Beam && frame == 4 {
                    let upper_half = (size * size / 2) as usize;
                    assert_eq!(
                        &pixels[..upper_half],
                        &expected[..upper_half],
                        "birth reversal must not change the other RibbonId's beam"
                    );
                    assert_ne!(
                        &pixels[upper_half..],
                        &expected[upper_half..],
                        "real birth reversal must reverse Beam taper, not retain pool-slot order"
                    );
                } else {
                    assert_eq!(
                        &pixels, expected,
                        "{kind:?}: slot reuse without birth reversal must preserve all pixels"
                    );
                }
            } else {
                baseline = Some(pixels);
            }
        }
        recorded.release(&device);
        if frame == 2 {
            // The recycled bottom sample now has a birth gap of two, while
            // the untouched upper pair still has gap one. Change only the
            // material: do not initialize particles, rerun simulation/gather,
            // or feed any diagnostic readback into the producer buffers.
            for (name, settings, expected_u, heads, lower_paints, upper_paints) in [
                (
                    "birth gap breaks recycled edge",
                    ParticleStripSettings {
                        max_birth_gap: Some(1),
                        ..material.strip
                    },
                    [0.0, 0.0, 0.0, 2.4],
                    [1, 2, 3, 3],
                    false,
                    true,
                ),
                (
                    "distance breaks both strips",
                    ParticleStripSettings {
                        max_segment_length: Some(0.5),
                        ..material.strip
                    },
                    [0.0; 4],
                    [1, 2, 3, 4],
                    false,
                    false,
                ),
                (
                    "disabled limits reconnect from unchanged GPU input",
                    ParticleStripSettings {
                        max_segment_length: None,
                        max_birth_gap: None,
                        ..material.strip
                    },
                    [0.0, 2.4, 0.0, 2.4],
                    [1, 1, 3, 3],
                    true,
                    true,
                ),
            ] {
                renderer
                    .set_material(ParticleSurfaceMaterial {
                        strip: settings,
                        ..material
                    })
                    .expect("publish emitter strip policy through material");
                renderer
                    .set_view(&queue, ParticleCullView::unrestricted())
                    .expect("upload only view/material constants");
                let policy_frame = renderer
                    .execute(&device, &queue)
                    .expect("consume resident bridge input with new policy");
                assert!(device.poll_wait());
                assert_strip_prefix(
                    &read_strip_vertices(&queue, &renderer),
                    &expected_u,
                    &heads,
                    &format!("{kind:?}: {name}"),
                );
                let pixels = read_texture_rgba8(&queue, renderer.raster_target(), size, size);
                assert_eq!(
                    strip_band_paints(&pixels, -0.45),
                    lower_paints,
                    "{kind:?}: {name}: recycled strip raster"
                );
                assert_eq!(
                    strip_band_paints(&pixels, 0.45),
                    upper_paints,
                    "{kind:?}: {name}: untouched strip raster"
                );
                policy_frame.release(&device);
            }
            assert_eq!(
                read_buffer(
                    &queue,
                    owner.input_buffer(),
                    4 * PARTICLE_RENDER_INPUT_BYTES
                ),
                input,
                "{kind:?}: policy changes must not rewrite resident bridge records"
            );
            assert_eq!(
                read_buffer(&queue, simulation.particles(), 4 * GPU_PARTICLE_STRIDE),
                pool,
                "{kind:?}: policy changes must not mutate the simulation pool"
            );
            renderer
                .set_material(material)
                .expect("restore strip policy");
            renderer
                .set_view(&queue, ParticleCullView::unrestricted())
                .expect("restore view/material constants for following simulation frame");
        }
    }
    renderer.destroy(&device);
    bridge.destroy(&device);
    owner.destroy(&device);
    simulation.destroy(&device);
    device.destroy_texture_view(color_view);
    device.destroy_texture_view(depth_view);
    device.destroy_texture(color);
    device.destroy_texture(depth);
}

#[test]
fn physical_gpu_strips_respect_ribbon_birth_boundaries_and_missing_topology() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED RibbonId/birth topology test: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for RibbonId/birth topology test: {error}"),
    };
    let points = [
        ParticleRenderInput::new([-0.6, -0.45, 0.0], 0.06, 0.8, 91)
            .with_ribbon_topology(11, u32::MAX as u64),
        ParticleRenderInput::new([0.6, -0.45, 0.0], 0.06, 0.1, 3)
            .with_ribbon_topology(11, 1u64 << 32),
        ParticleRenderInput::new([-0.6, 0.45, 0.0], 0.06, 0.6, 77)
            .with_ribbon_topology(29, u64::MAX - 1),
        ParticleRenderInput::new([0.6, 0.45, 0.0], 0.06, 0.3, 8).with_ribbon_topology(29, u64::MAX),
    ];
    let mut duplicate_birth = points[1];
    duplicate_birth.birth_sequence = points[0].birth_sequence;
    let mut missing = points[1];
    missing.topology_flags = 0;
    let mut invalid_lifetime = points[1];
    invalid_lifetime.flags = 1;
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        for sort in [SortStrategy::None, SortStrategy::ViewDepthBitonic] {
            let geometry = match kind {
                RendererKind::Ribbon => RendererGeometry::Ribbon {
                    chain_count: 4,
                    segments_per_chain: 1,
                    first_instance: 0,
                },
                RendererKind::Beam => RendererGeometry::Beam {
                    chain_count: 4,
                    segments_per_chain: 1,
                    first_instance: 0,
                },
                _ => unreachable!(),
            };
            // Standalone strips must enforce topology too, including Sort::None.
            let stage = ParticleRendererGpu::new(
                &device,
                8,
                ParticleRendererRoute::new(kind, sort, geometry).expect("topology route"),
            )
            .expect("standalone topology stage");
            let mut baseline = None;
            for (name, records, expected_visible, paints) in [
                ("two ribbons", points.to_vec(), 4, true),
                (
                    "scatter permutation",
                    vec![points[3], points[0], points[2], points[1]],
                    4,
                    true,
                ),
                ("ribbon boundary", vec![points[0], points[2]], 2, false),
                (
                    "duplicate birth",
                    vec![points[0], duplicate_birth],
                    2,
                    false,
                ),
                ("missing metadata", vec![points[0], missing], 1, false),
                ("missing all metadata", vec![missing], 0, false),
                (
                    "invalid lifetime",
                    vec![points[0], invalid_lifetime],
                    1,
                    false,
                ),
            ] {
                stage
                    .set_inputs(&queue, &records, ParticleCullView::unrestricted())
                    .expect("topology inputs");
                let recorded = stage.execute(&device, &queue).expect("topology graph");
                assert!(device.poll_wait());
                let args = read_buffer(&queue, stage.indexed_args(), 20);
                assert_eq!(
                    u32::from_le_bytes(args[4..8].try_into().unwrap()),
                    expected_visible
                );
                let pixels = read_texture_rgba8(
                    &queue,
                    stage.raster_target(),
                    RENDERER_MATRIX_TARGET_SIZE,
                    RENDERER_MATRIX_TARGET_SIZE,
                );
                if paints {
                    let visible = read_buffer(&queue, stage.visible_indices(), 16);
                    let identities: Vec<_> = visible
                        .chunks_exact(4)
                        .map(|word| {
                            records[u32::from_le_bytes(word.try_into().unwrap()) as usize]
                                .particle_index
                        })
                        .collect();
                    assert_eq!(identities, [91, 3, 77, 8], "{name}: true birth order");
                    let size = RENDERER_MATRIX_TARGET_SIZE;
                    for center_y in [-0.45_f32, 0.45] {
                        for side in [-1.0_f32, 1.0] {
                            let x = 0.25;
                            let y = center_y + side * 0.025;
                            let px = ((x + 1.0) * 0.5 * size as f32) as u32;
                            let py = ((1.0 - y) * 0.5 * size as f32) as u32;
                            assert!(
                                pixels[((py * size + px) * 4) as usize] > 8,
                                "{kind:?}/{sort:?}/{name}: missing actual strip half"
                            );
                        }
                    }
                    for py in (size / 2 - 8)..(size / 2 + 8) {
                        for px in (size / 2 - 24)..(size / 2 + 24) {
                            let offset = ((py * size + px) * 4) as usize;
                            assert_eq!(
                                pixels[offset..offset + 3],
                                [0, 0, 0],
                                "{kind:?}/{sort:?}/{name}: joined distinct RibbonIds"
                            );
                        }
                    }
                    if let Some(expected) = &baseline {
                        assert_eq!(
                            &pixels, expected,
                            "scatter changes real RibbonId/birth topology"
                        );
                    } else {
                        baseline = Some(pixels);
                    }
                } else {
                    assert!(
                        pixels.chunks_exact(4).all(|pixel| pixel[..3] == [0, 0, 0]),
                        "{kind:?}/{sort:?}/{name}: invalid connection produced pixels"
                    );
                }
                recorded.release(&device);
            }
            stage.destroy(&device);
        }
    }
}

#[test]
fn physical_gpu_strip_routes_do_not_connect_emitters_or_stale_tail() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED strip boundary test: no physical GPU");
            return;
        }
        Err(error) => panic!("physical GPU required for strip boundary test: {error}"),
    };
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        let stage = ParticleRendererGpu::new(&device, 4, route(kind)).expect("strip stage");
        let mut records = [
            ParticleRenderInput::new([-0.6, 0.0, 0.0], 0.15, 0.2, 97).with_ribbon_topology(4, 1),
            ParticleRenderInput::new([0.6, 0.0, 0.0], 0.15, 0.4, 41).with_ribbon_topology(4, 2),
        ];
        records[0].emitter_id = 7;
        records[1].emitter_id = 8;
        for (same_emitter, count, paints) in [
            (false, 2, false),
            (true, 2, true),
            (true, 1, false),
            (true, 0, false),
        ] {
            if same_emitter {
                records[1].emitter_id = 7;
            }
            stage
                .set_inputs(&queue, &records[..count], ParticleCullView::unrestricted())
                .expect("strip input count updates");
            let recorded = stage
                .execute(&device, &queue)
                .expect("strip graph executes");
            assert!(device.poll_wait());
            let pixels = read_texture_rgba8(
                &queue,
                stage.raster_target(),
                RENDERER_MATRIX_TARGET_SIZE,
                RENDERER_MATRIX_TARGET_SIZE,
            );
            assert_eq!(
                pixels
                    .chunks_exact(4)
                    .any(|pixel| pixel[..3].iter().any(|value| *value > 8)),
                paints,
                "{kind:?}: same_emitter={same_emitter}, active_count={count}"
            );
            recorded.release(&device);
        }
        stage.destroy(&device);
    }
}

fn strip_hardware_device() -> Option<(
    prism_render_driver_wgpu::WgpuDevice,
    prism_render_driver_wgpu::WgpuQueue,
)> {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => Some(pair),
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            eprintln!("SKIPPED strip arc-length/break regression: no physical GPU");
            None
        }
        Err(error) => {
            panic!("physical GPU required for strip arc-length/break regression: {error}")
        }
    }
}

fn configured_strip_route(kind: RendererKind, chains: u32, segments: u32) -> ParticleRendererRoute {
    let geometry = match kind {
        RendererKind::Ribbon => RendererGeometry::Ribbon {
            chain_count: chains,
            segments_per_chain: segments,
            first_instance: 5,
        },
        RendererKind::Beam => RendererGeometry::Beam {
            chain_count: chains,
            segments_per_chain: segments,
            first_instance: 5,
        },
        _ => unreachable!(),
    };
    ParticleRendererRoute::new(kind, SortStrategy::None, geometry).unwrap()
}

// Read the real GPU prefix consumed by the production vertex shader; the CPU
// never supplies these values to the stage. Each record is U/head/edge/valid.
fn read_strip_vertices(
    queue: &prism_render_driver_wgpu::WgpuQueue,
    stage: &ParticleRendererGpu,
) -> Vec<(f32, u32, u32, u32)> {
    read_buffer(
        queue,
        stage.strip_vertices().expect("strip prefix buffer"),
        u64::from(stage.work_capacity()) * 16,
    )
    .chunks_exact(16)
    .map(|bytes| {
        (
            f32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        )
    })
    .collect()
}

// These are GPU outputs only. Production never reads them back or computes
// subdivision/arc data on the CPU.
fn read_tessellated_edges(
    queue: &prism_render_driver_wgpu::WgpuQueue,
    stage: &ParticleRendererGpu,
    max_subdivisions: u32,
) -> (u32, Vec<[f32; 12]>) {
    let args = read_buffer(queue, stage.indexed_args(), 20);
    assert_eq!(u32::from_le_bytes(args[..4].try_into().unwrap()), 6);
    let count = u32::from_le_bytes(args[4..8].try_into().unwrap());
    assert!(count <= stage.work_capacity() * max_subdivisions);
    let geometry: Vec<_> = read_buffer(
        queue,
        stage.strip_tessellated_edges().expect("GPU curve geometry"),
        u64::from(stage.work_capacity()) * u64::from(max_subdivisions) * 48,
    )
    .chunks_exact(48)
    .map(|bytes| {
        core::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
    })
    .collect();
    assert!(geometry.iter().flatten().all(|v| v.is_finite()));
    assert!(
        geometry[count as usize..]
            .iter()
            .flatten()
            .all(|&v| v == 0.0),
        "unused expanded geometry must be cleared, not submitted as degenerate draw work"
    );
    (count, geometry)
}

fn read_tessellation_prefixes(
    queue: &prism_render_driver_wgpu::WgpuQueue,
    stage: &ParticleRendererGpu,
) -> Vec<(u32, u32, f32, u32)> {
    read_buffer(
        queue,
        stage
            .strip_tessellation_prefixes()
            .expect("GPU tessellation scan"),
        u64::from(stage.work_capacity()) * 16,
    )
    .chunks_exact(16)
    .map(|b| {
        (
            u32::from_le_bytes(b[0..4].try_into().unwrap()),
            u32::from_le_bytes(b[4..8].try_into().unwrap()),
            f32::from_le_bytes(b[8..12].try_into().unwrap()),
            u32::from_le_bytes(b[12..16].try_into().unwrap()),
        )
    })
    .collect()
}

fn assert_tessellated_xyz_uv(edges: &[[f32; 12]], scale: f32) {
    for edge in edges {
        let length = ((edge[4] - edge[0]).powi(2)
            + (edge[5] - edge[1]).powi(2)
            + (edge[6] - edge[2]).powi(2))
        .sqrt();
        assert!(length > 0.0, "valid curve must generate real geometry");
        assert!(
            (edge[9] - edge[8] - length * scale).abs() < 2e-5,
            "UV increment must measure the generated XYZ subedge: {edge:?}"
        );
    }
}

#[test]
fn physical_gpu_strip_tessellation_camera_lod_emits_curves_and_xyz_arc_uv() {
    let Some((device, queue)) = strip_hardware_device() else {
        return;
    };
    let settings = ParticleStripTessellation {
        max_subdivisions: 16,
        target_segment_pixels: 4.0,
        target_curve_error_pixels: 0.15,
    };
    let projection = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        let mut stage = ParticleRendererGpu::new_tessellated(
            &device,
            8,
            configured_strip_route(kind, 4, 1),
            settings,
        )
        .unwrap();
        stage
            .set_strip_settings(ParticleStripSettings {
                uv_units_per_world_unit: 2.0,
                ..Default::default()
            })
            .unwrap();
        let mut counts = Vec::new();
        let mut offset_geometry = None;
        for (case, z, viewport) in [
            ("near", -2.0, [0, 0, 112, 112]),
            ("offset only", -2.0, [7, 5, 112, 112]),
            ("small viewport", -2.0, [0, 0, 28, 28]),
            ("far", -20.0, [0, 0, 112, 112]),
        ] {
            let records: Vec<_> = [
                [-0.8, 0.0, z],
                [-0.3, 0.5, z - 0.2],
                [0.3, -0.4, z + 0.1],
                [0.8, 0.1, z - 0.1],
            ]
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                ParticleRenderInput::new(p, 0.04, 0.5, (4 - i) as u32)
                    .with_ribbon_topology(7, u64::from(u32::MAX) - 1 + i as u64)
            })
            .collect();
            let camera = ParticleCamera::new(
                projection,
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                viewport,
            )
            .unwrap();
            stage
                .set_inputs(
                    &queue,
                    &records,
                    ParticleCullView::from_camera(camera, 1.0, 65.0, false).unwrap(),
                )
                .unwrap();
            let recorded = stage.execute(&device, &queue).unwrap();
            assert!(device.poll_wait());
            let (count, edges) = read_tessellated_edges(&queue, &stage, settings.max_subdivisions);
            let prefix = read_tessellation_prefixes(&queue, &stage);
            assert_eq!(prefix[7].0, count);
            assert!(prefix
                .iter()
                .all(|v| v.1 <= settings.max_subdivisions && v.2.is_finite()));
            assert_tessellated_xyz_uv(&edges[..count as usize], 2.0);
            for pair in edges[..count as usize].windows(2) {
                assert!(
                    (pair[0][9] - pair[1][8]).abs() < 2e-5,
                    "{kind:?}/{case}: continuous arc UV"
                );
            }
            if case == "near" {
                assert!(
                    count > 3,
                    "near camera must generate more than one subedge per source edge"
                );
                let chord_uv = read_strip_vertices(&queue, &stage)[3].0;
                assert!(
                    edges[count as usize - 1][9] > chord_uv + 1e-4,
                    "UV must measure the curved geometry, not the source polyline"
                );
                let first_count = prefix[1].1 as usize;
                assert!(first_count > 1, "near source edge must be subdivided");
                let chord = [
                    records[1].center_radius[0] - records[0].center_radius[0],
                    records[1].center_radius[1] - records[0].center_radius[1],
                ];
                assert!(
                    edges[..first_count - 1].iter().any(|e| {
                        let x = e[4] - records[0].center_radius[0];
                        let y = e[5] - records[0].center_radius[1];
                        (x * chord[1] - y * chord[0]).abs() > 1e-4
                    }),
                    "real generated vertices must leave the original chord"
                );
                let pixels = read_texture_rgba8(
                    &queue,
                    stage.raster_target(),
                    RENDERER_MATRIX_TARGET_SIZE,
                    RENDERER_MATRIX_TARGET_SIZE,
                );
                assert!(pixels
                    .chunks_exact(4)
                    .any(|p| p[..3].iter().any(|&v| v > 8)));
                offset_geometry = Some(edges.clone());
            } else if case == "offset only" {
                assert_eq!(
                    offset_geometry.as_ref().unwrap(),
                    &edges,
                    "viewport origin must not change LOD or world geometry"
                );
            }
            counts.push(count);
            recorded.release(&device);
        }
        assert_eq!(counts[0], counts[1]);
        assert!(
            counts[0] > counts[2],
            "smaller viewport must reduce actual indirect work: {counts:?}"
        );
        assert!(
            counts[0] > counts[3],
            "far camera must reduce actual indirect work: {counts:?}"
        );
        stage.destroy(&device);
    }
}

#[test]
fn physical_gpu_strip_tessellation_compacts_across_workgroups_and_clears_recycled_tail() {
    let Some((device, queue)) = strip_hardware_device() else {
        return;
    };
    let points: Vec<_> = (0..129u32)
        .map(|i| {
            let mut p = ParticleRenderInput::new(
                [-0.5 + i as f32 / 256.0, 0.0, i as f32 / 512.0],
                0.02,
                0.5,
                200 - i,
            )
            .with_ribbon_topology(
                if i < 65 { 11 } else { 12 },
                u64::from(u32::MAX) - 32 + u64::from(i) + u64::from(i >= 64),
            );
            p.emitter_id = if i < 97 { 7 } else { 8 };
            p
        })
        .collect();
    let reversed: Vec<_> = points.iter().copied().rev().collect();
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        // S=1 is a real polyline fallback, not a different CPU geometry path.
        let mut stage = ParticleRendererGpu::new_tessellated(
            &device,
            129,
            configured_strip_route(kind, 129, 1),
            ParticleStripTessellation {
                max_subdivisions: 1,
                ..Default::default()
            },
        )
        .unwrap();
        stage
            .set_strip_settings(ParticleStripSettings {
                uv_units_per_world_unit: 3.0,
                max_birth_gap: Some(1),
                ..Default::default()
            })
            .unwrap();
        for records in [reversed.as_slice(), &points[..1], &points[..0]] {
            stage
                .set_inputs(&queue, records, ParticleCullView::unrestricted())
                .unwrap();
            let recorded = stage.execute(&device, &queue).unwrap();
            assert!(device.poll_wait());
            let (count, edges) = read_tessellated_edges(&queue, &stage, 1);
            let prefix = read_tessellation_prefixes(&queue, &stage);
            assert_eq!(count, if records.len() == 129 { 125 } else { 0 });
            assert_eq!(prefix[128].0, count);
            assert_tessellated_xyz_uv(&edges[..count as usize], 3.0);
            if records.len() == 129 {
                let mut edge_index = 0;
                for rank in 0..129 {
                    let head = if rank < 64 {
                        1
                    } else if rank == 64 {
                        65
                    } else if rank < 97 {
                        66
                    } else {
                        98
                    };
                    assert_eq!(prefix[rank].3, head);
                    assert_eq!(prefix[rank].1, u32::from(rank + 1 != head as usize));
                    if prefix[rank].1 == 0 {
                        continue;
                    }
                    let edge = edges[edge_index];
                    assert_eq!(&edge[..3], &points[rank - 1].center_radius[..3]);
                    assert_eq!(&edge[4..7], &points[rank].center_radius[..3]);
                    if rank == head as usize {
                        assert_eq!(edge[8], 0.0);
                    }
                    edge_index += 1;
                }
                assert_eq!(edge_index, count as usize);
            } else {
                assert!(prefix.iter().all(|v| v.0 == 0 && v.1 == 0 && v.2 == 0.0));
            }
            recorded.release(&device);
        }
        stage.destroy(&device);
    }
}

#[test]
fn physical_gpu_strip_tessellation_borrowed_emitter_breaks_isolate_curve_neighbors() {
    let Some((device, queue)) = strip_hardware_device() else {
        return;
    };
    let owner = ParticleRendererGpu::new(&device, 8, route(RendererKind::Sprite)).unwrap();
    let table = device.create_buffer(&rhi::BufferDescriptor::new(
        32,
        rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST | rhi::BufferUsages::COPY_SRC,
    ));
    let table_bytes: Vec<_> = [1u32, 0, 0, 0, 2, 4, 17, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    queue.write_buffer(table, 0, &table_bytes);
    let source = ParticleEmitterGpuSource {
        input: owner.input_buffer(),
        input_count: owner.input_count_buffer(),
        route_table: table,
        route_index: 0,
        route_capacity: 1,
        emitter_id: 17,
    };
    let settings = ParticleStripTessellation {
        max_subdivisions: 8,
        target_segment_pixels: 2.0,
        target_curve_error_pixels: 0.1,
    };
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        let mut stage = ParticleRendererGpu::new_emitter_tessellated_with_budget(
            &device,
            8,
            4,
            configured_strip_route(kind, 0, 3),
            source,
            settings,
        )
        .unwrap();
        for policy in ["distance", "birth", "ribbon", "degenerate", "invalid"] {
            let mut points = [
                ParticleRenderInput::new([-0.75, -0.4, 0.0], 0.04, 0.5, 30),
                ParticleRenderInput::new([-0.5, -0.4, 0.1], 0.04, 0.5, 20),
                ParticleRenderInput::new([0.25, 0.4, 0.0], 0.04, 0.5, 10),
                ParticleRenderInput::new([0.75, 0.4, 0.2], 0.04, 0.5, 0),
            ];
            for (i, p) in points.iter_mut().enumerate() {
                p.emitter_id = 17;
                *p = p.with_ribbon_topology(
                    if policy == "ribbon" && i >= 2 { 8 } else { 7 },
                    u64::from(u32::MAX) - 1
                        + i as u64
                        + if policy == "birth" && i >= 2 { 7 } else { 0 },
                );
            }
            if policy == "degenerate" {
                points[1].center_radius = points[0].center_radius;
            }
            let mut records = vec![points[0]; 8];
            records[2..6].copy_from_slice(&points);
            owner
                .set_inputs(&queue, &records, ParticleCullView::unrestricted())
                .unwrap();
            if policy == "invalid" {
                queue.write_buffer(
                    owner.input_buffer(),
                    3 * PARTICLE_RENDER_INPUT_BYTES + 8,
                    &f32::NAN.to_le_bytes(),
                );
            }
            stage
                .set_strip_settings(ParticleStripSettings {
                    max_segment_length: if policy == "birth" || policy == "ribbon" {
                        None
                    } else {
                        Some(0.6)
                    },
                    max_birth_gap: if policy == "birth" { Some(1) } else { None },
                    ..Default::default()
                })
                .unwrap();
            stage
                .set_view(&queue, ParticleCullView::unrestricted())
                .unwrap();
            let before = read_buffer(
                &queue,
                owner.input_buffer(),
                8 * PARTICLE_RENDER_INPUT_BYTES,
            );
            let recorded = stage.execute(&device, &queue).unwrap();
            assert!(device.poll_wait());
            let (count, edges) = read_tessellated_edges(&queue, &stage, 8);
            let prefix = read_tessellation_prefixes(&queue, &stage);
            assert_eq!(prefix[0].1, 0);
            assert_eq!(
                prefix[2].1, 0,
                "{kind:?}/{policy}: explicit break must survive LOD"
            );
            let first_valid = policy != "degenerate" && policy != "invalid";
            assert_eq!(prefix[1].1 > 0, first_valid);
            assert!(prefix[3].1 > 0);
            assert_eq!(count, prefix[1].1 + prefix[3].1);
            assert_tessellated_xyz_uv(&edges[..count as usize], 1.0);
            for (i, edge) in edges[..count as usize].iter().enumerate() {
                let expected_y = if i < prefix[1].1 as usize { -0.4 } else { 0.4 };
                assert!(
                    (edge[1] - expected_y).abs() < 2e-6 && (edge[5] - expected_y).abs() < 2e-6,
                    "{kind:?}/{policy}: neighbor influenced curve across break: {edge:?}"
                );
                if i == prefix[1].1 as usize {
                    assert_eq!(edge[8], 0.0);
                }
            }
            let args = read_buffer(&queue, stage.indexed_args(), 20);
            assert_eq!(u32::from_le_bytes(args[16..20].try_into().unwrap()), 0);
            assert_eq!(
                read_buffer(
                    &queue,
                    owner.input_buffer(),
                    8 * PARTICLE_RENDER_INPUT_BYTES
                ),
                before,
                "tessellation must not rewrite the borrowed producer"
            );
            assert_eq!(read_buffer(&queue, table, 32), table_bytes);
            recorded.release(&device);
        }
        // A producer-authoritative empty route clears generated output as well
        // as the compact indirect count, without any CPU geometry upload.
        queue.write_buffer(table, 20, &0u32.to_le_bytes());
        let recorded = stage.execute(&device, &queue).unwrap();
        assert!(device.poll_wait());
        assert_eq!(read_tessellated_edges(&queue, &stage, 8).0, 0);
        recorded.release(&device);
        stage.destroy(&device);
        queue.write_buffer(table, 0, &table_bytes);
    }
    device.destroy_buffer(table);
    owner.destroy(&device);
}

fn assert_strip_prefix(actual: &[(f32, u32, u32, u32)], u: &[f32], heads: &[u32], context: &str) {
    assert_eq!(u.len(), heads.len());
    assert!(actual.len() >= u.len());
    for (rank, &(value, head, edge, valid)) in actual.iter().enumerate() {
        assert!(value.is_finite(), "{context}: nonfinite U at {rank}");
        if rank < u.len() {
            assert!(
                (value - u[rank]).abs() <= 2e-5 * u[rank].abs().max(1.0),
                "{context}: rank {rank} U {value}, expected {}",
                u[rank]
            );
            assert_eq!(head, heads[rank], "{context}: head at {rank}");
            assert_eq!(
                edge,
                u32::from(head != rank as u32 + 1),
                "{context}: edge at {rank}"
            );
            assert_eq!(valid, 1, "{context}: valid at {rank}");
        } else {
            assert_eq!(
                (value, head, edge, valid),
                (0.0, rank as u32 + 1, 0, 0),
                "{context}: stale tail at {rank}"
            );
        }
    }
}

#[test]
fn physical_gpu_strips_accumulate_xyz_uv_and_apply_distance_and_u64_birth_breaks() {
    let Some((device, queue)) = strip_hardware_device() else {
        return;
    };
    let base = u64::from(u32::MAX) - 1;
    let births = [
        base,
        base + 1,
        base + 2,
        base + 6,
        base + 7,
        base + 8 + (1u64 << 32),
    ];
    let positions = [
        [-0.75, -0.5, 0.0],
        [-0.5, -0.5, 0.0],
        [-0.5, -0.5, 0.5],
        [0.0, -0.5, 0.5],
        [0.25, -0.5, 0.5],
        [0.5, -0.5, 0.5],
    ];
    let points: Vec<_> = positions
        .into_iter()
        .zip(births)
        .enumerate()
        .map(|(index, (p, birth))| {
            let mut record = ParticleRenderInput::new(p, 0.04, 0.5, 99 - index as u32)
                .with_ribbon_topology(23, birth);
            record.emitter_id = 17;
            record
        })
        .collect();
    let scattered: Vec<_> = [5, 2, 0, 4, 1, 3].map(|index| points[index]).into();
    let policy = |scale, distance, gap| ParticleStripSettings {
        uv_units_per_world_unit: scale,
        max_segment_length: distance,
        max_birth_gap: gap,
    };
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        for sort in [SortStrategy::None, SortStrategy::ViewDepthBitonic] {
            let mut renderer_route = configured_strip_route(kind, 6, 1);
            renderer_route.sort = sort;
            let mut stage = ParticleRendererGpu::new(&device, 8, renderer_route).unwrap();
            for (name, settings, expected_u, heads) in [
                (
                    "disabled limits",
                    policy(2.0, None, None),
                    [0.0, 0.5, 1.5, 2.5, 3.0, 3.5],
                    [1; 6],
                ),
                (
                    "inclusive XYZ distance",
                    policy(2.0, Some(0.5), None),
                    [0.0, 0.5, 1.5, 2.5, 3.0, 3.5],
                    [1; 6],
                ),
                (
                    "distance resets U",
                    policy(2.0, Some(0.25), None),
                    [0.0, 0.5, 0.0, 0.0, 0.5, 1.0],
                    [1, 1, 3, 4, 4, 4],
                ),
                (
                    "u64 carry and gap",
                    policy(2.0, None, Some(1)),
                    [0.0, 0.5, 1.5, 0.0, 0.5, 0.0],
                    [1, 1, 1, 4, 4, 6],
                ),
                (
                    "inclusive u64 high word",
                    policy(2.0, None, Some((1u64 << 32) + 1)),
                    [0.0, 0.5, 1.5, 2.5, 3.0, 3.5],
                    [1; 6],
                ),
                (
                    "u64 high word one over",
                    policy(2.0, None, Some(1u64 << 32)),
                    [0.0, 0.5, 1.5, 2.5, 3.0, 0.0],
                    [1, 1, 1, 1, 1, 6],
                ),
                (
                    "both limits",
                    policy(2.0, Some(0.5), Some(4)),
                    [0.0, 0.5, 1.5, 2.5, 3.0, 0.0],
                    [1, 1, 1, 1, 1, 6],
                ),
                (
                    "explicit zero distance",
                    policy(2.0, Some(0.0), None),
                    [0.0; 6],
                    [1, 2, 3, 4, 5, 6],
                ),
                (
                    "explicit zero birth gap",
                    policy(2.0, None, Some(0)),
                    [0.0; 6],
                    [1, 2, 3, 4, 5, 6],
                ),
                (
                    "zero density preserves geometry",
                    policy(0.0, None, None),
                    [0.0; 6],
                    [1; 6],
                ),
            ] {
                // The registry/material path must publish the same config as
                // the explicit low-level setter, without another vertex ABI.
                stage
                    .set_material(ParticleSurfaceMaterial {
                        softness: 0.0,
                        strip: settings,
                        ..ParticleSurfaceMaterial::for_route(renderer_route)
                    })
                    .unwrap();
                stage
                    .set_inputs(&queue, &scattered, ParticleCullView::unrestricted())
                    .unwrap();
                let recorded = stage.execute(&device, &queue).unwrap();
                assert!(device.poll_wait());
                let context = format!("{kind:?}/{sort:?}/{name}");
                assert_strip_prefix(
                    &read_strip_vertices(&queue, &stage),
                    &expected_u,
                    &heads,
                    &context,
                );
                let visible = read_buffer(&queue, stage.visible_indices(), 24);
                let ordered: Vec<_> = visible
                    .chunks_exact(4)
                    .map(|word| {
                        scattered[u32::from_le_bytes(word.try_into().unwrap()) as usize]
                            .particle_index
                    })
                    .collect();
                assert_eq!(
                    ordered,
                    [99, 98, 97, 96, 95, 94],
                    "{context}: birth, not slot/depth"
                );
                let pixels = read_texture_rgba8(
                    &queue,
                    stage.raster_target(),
                    RENDERER_MATRIX_TARGET_SIZE,
                    RENDERER_MATRIX_TARGET_SIZE,
                );
                let paints = pixels
                    .chunks_exact(4)
                    .any(|p| p[..3].iter().any(|&v| v > 8));
                assert_eq!(
                    paints,
                    heads != [1, 2, 3, 4, 5, 6],
                    "{context}: raster edge survival"
                );
                recorded.release(&device);
            }
            stage.destroy(&device);
        }
    }
}

#[test]
fn physical_gpu_strip_prefix_crosses_workgroups_and_clears_non_power_of_two_tail() {
    let Some((device, queue)) = strip_hardware_device() else {
        return;
    };
    let points: Vec<_> = (0..129u32)
        .map(|index| {
            let mut point = ParticleRenderInput::new(
                [-0.5 + index as f32 / 256.0, 0.0, index as f32 / 512.0],
                0.02,
                0.5,
                200 - index,
            )
            .with_ribbon_topology(
                if index < 65 { 11 } else { 12 },
                u64::from(u32::MAX) - 32 + u64::from(index) + u64::from(index >= 64),
            );
            point.emitter_id = if index < 97 { 7 } else { 8 };
            point
        })
        .collect();
    let shuffled: Vec<_> = points.iter().copied().rev().collect();
    let distance = 5.0f32.sqrt() / 512.0;
    let heads: Vec<_> = (0..129)
        .map(|rank| {
            if rank < 64 {
                1
            } else if rank < 65 {
                65
            } else if rank < 97 {
                66
            } else {
                98
            }
        })
        .collect();
    let expected: Vec<_> = heads
        .iter()
        .enumerate()
        .map(|(rank, &head)| (rank as u32 + 1 - head) as f32 * distance * 3.0)
        .collect();
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        let mut stage =
            ParticleRendererGpu::new(&device, 129, configured_strip_route(kind, 129, 1)).unwrap();
        stage
            .set_strip_settings(ParticleStripSettings {
                uv_units_per_world_unit: 3.0,
                max_segment_length: None,
                max_birth_gap: Some(1),
            })
            .unwrap();
        for (records, u, heads) in [
            (shuffled.as_slice(), expected.as_slice(), heads.as_slice()),
            (&points[..1], &[0.0][..], &[1][..]),
            (&points[..0], &[][..], &[][..]),
        ] {
            stage
                .set_inputs(&queue, records, ParticleCullView::unrestricted())
                .unwrap();
            let recorded = stage.execute(&device, &queue).unwrap();
            assert!(device.poll_wait());
            assert_strip_prefix(
                &read_strip_vertices(&queue, &stage),
                u,
                heads,
                &format!("{kind:?}: capacity129 count{}", records.len()),
            );
            let pixels = read_texture_rgba8(
                &queue,
                stage.raster_target(),
                RENDERER_MATRIX_TARGET_SIZE,
                RENDERER_MATRIX_TARGET_SIZE,
            );
            assert_eq!(
                pixels
                    .chunks_exact(4)
                    .any(|p| p[..3].iter().any(|&v| v > 8)),
                records.len() > 1
            );
            recorded.release(&device);
        }
        stage.destroy(&device);
    }
}

fn strip_band_paints(pixels: &[u8], world_y: f32) -> bool {
    let size = RENDERER_MATRIX_TARGET_SIZE;
    let center = ((1.0 - world_y) * 0.5 * size as f32) as u32;
    (center - 2..=center + 2).any(|y| {
        (0..size).any(|x| {
            let offset = ((y * size + x) * 4) as usize;
            pixels[offset..offset + 3].iter().any(|&v| v > 8)
        })
    })
}

#[test]
fn physical_gpu_strip_breaks_do_not_leap_substrips_and_reject_invalid_producer_edges() {
    let Some((device, queue)) = strip_hardware_device() else {
        return;
    };
    let points = [
        ParticleRenderInput::new([-0.75, -0.4, 0.0], 0.04, 0.5, 30).with_ribbon_topology(7, 1),
        ParticleRenderInput::new([-0.5, -0.4, 0.0], 0.04, 0.5, 20).with_ribbon_topology(7, 2),
        ParticleRenderInput::new([0.25, 0.4, 0.0], 0.04, 0.5, 10).with_ribbon_topology(7, 3),
        ParticleRenderInput::new([0.75, 0.4, 0.0], 0.04, 0.5, 0).with_ribbon_topology(7, 4),
    ];
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        for anchored in [true, false] {
            let renderer_route = configured_strip_route(
                kind,
                if anchored { 1 } else { 4 },
                if anchored { 3 } else { 1 },
            );
            let mut stage = ParticleRendererGpu::new(&device, 8, renderer_route).unwrap();
            stage
                .set_material(ParticleSurfaceMaterial {
                    softness: 0.0,
                    ..ParticleSurfaceMaterial::for_route(renderer_route)
                })
                .unwrap();
            stage
                .set_strip_settings(ParticleStripSettings {
                    max_segment_length: Some(0.5),
                    ..Default::default()
                })
                .unwrap();
            for corruption in 0..3 {
                let mut records = points;
                if corruption == 1 {
                    records[1].center_radius = records[0].center_radius; // Degenerate edge.
                }
                stage
                    .set_inputs(&queue, &records, ParticleCullView::unrestricted())
                    .unwrap();
                if corruption == 2 {
                    // Bypass CPU validation exactly as a GPU producer can.
                    queue.write_buffer(
                        stage.input_buffer(),
                        PARTICLE_RENDER_INPUT_BYTES + 8,
                        &f32::NAN.to_le_bytes(),
                    );
                }
                let recorded = stage.execute(&device, &queue).unwrap();
                assert!(device.poll_wait());
                let prefix = read_strip_vertices(&queue, &stage);
                if corruption == 0 {
                    assert_strip_prefix(
                        &prefix,
                        &[0.0, 0.25, 0.0, 0.5],
                        &[1, 1, 3, 3],
                        "distance break",
                    );
                } else if corruption == 1 {
                    assert_strip_prefix(
                        &prefix,
                        &[0.0, 0.0, 0.0, 0.5],
                        &[1, 2, 3, 3],
                        "zero-length break",
                    );
                } else {
                    assert_eq!(prefix[0], (0.0, 1, 0, 1));
                    assert_eq!(prefix[1], (0.0, 2, 0, 0));
                    assert_eq!(prefix[2], (0.0, 3, 0, 1));
                    assert_eq!(prefix[3], (0.5, 3, 1, 1));
                    assert!(prefix.iter().all(|v| v.0.is_finite()));
                    for (rank, &record) in prefix.iter().enumerate().skip(4) {
                        assert_eq!(
                            record,
                            (0.0, rank as u32 + 1, 0, 0),
                            "{kind:?}: stale invalid-producer tail at {rank}"
                        );
                    }
                }
                let pixels = read_texture_rgba8(
                    &queue,
                    stage.raster_target(),
                    RENDERER_MATRIX_TARGET_SIZE,
                    RENDERER_MATRIX_TARGET_SIZE,
                );
                assert_eq!(
                    strip_band_paints(&pixels, -0.4),
                    corruption == 0,
                    "{kind:?}: invalid/degenerate first edge"
                );
                assert_eq!(
                    strip_band_paints(&pixels, 0.4),
                    !anchored,
                    "{kind:?}: later substrip needs its own instance, anchored={anchored}"
                );
                assert!(
                    !strip_band_paints(&pixels, 0.0),
                    "{kind:?}: bridge crossed distance break"
                );
                recorded.release(&device);
            }
            stage.destroy(&device);
        }
    }
}

#[test]
fn physical_gpu_strip_uv_saturates_finitely_and_overflowing_edges_break() {
    let Some((device, queue)) = strip_hardware_device() else {
        return;
    };
    for kind in [RendererKind::Ribbon, RendererKind::Beam] {
        let mut stage =
            ParticleRendererGpu::new(&device, 4, configured_strip_route(kind, 4, 1)).unwrap();
        for (name, z, scale, expected_u, heads) in [
            (
                "scaled XYZ length avoids squared overflow",
                [0.0, 1e20, 2e20],
                1.0,
                [0.0, 1e20, 2e20],
                [1, 1, 1],
            ),
            (
                "density product saturates",
                [0.0, 0.25, 0.5],
                f32::MAX,
                [0.0, 1e30, 1e30],
                [1, 1, 1],
            ),
            (
                "prefix sum saturates",
                [0.0, 0.75e30, 1.5e30],
                1.0,
                [0.0, 0.75e30, 1e30],
                [1, 1, 1],
            ),
            (
                "unrepresentable XYZ delta disconnects",
                [-3e38, 3e38, 3e38],
                1.0,
                [0.0; 3],
                [1, 2, 3],
            ),
        ] {
            let records: Vec<_> = z
                .into_iter()
                .enumerate()
                .map(|(index, depth)| {
                    ParticleRenderInput::new([0.0, 0.0, depth], 0.04, 0.5, index as u32)
                        .with_ribbon_topology(1, index as u64)
                })
                .collect();
            stage
                .set_strip_settings(ParticleStripSettings {
                    uv_units_per_world_unit: scale,
                    ..Default::default()
                })
                .unwrap();
            stage
                .set_inputs(&queue, &records, ParticleCullView::unrestricted())
                .unwrap();
            let recorded = stage.execute(&device, &queue).unwrap();
            assert!(device.poll_wait());
            assert_strip_prefix(
                &read_strip_vertices(&queue, &stage),
                &expected_u,
                &heads,
                &format!("{kind:?}: {name}"),
            );
            recorded.release(&device);
        }
        stage.destroy(&device);
    }
}
