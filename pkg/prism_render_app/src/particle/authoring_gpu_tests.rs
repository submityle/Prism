//! Physical end-to-end tests: authoring is the only renderer input supplied by CPU.
//! Pool/input/route/indirect readbacks are evidence, never fixture uploads.

use super::*;
use prism_app::{App, FixedPreUpdate};
use prism_particle_app::{
    set_particle_fixed_timestep, EmitterRuntimeComponent, ParticleMaterialStyle,
    ParticleMeshVertex as AuthorVertex, ParticleRendererConfig, ParticleSimulationConfig,
    ParticleSimulationPlugin, ParticleSimulationSource,
};
use prism_render_architecture::particle::{
    emitter::{BurstSpawn, Emitter, EmitterShape, SpawnParams},
    runtime::{EmitterRuntime, EmitterRuntimeConfig},
    EmitterHandle, Vec3,
};
use prism_render_driver as rhi;
use prism_render_driver_wgpu::{
    require_hardware_gpu, HardwareDeviceError, WgpuDevice, WgpuInstance, WgpuQueue,
};
use prism_render_gpudriven::GPU_PARTICLE_STRIDE;
use prism_render_graph::{ImportedTexture, PassFlags, SizeClass, TextureDesc};

const SIZE: u32 = 128;
const DT: f32 = 0.03125;

fn hardware() -> Option<(WgpuDevice, WgpuQueue)> {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => Some(pair),
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1: no hardware adapter"
            );
            eprintln!("SKIPPED authoring GPU test: no hardware adapter");
            None
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(!require_hardware_gpu(), "physical GPU required: {evidence}");
            eprintln!("SKIPPED authoring GPU test: {evidence}");
            None
        }
        Err(HardwareDeviceError::Device(error)) => panic!("hardware device failed: {error}"),
    }
}

fn app(capacity: u32) -> App {
    let mut app = App::new();
    app.add_plugins(ParticleSimulationPlugin);
    set_particle_fixed_timestep(&mut app, core::time::Duration::from_micros(31_250));
    app.world_mut()
        .resource_mut::<ParticleSimulationConfig>()
        .capacity = capacity;
    app
}

fn extract(app: &mut App, render: &mut World) -> ParticleGpuSimulationInputs {
    extract_particle_simulation_inputs(app.world_mut(), render);
    let inputs = render
        .remove_resource::<ParticleGpuSimulationInputs>()
        .unwrap();
    assert_eq!(inputs.error, None);
    assert_eq!(inputs.overflow, None);
    assert!(inputs.lifecycle.is_some());
    inputs
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|bytes| word(bytes, 0)).collect()
}

fn scalar(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(word(bytes, offset))
}

fn birth(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn pool(queue: &WgpuQueue, state: &ParticleGpuState, capacity: u32) -> Vec<u8> {
    queue
        .read_buffer(
            state.gpu_simulation.particles(),
            u64::from(capacity) * GPU_PARTICLE_STRIDE,
        )
        .expect("particle authoring pool readback must complete")
}

fn pool_record(bytes: &[u8], slot: usize) -> &[u8] {
    let stride = GPU_PARTICLE_STRIDE as usize;
    &bytes[slot * stride..(slot + 1) * stride]
}

fn author(
    renderer: ParticleSurfaceRenderer,
    tint: [f32; 4],
    width: f32,
) -> ParticleRendererComponent {
    ParticleRendererConfig {
        renderer,
        sort: SortStrategy::None,
        material: ParticleMaterialStyle {
            softness: 0.0,
            tint,
            ribbon_width: width,
            ..ParticleMaterialStyle::default()
        },
    }
    .into()
}

fn runtime(capacity: u32, lifetime: f32, size: f32, times: &[f32], origin: Vec3) -> EmitterRuntime {
    EmitterRuntime::new(
        Emitter::new(
            EmitterHandle(1),
            EmitterShape::Point,
            SpawnParams::default(),
        ),
        EmitterRuntimeConfig {
            capacity,
            lifetime,
            size,
            bursts: times
                .iter()
                .map(|&time| BurstSpawn { time, count: 1 })
                .collect(),
            ..EmitterRuntimeConfig::default()
        },
        origin,
        Vec3::ZERO,
    )
    .expect("valid real CPU emitter")
}

// Make births 2 and 3 by expiring birth 1 and really recycling its CPU slot.
// The render bootstrap must preserve these identities rather than enumerate
// the packed array, particle_id, or original CPU slots as strip chronology.
fn recycled_strip(y: f32) -> EmitterRuntime {
    let mut emitter = runtime(2, 2.5 * DT, 0.025, &[DT, 2.0 * DT, 4.0 * DT], Vec3::ZERO);
    assert_eq!(emitter.step(DT).spawned, 1);
    let first_slot = emitter.live_particles().next().unwrap().0;
    emitter.set_transform(Vec3::new(-0.65, y, 0.5), Vec3::ZERO);
    assert_eq!(emitter.step(DT).spawned, 1);
    emitter.set_transform(Vec3::new(0.65, y, 0.5), Vec3::ZERO);
    let stats = emitter.step(2.0 * DT);
    assert_eq!((stats.spawned, stats.expired, stats.alive), (1, 1, 2));
    let mut records = emitter.live_particles().collect::<Vec<_>>();
    records.sort_by_key(|(_, particle)| particle.birth_sequence);
    assert_eq!(
        records
            .iter()
            .map(|(_, p)| p.birth_sequence)
            .collect::<Vec<_>>(),
        [2, 3]
    );
    assert_eq!(records[1].0, first_slot, "a genuine reused CPU slot");
    emitter
}

/// Execute the production bridge/per-emitter graph into a real HDR target.
/// There is deliberately no set_inputs/initialize_particles in this module.
fn raster(device: &WgpuDevice, queue: &WgpuQueue, state: &ParticleGpuState) -> Vec<[f32; 4]> {
    let extent = rhi::Extent3d::new_2d(SIZE, SIZE);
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
    let mut graph = RenderGraph::new(extent);
    let color_handle = graph.import_texture(
        "authored-hdr",
        TextureDesc::color(rhi::TextureFormat::Rgba16Float)
            .with_size(SizeClass::absolute_2d(SIZE, SIZE))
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
        "authored-depth",
        TextureDesc::depth(rhi::TextureFormat::Depth32Float)
            .with_size(SizeClass::absolute_2d(SIZE, SIZE)),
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
    graph.add_raster_pass("clear authored scene", PassFlags::SIDE_EFFECT, |builder| {
        initialized_color = builder.color_attachment(color_handle);
        initialized_depth = builder.depth_attachment(depth_handle);
        |_| {}
    });
    state
        .append_gpu_to_graph(&mut graph, initialized_color, initialized_depth)
        .expect("production GPU graph");
    let recorded = graph
        .execute(device, queue)
        .expect("real bridge and raster submission");
    assert!(device.poll_wait());
    let draws = recorded
        .commands()
        .passes
        .iter()
        .flat_map(|pass| match pass {
            rhi::Pass::Render { commands, .. } => commands
                .iter()
                .filter_map(|command| match command {
                    rhi::RenderCommand::DrawIndexedIndirect { buffer, .. } => Some(*buffer),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect::<Vec<_>>();
    let stages = state.gpu_emitters.as_ref().unwrap().emitters();
    assert_eq!(
        draws.len(),
        stages.len(),
        "one indexed draw per authored consumer"
    );
    for (index, stage) in stages.iter().enumerate() {
        assert!(draws.contains(&stage.indexed_args()));
        for other in &stages[..index] {
            assert_ne!(stage.indexed_args(), other.indexed_args());
            assert_ne!(stage.control(), other.control());
            assert_ne!(stage.visible_indices(), other.visible_indices());
        }
    }
    let pixels = queue
        .read_texture_rgba16f(color, SIZE, SIZE)
        .expect("particle authoring output readback must complete");
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    assert!(pixels.iter().flatten().all(|v| v.is_finite()));
    recorded.release(device);
    device.destroy_texture_view(color_view);
    device.destroy_texture_view(depth_view);
    device.destroy_texture(color);
    device.destroy_texture(depth);
    pixels
}

fn pixel(pixels: &[[f32; 4]], x: f32, y: f32) -> [f32; 4] {
    let col = ((x + 1.0) * 0.5 * SIZE as f32).floor() as usize;
    let row = ((1.0 - y) * 0.5 * SIZE as f32).floor() as usize;
    pixels[row * SIZE as usize + col]
}

fn hdr(pixel: [f32; 4], channel: usize, value: f32) {
    assert!(value > 1.0);
    for (index, actual) in pixel[..3].iter().enumerate() {
        let expected = if index == channel { value } else { 0.0 };
        assert!(
            (actual - expected).abs() < 0.02,
            "HDR material: got {pixel:?}, channel {channel}, expected {value}"
        );
    }
}

fn black(pixel: [f32; 4]) {
    assert!(
        pixel[..3].iter().all(|value| value.abs() < 0.001),
        "expected background: {pixel:?}"
    );
}

// Expected routes are identities/counts, NOT uploaded CPU live ranges.
// Verify GPU-published prefix ranges, cull, draw counts and sorted topology.
fn audit(
    queue: &WgpuQueue,
    state: &ParticleGpuState,
    capacity: u32,
    expected: &[(u32, u32, RendererKind, u32)],
) {
    let routes = expected
        .iter()
        .map(|&(emitter, count, _, _)| (emitter, count))
        .collect::<Vec<_>>();
    let consumers = expected
        .iter()
        .enumerate()
        .map(|(route, &(_, _, kind, indices))| (route, kind, indices))
        .collect::<Vec<_>>();
    audit_consumers(queue, state, capacity, &routes, &consumers);
}

// Routes partition the pool exactly once; consumers may reuse the same route.
// Never sum consumer counts to infer simulation/bridge live-particle counts.
fn audit_consumers(
    queue: &WgpuQueue,
    state: &ParticleGpuState,
    capacity: u32,
    routes: &[(u32, u32)],
    consumers: &[(usize, RendererKind, u32)],
) {
    let total: u32 = routes.iter().map(|(_, count)| count).sum();
    assert_eq!(
        word(
            &queue
                .read_buffer(state.gpu_simulation.control(), 12)
                .expect("particle control readback must complete"),
            8,
        ),
        total
    );
    assert_eq!(
        words(
            &queue
                .read_buffer(state.gpu_renderer.input_count_buffer(), 4)
                .expect("particle input-count readback must complete"),
        ),
        [total]
    );
    let table = queue
        .read_buffer(
            state.gpu_bridge.emitter_route_table_buffer(),
            (routes.len() as u64 + 1) * 16,
        )
        .expect("particle route-table readback must complete");
    assert_eq!(words(&table[..16]), [routes.len() as u32, 0, 0, 0]);
    let pool = pool(queue, state, capacity);
    let input = queue
        .read_buffer(
            state.gpu_renderer.input_buffer(),
            u64::from(capacity) * PARTICLE_RENDER_INPUT_STRIDE,
        )
        .expect("particle input stream readback must complete");
    let input_stride = PARTICLE_RENDER_INPUT_STRIDE as usize;
    assert_eq!(
        pool.chunks_exact(GPU_PARTICLE_STRIDE as usize)
            .filter(|p| word(p, 36) != 0)
            .count(),
        total as usize
    );
    let mut start = 0;
    let mut starts = Vec::new();
    let mut slots_seen = Vec::new();
    for (route_index, &(emitter, count)) in routes.iter().enumerate() {
        starts.push(start);
        assert_eq!(
            words(&table[(route_index + 1) * 16..(route_index + 2) * 16]),
            [start, count, emitter, route_index as u32]
        );
        for source in start..start + count {
            let record =
                &input[source as usize * input_stride..(source as usize + 1) * input_stride];
            let slot = word(record, 20) as usize;
            assert!(slot < capacity as usize);
            assert!(
                !slots_seen.contains(&slot),
                "every live slot appears exactly once"
            );
            slots_seen.push(slot);
            let particle = pool_record(&pool, slot);
            assert_eq!(word(particle, 36), 1);
            assert_eq!(word(particle, 44), emitter);
            assert_eq!(word(record, 28), emitter);
            assert_eq!(&record[..12], &particle[..12]);
            assert_eq!(
                &record[32..48],
                &particle[48..64],
                "bridge preserves RibbonId/birth/flags"
            );
            assert_eq!(word(record, 44), 1);
        }
        start += count;
    }
    assert_eq!(slots_seen.len(), total as usize);
    let stages = state.gpu_emitters.as_ref().unwrap().emitters();
    assert_eq!(stages.len(), consumers.len());
    for (&(route_index, kind, indices), stage) in consumers.iter().zip(stages) {
        let (emitter, count) = routes[route_index];
        let start = starts[route_index];
        assert_eq!(stage.route().geometry.kind(), kind);
        assert_eq!(stage.capacity(), capacity);
        assert_eq!(stage.input_buffer(), state.gpu_renderer.input_buffer());
        assert_eq!(
            stage.input_count_buffer(),
            state.gpu_renderer.input_count_buffer()
        );
        assert_eq!(
            words(
                &queue
                    .read_buffer(stage.control(), 16)
                    .expect("particle stage control readback must complete"),
            ),
            [count, start, start + count, emitter]
        );
        assert_eq!(
            words(
                &queue
                    .read_buffer(stage.indexed_args(), 20)
                    .expect("particle indexed-args readback must complete"),
            ),
            [indices, count, 0, 0, 0]
        );
        let visible = queue
            .read_buffer(stage.visible_indices(), u64::from(count) * 4)
            .expect("particle visible-index readback must complete");
        let mut seen = Vec::new();
        let mut previous_birth = None;
        for source in words(&visible) {
            assert!((start..start + count).contains(&source));
            assert!(
                !seen.contains(&source),
                "consumer cannot repeat a live source"
            );
            seen.push(source);
            if matches!(kind, RendererKind::Ribbon | RendererKind::Beam) {
                let sequence = birth(&input[source as usize * input_stride..], 36);
                if let Some(previous) = previous_birth {
                    assert!(
                        previous < sequence,
                        "strip uses true birth order, not scatter/slot order"
                    );
                }
                previous_birth = Some(sequence);
            }
        }
        assert_eq!(seen.len(), count as usize);
    }
}

#[test]
fn physical_gpu_authored_mesh_ribbon_beam_bootstrap_reaches_hdr_and_counts() {
    let Some((device, queue)) = hardware() else {
        return;
    };
    let mut app = app(5);
    // The empty emitter is deliberately retained in lifecycle alignment, but
    // has no draw. Published GPU route indices must not become emitter IDs.
    app.world_mut().spawn(EmitterRuntimeComponent::new(runtime(
        1,
        10.0,
        0.1,
        &[],
        Vec3::ZERO,
    )));
    let mut mesh_author = author(
        ParticleSurfaceRenderer::Mesh {
            vertices: Arc::from([
                AuthorVertex {
                    position: [-1.0, -1.0, 0.0],
                    uv: [0.0, 0.0],
                },
                AuthorVertex {
                    position: [1.0, -1.0, 0.0],
                    uv: [1.0, 0.0],
                },
                AuthorVertex {
                    position: [-1.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                },
            ]),
            indices: Arc::from([0, 1, 2]),
        },
        [3.0, 0.0, 0.0, 1.0],
        0.08,
    );
    mesh_author.renderers[0].material.scale = [1.5, 0.5];
    let mut mesh = runtime(1, 10.0, 0.1, &[DT], Vec3::new(-0.55, 0.58, 0.5));
    assert_eq!(mesh.step(DT).spawned, 1);
    app.world_mut()
        .spawn((EmitterRuntimeComponent::new(mesh), mesh_author.clone()));
    let ribbon_author = author(
        ParticleSurfaceRenderer::Ribbon { ribbon_id: 31 },
        [0.0, 2.0, 0.0, 1.0],
        0.08,
    );
    let beam_author = author(
        ParticleSurfaceRenderer::Beam { ribbon_id: 97 },
        [0.0, 0.0, 4.0, 1.0],
        0.1,
    );
    app.world_mut().spawn((
        EmitterRuntimeComponent::new(recycled_strip(0.0)),
        ribbon_author.clone(),
    ));
    app.world_mut().spawn((
        EmitterRuntimeComponent::new(recycled_strip(-0.55)),
        beam_author.clone(),
    ));
    let mut render = World::new();
    let mut inputs = extract(&mut app, &mut render);
    let lifecycle = inputs.lifecycle.as_ref().unwrap().clone();
    assert_eq!(lifecycle.bootstrap.emitters().len(), 4);
    assert_eq!(lifecycle.bootstrap.emitters()[0].particle_count, 0);
    assert_eq!(
        lifecycle.renderers,
        [
            ParticleRendererComponent::default(),
            mesh_author,
            ribbon_author,
            beam_author
        ]
    );
    assert_eq!(lifecycle.bootstrap.len(), 5);
    let mut state =
        ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 5).expect("GPU state");
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 1)
        .expect("authored bootstrap");
    let pixels = raster(&device, &queue, &state);
    audit(
        &queue,
        &state,
        5,
        &[
            (1, 1, RendererKind::Mesh, 3),
            (2, 2, RendererKind::Ribbon, 6),
            (3, 2, RendererKind::Beam, 6),
        ],
    );
    let gpu_pool = pool(&queue, &state, 5);
    for (index, entry) in lifecycle.bootstrap.particles().iter().enumerate() {
        let record = pool_record(&gpu_pool, index);
        assert_eq!(
            [scalar(record, 0), scalar(record, 4), scalar(record, 8)],
            [
                entry.particle.position.x,
                entry.particle.position.y,
                entry.particle.position.z
            ]
        );
        assert_eq!(word(record, 40), entry.particle.particle_id);
        assert_eq!(birth(record, 52), entry.particle.birth_sequence);
        let emitter = word(record, 44) as usize;
        assert_eq!(
            word(record, 48),
            lifecycle.renderers[emitter].ribbon_id().unwrap_or(0)
        );
    }
    hdr(pixel(&pixels, -0.78, 0.55), 0, 3.0);
    black(pixel(&pixels, -0.30, 0.65)); // Outside custom triangle, inside its bounding quad.
    for y in [-0.025, 0.025] {
        hdr(pixel(&pixels, 0.25, y), 1, 2.0);
    }
    for y in [-0.575, -0.525] {
        hdr(pixel(&pixels, 0.25, y), 2, 4.0);
    }
    black(pixel(&pixels, 0.9, 0.85));
    // A render-only frame must not integrate or refill even these nearly-expired CPU births.
    render.insert_resource(inputs);
    let mut inputs = extract(&mut app, &mut render);
    assert!(Arc::ptr_eq(inputs.lifecycle.as_ref().unwrap(), &lifecycle));
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 2)
        .unwrap();
    assert_eq!(pool(&queue, &state, 5), gpu_pool);
    assert_eq!(raster(&device, &queue, &state), pixels);
    assert!(queue.wait_idle());
    state.destroy();
}

fn shared_pool_consumers(kind: RendererKind) {
    let Some((device, queue)) = hardware() else {
        return;
    };
    let strip = match kind {
        RendererKind::Ribbon => ParticleSurfaceRenderer::Ribbon { ribbon_id: 43 },
        RendererKind::Beam => ParticleSurfaceRenderer::Beam { ribbon_id: 43 },
        _ => unreachable!("strip-only helper"),
    };
    let mesh = ParticleRendererConfig {
        // An intentionally off-centre custom triangle. Its top extends above
        // the strip so both independently bound HDR materials are observable.
        renderer: ParticleSurfaceRenderer::Mesh {
            vertices: Arc::from([
                AuthorVertex {
                    position: [-1.0, 2.0, 0.0],
                    uv: [0.0, 0.0],
                },
                AuthorVertex {
                    position: [1.0, 2.0, 0.0],
                    uv: [1.0, 0.0],
                },
                AuthorVertex {
                    position: [0.0, 6.0, 0.0],
                    uv: [0.5, 1.0],
                },
            ]),
            indices: Arc::from([0, 1, 2]),
        },
        sort: SortStrategy::None,
        material: ParticleMaterialStyle {
            scale: [2.0, 1.0],
            softness: 0.0,
            tint: [3.0, 0.0, 0.0, 1.0],
            ..Default::default()
        },
    };
    let strip = ParticleRendererConfig {
        renderer: strip,
        sort: SortStrategy::None,
        material: ParticleMaterialStyle {
            softness: 0.0,
            tint: [0.0, 2.0, 0.0, 1.0],
            ribbon_width: 0.08,
            ..Default::default()
        },
    };
    let author = ParticleRendererComponent {
        renderers: vec![mesh, strip],
    };
    assert_eq!(author.validate(), Ok(()));
    assert_eq!(author.ribbon_id(), Some(43));
    let mut app = app(2);
    let emitter = app.world_mut().spawn((
        EmitterRuntimeComponent::new(recycled_strip(0.0)),
        author.clone(),
    ));
    let mut render = World::new();
    let mut inputs = extract(&mut app, &mut render);
    let lifecycle = inputs.lifecycle.as_ref().unwrap().clone();
    assert_eq!(lifecycle.bootstrap.emitters().len(), 1);
    assert_eq!(lifecycle.bootstrap.emitters()[0].emitter_entity, emitter);
    assert_eq!(
        lifecycle.bootstrap.len(),
        2,
        "one pool, not one copy per consumer"
    );
    assert_eq!(lifecycle.renderers, [author]);
    let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 2)
        .expect("shared simulation state");
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 1)
        .expect("flattened emitter consumer registry");
    let pixels = raster(&device, &queue, &state);
    audit_consumers(
        &queue,
        &state,
        2,
        &[(0, 2)],
        &[(0, RendererKind::Mesh, 3), (0, kind, 6)],
    );
    let draws = state
        .fabric
        .as_ref()
        .expect("physical Fabric binding")
        .draws();
    assert_eq!(draws.len(), 2);
    assert_eq!(
        draws[0].object_id, draws[1].object_id,
        "consumers preserve the shared emitter identity"
    );
    assert_eq!((draws[0].renderer_index, draws[1].renderer_index), (0, 1));
    assert_eq!(
        draws[0].stream.buffer, draws[1].stream.buffer,
        "one bridge stream"
    );
    assert_eq!(draws[0].stream.buffer, state.gpu_renderer.input_buffer());
    assert_ne!(
        draws[0].alive.buffer, draws[1].alive.buffer,
        "independent visibility"
    );
    let original_pool = pool(&queue, &state, 2);
    for slot in 0..2 {
        let record = pool_record(&original_pool, slot);
        assert_eq!(words(&record[44..52]), [0, 43]);
        assert!(
            [2, 3].contains(&birth(record, 52)),
            "real recycled bootstrap births"
        );
    }
    hdr(pixel(&pixels, -0.65, 0.15), 0, 3.0);
    hdr(pixel(&pixels, 0.65, 0.15), 0, 3.0);
    hdr(pixel(&pixels, 0.0, 0.0), 1, 2.0);
    black(pixel(&pixels, -0.56, 0.26)); // Within triangle AABB, outside actual geometry.
    black(pixel(&pixels, 0.0, 0.15));

    // A live list edit is not permission to replace either the pool or its
    // frozen consumers. No new fixed step means no repeated simulation work.
    app.world_mut()
        .get_mut::<ParticleRendererComponent>(emitter)
        .unwrap()
        .renderers
        .clear();
    render.insert_resource(inputs);
    let mut inputs = extract(&mut app, &mut render);
    assert!(Arc::ptr_eq(inputs.lifecycle.as_ref().unwrap(), &lifecycle));
    let simulation_buffer = state.gpu_simulation.particles();
    let applied = state.applied_steps;
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 2)
        .expect("render-only frame retains frozen consumer list");
    assert_eq!(state.gpu_simulation.particles(), simulation_buffer);
    assert_eq!(state.applied_steps, applied);
    assert_eq!(pool(&queue, &state, 2), original_pool);
    assert_eq!(raster(&device, &queue, &state), pixels);

    // Recreate GPU owners from the same immutable lifecycle, not the edited
    // author component. This is the bootstrap-only recovery case (no journal).
    let mut recovered = ParticleGpuState::new(&device, Arc::new(device.clone()), 2, 2)
        .expect("recreated device-generation owners");
    recovered
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 3)
        .expect("recovery restores every consumer from one lifecycle");
    assert_ne!(recovered.gpu_simulation.particles(), simulation_buffer);
    assert_eq!(raster(&device, &queue, &recovered), pixels);
    audit_consumers(
        &queue,
        &recovered,
        2,
        &[(0, 2)],
        &[(0, RendererKind::Mesh, 3), (0, kind, 6)],
    );
    assert_eq!(pool(&queue, &recovered, 2), original_pool);

    // Continue the original pool through actual GPU death and rebirth. Both
    // consumers see the same changing route count, not independent simulations.
    render.insert_resource(inputs);
    app.world_mut().run_schedule(FixedPreUpdate);
    let mut inputs = extract(&mut app, &mut render);
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 4)
        .expect("shared emitter GPU expiration");
    let expired_pixels = raster(&device, &queue, &state);
    audit_consumers(
        &queue,
        &state,
        2,
        &[(0, 1)],
        &[(0, RendererKind::Mesh, 3), (0, kind, 6)],
    );
    let expired_pool = pool(&queue, &state, 2);
    let expired_slot = (0..2)
        .find(|&slot| word(pool_record(&expired_pool, slot), 36) == 0)
        .expect("short-lived real bootstrap birth expired on GPU");
    assert_eq!(birth(pool_record(&original_pool, expired_slot), 52), 2);
    black(pixel(&expired_pixels, 0.0, 0.0));
    hdr(pixel(&expired_pixels, 0.65, 0.15), 0, 3.0);
    assert_eq!(state.applied_steps, applied + 1);
    render.insert_resource(inputs);
    let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
    config.params.spawn_count = 1;
    config.params.spawn_position = [-0.65, 0.0, 0.5];
    config.params.spawn_lifetime = 10.0;
    app.world_mut().run_schedule(FixedPreUpdate);
    let mut inputs = extract(&mut app, &mut render);
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 5)
        .expect("one GPU birth fans out to both consumers");
    let reborn_pixels = raster(&device, &queue, &state);
    audit_consumers(
        &queue,
        &state,
        2,
        &[(0, 2)],
        &[(0, RendererKind::Mesh, 3), (0, kind, 6)],
    );
    assert_eq!(state.gpu_simulation.particles(), simulation_buffer);
    assert_eq!(state.applied_steps, applied + 2);
    let reborn_pool = pool(&queue, &state, 2);
    let reborn = pool_record(&reborn_pool, expired_slot);
    assert_eq!(word(reborn, 36), 1);
    assert_eq!(words(&reborn[44..52]), [0, 43]);
    assert!(birth(reborn, 52) > 3, "new birth in the original pool slot");
    hdr(pixel(&reborn_pixels, -0.65, 0.15), 0, 3.0);
    hdr(pixel(&reborn_pixels, 0.65, 0.15), 0, 3.0);
    hdr(pixel(&reborn_pixels, 0.0, 0.0), 1, 2.0);
    assert!(queue.wait_idle());
    recovered.destroy();
    state.destroy();
}

#[test]
fn physical_gpu_authored_one_emitter_mesh_ribbon_share_pool_and_route() {
    shared_pool_consumers(RendererKind::Ribbon);
}

#[test]
fn physical_gpu_authored_one_emitter_mesh_beam_share_pool_and_route() {
    shared_pool_consumers(RendererKind::Beam);
}

fn spawn_reuse(kind: RendererKind) {
    let Some((device, queue)) = hardware() else {
        return;
    };
    let mut app = app(2);
    let surface = match kind {
        RendererKind::Ribbon => ParticleSurfaceRenderer::Ribbon { ribbon_id: 73 },
        RendererKind::Beam => ParticleSurfaceRenderer::Beam { ribbon_id: 73 },
        _ => unreachable!("strip-only helper"),
    };
    app.world_mut().spawn((
        ParticleSimulationSource,
        author(surface, [2.0, 0.0, 0.0, 1.0], 0.1),
    ));
    let mut render = World::new();
    let mut inputs = extract(&mut app, &mut render);
    assert!(inputs.lifecycle.as_ref().unwrap().bootstrap.is_empty());
    assert_eq!(
        inputs.lifecycle.as_ref().unwrap().spawn_renderer.renderers[0].kind(),
        kind
    );
    let mut state =
        ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 2).expect("GPU spawn state");
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 0)
        .unwrap();
    render.insert_resource(inputs);
    let mut frame = 0_u64;
    let mut tick = |app: &mut App,
                    render: &mut World,
                    state: &mut ParticleGpuState,
                    spawn: u32,
                    x: f32,
                    lifetime: f32| {
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.params.spawn_count = spawn;
        config.params.spawn_position = [x, 0.0, 0.5];
        config.params.spawn_lifetime = lifetime;
        app.world_mut().run_schedule(FixedPreUpdate);
        let mut inputs = extract(app, render);
        frame += 1;
        state
            .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, frame)
            .expect("fixed GPU birth/death step");
        render.insert_resource(inputs);
        raster(&device, &queue, state)
    };
    let single = tick(&mut app, &mut render, &mut state, 1, -0.6, 3.5 * DT);
    audit(&queue, &state, 2, &[(0, 1, kind, 6)]);
    black(pixel(&single, 0.0, 0.0));
    let first_pool = pool(&queue, &state, 2);
    let old_slot = (0..2)
        .find(|&slot| word(pool_record(&first_pool, slot), 36) == 1)
        .unwrap();
    let old = pool_record(&first_pool, old_slot).to_vec();
    let joined = tick(&mut app, &mut render, &mut state, 1, 0.6, 10.0);
    audit(&queue, &state, 2, &[(0, 2, kind, 6)]);
    for y in [-0.025, 0.025] {
        hdr(pixel(&joined, 0.0, y), 0, 2.0);
    }
    let paired_pool = pool(&queue, &state, 2);
    let survivor_slot = 1 - old_slot;
    let survivor = pool_record(&paired_pool, survivor_slot).to_vec();
    assert_eq!(scalar(&survivor, 0), 0.6);
    assert!(birth(&survivor, 52) > birth(&old, 52));
    // Bound the wait but observe death instead of assuming newborn integration
    // order or which physical invocation won the original atomic spawn claim.
    let mut expired = false;
    for _ in 0..5 {
        let pixels = tick(&mut app, &mut render, &mut state, 0, 0.0, 10.0);
        let current = pool(&queue, &state, 2);
        if word(pool_record(&current, old_slot), 36) == 0 {
            audit(&queue, &state, 2, &[(0, 1, kind, 6)]);
            black(pixel(&pixels, 0.0, 0.0));
            expired = true;
            break;
        }
        audit(&queue, &state, 2, &[(0, 2, kind, 6)]);
    }
    assert!(expired, "the short-lived GPU particle really expires");
    let reborn_pixels = tick(&mut app, &mut render, &mut state, 1, -0.6, 10.0);
    audit(&queue, &state, 2, &[(0, 2, kind, 6)]);
    for y in [-0.025, 0.025] {
        hdr(pixel(&reborn_pixels, 0.0, y), 0, 2.0);
    }
    let reborn_pool = pool(&queue, &state, 2);
    let reborn = pool_record(&reborn_pool, old_slot);
    assert_eq!(word(reborn, 36), 1);
    assert_eq!(scalar(reborn, 0), -0.6);
    assert_eq!(
        word(reborn, 40),
        word(&old, 40),
        "slot-local particle ID may be reused"
    );
    assert!(
        birth(reborn, 52) > birth(&survivor, 52),
        "actual new GPU birth, not pool rebootstrap"
    );
    assert_eq!(words(&reborn[44..52]), [0, 73]);
    assert_eq!(
        birth(pool_record(&reborn_pool, survivor_slot), 52),
        birth(&survivor, 52)
    );
    if kind == RendererKind::Beam {
        // Taper reverses when the surviving right endpoint becomes the older
        // birth. Same source positions/slot IDs must produce different pixels.
        assert_ne!(reborn_pixels, joined);
        black(pixel(&joined, 0.45, 0.08));
        hdr(pixel(&reborn_pixels, 0.45, 0.08), 0, 2.0);
    }
    let applied = state.applied_steps;
    app.world_mut()
        .resource_mut::<ParticleSimulationConfig>()
        .paused = true;
    for _ in 0..2 {
        app.world_mut().run_schedule(FixedPreUpdate);
        let mut inputs = extract(&mut app, &mut render);
        state
            .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 100)
            .unwrap();
        assert_eq!(state.applied_steps, applied);
        assert_eq!(
            pool(&queue, &state, 2),
            reborn_pool,
            "paused extraction never repeats a birth or refills slots"
        );
        assert_eq!(raster(&device, &queue, &state), reborn_pixels);
        render.insert_resource(inputs);
    }
    assert!(queue.wait_idle());
    state.destroy();
}

#[test]
fn physical_gpu_authored_ribbon_spawn_reuses_slots_with_fresh_births() {
    spawn_reuse(RendererKind::Ribbon);
}

#[test]
fn physical_gpu_authored_beam_spawn_reuses_slots_with_fresh_births() {
    spawn_reuse(RendererKind::Beam);
}
