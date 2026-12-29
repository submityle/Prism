//! Physical GPU acceptance: compressed manifest -> resident gather/pack -> VT
//! publication -> shader atlas consumption. Only the consumer output is mapped.
#![cfg(feature = "resident-page-streaming")]
#![expect(
    clippy::print_stderr,
    reason = "record physical adapter evidence or explicit skips"
)]

use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
    time::Duration,
};

use prism_app::App;
use prism_asset::{AssetId, AssetIndex, StableGuid};
use prism_asset_container::{
    ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerIdentity, ContainerReader,
    ContainerWriter, GpuBlockDecodeBackend, GpuResidentManifestAsset, ManifestRoute, OverlaySet,
    RuntimeManifest,
};
use prism_gdeflate_gpu::buffer;
use prism_image::Image;
use prism_render_app::{
    material::{MaterialParameterBuffers, MaterialUploadStats, RenderMaterials, TextureRequest},
    NativeMaterialVt, NativeVtBinding, NativeVtConfig, NativeVtError, NativeVtPublish,
    NativeVtResidency, NativeVtResidentError, NativeVtResidentLimits, NativeVtResidentPlugin,
    NativeVtResidentUploader, NativeVtScheduler, NativeVtSources, PrismRenderPlugin, RenderApp,
    RenderAppConfig, RenderRuntimeResource, ResidentRenderDevice, ResidentWgpuInstance,
};
use prism_render_architecture::{abi::GenerationalHandle, texture_streaming::GpuPageTable};
use prism_render_driver::{Adapter, Extent3d, Instance, PowerPreference, RequestAdapterOptions};
use prism_render_driver_wgpu::{AdapterEvidence, WgpuDevice};
use prism_render_material::{
    build_material_vt_atlas_tile, fallback_material_record, MaterialVtAtlasConfig,
    MaterialVtFormat, MaterialVtSourceDescriptor, MaterialVtSourceLayout, MaterialVtSourceSnapshot,
};
use prism_render_runtime::{RenderInitError, RenderRuntime};

static GPU_TEST: Mutex<()> = Mutex::new(());
const SOURCE_OFFSET: u64 = 65_533; // Unaligned RGBA and a compressed 64KiB block seam.
const XOR: u32 = 0xa759_31ed;

fn require_gpu() -> bool {
    std::env::var_os("PRISM_REQUIRE_GPU").is_some() || std::env::var_os("REQUIRE_GPU").is_some()
}

fn physical(info: &prism_render_driver::AdapterInfo) -> bool {
    let evidence = AdapterEvidence::from_info(info);
    if evidence.is_hardware() {
        eprintln!("resident VT REAL HARDWARE GPU: {evidence}");
        true
    } else {
        assert!(!require_gpu(), "physical GPU required: {evidence}");
        eprintln!("SKIPPED resident VT: non-hardware adapter: {evidence}");
        false
    }
}

fn runtime() -> Option<RenderRuntime<ResidentWgpuInstance>> {
    match RenderRuntime::headless(ResidentWgpuInstance::new(), Extent3d::new_2d(8, 8)) {
        Ok(runtime) => physical(runtime.adapter_info()).then_some(runtime),
        Err(RenderInitError::NoAdapter) => {
            assert!(
                !require_gpu(),
                "physical GPU required, but no adapter was found"
            );
            eprintln!("SKIPPED resident VT: no adapter");
            None
        }
        Err(error) => panic!("resident VT runtime creation failed: {error}"),
    }
}

fn config() -> NativeVtConfig {
    NativeVtConfig {
        page_size: 8,
        gutter_px: 1,
        tiles_per_row: 4,
        atlas_layers: 2,
        max_entries: 32,
        format: MaterialVtFormat::Rgba8Unorm,
    }
}

fn image() -> AssetId<Image> {
    AssetId::new(AssetIndex::from_parts(9001, 1))
}

fn material(materials: &mut RenderMaterials) -> GenerationalHandle {
    let handle = materials.registry_mut().allocate().unwrap();
    let mut record = fallback_material_record(handle, 1);
    record.textures = materials
        .resolve_textures(handle.index, [(11, TextureRequest::Image(image()))])
        .expect("fixture image fits the texture heap");
    materials.publish(record).unwrap();
    materials.registry_mut().take_dirty();
    handle
}

fn oracle(texture: u32, seed: u8) -> MaterialVtSourceSnapshot {
    let descriptor =
        MaterialVtSourceDescriptor::new(texture, 19, 9, 2, 8, 5, MaterialVtFormat::Rgba8Unorm)
            .unwrap();
    let layout = MaterialVtSourceLayout::new(descriptor).unwrap();
    let mut bytes = vec![0; layout.byte_len() as usize];
    for mip in layout.mips() {
        for layer in 0..descriptor.layers() {
            for y in 0..mip.height {
                for x in 0..mip.width {
                    let offset = mip.offset_bytes
                        + u64::from(layer) * mip.layer_stride_bytes
                        + u64::from(y) * u64::from(mip.row_pitch_bytes)
                        + u64::from(x) * 4;
                    for c in 0..4 {
                        bytes[offset as usize + c] = seed
                            .wrapping_add(mip.mip.wrapping_mul(41))
                            .wrapping_add((layer as u8).wrapping_mul(83))
                            .wrapping_add((x as u8).wrapping_mul(17))
                            .wrapping_add((y as u8).wrapping_mul(29))
                            .wrapping_add((c as u8).wrapping_mul(53));
                    }
                }
            }
        }
    }
    assert_eq!(
        layout
            .mips()
            .iter()
            .map(|m| (m.width, m.height))
            .collect::<Vec<_>>(),
        [(19, 9), (9, 4), (4, 2), (2, 1), (1, 1)]
    );
    MaterialVtSourceSnapshot::new(descriptor, bytes).unwrap()
}

// Same real container/manifest fixture as resident_page_pool_gpu. The CPU
// decode checks the independent oracle; it is never registered as a VT source.
fn asset(
    shared: &ResidentRenderDevice,
    source: &MaterialVtSourceSnapshot,
) -> Arc<GpuResidentManifestAsset> {
    const LOCAL: StableGuid = StableGuid::from_u128(41);
    const LOGICAL: StableGuid = StableGuid::from_u128(97);
    let mut raw = vec![0; SOURCE_OFFSET as usize];
    raw.extend_from_slice(source.bytes());
    raw.extend_from_slice(&[0x6d; 17]);
    let mut writer = ContainerWriter::new();
    writer.add(LOCAL, raw.clone()).unwrap();
    let plan = ChunkPlanner::new(ChunkPolicy {
        max_chunk_size: raw.len() as u64 + 64,
        chunk_alignment: 64,
        max_chunks: 1,
    })
    .plan([ChunkInput {
        guid: LOCAL,
        size: raw.len() as u64,
        alignment: 1,
        dependencies: Vec::new(),
        priority: 0,
    }])
    .unwrap();
    let bytes = writer
        .finish_with_chunk_compression(&plan, 64, Codec::BlockDeflate)
        .unwrap();
    assert!(bytes.len() < raw.len(), "fixture must actually compress");
    let reader = ContainerReader::new(bytes).unwrap();
    assert_eq!(reader.read_all(LOCAL).unwrap(), raw);
    assert_eq!(reader.entry(LOCAL).unwrap().raw_offset, 0);
    assert_eq!(reader.chunk(0).unwrap().codec, Codec::BlockDeflate);
    let info = reader.info();
    let mut manifest = RuntimeManifest::new();
    manifest
        .insert(ManifestRoute {
            guid: LOGICAL,
            container_name: "vt".into(),
            priority: 7,
            container_guid: LOCAL,
        })
        .unwrap();
    manifest
        .bind_container(
            "vt",
            ContainerIdentity {
                byte_len: info.total_len,
                content_hash: info.content_hash,
                generation: info.generation,
            },
        )
        .unwrap();
    let mut overlays = OverlaySet::new();
    overlays.mount("vt", 7, reader);
    let backend = GpuBlockDecodeBackend::new(Arc::new(shared.context().clone()));
    Arc::new(
        manifest
            .bind(&overlays)
            .unwrap()
            .bind_gpu_resident_asset(LOGICAL, &backend)
            .unwrap(),
    )
}

fn register(
    sources: &mut NativeVtSources,
    shared: &ResidentRenderDevice,
    oracle: &MaterialVtSourceSnapshot,
) {
    let source = sources
        .insert_resident(
            image(),
            asset(shared, oracle),
            oracle.descriptor(),
            SOURCE_OFFSET,
        )
        .unwrap();
    assert!(
        source.cpu_snapshot().is_none(),
        "GPU path must not hide a CPU snapshot fallback"
    );
    assert_eq!(source.layout(), oracle.layout());
}

fn residency(source: &MaterialVtSourceSnapshot, sparse: bool) -> NativeVtResidency {
    let mut pages: Vec<_> = source
        .page_keys()
        .filter(|k| !sparse || k.mip == 4 || (k.x + k.y + k.layer) % 2 == 0)
        .enumerate()
        .map(|(i, key)| (key, (i as u32 * 7) % 32))
        .collect();
    pages.reverse(); // Not source order, nor physical slot order.
    NativeVtResidency {
        pages,
        portable: Vec::new(),
    }
}

fn complete(shared: &ResidentRenderDevice) {
    let ctx = shared.context();
    let submission = ctx.queue().submit([]);
    ctx.device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(30)),
        })
        .expect("real resident VT queue completion");
}

fn publish(
    vt: &mut NativeMaterialVt<WgpuDevice>,
    runtime: &RenderRuntime<ResidentWgpuInstance>,
    sources: &NativeVtSources,
    materials: &mut RenderMaterials,
    shared: &ResidentRenderDevice,
) {
    complete(shared);
    assert!(matches!(
        vt.try_publish(runtime, sources, materials).unwrap(),
        NativeVtPublish::Published { .. }
    ));
    assert!(!vt.has_pending_upload());
}

// Test-only native submission: retain the creator-device binding lease until
// synchronous readback completes. No staging can race this consumer. Production
// graph submissions should use the lease's execute_prepared ownership protocol.
fn assert_atlas(
    shared: &ResidentRenderDevice,
    binding: &NativeVtBinding<WgpuDevice>,
    source: &MaterialVtSourceSnapshot,
    residency: &NativeVtResidency,
) {
    let ctx = shared.context();
    let device = ctx.device();
    let view = shared.device().wgpu_texture_view(binding.atlas_view());
    assert!(view
        .texture()
        .usage()
        .contains(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST));
    assert!(!view
        .texture()
        .usage()
        .contains(wgpu::TextureUsages::COPY_SRC));
    let table = shared.device().wgpu_buffer(binding.page_table());
    let cfg = shared.device().wgpu_buffer(binding.config());
    for input in [&table, &cfg] {
        assert!(input.usage().contains(wgpu::BufferUsages::STORAGE));
        assert!(!input
            .usage()
            .intersects(wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::MAP_READ));
    }
    let mut expected = vec![1, residency.pages.len() as u32, 8, 10, 4, 2, 1, 4];
    expected.extend_from_slice(GpuPageTable::from_bindings(&residency.pages).words());
    let keys = residency.pages.iter().map(|p| p.0).collect::<BTreeSet<_>>();
    let mut sorted = residency.pages.clone();
    sorted.sort_unstable_by_key(|p| p.0);
    let atlas = MaterialVtAtlasConfig::new(1, 4).unwrap();
    for (key, slot) in sorted {
        let tile = build_material_vt_atlas_tile(source, key, slot, &keys, atlas).unwrap();
        for y in 0..10usize {
            for x in 0..10usize {
                let offset = y * tile.bytes_per_row as usize + x * 4;
                expected.push(u32::from_le_bytes(
                    tile.staging_bytes[offset..offset + 4].try_into().unwrap(),
                ));
            }
        }
    }
    let word_count = expected.len() as u32;
    let byte_len = u64::from(word_count) * 4;
    let output = buffer::storage_rw_zeroed(device, "vt_shader_consumer", byte_len);
    let stage = buffer::staging(device, "vt_test_only_shader_output", byte_len);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vt_shader_consumer"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"
@group(0) @binding(0) var atlas: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> table: array<u32>;
@group(0) @binding(2) var<storage, read> cfg: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if (i >= {word_count}u) {{ return; }}
    if (i < 8u) {{ output[i] = cfg[i] ^ {XOR}u; return; }}
    let table_words = cfg[1] * 4u;
    if (i - 8u < table_words) {{ output[i] = table[i - 8u] ^ {XOR}u; return; }}
    // Invalid metadata must fail the CPU comparison, never cause invalid math.
    if (cfg[3] != 10u || cfg[4] != 4u || cfg[5] != 2u) {{ return; }}
    let texel = i - 8u - table_words;
    let area = cfg[3] * cfg[3];
    let entry = texel / area;
    if (entry >= cfg[1]) {{ return; }}
    let slot = table[entry * 4u + 3u];
    let local = texel % area;
    let x = (slot % cfg[4]) * cfg[3] + local % cfg[3];
    let y = ((slot / cfg[4]) % cfg[4]) * cfg[3] + local / cfg[3];
    let layer = slot / (cfg[4] * cfg[4]);
    let color = textureLoad(atlas, vec2<i32>(i32(x), i32(y)), i32(layer), 0);
    let rgba = vec4<u32>(round(clamp(color, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    output[i] = (rgba.x | (rgba.y << 8u) | (rgba.z << 16u) | (rgba.w << 24u)) ^ {XOR}u;
}}
"#
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("vt_shader_consumer"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vt_shader_consumer"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: table.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: cfg.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(word_count.div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &stage, 0, byte_len);
    let submission = ctx.queue().submit([encoder.finish()]);
    let actual: Vec<u32> = buffer::read_back::<u32>(ctx, &stage, submission)
        .expect("test-only shader output readback")
        .into_iter()
        .map(|w| w ^ XOR)
        .collect();
    assert_eq!(
        actual, expected,
        "published table/config and every atlas texel, including gutters"
    );
}

#[test]
fn compressed_resident_vt_shader_matches_cpu_npot_layers_and_sparse_gutters() {
    let _guard = GPU_TEST.lock().unwrap();
    let Some(runtime) = runtime() else {
        return;
    };
    let shared = ResidentRenderDevice::from_runtime(&runtime).unwrap();
    let mut materials = RenderMaterials::new(8);
    let handle = material(&mut materials);
    let slot = materials.texture_slot(image()).unwrap();
    let source = oracle(slot.index, 7);
    let mut sources = NativeVtSources::default();
    register(&mut sources, &shared, &source);
    let mut vt = NativeMaterialVt::new(&runtime, config()).unwrap();
    let uploader = NativeVtResidentUploader::new(shared.clone()).unwrap();
    for sparse in [false, true] {
        let residency = residency(&source, sparse);
        assert!(
            residency.pages.iter().any(|p| p.1 >= 16),
            "exercise physical atlas layer one"
        );
        assert!(matches!(
            vt.stage(&runtime, &sources, materials.textures(), &residency),
            Err(NativeVtError::RequiresResidentUpload(_))
        ));
        uploader
            .stage(
                &mut vt,
                &runtime,
                &sources,
                materials.textures(),
                &residency,
                NativeVtResidentLimits::default(),
            )
            .unwrap();
        assert!(vt.has_pending_upload());
        // Completion may race on real hardware; never require a Waiting result.
        publish(&mut vt, &runtime, &sources, &mut materials, &shared);
        let row = materials.registry().get(handle).unwrap().textures[0];
        assert_eq!(
            row,
            source
                .texture_row(slot.index, slot.generation, row.semantic, row.sampler_index)
                .gpu
        );
        let binding = vt.active_binding(&runtime).unwrap().unwrap();
        assert_atlas(&shared, &binding, &source, &residency);
    }
}

#[test]
fn resident_budget_and_stale_source_slot_cannot_replace_old_publication() {
    let _guard = GPU_TEST.lock().unwrap();
    let Some(runtime) = runtime() else {
        return;
    };
    let shared = ResidentRenderDevice::from_runtime(&runtime).unwrap();
    let mut materials = RenderMaterials::new(8);
    let handle = material(&mut materials);
    let texture = materials.texture_slot(image()).unwrap().index;
    let baseline = oracle(texture, 7);
    let residency = residency(&baseline, false);
    let mut sources = NativeVtSources::default();
    register(&mut sources, &shared, &baseline);
    let mut vt = NativeMaterialVt::new(&runtime, config()).unwrap();
    let uploader = NativeVtResidentUploader::new(shared.clone()).unwrap();
    let limits = NativeVtResidentLimits::default();
    uploader
        .stage(
            &mut vt,
            &runtime,
            &sources,
            materials.textures(),
            &residency,
            limits,
        )
        .unwrap();
    publish(&mut vt, &runtime, &sources, &mut materials, &shared);
    materials.registry_mut().take_dirty();
    let row = materials.registry().get(handle).unwrap().textures[0];
    let epoch = materials.snapshot();
    let active = vt.active_binding(&runtime).unwrap().unwrap();
    let mut rejected = Vec::new();
    rejected.push(NativeVtResidentLimits {
        max_upload_bytes: 0,
        ..limits
    });
    // Enough for one tile+gather, not the complete 22-page upload.
    rejected.push(NativeVtResidentLimits {
        max_upload_bytes: 4480,
        ..limits
    });
    rejected.push(NativeVtResidentLimits {
        max_source_ranges: 0,
        ..limits
    });
    let mut low = limits;
    low.decode.max_tiles = 1;
    rejected.push(low);
    let mut low = limits;
    low.decode.max_device_bytes = 1;
    rejected.push(low);
    let mut low = limits;
    low.assembly.max_slices = 0;
    rejected.push(low);
    let mut low = limits;
    low.assembly.max_device_bytes = 0;
    rejected.push(low);
    for (case, admission) in rejected.into_iter().enumerate() {
        let error = uploader
            .stage(
                &mut vt,
                &runtime,
                &sources,
                materials.textures(),
                &residency,
                admission,
            )
            .expect_err("whole-stage admission must reject");
        match case {
            0 | 1 => assert!(matches!(error, NativeVtResidentError::UploadBudget { .. })),
            2 => assert!(matches!(
                error,
                NativeVtResidentError::SourceRangeLimit { .. }
            )),
            3 | 4 => assert!(matches!(error, NativeVtResidentError::Manifest(_))),
            _ => assert!(matches!(error, NativeVtResidentError::Assembly(_))),
        }
        assert!(!vt.has_pending_upload());
        assert_eq!(
            vt.try_publish(&runtime, &sources, &mut materials).unwrap(),
            NativeVtPublish::Idle
        );
        let current = vt.active_binding(&runtime).unwrap().unwrap();
        assert_eq!(current.atlas_view(), active.atlas_view());
        assert_eq!(current.page_table(), active.page_table());
        assert_eq!(current.config(), active.config());
        assert_eq!(materials.snapshot(), epoch);
        assert_eq!(materials.registry().get(handle).unwrap().textures[0], row);
        assert!(materials.registry_mut().take_dirty().is_empty());
        assert_atlas(&shared, &current, &baseline, &residency);
    }
    let replacement = oracle(texture, 43);
    register(&mut sources, &shared, &replacement);
    uploader
        .stage(
            &mut vt,
            &runtime,
            &sources,
            materials.textures(),
            &residency,
            limits,
        )
        .unwrap();
    let latest = oracle(texture, 99);
    register(&mut sources, &shared, &latest);
    complete(&shared);
    assert_eq!(
        vt.try_publish(&runtime, &sources, &mut materials),
        Err(NativeVtError::StaleSource(texture))
    );
    assert!(!vt.has_pending_upload());
    assert_eq!(materials.snapshot(), epoch);
    assert_eq!(materials.registry().get(handle).unwrap().textures[0], row);
    assert!(materials.registry_mut().take_dirty().is_empty());
    let current = vt.active_binding(&runtime).unwrap().unwrap();
    assert_eq!(current.atlas_view(), active.atlas_view());
    assert_eq!(current.page_table(), active.page_table());
    assert_eq!(current.config(), active.config());
    assert_atlas(&shared, &current, &baseline, &residency);
    drop(current);
    drop(active);
    // A rejected stage must leave its inactive slice reusable.
    uploader
        .stage(
            &mut vt,
            &runtime,
            &sources,
            materials.textures(),
            &residency,
            limits,
        )
        .unwrap();
    publish(&mut vt, &runtime, &sources, &mut materials, &shared);
    let active = vt.active_binding(&runtime).unwrap().unwrap();
    assert_atlas(&shared, &active, &latest, &residency);
    materials.registry_mut().take_dirty();
    let epoch = materials.snapshot();
    let row = materials.registry().get(handle).unwrap().textures[0];
    uploader
        .stage(
            &mut vt,
            &runtime,
            &sources,
            materials.textures(),
            &residency,
            limits,
        )
        .unwrap();
    let previous = materials.texture_slot(image()).unwrap();
    assert!(materials.textures_mut().release(image()));
    let next = materials
        .textures_mut()
        .acquire(image())
        .expect("released slot is reusable");
    assert_eq!(previous.index, next.index);
    assert_ne!(previous.generation, next.generation);
    complete(&shared);
    assert_eq!(
        vt.try_publish(&runtime, &sources, &mut materials),
        Err(NativeVtError::StaleSlot(texture))
    );
    assert!(!vt.has_pending_upload());
    assert_eq!(materials.snapshot(), epoch);
    assert_eq!(materials.registry().get(handle).unwrap().textures[0], row);
    assert!(materials.registry_mut().take_dirty().is_empty());
    let current = vt.active_binding(&runtime).unwrap().unwrap();
    assert_eq!(current.atlas_view(), active.atlas_view());
    assert_eq!(current.page_table(), active.page_table());
    assert_eq!(current.config(), active.config());
    assert_atlas(&shared, &current, &latest, &residency);
}

#[test]
fn recovered_device_requires_new_uploader_and_new_resident_asset_context() {
    let _guard = GPU_TEST.lock().unwrap();
    let Some(mut runtime) = runtime() else {
        return;
    };
    let shared = ResidentRenderDevice::from_runtime(&runtime).unwrap();
    let mut materials = RenderMaterials::new(8);
    material(&mut materials);
    let source = oracle(materials.texture_slot(image()).unwrap().index, 17);
    let residency = residency(&source, true);
    let mut sources = NativeVtSources::default();
    register(&mut sources, &shared, &source);
    let mut vt = NativeMaterialVt::new(&runtime, config()).unwrap();
    let old = NativeVtResidentUploader::new(shared.clone()).unwrap();
    old.stage(
        &mut vt,
        &runtime,
        &sources,
        materials.textures(),
        &residency,
        NativeVtResidentLimits::default(),
    )
    .unwrap();
    publish(&mut vt, &runtime, &sources, &mut materials, &shared);
    let previous_generation = runtime.device_generation();
    // Administrative recovery creates a fresh logical device, not an induced
    // physical GPU-loss test. Keep the old asset/context alive deliberately.
    runtime.recover_device().unwrap();
    assert!(runtime.device_generation() > previous_generation);
    vt.recreate_for_device(&runtime).unwrap();
    assert!(vt.active_binding(&runtime).unwrap().is_none());
    assert!(matches!(
        old.stage(
            &mut vt,
            &runtime,
            &sources,
            materials.textures(),
            &residency,
            NativeVtResidentLimits::default()
        ),
        Err(NativeVtResidentError::Vt(NativeVtError::DeviceMismatch))
    ));
    let shared = ResidentRenderDevice::from_runtime(&runtime).unwrap();
    let new = NativeVtResidentUploader::new(shared.clone()).unwrap();
    assert!(matches!(
        new.stage(
            &mut vt,
            &runtime,
            &sources,
            materials.textures(),
            &residency,
            NativeVtResidentLimits::default()
        ),
        Err(NativeVtResidentError::Vt(NativeVtError::DeviceMismatch))
    ));
    assert!(!vt.has_pending_upload());
    register(&mut sources, &shared, &source);
    new.stage(
        &mut vt,
        &runtime,
        &sources,
        materials.textures(),
        &residency,
        NativeVtResidentLimits::default(),
    )
    .unwrap();
    publish(&mut vt, &runtime, &sources, &mut materials, &shared);
    let binding = vt.active_binding(&runtime).unwrap().unwrap();
    assert_eq!(binding.device_generation(), runtime.device_generation());
    assert_atlas(&shared, &binding, &source, &residency);
}

fn hardware_app() -> Option<App> {
    let instance = ResidentWgpuInstance::new();
    let Some(adapter) = instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        force_fallback: false,
    }) else {
        assert!(
            !require_gpu(),
            "resident RenderApp requires a physical adapter"
        );
        eprintln!("SKIPPED resident VT RenderApp: no adapter");
        return None;
    };
    if !physical(adapter.info()) {
        return None;
    }
    let config = RenderAppConfig::new(Extent3d::new_2d(8, 8))
        .with_material_capacity(8)
        .with_material_parameter_words(256)
        .with_material_texture_rows(8)
        .with_particle_capacity(0)
        .with_material_virtual_texture(config());
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(instance, config));
    app.add_plugins(NativeVtResidentPlugin::default());
    app.finish();
    let runtime = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderRuntimeResource<ResidentWgpuInstance>>()
        .runtime();
    assert!(physical(runtime.adapter_info()));
    Some(app)
}

#[test]
fn production_app_resident_plugin_dispatches_and_publishes_shader_visible_atlas() {
    let _guard = GPU_TEST.lock().unwrap();
    let Some(mut app) = hardware_app() else {
        return;
    };
    let (shared, source, handle) = {
        let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
        let shared = ResidentRenderDevice::from_runtime(
            world
                .resource::<RenderRuntimeResource<ResidentWgpuInstance>>()
                .runtime(),
        )
        .unwrap();
        let materials = world.resource_mut::<RenderMaterials>();
        let handle = material(materials);
        let source = oracle(materials.texture_slot(image()).unwrap().index, 61);
        register(world.resource_mut::<NativeVtSources>(), &shared, &source);
        let origin = world
            .resource::<NativeVtScheduler>()
            .feedback_origin(
                world
                    .resource::<RenderRuntimeResource<ResidentWgpuInstance>>()
                    .runtime(),
                world.resource::<NativeMaterialVt<WgpuDevice>>(),
                world.resource::<NativeVtSources>(),
                world.resource::<RenderMaterials>(),
            )
            .unwrap();
        assert_eq!(
            world
                .resource_mut::<NativeVtScheduler>()
                .set_feedback(origin, source.page_keys()),
            22
        );
        (shared, source, handle)
    };
    // Exercise actual App extraction + production Prepare ordering, including
    // the installed driver's GPU dispatch and the ordinary material-buffer sync.
    let mut ready = false;
    for _ in 0..8 {
        app.update();
        complete(&shared);
        let world = &app.get_sub_app(RenderApp).unwrap().world;
        let stats = world.resource::<MaterialUploadStats>();
        assert!(
            stats.native_vt_errors.is_empty(),
            "production dispatch: {:?}",
            stats.native_vt_errors
        );
        if world.resource::<NativeVtScheduler>().is_ready() {
            ready = true;
            break;
        }
    }
    assert!(
        ready,
        "resident plugin must progress through real queue completion"
    );
    let (ids, epoch, planned) = {
        let world = &app.get_sub_app(RenderApp).unwrap().world;
        let runtime = world
            .resource::<RenderRuntimeResource<ResidentWgpuInstance>>()
            .runtime();
        let owner = world.resource::<NativeMaterialVt<WgpuDevice>>();
        assert!(!owner.has_pending_upload());
        let binding = owner.active_binding(runtime).unwrap().unwrap();
        let planned = world
            .resource::<NativeVtScheduler>()
            .plan()
            .unwrap()
            .residency
            .clone();
        assert_eq!(
            planned.pages.len(),
            22,
            "feedback must reach real production planning"
        );
        assert_atlas(&shared, &binding, &source, &planned);
        let materials = world.resource::<RenderMaterials>();
        let record = materials.registry().get(handle).unwrap();
        let row = record.textures[0];
        assert_eq!(
            row,
            source
                .texture_row(row.index, row.generation, row.semantic, row.sampler_index)
                .gpu
        );
        assert!(
            world
                .resource::<NativeVtSources>()
                .get(source.descriptor().texture_id())
                .unwrap()
                .cpu_snapshot()
                .is_none(),
            "production extraction must retain the resident source"
        );
        assert_eq!(
            world
                .resource::<MaterialParameterBuffers>()
                .textures_of(handle.index),
            Some(record.textures.as_slice())
        );
        assert!(world.resource::<MaterialUploadStats>().native_vt_ready);
        (
            (binding.atlas_view(), binding.page_table(), binding.config()),
            materials.snapshot(),
            planned,
        )
    };
    app.update();
    let world = &app.get_sub_app(RenderApp).unwrap().world;
    let runtime = world
        .resource::<RenderRuntimeResource<ResidentWgpuInstance>>()
        .runtime();
    let owner = world.resource::<NativeMaterialVt<WgpuDevice>>();
    assert!(
        !owner.has_pending_upload(),
        "quiet frame must not schedule a redundant upload"
    );
    let binding = owner.active_binding(runtime).unwrap().unwrap();
    assert_eq!(
        (binding.atlas_view(), binding.page_table(), binding.config()),
        ids
    );
    assert_eq!(world.resource::<RenderMaterials>().snapshot(), epoch);
    assert_atlas(&shared, &binding, &source, &planned);
}
