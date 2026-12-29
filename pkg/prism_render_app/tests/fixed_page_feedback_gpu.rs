//! Native buffer-page closure. Every asset demand here originates in a GPU miss.
#![cfg(feature = "fixed-page-feedback")]

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use prism_app::App;
use prism_asset::{
    AssetMeta, AssetReader, AssetSources, FeedbackDemandQueue, MemSource, PageBudget, PageId,
    PageKey, PageResidency, PageSize, ReadError,
};
use prism_ecs::{
    prelude::{Res, ResMut, Resource},
    schedule::{IntoSystemConfigs, Schedules},
};
use prism_render_app::{
    register_fixed_page_feedback, FixedPageFeedback, FixedPageFeedbackConfig,
    FixedPageFeedbackError, FixedPageFeedbackGpu, FixedPagePoolDescriptor, FixedPageQuery,
    FixedPageReleasePayload, FixedPageRenderQueue, FixedPageSlotKey, FixedPageStreamingConfig,
    FixedPageStreamingGpu, FixedPageStreamingSource, FixedPageStreamingStats, PageAllocation,
    PageResidencyBridgeError, PrismRenderPlugin, Render, RenderApp, RenderAppConfig,
    RenderRuntimeResource, RenderSystems,
};
use prism_render_architecture::texture_streaming::{GpuPageTable, TexturePageKey};
use prism_render_driver::{BufferUsages, Extent3d, RenderQueue};
use prism_render_driver_wgpu::{
    require_hardware_gpu, AdapterEvidence, HardwareDeviceError, WgpuInstance,
};

const MISS: u32 = u32::MAX;
const PATH: &str = "memory://pages.bin";

struct RangeReader {
    bytes: Vec<u8>,
    ranges: Mutex<Vec<(u64, u64)>>,
    fail: AtomicBool,
}

impl RangeReader {
    fn new(words: &[u32]) -> Arc<Self> {
        Arc::new(Self {
            bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
            ranges: Mutex::new(Vec::new()),
            fail: AtomicBool::new(false),
        })
    }

    fn ranges(&self) -> Vec<(u64, u64)> {
        self.ranges.lock().unwrap().clone()
    }
}

impl AssetReader for RangeReader {
    fn read(&self, _: &str) -> Result<Vec<u8>, ReadError> {
        panic!("fixed-page feedback must use range reads");
    }

    fn read_range(&self, path: &str, offset: u64, len: u64) -> Result<Vec<u8>, ReadError> {
        assert_eq!(path, "pages.bin");
        self.ranges.lock().unwrap().push((offset, len));
        if self.fail.load(Ordering::SeqCst) {
            return Err(ReadError::Io("injected range failure".into()));
        }
        let size = self.bytes.len() as u64;
        let end = offset
            .checked_add(len)
            .filter(|&end| end <= size)
            .ok_or(ReadError::OutOfRange { offset, len, size })?;
        Ok(self.bytes[offset as usize..end as usize].to_vec())
    }

    fn metadata(&self, _: &str) -> Result<AssetMeta, ReadError> {
        Ok(AssetMeta {
            size: self.bytes.len() as u64,
            modified_ms: None,
            is_dir: false,
        })
    }
}

fn source(reader: Arc<RangeReader>, revision: u64) -> FixedPageStreamingSource {
    let mut sources = AssetSources::new();
    for n in 1..revision {
        sources.mount(&format!("revision-{n}"), Arc::new(MemSource::new()), -1);
    }
    sources.mount("memory", reader, 0);
    assert_eq!(sources.revision(), revision);
    FixedPageStreamingSource::with_feedback_queue(
        sources,
        PageResidency::new(PageSize::new(8).unwrap(), PageBudget::new(32, 2).unwrap()).unwrap(),
        FeedbackDemandQueue::new(8, 1000),
    )
}

fn hardware_app() -> Option<App> {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok(_) => {}
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1: no physical GPU"
            );
            eprintln!("SKIPPED native fixed-page feedback: no physical GPU");
            return None;
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(!require_hardware_gpu(), "PRISM_REQUIRE_GPU=1: {evidence}");
            eprintln!("SKIPPED native fixed-page feedback: {evidence}");
            return None;
        }
        Err(HardwareDeviceError::Device(error)) => panic!("GPU device creation: {error}"),
    }
    let config = RenderAppConfig::new(Extent3d::new_2d(8, 8))
        .with_material_capacity(4)
        .with_material_parameter_words(64)
        .with_material_texture_rows(4)
        // This fixture exercises native page streaming, with no particle
        // snapshot or draw consumer. Zero capacity disables that optional stage.
        .with_particle_capacity(0);
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(WgpuInstance::new(), config));
    let runtime = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    let evidence = AdapterEvidence::from_info(runtime.adapter_info());
    assert!(
        evidence.is_hardware(),
        "actual RenderApp device: {evidence}"
    );
    Some(app)
}

fn install(app: &mut App, reader: Arc<RangeReader>, pool_pages: u32) {
    register_fixed_page_feedback(
        app,
        source(reader, 1),
        FixedPageStreamingConfig::new(FixedPagePoolDescriptor::new(
            8,
            pool_pages,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        )),
        FixedPageFeedbackConfig {
            max_bindings: 4,
            max_queries: 4,
            max_device_bytes: 1024,
        },
    )
    .unwrap();
}

fn key(x: u16) -> TexturePageKey {
    TexturePageKey {
        texture: 0x1234_5678,
        mip: 7,
        layer: 0x2345,
        x,
        y: 0xabcd,
    }
}

fn query(key: TexturePageKey, word_in_page: u32) -> FixedPageQuery {
    FixedPageQuery { key, word_in_page }
}

fn bind(app: &mut App, key: TexturePageKey, index: u64) {
    let page = PageKey::from_sources(
        app.world().resource::<FixedPageStreamingSource>().sources(),
        PATH,
        index,
    );
    app.world_mut()
        .resource_mut::<FixedPageFeedback>()
        .bind(key, page)
        .unwrap();
}

fn queries(app: &mut App, queries: &[FixedPageQuery]) {
    app.world_mut()
        .resource_mut::<FixedPageFeedback>()
        .set_queries(queries)
        .unwrap();
}

fn tick(app: &mut App) {
    app.update();
    let world = &app.get_sub_app(RenderApp).unwrap().world;
    assert_eq!(world.resource::<FixedPageFeedbackGpu>().last_error, None);
    // Only the test waits. Production polls its one bounded capture asynchronously.
    assert!(world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime()
        .wait_idle());
}

fn until(app: &mut App, predicate: impl Fn(&App) -> bool) {
    for _ in 0..24 {
        tick(app);
        if predicate(app) {
            return;
        }
    }
    let feedback = app.world().resource::<FixedPageFeedback>();
    panic!(
        "feedback did not converge: {:?}, samples {:?}",
        feedback.last_error, feedback.last_samples
    );
}

fn hit(app: &App, key: TexturePageKey, word: u32, expected: u32) -> bool {
    app.world()
        .resource::<FixedPageFeedback>()
        .last_samples
        .iter()
        .any(|sample| {
            sample.query == query(key, word) && sample.slot != MISS && sample.value == expected
        })
}

fn slot(index: u64) -> FixedPageSlotKey {
    FixedPageSlotKey {
        path: PATH.into(),
        page_index: index,
    }
}

fn allocation(app: &App, index: u64, revision: u64) -> Option<PageAllocation> {
    app.get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<FixedPageStreamingGpu<WgpuInstance>>()
        .bridge()
        .allocation_for_slot(&slot(index), revision)
}

fn table(app: &App) -> &FixedPageFeedbackGpu {
    app.get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<FixedPageFeedbackGpu>()
}

fn page_id(app: &App, index: u64) -> PageId {
    let residency = app
        .world()
        .resource::<FixedPageStreamingSource>()
        .residency();
    residency
        .eviction_candidates()
        .into_iter()
        .find(|&page| residency.key(page).unwrap().page_index() == index)
        .unwrap()
}

// An independent downstream shader reads the live canonical table and both
// words of the actual physical page. Its GPU snapshot survives later table
// writes and slot reuse. No CPU payload is used to produce these six words.
struct AsyncPageConsumer {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
    mapped: Arc<Mutex<Option<bool>>>,
    submitted: bool,
}

impl AsyncPageConsumer {
    fn new(app: &App) -> Self {
        let world = &app.get_sub_app(RenderApp).unwrap().world;
        let runtime = world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        let device = runtime.device().wgpu_device();
        let pool = world
            .resource::<FixedPageStreamingGpu<WgpuInstance>>()
            .bridge()
            .pool();
        assert_eq!(pool.page_size(), 8);
        assert_eq!(table(app).entry_count(), 1);
        let physical = runtime.device().wgpu_buffer(pool.buffer());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("async-fixed-page-consumer"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
@group(0) @binding(0) var<storage, read> table: array<u32>;
@group(0) @binding(1) var<storage, read> pool: array<u32>;
@group(0) @binding(2) var<storage, read_write> snapshot: array<u32>;
@compute @workgroup_size(1)
fn main() {
    snapshot[0] = table[0];
    snapshot[1] = table[1];
    snapshot[2] = table[2];
    snapshot[3] = table[3];
    snapshot[4] = pool[table[3] * 2u];
    snapshot[5] = pool[table[3] * 2u + 1u];
}
"#
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("async-fixed-page-consumer"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("async-fixed-page-snapshot"),
            size: 24,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("async-fixed-page-readback"),
            size: 24,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("async-fixed-page-consumer"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: table(app).table_buffer().unwrap().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: physical.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        Self {
            pipeline,
            bind,
            output,
            staging,
            mapped: Arc::new(Mutex::new(None)),
            submitted: false,
        }
    }

    fn submit(&mut self, runtime: &prism_render_runtime::RenderRuntime<WgpuInstance>) {
        assert!(!self.submitted);
        let mut encoder = runtime.device().wgpu_device().create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("async-fixed-page-consumer"),
            },
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("async-fixed-page-consumer"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.staging, 0, 24);
        runtime.queue().wgpu_queue().submit([encoder.finish()]);
        let mapped = self.mapped.clone();
        self.staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *mapped.lock().unwrap() = Some(result.is_ok());
            });
        self.submitted = true;
    }

    fn snapshot(&self) -> Option<[u32; 6]> {
        let mapped = *self.mapped.lock().unwrap();
        let success = mapped?;
        assert!(success, "downstream GPU snapshot map failed");
        let bytes = self
            .staging
            .slice(..)
            .get_mapped_range()
            .expect("mapped snapshot");
        Some(core::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        }))
    }
}

#[derive(Resource)]
struct InFlightPageProbe {
    old: AsyncPageConsumer,
    old_allocation: PageAllocation,
    observed_retirement: bool,
}

fn submit_old_page_consumer(
    mut probe: ResMut<InFlightPageProbe>,
    runtime: Res<RenderRuntimeResource<WgpuInstance>>,
) {
    if !probe.old.submitted {
        probe.old.submit(runtime.runtime());
        // No poll, queue-idle wait, or per-submission wait occurs between
        // this submit and the source-replacement PrepareResources stage.
    }
}

fn observe_page_retirement(
    mut probe: ResMut<InFlightPageProbe>,
    gpu: Res<FixedPageStreamingGpu<WgpuInstance>>,
    feedback: Res<FixedPageFeedbackGpu>,
) {
    if probe.observed_retirement {
        return;
    }
    assert!(probe.old.submitted);
    let pool = gpu.bridge().pool();
    assert_eq!(pool.resident_page_count(), 0);
    assert_eq!(pool.pending_reclaim_page_count(), 1);
    assert_eq!(
        pool.free_page_count(),
        0,
        "unsignalled retirement cannot reuse the full pool"
    );
    assert!(gpu.bridge().allocation_for_slot(&slot(0), 1).is_none());
    assert_eq!(
        feedback.entry_count(),
        0,
        "retiring page is withheld from new consumers"
    );
    probe.observed_retirement = true;
}

#[test]
fn gpu_miss_drives_exact_range_read_persistent_table_and_actual_pool_consumer() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let reader = RangeReader::new(&[11, 12, 21, 22, 31, 32]);
    install(&mut app, reader.clone(), 2);
    let a = key(0xff01);
    let unknown = TexturePageKey { layer: 0x2346, ..a };
    bind(&mut app, a, 1);
    queries(&mut app, &[query(a, 0), query(a, 1), query(unknown, 0)]);
    tick(&mut app);
    assert!(reader.ranges().is_empty(), "no CPU-injected demand");
    assert_eq!(table(&app).entry_count(), 0);
    let persistent = table(&app).table_buffer().unwrap().clone();
    until(&mut app, |app| {
        app.world().resource::<FixedPageFeedback>().captures > 0
    });
    assert!(app
        .world()
        .resource::<FixedPageFeedback>()
        .last_samples
        .iter()
        .all(|sample| sample.slot == MISS));
    until(&mut app, |app| hit(app, a, 0, 21) && hit(app, a, 1, 22));
    assert_eq!(reader.ranges(), [(8, 8)]);
    assert_eq!(table(&app).entry_count(), 1);
    assert_eq!(table(&app).table_buffer().unwrap(), &persistent);
    let physical = allocation(&app, 1, 1).unwrap();
    let feedback = app.world().resource::<FixedPageFeedback>();
    assert!(feedback.unknown_misses > 0);
    assert_eq!(feedback.last_samples[0].slot, physical.first_page());
    assert!(
        app.world()
            .resource::<FixedPageStreamingSource>()
            .feedback_stats()
            .merged
            >= 1
    );

    // Change only the GPU pool. A subsequent shader result must observe it,
    // while the asset's resident CPU bytes still contain the original value.
    let runtime = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    runtime.queue().write_buffer(
        physical.buffer(),
        physical.offset_bytes(8) + 4,
        &0xdead_beefu32.to_le_bytes(),
    );
    until(&mut app, |app| hit(app, a, 1, 0xdead_beef));
    let page = page_id(&app, 1);
    assert_eq!(
        &app.world()
            .resource::<FixedPageStreamingSource>()
            .residency()
            .resident_bytes(page)
            .unwrap()[4..],
        &22u32.to_le_bytes()
    );

    let b = key(1);
    bind(&mut app, b, 2);
    let error = app
        .world_mut()
        .resource_mut::<FixedPageFeedback>()
        .set_queries(&[query(b, 0), query(a, 2)])
        .unwrap_err();
    assert!(matches!(error, FixedPageFeedbackError::InvalidConfig(_)));
    for _ in 0..4 {
        tick(&mut app);
    }
    assert_eq!(
        reader.ranges(),
        [(8, 8)],
        "invalid late query admits no partial workload"
    );
    queries(&mut app, &[query(b, 1)]);
    until(&mut app, |app| hit(app, b, 1, 32));
    assert_eq!(reader.ranges(), [(8, 8), (16, 8)]);
    assert_eq!(table(&app).entry_count(), 2);
    assert_eq!(table(&app).table_buffer().unwrap(), &persistent);
}

#[test]
fn full_physical_pool_withholds_mapping_then_eviction_fence_allows_recovery() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let reader = RangeReader::new(&[11, 12, 21, 22]);
    install(&mut app, reader.clone(), 1);
    let (a, b) = (key(0), key(1));
    bind(&mut app, a, 0);
    bind(&mut app, b, 1);
    queries(&mut app, &[query(a, 0)]);
    until(&mut app, |app| hit(app, a, 0, 11));
    let old = allocation(&app, 0, 1).unwrap();
    queries(&mut app, &[query(b, 0)]);
    until(&mut app, |app| {
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<FixedPageStreamingStats>()
            .upload_errors
            > 0
    });
    assert_eq!(allocation(&app, 0, 1), Some(old));
    assert_eq!(allocation(&app, 1, 1), None);
    assert_eq!(table(&app).entry_count(), 1);
    assert_eq!(reader.ranges(), [(0, 8), (8, 8)]);
    assert!(!app
        .world()
        .resource::<FixedPageFeedback>()
        .last_samples
        .iter()
        .any(|s| s.query.key == b && s.slot != MISS));

    queries(&mut app, &[]);
    for _ in 0..3 {
        tick(&mut app);
    }
    let evicted = page_id(&app, 0);
    app.world_mut()
        .resource_mut::<FixedPageStreamingSource>()
        .residency_mut()
        .evict(evicted)
        .unwrap();
    tick(&mut app);
    assert_eq!(allocation(&app, 0, 1), None);
    assert_eq!(allocation(&app, 1, 1), None);
    assert_eq!(table(&app).entry_count(), 0);
    let pool = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<FixedPageStreamingGpu<WgpuInstance>>()
        .bridge()
        .pool();
    assert_eq!(pool.pending_reclaim_page_count(), 1);
    assert_eq!(
        pool.free_page_count(),
        0,
        "retirement is not immediate reuse"
    );
    tick(&mut app);
    let replacement = allocation(&app, 1, 1).unwrap();
    assert_eq!(replacement.first_page(), old.first_page());
    assert_ne!(replacement.token(), old.token());
    assert_eq!(table(&app).entry_count(), 1);
    queries(&mut app, &[query(b, 0)]);
    until(&mut app, |app| hit(app, b, 0, 21));
    assert_eq!(reader.ranges(), [(0, 8), (8, 8)]);
}

#[test]
fn stale_capture_failed_io_and_late_release_cannot_publish_wrong_revision() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let reader = RangeReader::new(&[11, 12, 21, 22]);
    install(&mut app, reader.clone(), 3);
    let a = key(7);
    bind(&mut app, a, 0);
    queries(&mut app, &[query(a, 0)]);
    tick(&mut app); // Capture refers to page zero, but is not yet admitted.
    bind(&mut app, a, 1);
    tick(&mut app);
    tick(&mut app);
    assert!(reader.ranges().is_empty());
    assert_eq!(
        app.world().resource::<FixedPageFeedback>().last_error,
        Some(FixedPageFeedbackError::StaleCapture)
    );
    until(&mut app, |app| hit(app, a, 0, 21));
    assert_eq!(reader.ranges(), [(8, 8)]);
    let old = allocation(&app, 1, 1).unwrap();
    let persistent = table(&app).table_buffer().unwrap().clone();

    let newer = RangeReader::new(&[61, 62, 71, 72]);
    newer.fail.store(true, Ordering::SeqCst);
    app.world_mut().insert_resource(source(newer.clone(), 2));
    bind(&mut app, a, 1);
    tick(&mut app);
    assert_eq!(table(&app).entry_count(), 0, "old revision is withheld");
    assert_eq!(allocation(&app, 1, 1), None);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<FixedPageStreamingGpu<WgpuInstance>>()
            .bridge()
            .pool()
            .pending_reclaim_page_count(),
        1
    );
    until(&mut app, |app| {
        app.world().resource::<FixedPageStreamingStats>().io_errors > 0
    });
    assert_eq!(table(&app).entry_count(), 0);
    assert_eq!(
        allocation(&app, 1, 1),
        None,
        "source replacement retires the previous source even when new I/O fails"
    );
    assert_eq!(allocation(&app, 1, 2), None);
    newer.fail.store(false, Ordering::SeqCst);
    until(&mut app, |app| allocation(app, 1, 2).is_some());
    let new = allocation(&app, 1, 2).unwrap();
    assert_ne!(new.token(), old.token());
    assert_eq!(allocation(&app, 1, 1), None);
    assert_eq!(table(&app).entry_count(), 1);
    assert_eq!(table(&app).table_buffer().unwrap(), &persistent);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<FixedPageStreamingGpu<WgpuInstance>>()
            .bridge()
            .pool()
            .pending_reclaim_page_count(),
        0
    );
    until(&mut app, |app| hit(app, a, 0, 71));

    // Use the replacement's actual CPU ID: the stale revision must protect
    // it even when a replaced source has reused the original page identity.
    let current_page = page_id(&app, 1);
    let render = app.sub_app_mut(RenderApp).unwrap();
    render
        .world
        .resource_mut::<FixedPageRenderQueue>()
        .push_release(FixedPageReleasePayload {
            page: current_page,
            slot: slot(1),
            revision: 1,
        });
    tick(&mut app);
    let stats = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<FixedPageStreamingStats>();
    assert_eq!(stats.upload_errors, 1);
    assert_eq!(
        stats.last_upload_error,
        Some(PageResidencyBridgeError::StaleRevision {
            current: 2,
            incoming: 1
        })
    );
    assert_eq!(allocation(&app, 1, 2), Some(new));
    assert_eq!(table(&app).entry_count(), 1);
}

#[test]
fn independent_same_revision_source_reuses_full_pool_without_old_hits_or_orphans() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let reader = RangeReader::new(&[11, 12, 21, 22]);
    install(&mut app, reader.clone(), 1);
    let a = key(31);
    bind(&mut app, a, 0);
    queries(&mut app, &[query(a, 0)]);
    until(&mut app, |app| hit(app, a, 0, 11));
    let old = allocation(&app, 0, 1).unwrap();
    let old_id = page_id(&app, 0);
    tick(&mut app);
    let replacement = RangeReader::new(&[101, 102, 201, 202]);
    // Independent source tables both have local revision one.
    app.world_mut()
        .insert_resource(source(replacement.clone(), 1));
    bind(&mut app, a, 1);
    tick(&mut app);
    assert_eq!(allocation(&app, 0, 1), None);
    assert_eq!(table(&app).entry_count(), 0);
    assert!(
        replacement.ranges().is_empty(),
        "late old capture is not a new-source demand"
    );
    assert!(app
        .world()
        .resource::<FixedPageFeedback>()
        .last_samples
        .is_empty());
    let pool = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<FixedPageStreamingGpu<WgpuInstance>>()
        .bridge()
        .pool();
    assert_eq!(pool.pending_reclaim_page_count(), 1);
    assert_eq!(pool.free_page_count(), 0);
    until(&mut app, |app| hit(app, a, 0, 201));
    let new = allocation(&app, 1, 1).unwrap();
    assert_eq!(page_id(&app, 1), old_id);
    assert_eq!(new.first_page(), old.first_page());
    assert_ne!(new.token(), old.token());
    assert_eq!(replacement.ranges(), [(8, 8)]);
    let pool = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<FixedPageStreamingGpu<WgpuInstance>>()
        .bridge()
        .pool();
    assert_eq!(pool.resident_page_count(), 1);
    assert_eq!(pool.pending_reclaim_page_count(), 0);
    assert_eq!(pool.free_page_count(), 0);
    assert_eq!(table(&app).entry_count(), 1);
}

#[test]
fn asynchronous_old_consumer_survives_source_replacement_and_full_pool_retirement() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let reader = RangeReader::new(&[11, 12, 21, 22]);
    install(&mut app, reader.clone(), 1);
    let old_key = key(51);
    bind(&mut app, old_key, 0);
    queries(&mut app, &[query(old_key, 0)]);
    until(&mut app, |app| hit(app, old_key, 0, 11));
    // Idle waits are permitted only in the initial demand/load fixture. The
    // consumer is not submitted until the replacement frame starts below.
    let old_allocation = allocation(&app, 0, 1).unwrap();
    let old_page = page_id(&app, 0);
    let persistent = table(&app).table_buffer().unwrap().clone();
    let old_consumer = AsyncPageConsumer::new(&app);
    {
        let render = app.sub_app_mut(RenderApp).unwrap();
        render.world.insert_resource(InFlightPageProbe {
            old: old_consumer,
            old_allocation,
            observed_retirement: false,
        });
        let schedule = render
            .world
            .resource_mut::<Schedules>()
            .get_mut(Render)
            .unwrap();
        // This consumer is intentionally submitted after extract but before
        // physical retirement/table publication. Cleanup therefore covers its
        // native submission even if no tracked frame includes that submission.
        schedule.add_systems(submit_old_page_consumer.in_set(RenderSystems::PrepareAssets));
        schedule.add_systems(observe_page_retirement.in_set(RenderSystems::PrepareResourcesFlush));
    }
    let replacement = RangeReader::new(&[101, 102, 201, 202]);
    app.world_mut()
        .insert_resource(source(replacement.clone(), 1));
    let new_key = key(52);
    app.world_mut()
        .resource_mut::<FixedPageFeedback>()
        .unbind(old_key)
        .unwrap();
    bind(&mut app, new_key, 1);
    queries(&mut app, &[query(new_key, 1)]);

    // app.update drives the actual production completion machinery. No tick,
    // wait_idle, or wait_for_submission is used after the old consumer submit.
    app.update();
    {
        let world = &app.get_sub_app(RenderApp).unwrap().world;
        let probe = world.resource::<InFlightPageProbe>();
        assert!(probe.old.submitted && probe.observed_retirement);
        assert_eq!(probe.old_allocation, old_allocation);
        assert_eq!(world.resource::<FixedPageFeedbackGpu>().last_error, None);
    }
    assert!(
        replacement.ranges().is_empty(),
        "late old feedback cannot demand new-source bytes"
    );
    assert!(app
        .world()
        .resource::<FixedPageFeedback>()
        .last_samples
        .is_empty());

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        app.update();
        let world = &app.get_sub_app(RenderApp).unwrap().world;
        let runtime = world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        runtime
            .device()
            .wgpu_device()
            .poll(wgpu::PollType::Poll)
            .expect("nonblocking progress poll");
        assert_eq!(world.resource::<FixedPageFeedbackGpu>().last_error, None);
        let old_done = world
            .resource::<InFlightPageProbe>()
            .old
            .snapshot()
            .is_some();
        if old_done && hit(&app, new_key, 1, 202) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "asynchronous replacement did not converge"
        );
        std::thread::yield_now();
    }
    let new_allocation = allocation(&app, 1, 1).unwrap();
    assert_eq!(
        page_id(&app, 1),
        old_page,
        "independent sources reuse CPU identity"
    );
    assert_eq!(new_allocation.first_page(), old_allocation.first_page());
    assert_ne!(new_allocation.token(), old_allocation.token());
    assert_eq!(table(&app).table_buffer().unwrap(), &persistent);

    // Read back the old snapshot only after the same physical slot holds the
    // new source, then independently sample the current live table and pool.
    let old_snapshot = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<InFlightPageProbe>()
        .old
        .snapshot()
        .unwrap();
    let mut new_consumer = AsyncPageConsumer::new(&app);
    new_consumer.submit(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime(),
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let new_snapshot = loop {
        let runtime = app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        runtime
            .device()
            .wgpu_device()
            .poll(wgpu::PollType::Poll)
            .expect("nonblocking consumer poll");
        if let Some(snapshot) = new_consumer.snapshot() {
            break snapshot;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "downstream consumer map timed out"
        );
        std::thread::yield_now();
    };
    let [a, b, c] = GpuPageTable::compare_words(old_key);
    assert_eq!(old_snapshot, [a, b, c, old_allocation.first_page(), 11, 12]);
    let [a, b, c] = GpuPageTable::compare_words(new_key);
    assert_eq!(
        new_snapshot,
        [a, b, c, new_allocation.first_page(), 201, 202]
    );
    let pool = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<FixedPageStreamingGpu<WgpuInstance>>()
        .bridge()
        .pool();
    assert_eq!(pool.resident_page_count(), 1);
    assert_eq!(pool.pending_reclaim_page_count(), 0);
    assert_eq!(pool.free_page_count(), 0);
    assert_eq!(reader.ranges(), [(0, 8)]);
    assert_eq!(replacement.ranges(), [(8, 8)]);
}

#[test]
fn destroyed_device_recovery_replays_resident_pool_and_downstream_shader_without_io() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let reader = RangeReader::new(&[51, 52]);
    install(&mut app, reader.clone(), 1);
    let a = key(41);
    bind(&mut app, a, 0);
    queries(&mut app, &[query(a, 1)]);
    until(&mut app, |app| hit(app, a, 1, 52));
    let runtime = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    let generation = runtime.device_generation();
    let old_device = runtime.device_handle();
    old_device.wgpu_device().destroy();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let runtime = app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        if runtime.device_lost().is_some() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "device-loss callback timed out"
        );
        let _ = old_device.wgpu_device().poll(wgpu::PollType::Poll);
        std::thread::yield_now();
    }
    let mut recovered = false;
    for _ in 0..32 {
        app.update();
        let render = app.get_sub_app(RenderApp).unwrap();
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        if runtime.device_generation() > generation && runtime.device_lost().is_none() {
            assert!(runtime.wait_idle());
            // A rebuilt publication may be withheld for one extract handshake.
            let feedback = render.world.resource::<FixedPageFeedbackGpu>();
            if feedback.last_error.is_some() {
                assert_eq!(feedback.entry_count(), 0);
                assert!(feedback.table_buffer().is_none());
            } else if feedback.entry_count() == 1 {
                recovered = true;
                break;
            }
        }
    }
    assert!(recovered, "native fixed-page publication did not recover");
    // Discard any pre-loss CPU sample: require a new completed GPU consumer.
    app.world_mut()
        .resource_mut::<FixedPageFeedback>()
        .last_samples
        .clear();
    until(&mut app, |app| hit(app, a, 1, 52));
    assert_eq!(
        reader.ranges(),
        [(0, 8)],
        "resident replay performs no new asset I/O"
    );
    assert_eq!(table(&app).entry_count(), 1);
    assert!(allocation(&app, 0, 1).is_some());
}

#[test]
fn registration_rejects_budget_and_device_limits_before_installing_stream() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let reader = RangeReader::new(&[11, 12]);
    let config = FixedPageStreamingConfig::new(FixedPagePoolDescriptor::new(
        8,
        1,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    let budget = FixedPageFeedbackConfig {
        max_bindings: 1,
        max_queries: 1,
        max_device_bytes: 71,
    };
    // 8 pool + 16 table + 16 query + 8 output + 8 staging + 16 uniform = 72.
    assert!(register_fixed_page_feedback(
        &mut app,
        source(reader.clone(), 1),
        config.clone(),
        budget
    )
    .is_err());
    assert!(app.world().get_resource::<FixedPageFeedback>().is_none());
    assert!(app
        .world()
        .get_resource::<FixedPageStreamingSource>()
        .is_none());
    let limit = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime()
        .device()
        .wgpu_device()
        .limits()
        .max_storage_buffer_binding_size;
    let too_many = FixedPageFeedbackConfig {
        max_bindings: limit as usize / 16 + 1,
        max_queries: 1,
        max_device_bytes: u64::MAX,
    };
    assert!(
        register_fixed_page_feedback(&mut app, source(reader.clone(), 1), config, too_many)
            .is_err()
    );
    assert!(app
        .world()
        .get_resource::<FixedPageStreamingSource>()
        .is_none());
    install(&mut app, reader, 1);
    bind(&mut app, key(0), 0);
    queries(&mut app, &[query(key(0), 0)]);
    until(&mut app, |app| hit(app, key(0), 0, 11));
}
