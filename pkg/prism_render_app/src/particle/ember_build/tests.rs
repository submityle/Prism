use super::*;
use prism_render_architecture::particle::attributes::AttributeLayoutPlan;
use prism_render_architecture::particle::authoring::{
    RendererConfig, RendererConfigId, SerializationFormat, ShadingSettings,
};
use prism_render_architecture::particle::compiler::CompiledDispatch;
use prism_render_architecture::particle::modules::ResourceDecl;
use prism_render_architecture::particle::{EmberShadingModel, IterationDomain};
use prism_render_driver as rhi;
use prism_render_driver_null::{NullAdapter, NullDevice, NullInstance, NullQueue, NullSurface};
use std::time::{Duration, Instant};

// Tests sharing the process-wide worker gate serialize their own schedulers.
static SCHEDULER_TEST: Mutex<()> = Mutex::new(());
const HANDLE: EmberAssetHandle = EmberAssetHandle(7);

fn device() -> Arc<NullDevice> {
    Arc::new(NullDevice::new_with_capabilities(rhi::DeviceCapabilities {
        backend: rhi::Backend::Noop,
        features: rhi::Features::NONE,
        limits: rhi::Limits::baseline(),
    }))
}

fn input(revision: u64) -> EmberRenderAsset {
    EmberRenderAsset {
        asset_revision: EmberAssetRevision::from_value(revision),
        graph: GraphAssetRef(1),
        graph_revision: Some(EmberAssetRevision::from_value(revision)),
        asset: Arc::new(EmberAsset {
            format_version: 1,
            graph: GraphAssetRef(1),
            params: Vec::new(),
            renderer_config: RendererConfig {
                id: RendererConfigId(0),
                kind: prism_render_architecture::particle::authoring::RendererKind::Sprite,
                writes_motion_vectors: false,
            },
            shading: ShadingSettings {
                model: EmberShadingModel::Unlit,
                receive_shadows: false,
                cast_shadows: false,
            },
            format: SerializationFormat::Binary,
        }),
        compiled: Some(Arc::new(CompiledGraph {
            source: String::from("@compute @workgroup_size(64) fn main() {}"),
            stage_order: vec![0],
            entry_points: vec![String::from("main")],
            dispatches: vec![CompiledDispatch {
                stage_index: 0,
                domain: IterationDomain::PerParticle,
                default_count: 1,
                iterations: 1,
                entry_point: String::from("main"),
            }],
            bindings: vec![ResourceDecl::buffer("ember_dispatch_counts", 1, 0)],
            parameter_blocks: Vec::new(),
            attribute_layout: AttributeLayoutPlan::build(0, &[]),
            attribute_bindings: Vec::new(),
        })),
        runtime_values: Arc::new(Vec::new()),
        stage_counts: Arc::new(Vec::new()),
        attribute_bytes: Arc::new(Vec::new()),
    }
}

fn extracted(value: EmberRenderAsset) -> ExtractedEmberRenderAssets {
    ExtractedEmberRenderAssets {
        entries: BTreeMap::from([(HANDLE, value)]),
    }
}

fn request(value: &EmberRenderAsset) -> BuildRequest {
    BuildRequest::new(value, &ExtractedEmberExternalGpuResources::default(), 1)
        .expect("fixture has no external bindings")
}

type Completion = Box<dyn FnOnce() + Send>;

struct DelayedQueue {
    render_thread: std::thread::ThreadId,
    writes: Mutex<Vec<(BufferId, u64, Vec<u8>)>>,
    callbacks: Mutex<Vec<Completion>>,
    fail_upload: AtomicBool,
    fail_submit: AtomicBool,
    fail_completion: AtomicBool,
    flushes: Mutex<usize>,
}

impl DelayedQueue {
    fn new() -> Self {
        Self {
            render_thread: std::thread::current().id(),
            writes: Mutex::new(Vec::new()),
            callbacks: Mutex::new(Vec::new()),
            fail_upload: AtomicBool::new(false),
            fail_submit: AtomicBool::new(false),
            fail_completion: AtomicBool::new(false),
            flushes: Mutex::new(0),
        }
    }

    fn complete(&self) {
        let callbacks = core::mem::take(&mut *self.callbacks.lock().unwrap());
        for callback in callbacks {
            callback();
        }
    }
}

impl RenderQueue for DelayedQueue {
    fn write_buffer(&self, buffer: BufferId, offset: u64, bytes: &[u8]) {
        assert_eq!(
            std::thread::current().id(),
            self.render_thread,
            "only render-thread publication may touch the real queue"
        );
        assert!(
            !self.fail_upload.load(Ordering::Acquire),
            "injected queue failure"
        );
        self.writes
            .lock()
            .unwrap()
            .push((buffer, offset, bytes.to_vec()));
    }
    fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {
        panic!("graph materializer must not upload textures");
    }
    fn submit(&self, commands: &[CommandBuffer]) {
        assert!(
            commands.is_empty(),
            "prepare may only flush retirement uploads, never submit graph commands"
        );
        assert!(
            !self.fail_submit.load(Ordering::Acquire),
            "injected flush failure"
        );
        *self.flushes.lock().unwrap() += 1;
    }
}

impl FrameSync for DelayedQueue {
    fn submit_tracked(&self, _: &[CommandBuffer]) -> rhi::CompletionToken {
        Box::new(())
    }
    fn wait_for(&self, _: &(dyn core::any::Any + Send + Sync)) -> bool {
        self.callbacks.lock().unwrap().is_empty()
    }
    fn wait_idle(&self) -> bool {
        self.callbacks.lock().unwrap().is_empty()
    }
    fn on_submitted_work_done(&self, callback: Completion) {
        assert!(
            !self.fail_completion.load(Ordering::Acquire),
            "injected completion registration failure"
        );
        self.callbacks.lock().unwrap().push(callback);
    }
}

fn pump_until(
    registry: &mut EmberGpuAssetRegistry,
    values: &ExtractedEmberRenderAssets,
    external: &ExtractedEmberExternalGpuResources,
    device: &Arc<NullDevice>,
    queue: &DelayedQueue,
    ready: impl Fn(&EmberGpuAssetRegistry) -> bool,
) -> EmberPrepareStatus {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut status = EmberPrepareStatus::default();
    loop {
        prepare(
            registry,
            values,
            external,
            &mut status,
            device.clone(),
            queue,
            1,
        );
        if ready(registry) {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "bounded worker did not make progress"
        );
        std::thread::yield_now();
    }
}

// Install an already completed real GPU product to test publication ordering
// deterministically, without racing the platform's thread scheduling.
fn completed(registry: &mut EmberGpuAssetRegistry, product: Materialized) {
    let handle = HANDLE;
    let key = product.request.key.clone();
    registry
        .builds
        .request(handle, product.request.clone())
        .unwrap();
    registry.builds.slots.get_mut(&handle).unwrap().phase = BuildPhase::Running;
    let (sender, receiver) = mpsc::sync_channel(1);
    assert!(sender.send(Ok(product)).is_ok());
    drop(sender);
    registry.builds.active = Some(ActiveBuild {
        handle,
        key,
        receiver: Mutex::new(receiver),
        thread: std::thread::Builder::new()
            .spawn(|| {})
            .expect("test join handle"),
    });
}

#[test]
fn materialization_stages_defaults_and_drop_releases_all_owned_ids() {
    let device = device();
    let product = materialize(
        device.clone(),
        request(&input(1)),
        Arc::new(AtomicBool::new(true)),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    assert!(product.state.compute_pipeline(0).is_some());
    assert_eq!(product.uploads.len(), 1);
    assert_eq!(product.uploads[0].2, 1u32.to_le_bytes());
    assert!(device.live_resource_count() > 0);
    drop(product);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn constructor_unwind_rolls_back_buffers_before_a_state_exists() {
    struct PanicUploads;
    impl RenderQueue for PanicUploads {
        fn write_buffer(&self, _: BufferId, _: u64, _: &[u8]) {
            panic!("upload fault");
        }
        fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {
            panic!("unexpected");
        }
        fn submit(&self, _: &[CommandBuffer]) {
            panic!("unexpected");
        }
    }
    let device = device();
    let graph = input(1).compiled.unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        CompiledGraphGpuState::new(
            &*device,
            &PanicUploads,
            &graph,
            &CompiledGraphGpuResourceRegistry::new(),
        )
    }));
    assert!(result.is_err());
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn admission_is_bounded_deduplicated_latest_only_and_rejects_rollbacks() {
    let mut scheduler = EmberBuildScheduler::default();
    for index in 0..CAPACITY {
        scheduler
            .request(EmberAssetHandle(index as u32), request(&input(1)))
            .unwrap();
    }
    assert!(scheduler
        .request(EmberAssetHandle(CAPACITY as u32), request(&input(1)))
        .is_err());
    let slot = scheduler.slots.get_mut(&HANDLE).unwrap();
    slot.phase = BuildPhase::Resident;
    scheduler.request(HANDLE, request(&input(1))).unwrap();
    assert!(matches!(
        scheduler.slots[&HANDLE].phase,
        BuildPhase::Resident
    ));
    scheduler.request(HANDLE, request(&input(3))).unwrap();
    scheduler.request(HANDLE, request(&input(4))).unwrap();
    assert!(scheduler.request(HANDLE, request(&input(2))).is_err());
    assert_eq!(scheduler.slots.len(), CAPACITY);
    assert_eq!(
        scheduler.slots[&HANDLE].request.key.revision,
        EmberAssetRevision::from_value(4)
    );
    assert!(matches!(scheduler.slots[&HANDLE].phase, BuildPhase::Queued));
}

fn with_external(value: &mut EmberRenderAsset) {
    Arc::make_mut(value.compiled.as_mut().unwrap())
        .bindings
        .push(ResourceDecl::buffer("field", 0, 0));
}

fn external_binding(buffer: BufferId, revision: u64) -> CompiledGraphGpuBinding {
    CompiledGraphGpuBinding {
        slot: CompiledGraphGpuResourceSlot::new(0, 0),
        revision: CompiledGraphGpuRevision::from_value(revision),
        resource: CompiledGraphGpuExternalResource::StorageBuffer {
            buffer,
            size: Some(16),
        },
    }
}

fn external(
    binding: CompiledGraphGpuBinding,
    generation: u64,
    owner: Arc<dyn core::any::Any + Send + Sync>,
) -> ExtractedEmberExternalGpuResources {
    let mut resources = ExtractedEmberExternalGpuResources::default();
    resources.registry.insert_exact_revision(binding).unwrap();
    resources.owner_leases.insert(
        binding.slot,
        ExternalOwnerLease {
            binding,
            device_generation: generation,
            _owner: owner,
        },
    );
    resources
}

#[test]
fn external_gate_requires_exact_ids_revision_generation_and_ignores_unrelated_slots() {
    let mut value = input(1);
    let binding = external_binding(BufferId::from_parts(1, 1), 4);
    let mut resources = external(binding, 1, Arc::new(()));
    // This publication is unused; it must neither require a lease nor affect a key.
    resources
        .registry
        .set_storage_buffer(
            CompiledGraphGpuResourceSlot::new(3, 7),
            BufferId::from_parts(9, 1),
            Some(16),
        )
        .unwrap();
    assert!(BuildRequest::new(&value, &resources, 1)
        .unwrap()
        .key
        .external
        .is_empty());
    with_external(&mut value);
    assert_eq!(
        BuildRequest::new(&value, &resources, 1)
            .unwrap()
            .key
            .external,
        vec![binding]
    );
    assert!(BuildRequest::new(&value, &resources, 2).is_err());
    let lease = resources.owner_leases.get_mut(&binding.slot).unwrap();
    lease.binding.resource = CompiledGraphGpuExternalResource::StorageBuffer {
        buffer: BufferId::from_parts(2, 1),
        size: Some(16),
    };
    assert!(BuildRequest::new(&value, &resources, 1).is_err());
    resources.owner_leases.clear();
    assert!(BuildRequest::new(&value, &resources, 1).is_err());
}

#[test]
fn external_revisions_cannot_roll_back_or_alias_ids_even_for_a_newer_graph() {
    let mut value = input(1);
    with_external(&mut value);
    let binding = external_binding(BufferId::from_parts(1, 1), 4);
    let mut scheduler = EmberBuildScheduler::default();
    scheduler
        .request(
            HANDLE,
            BuildRequest::new(&value, &external(binding, 1, Arc::new(())), 1).unwrap(),
        )
        .unwrap();
    value.graph_revision = Some(EmberAssetRevision::from_value(2));
    for incoming in [
        external_binding(BufferId::from_parts(2, 1), 3),
        external_binding(BufferId::from_parts(2, 1), 4),
    ] {
        let request = BuildRequest::new(&value, &external(incoming, 1, Arc::new(())), 1).unwrap();
        assert!(scheduler.request(HANDLE, request).is_err());
    }
    scheduler
        .request(
            HANDLE,
            BuildRequest::new(
                &value,
                &external(
                    external_binding(BufferId::from_parts(2, 1), 5),
                    1,
                    Arc::new(()),
                ),
                1,
            )
            .unwrap(),
        )
        .unwrap();
}

#[test]
fn extraction_drops_lease_on_exact_binding_republication() {
    let mut main = World::new();
    let mut resources = EmberExternalGpuResources::new();
    let slot = CompiledGraphGpuResourceSlot::new(0, 0);
    let revision = resources
        .registry_mut()
        .set_storage_buffer(slot, BufferId::from_parts(1, 1), Some(16))
        .unwrap();
    assert!(resources.set_owner_lease(slot, revision, 1, Arc::new(())));
    assert!(!resources.set_owner_lease(
        slot,
        CompiledGraphGpuRevision::from_value(0),
        1,
        Arc::new(())
    ));
    main.insert_resource(resources);
    let mut render = World::new();
    extract_ember_external_gpu_resources(&mut main, &mut render);
    assert_eq!(
        render
            .resource::<ExtractedEmberExternalGpuResources>()
            .owner_leases
            .len(),
        1
    );
    main.resource_mut::<EmberExternalGpuResources>()
        .registry_mut()
        .set_storage_buffer(slot, BufferId::from_parts(1, 1), Some(16))
        .unwrap();
    extract_ember_external_gpu_resources(&mut main, &mut render);
    assert!(render
        .resource::<ExtractedEmberExternalGpuResources>()
        .owner_leases
        .is_empty());
}

#[test]
fn async_replacement_failure_preserves_pipeline_and_success_waits_for_completion() {
    let _serial = SCHEDULER_TEST
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let device = device();
    let queue = DelayedQueue::new();
    let external = ExtractedEmberExternalGpuResources::default();
    let mut registry = EmberGpuAssetRegistry::default();
    let values = extracted(input(1));
    let status = pump_until(
        &mut registry,
        &values,
        &external,
        &device,
        &queue,
        |registry| registry.graph_revision(HANDLE) == Some(EmberAssetRevision::from_value(1)),
    );
    assert!(!status.fatal);
    assert_eq!(status.updated_graphs, 1);
    let pipeline = registry.state(HANDLE).unwrap().compute_pipeline(0);
    let one_state = device.live_resource_count();
    assert_eq!(
        queue.writes.lock().unwrap().len(),
        2,
        "defaults and runtime upload occur once"
    );

    let mut params_only = input(1);
    params_only.asset_revision = EmberAssetRevision::from_value(2);
    params_only.stage_counts = Arc::new(vec![8]);
    let mut status = EmberPrepareStatus::default();
    prepare(
        &mut registry,
        &extracted(params_only),
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(registry.builds.active.is_none());
    assert_eq!(
        registry.state(HANDLE).unwrap().compute_pipeline(0),
        pipeline
    );
    assert_eq!(registry.entries[&HANDLE].stage_counts, vec![8]);

    let mut invalid = input(2);
    Arc::make_mut(invalid.compiled.as_mut().unwrap())
        .entry_points
        .clear();
    let mut status = pump_until(
        &mut registry,
        &extracted(invalid),
        &external,
        &device,
        &queue,
        |registry| matches!(registry.builds.slots[&HANDLE].phase, BuildPhase::Failed(_)),
    );
    assert!(!status.fatal);
    assert_eq!(status.outcome, EmberPrepareOutcome::PreservedPrevious);
    assert_eq!(
        registry.state(HANDLE).unwrap().compute_pipeline(0),
        pipeline
    );
    assert_eq!(device.live_resource_count(), one_state);

    pump_until(
        &mut registry,
        &extracted(input(3)),
        &external,
        &device,
        &queue,
        |registry| registry.graph_revision(HANDLE) == Some(EmberAssetRevision::from_value(3)),
    );
    assert_ne!(
        registry.state(HANDLE).unwrap().compute_pipeline(0),
        pipeline
    );
    assert_eq!(device.live_resource_count(), one_state * 2);
    assert_eq!(registry.builds.retired.len(), 1);
    queue.complete();
    assert_eq!(
        device.live_resource_count(),
        one_state * 2,
        "callback must only signal"
    );
    prepare(
        &mut registry,
        &extracted(input(3)),
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(device.live_resource_count(), one_state);
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(registry.compute_pass_count(), 0);
    assert_eq!(device.live_resource_count(), one_state);
    queue.complete();
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(device.live_resource_count(), 0);
    registry.destroy(&*device);
}

#[test]
fn a_completed_obsolete_result_never_publishes_even_for_one_frame() {
    let _serial = SCHEDULER_TEST
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let device = device();
    let queue = DelayedQueue::new();
    let mut registry = EmberGpuAssetRegistry::default();
    let product = materialize(
        device.clone(),
        request(&input(1)),
        registry.builds.allowed.clone(),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    let mut status = EmberPrepareStatus::default();
    prepare(
        &mut registry,
        &extracted(input(2)),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(registry.graph_revision(HANDLE), None);
    assert!(queue.writes.lock().unwrap().is_empty());
    assert_eq!(
        registry.builds.slots[&HANDLE].request.key.revision,
        EmberAssetRevision::from_value(2)
    );
    registry.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn invalid_latest_input_blocks_a_ready_result_without_losing_revision_watermark() {
    let device = device();
    let mut registry = EmberGpuAssetRegistry::default();
    let product = materialize(
        device.clone(),
        request(&input(3)),
        registry.builds.allowed.clone(),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    let mut missing = input(4);
    missing.compiled = None;
    let mut status = EmberPrepareStatus::default();
    prepare(
        &mut registry,
        &extracted(missing),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &NullQueue::new(),
        1,
    );
    assert!(status.fatal);
    assert_eq!(
        status.error_kind,
        Some(EmberPrepareErrorKind::GraphUnavailable)
    );
    assert!(matches!(
        registry.builds.slots[&HANDLE].phase,
        BuildPhase::Blocked
    ));
    assert!(registry.builds.request(HANDLE, request(&input(2))).is_err());
    assert!(
        registry.builds.request(HANDLE, request(&input(3))).is_err(),
        "even the last valid variant predates the invalid latest publication"
    );
    let mut stale_graph = input(4);
    stale_graph.graph_revision = Some(EmberAssetRevision::from_value(3));
    assert!(registry
        .builds
        .request(HANDLE, request(&stale_graph))
        .is_err());
    registry.builds.request(HANDLE, request(&input(4))).unwrap();
    assert!(matches!(
        registry.builds.slots[&HANDLE].phase,
        BuildPhase::Queued
    ));
    assert_eq!(device.live_resource_count(), 0);
    registry.destroy(&*device);
}

#[test]
fn invalid_first_publication_keeps_a_bounded_watermark_before_any_build() {
    let device = device();
    let mut registry = EmberGpuAssetRegistry::default();
    let mut status = EmberPrepareStatus::default();
    let external = ExtractedEmberExternalGpuResources::default();
    let mut invalid = input(4);
    invalid.compiled = None;
    prepare(
        &mut registry,
        &extracted(invalid.clone()),
        &external,
        &mut status,
        device.clone(),
        &NullQueue::new(),
        1,
    );
    assert!(status.fatal);
    assert!(registry.builds.slots.is_empty());
    assert!(registry.builds.request(HANDLE, request(&input(3))).is_err());
    assert!(registry
        .builds
        .observe(HANDLE, &input(3), &external)
        .is_err());
    registry.builds.request(HANDLE, request(&input(4))).unwrap();
    for index in 0..CAPACITY - 1 {
        registry
            .builds
            .observe(EmberAssetHandle(100 + index as u32), &invalid, &external)
            .unwrap();
    }
    assert!(registry
        .builds
        .observe(EmberAssetHandle(999), &invalid, &external)
        .is_err());
    assert!(registry
        .builds
        .request(EmberAssetHandle(999), request(&input(4)))
        .is_err());
    assert_eq!(device.live_resource_count(), 0);
    registry.destroy(&*device);
}

#[test]
fn missing_owner_lease_does_not_erase_a_newer_external_publication() {
    let mut scheduler = EmberBuildScheduler::default();
    let mut value = input(1);
    with_external(&mut value);
    let binding = external_binding(BufferId::from_parts(1, 1), 9);
    let mut resources = external(binding, 1, Arc::new(()));
    resources.owner_leases.clear();
    scheduler.observe(HANDLE, &value, &resources).unwrap();
    assert!(BuildRequest::new(&value, &resources, 1).is_err());
    // A temporary missing resource must not clear its revision watermark.
    scheduler
        .observe(
            HANDLE,
            &value,
            &ExtractedEmberExternalGpuResources::default(),
        )
        .unwrap();
    for stale in [
        external_binding(BufferId::from_parts(2, 1), 8),
        external_binding(BufferId::from_parts(2, 1), 9),
    ] {
        let resources = external(stale, 1, Arc::new(()));
        assert!(scheduler.observe(HANDLE, &value, &resources).is_err());
        let request = BuildRequest::new(&value, &resources, 1).unwrap();
        assert!(scheduler.request(HANDLE, request).is_err());
    }
    let resources = external(binding, 1, Arc::new(()));
    scheduler.observe(HANDLE, &value, &resources).unwrap();
    scheduler
        .request(HANDLE, BuildRequest::new(&value, &resources, 1).unwrap())
        .unwrap();
    scheduler.shutdown();
}

#[test]
fn invalid_runtime_update_leaves_resident_counts_and_queue_untouched() {
    let device = device();
    let queue = DelayedQueue::new();
    let product = materialize(
        device.clone(),
        request(&input(1)),
        Arc::new(AtomicBool::new(true)),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    let mut resident = entry(product);
    prepare_entry(&mut resident, &queue, &input(1)).unwrap();
    let writes = queue.writes.lock().unwrap().len();
    let pipeline = resident.state.compute_pipeline(0);
    let mut malformed = input(1);
    malformed.stage_counts = Arc::new(vec![1, 2]);
    assert!(prepare_entry(&mut resident, &queue, &malformed).is_err());
    assert_eq!(resident.stage_counts, vec![1]);
    malformed.stage_counts = Arc::new(vec![8]);
    malformed.attribute_bytes = Arc::new(vec![0; 4]);
    assert!(prepare_entry(&mut resident, &queue, &malformed).is_err());
    assert_eq!(
        queue.writes.lock().unwrap().len(),
        writes,
        "a later validation failure must not flush staged count updates"
    );
    assert_eq!(resident.stage_counts, vec![1]);
    assert_eq!(resident.state.compute_pipeline(0), pipeline);
    drop(resident);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn cancelled_completed_result_destroys_without_the_render_queue() {
    let device = device();
    let (sender, receiver) = mpsc::sync_channel(1);
    let worker_device = device.clone();
    let thread = std::thread::Builder::new()
        .spawn(move || {
            let result = materialize(
                worker_device,
                request(&input(1)),
                Arc::new(AtomicBool::new(true)),
            );
            let _ = sender.send(result);
        })
        .expect("test worker");
    drop(receiver);
    thread.join().expect("cancellation must not panic");
    assert_eq!(device.live_resource_count(), 0);
}

struct BufferOwner {
    device: Arc<NullDevice>,
    buffer: BufferId,
}
impl Drop for BufferOwner {
    fn drop(&mut self) {
        // All graph-owned groups/layouts/pipelines must have gone first.
        assert_eq!(self.device.live_resource_count(), 1);
        self.device.destroy_buffer(self.buffer);
    }
}

#[test]
fn real_external_owner_is_pinned_through_worker_resident_and_gpu_retirement() {
    let device = device();
    let buffer = device.create_buffer(&rhi::BufferDescriptor::new(16, BufferUsages::STORAGE));
    let owner = Arc::new(BufferOwner {
        device: device.clone(),
        buffer,
    });
    let weak = Arc::downgrade(&owner);
    let resources = external(external_binding(buffer, 1), 1, owner.clone());
    let mut value = input(1);
    with_external(&mut value);
    let request = BuildRequest::new(&value, &resources, 1).unwrap();
    drop(owner);
    let mut registry = EmberGpuAssetRegistry::default();
    let product = materialize(device.clone(), request, registry.builds.allowed.clone())
        .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    let queue = DelayedQueue::new();
    let mut status = EmberPrepareStatus::default();
    prepare(
        &mut registry,
        &extracted(value),
        &resources,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    drop(resources);
    assert!(weak.upgrade().is_some());
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(weak.upgrade().is_some());
    queue.complete();
    assert!(
        weak.upgrade().is_some(),
        "callback may not drop an external owner"
    );
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(weak.upgrade().is_none());
    assert_eq!(device.live_resource_count(), 0);
    registry.destroy(&*device);
}

#[test]
fn publication_upload_failure_retires_new_ids_and_keeps_previous_resident() {
    let device = device();
    let queue = DelayedQueue::new();
    let mut registry = EmberGpuAssetRegistry::default();
    let mut status = EmberPrepareStatus::default();
    let empty = ExtractedEmberExternalGpuResources::default();
    let product = materialize(
        device.clone(),
        request(&input(1)),
        registry.builds.allowed.clone(),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    prepare(
        &mut registry,
        &extracted(input(1)),
        &empty,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    let pipeline = registry.state(HANDLE).unwrap().compute_pipeline(0);
    let one_state = device.live_resource_count();
    let product = materialize(
        device.clone(),
        request(&input(2)),
        registry.builds.allowed.clone(),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    queue.fail_upload.store(true, Ordering::Release);
    prepare(
        &mut registry,
        &extracted(input(2)),
        &empty,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(!status.fatal);
    assert_eq!(
        registry.state(HANDLE).unwrap().compute_pipeline(0),
        pipeline
    );
    assert_eq!(device.live_resource_count(), one_state * 2);
    assert_eq!(
        *queue.flushes.lock().unwrap(),
        1,
        "failed uploads need a submission before retirement"
    );
    queue.complete();
    queue.fail_upload.store(false, Ordering::Release);
    prepare(
        &mut registry,
        &extracted(input(2)),
        &empty,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(device.live_resource_count(), one_state);
    registry.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn failed_upload_flush_cannot_retire_against_only_an_older_submission() {
    let device = device();
    let queue = DelayedQueue::new();
    queue.fail_upload.store(true, Ordering::Release);
    queue.fail_submit.store(true, Ordering::Release);
    let mut registry = EmberGpuAssetRegistry::default();
    let product = materialize(
        device.clone(),
        request(&input(1)),
        registry.builds.allowed.clone(),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    let mut status = EmberPrepareStatus::default();
    let values = extracted(input(1));
    let external = ExtractedEmberExternalGpuResources::default();
    prepare(
        &mut registry,
        &values,
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(status.fatal);
    assert_eq!(registry.builds.retired.len(), 1);
    assert!(registry.builds.retired[0].unsubmitted_uploads);
    assert!(queue.callbacks.lock().unwrap().is_empty());
    queue.complete();
    assert!(device.live_resource_count() > 0);
    queue.fail_submit.store(false, Ordering::Release);
    prepare(
        &mut registry,
        &values,
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(!registry.builds.retired[0].unsubmitted_uploads);
    assert!(device.live_resource_count() > 0);
    queue.complete();
    prepare(
        &mut registry,
        &values,
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(device.live_resource_count(), 0);
    registry.destroy(&*device);
}

#[test]
fn completion_registration_panic_retains_ids_and_retries_without_unwinding() {
    for delayed_flush in [false, true] {
        let device = device();
        let queue = DelayedQueue::new();
        queue.fail_completion.store(true, Ordering::Release);
        queue.fail_submit.store(delayed_flush, Ordering::Release);
        let mut scheduler = EmberBuildScheduler::default();
        let product = materialize(
            device.clone(),
            request(&input(1)),
            scheduler.allowed.clone(),
        )
        .unwrap_or_else(|error| panic!("materialize: {error}"));
        scheduler.retire(&queue, entry(product));
        assert_eq!(scheduler.retired.len(), 1);
        assert!(scheduler.retired[0].unsubmitted_uploads);
        queue.fail_submit.store(false, Ordering::Release);
        scheduler.collect(&queue);
        assert!(scheduler.retired[0].unsubmitted_uploads);
        assert!(queue.callbacks.lock().unwrap().is_empty());
        queue.complete();
        assert!(device.live_resource_count() > 0);
        queue.fail_completion.store(false, Ordering::Release);
        scheduler.collect(&queue);
        assert!(!scheduler.retired[0].unsubmitted_uploads);
        assert_eq!(queue.callbacks.lock().unwrap().len(), 1);
        queue.complete();
        assert!(device.live_resource_count() > 0, "callback only signals");
        scheduler.collect(&queue);
        assert!(scheduler.retired.is_empty());
        assert_eq!(device.live_resource_count(), 0);
        scheduler.shutdown();
    }
}

#[test]
fn removal_flushes_successful_uploads_from_a_frame_that_never_submitted() {
    let device = device();
    let queue = DelayedQueue::new();
    let mut registry = EmberGpuAssetRegistry::default();
    let external = ExtractedEmberExternalGpuResources::default();
    let mut status = EmberPrepareStatus::default();
    let product = materialize(
        device.clone(),
        request(&input(1)),
        registry.builds.allowed.clone(),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    prepare(
        &mut registry,
        &extracted(input(1)),
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(!queue.writes.lock().unwrap().is_empty());
    assert_eq!(*queue.flushes.lock().unwrap(), 0);
    // Simulate the renderer rejecting this frame without submitting its work.
    queue.fail_submit.store(true, Ordering::Release);
    let removed = ExtractedEmberRenderAssets::default();
    prepare(
        &mut registry,
        &removed,
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(registry.compute_pass_count(), 0);
    assert!(registry.builds.retired[0].unsubmitted_uploads);
    assert!(queue.callbacks.lock().unwrap().is_empty());
    queue.complete();
    assert!(device.live_resource_count() > 0);
    queue.fail_submit.store(false, Ordering::Release);
    prepare(
        &mut registry,
        &removed,
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(*queue.flushes.lock().unwrap(), 1);
    assert!(!registry.builds.retired[0].unsubmitted_uploads);
    queue.complete();
    prepare(
        &mut registry,
        &removed,
        &external,
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(device.live_resource_count(), 0);
    registry.destroy(&*device);
}

#[test]
fn spawn_failure_is_reported_without_panic_and_new_authored_revision_can_retry() {
    let _serial = SCHEDULER_TEST
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let device = device();
    let mut scheduler = EmberBuildScheduler::default();
    scheduler.request(HANDLE, request(&input(1))).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        scheduler.start_with(device.clone(), &BTreeMap::new(), |_job| {
            Err(std::io::Error::other("injected spawn failure"))
        });
        if matches!(scheduler.slots[&HANDLE].phase, BuildPhase::Failed(_)) {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert!(scheduler.active.is_none());
    assert!(!WORKER_BUSY.load(Ordering::Acquire));
    scheduler.request(HANDLE, request(&input(1))).unwrap();
    assert!(matches!(
        scheduler.slots[&HANDLE].phase,
        BuildPhase::Failed(_)
    ));
    let mut changed = input(1);
    changed.asset_revision = EmberAssetRevision::from_value(2);
    scheduler.request(HANDLE, request(&changed)).unwrap();
    assert!(matches!(scheduler.slots[&HANDLE].phase, BuildPhase::Queued));
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn one_process_worker_bounds_overlapping_registries_and_shutdown_reclaims_result() {
    let _serial = SCHEDULER_TEST
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let device = device();
    let mut first = EmberBuildScheduler::default();
    let mut second = EmberBuildScheduler::default();
    first.request(HANDLE, request(&input(1))).unwrap();
    second.request(HANDLE, request(&input(1))).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut release = None;
    while first.active.is_none() {
        let (sender, receiver) = mpsc::channel();
        first.start_with(device.clone(), &BTreeMap::new(), |job| {
            std::thread::Builder::new().spawn(move || {
                receiver.recv().expect("release test worker");
                job();
            })
        });
        if first.active.is_some() {
            release = Some(sender);
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    second.start_with(device.clone(), &BTreeMap::new(), |_job| {
        panic!("second registry must not spawn while process worker is leased")
    });
    assert!(second.active.is_none());
    release.unwrap().send(()).unwrap();
    first.shutdown();
    assert_eq!(
        device.live_resource_count(),
        0,
        "shutdown drops unconsumed product"
    );
    second.start(device.clone(), &BTreeMap::new());
    assert!(second.active.is_some());
    second.shutdown();
    assert!(!WORKER_BUSY.load(Ordering::Acquire));
    assert_eq!(device.live_resource_count(), 0);
}

macro_rules! forward_device {
    ($($method:ident($($argument:ident: $kind:ty),*) $(-> $result:ty)?; )*) => {
        $(fn $method(&self, $($argument: $kind),*) $(-> $result)? {
            self.inner.$method($($argument),*)
        })*
    };
}

// A real resource-tracking device which can fail late in construction. All
// allocations preceding the failure must be rolled back, not just buffers.
struct FaultDevice {
    inner: NullDevice,
    panic_pipeline: bool,
    lose_on_pipeline: Option<Arc<AtomicBool>>,
    pending_loss: Arc<AtomicBool>,
    live_at_loss: std::sync::atomic::AtomicUsize,
    pipeline_thread: Mutex<Option<std::thread::ThreadId>>,
}

impl RenderDevice for FaultDevice {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.inner.capabilities()
    }
    fn take_device_lost(&self) -> Option<rhi::DeviceLostReason> {
        self.pending_loss
            .swap(false, Ordering::AcqRel)
            .then_some(rhi::DeviceLostReason::Destroyed)
    }
    fn create_compute_pipeline(
        &self,
        descriptor: &rhi::ComputePipelineDescriptor,
    ) -> rhi::ComputePipelineId {
        *self.pipeline_thread.lock().unwrap() = Some(std::thread::current().id());
        if let Some(allowed) = &self.lose_on_pipeline {
            self.live_at_loss
                .store(self.inner.live_resource_count(), Ordering::Release);
            allowed.store(false, Ordering::Release);
        }
        assert!(!self.panic_pipeline, "injected pipeline failure");
        self.inner.create_compute_pipeline(descriptor)
    }
    forward_device! {
        create_buffer(descriptor: &rhi::BufferDescriptor) -> BufferId;
        create_texture(descriptor: &rhi::TextureDescriptor) -> rhi::TextureId;
        create_texture_view(texture: rhi::TextureId, descriptor: &rhi::TextureViewDescriptor) -> rhi::TextureViewId;
        create_sampler(descriptor: &rhi::SamplerDescriptor) -> rhi::SamplerId;
        create_shader_module(descriptor: &rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId;
        create_bind_group_layout(descriptor: &rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId;
        create_bind_group(descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId;
        create_pipeline_layout(descriptor: &rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId;
        create_render_pipeline(descriptor: &rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId;
        destroy_buffer(id: BufferId);
        destroy_texture(id: rhi::TextureId);
        destroy_texture_view(id: rhi::TextureViewId);
        destroy_sampler(id: rhi::SamplerId);
        destroy_shader_module(id: rhi::ShaderModuleId);
        destroy_bind_group_layout(id: rhi::BindGroupLayoutId);
        destroy_bind_group(id: rhi::BindGroupId);
        destroy_pipeline_layout(id: rhi::PipelineLayoutId);
        destroy_render_pipeline(id: rhi::RenderPipelineId);
        destroy_compute_pipeline(id: rhi::ComputePipelineId);
    }
}

#[test]
fn worker_builds_real_pipelines_off_render_thread_and_catches_backend_panic() {
    let _serial = SCHEDULER_TEST
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for panic_pipeline in [false, true] {
        let inner = device();
        let device = Arc::new(FaultDevice {
            inner: (*inner).clone(),
            panic_pipeline,
            lose_on_pipeline: None,
            pending_loss: Arc::new(AtomicBool::new(false)),
            live_at_loss: std::sync::atomic::AtomicUsize::new(0),
            pipeline_thread: Mutex::new(None),
        });
        let render_thread = std::thread::current().id();
        let mut scheduler = EmberBuildScheduler::default();
        scheduler.request(HANDLE, request(&input(1))).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while scheduler.active.is_none() {
            scheduler.start(device.clone(), &BTreeMap::new());
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let active = scheduler.active.take().unwrap();
        let result = active
            .receiver
            .into_inner()
            .unwrap()
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        active.thread.join().unwrap();
        assert_eq!(result.is_err(), panic_pipeline);
        let pipeline_thread = device.pipeline_thread.lock().unwrap().unwrap();
        assert_ne!(pipeline_thread, render_thread);
        drop(result);
        assert_eq!(
            inner.live_resource_count(),
            0,
            "all buffers/groups/layouts/shaders must unwind on pipeline panic"
        );
    }
}

#[test]
fn device_loss_abandons_constructor_rollback_and_completed_result_without_destroy() {
    for panic_pipeline in [false, true] {
        let inner = device();
        let allowed = Arc::new(AtomicBool::new(true));
        let faulty = Arc::new(FaultDevice {
            inner: (*inner).clone(),
            panic_pipeline,
            lose_on_pipeline: Some(allowed.clone()),
            pending_loss: Arc::new(AtomicBool::new(false)),
            live_at_loss: std::sync::atomic::AtomicUsize::new(0),
            pipeline_thread: Mutex::new(None),
        });
        let result = materialize(faulty.clone(), request(&input(1)), allowed.clone());
        assert_eq!(result.is_err(), panic_pipeline);
        assert!(!allowed.load(Ordering::Acquire));
        let live_at_loss = faulty.live_at_loss.load(Ordering::Acquire);
        assert!(live_at_loss > 0);
        drop(result);
        assert_eq!(
            inner.live_resource_count(),
            live_at_loss + usize::from(!panic_pipeline),
            "neither construction rollback nor completed-result Drop may destroy lost-device ids"
        );
        // All remaining ids are intentionally left to this old backend's teardown.
    }
    let device = device();
    let result = materialize(
        device.clone(),
        request(&input(1)),
        Arc::new(AtomicBool::new(false)),
    );
    assert!(
        result.is_err(),
        "an already abandoned build cannot allocate"
    );
    assert_eq!(device.live_resource_count(), 0);
}

struct LossInstance(Arc<AtomicBool>);

impl rhi::Instance for LossInstance {
    type Adapter = NullAdapter;
    type Device = FaultDevice;
    type Queue = NullQueue;
    type Surface = NullSurface;

    fn enumerate_adapters(&self) -> Vec<NullAdapter> {
        NullInstance::new().enumerate_adapters()
    }
    fn request_adapter(&self, options: &rhi::RequestAdapterOptions) -> Option<NullAdapter> {
        NullInstance::new().request_adapter(options)
    }
    fn request_adapter_for_surface(
        &self,
        options: &rhi::RequestAdapterOptions,
        surface: &NullSurface,
    ) -> Option<NullAdapter> {
        NullInstance::new().request_adapter_for_surface(options, surface)
    }
    fn create_device(
        &self,
        adapter: &NullAdapter,
        descriptor: &rhi::DeviceDescriptor,
    ) -> Result<(FaultDevice, NullQueue), rhi::DeviceError> {
        let (inner, queue) = NullInstance::new().create_device(adapter, descriptor)?;
        Ok((
            FaultDevice {
                inner,
                panic_pipeline: false,
                lose_on_pipeline: None,
                pending_loss: self.0.clone(),
                live_at_loss: std::sync::atomic::AtomicUsize::new(0),
                pipeline_thread: Mutex::new(None),
            },
            queue,
        ))
    }
    fn create_surface<W>(
        &self,
        _: Arc<W>,
        _: &FaultDevice,
        _: &NullQueue,
    ) -> Result<NullSurface, rhi::SurfaceError> {
        Err(rhi::SurfaceError::Unsupported)
    }
}

#[test]
fn host_loss_guard_closes_gate_before_first_recovery_return_and_preserves_notification() {
    let loss = Arc::new(AtomicBool::new(false));
    let runtime = prism_render_runtime::RenderRuntime::headless(
        LossInstance(loss.clone()),
        rhi::Extent3d::new_2d(1, 1),
    )
    .unwrap();
    let device = runtime.device_handle();
    let mut registry = EmberGpuAssetRegistry::default();
    registry.builds.generation = Some(runtime.device_generation());
    let mut desired = request(&input(1));
    desired.key.generation = runtime.device_generation();
    let product = materialize(device.clone(), desired, registry.builds.allowed.clone())
        .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    let live = device.inner.live_resource_count();
    assert!(live > 0);
    let allowed = registry.builds.allowed.clone();
    let mut world = World::new();
    world.insert_resource(crate::RenderRuntimeResource::new(runtime));
    world.insert_resource(registry);
    crate::plugin::abandon_lost_ember_device::<LossInstance>(&mut world);
    assert!(
        allowed.load(Ordering::Acquire),
        "healthy frames keep the gate open"
    );

    loss.store(true, Ordering::Release);
    crate::plugin::abandon_lost_ember_device::<LossInstance>(&mut world);
    assert!(!allowed.load(Ordering::Acquire));
    assert!(
        !loss.load(Ordering::Acquire),
        "runtime consumed the backend notification"
    );
    assert_eq!(
        world
            .resource::<crate::RenderRuntimeResource<LossInstance>>()
            .runtime()
            .device_lost(),
        Some(rhi::DeviceLostReason::Destroyed),
        "the host notification remains cached for recovery"
    );
    world.insert_resource(crate::device_loss::DeviceLossSignal::new());
    world.init_resource::<crate::queue::RenderQueues>();
    world.init_resource::<crate::SurfaceViewQueues>();
    world.init_resource::<crate::scene::VisibilityWorkList>();
    assert!(crate::recovery::recover_before_render::<LossInstance>(
        &mut world
    ));
    assert!(crate::recovery::is_recovering(&world));
    assert!(world
        .resource::<EmberGpuAssetRegistry>()
        .builds
        .active
        .is_some());
    drop(world.remove_resource::<EmberGpuAssetRegistry>());
    assert_eq!(
        device.inner.live_resource_count(),
        live,
        "first-frame loss abandons the completed result without backend destroy"
    );

    // Recovery may keep deferring on providers after installing a healthy
    // replacement. Its new registry must not be poisoned by RecoveryState.
    let runtime = prism_render_runtime::RenderRuntime::headless(
        LossInstance(loss),
        rhi::Extent3d::new_2d(1, 1),
    )
    .unwrap();
    world.insert_resource(crate::RenderRuntimeResource::new(runtime));
    world.insert_resource(EmberGpuAssetRegistry::default());
    crate::plugin::abandon_lost_ember_device::<LossInstance>(&mut world);
    assert!(crate::recovery::is_recovering(&world));
    assert!(world
        .resource::<EmberGpuAssetRegistry>()
        .builds
        .allowed
        .load(Ordering::Acquire));
}

#[test]
fn abandoned_generation_never_flushes_uploads_or_publishes_and_only_replacement_reopens_gate() {
    let replacement = device();
    let device = device();
    let queue = DelayedQueue::new();
    let mut registry = EmberGpuAssetRegistry::default();
    registry.builds.generation = Some(1);
    let make_product = |revision| {
        materialize(
            device.clone(),
            request(&input(revision)),
            registry.builds.allowed.clone(),
        )
        .unwrap_or_else(|error| panic!("materialize: {error}"))
    };
    let resident = make_product(1);
    let ready = make_product(2);
    let retired = make_product(0);
    registry.entries.insert(HANDLE, entry(resident));
    completed(&mut registry, ready);
    queue.fail_submit.store(true, Ordering::Release);
    registry.builds.retire(&queue, entry(retired));
    let live = device.live_resource_count();
    registry.abandon_materialization_device();
    let mut status = EmberPrepareStatus::default();
    prepare(
        &mut registry,
        &extracted(input(2)),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(status.fatal);
    assert!(status.error.as_deref().unwrap().contains("abandoned"));
    assert_eq!(status.updated_graphs, 0);
    assert!(registry.builds.active.is_some());
    assert_eq!(registry.builds.retired.len(), 1);
    assert_eq!(
        registry.entries[&HANDLE].graph_revision,
        EmberAssetRevision::from_value(1)
    );
    assert!(queue.writes.lock().unwrap().is_empty());
    assert!(queue.callbacks.lock().unwrap().is_empty());
    assert_eq!(*queue.flushes.lock().unwrap(), 0);
    assert_eq!(replacement.live_resource_count(), 0);
    assert_eq!(device.live_resource_count(), live);

    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        replacement.clone(),
        &queue,
        2,
    );
    assert!(!status.fatal);
    assert!(registry.builds.allowed.load(Ordering::Acquire));
    assert!(registry.entries.is_empty());
    assert!(registry.builds.retired.is_empty());
    assert!(registry.builds.active.is_none());
    assert_eq!(
        device.live_resource_count(),
        live,
        "all old ids belong to backend teardown"
    );
    assert!(queue.writes.lock().unwrap().is_empty());
    assert!(queue.callbacks.lock().unwrap().is_empty());
    assert_eq!(*queue.flushes.lock().unwrap(), 0);
    assert_eq!(replacement.live_resource_count(), 0);

    registry.builds.request(HANDLE, request(&input(3))).unwrap();
    registry.abandon_materialization_device();
    registry
        .builds
        .start_with(device.clone(), &registry.entries, |_job| {
            panic!("abandoned schedulers must never spawn work")
        });
    assert!(registry.builds.active.is_none());
}

#[test]
fn disconnected_worker_reports_failure_without_uploading_or_replacing_resident() {
    for has_resident in [false, true] {
        let device = device();
        let queue = DelayedQueue::new();
        let mut registry = EmberGpuAssetRegistry::default();
        if has_resident {
            let product = materialize(
                device.clone(),
                request(&input(1)),
                registry.builds.allowed.clone(),
            )
            .unwrap_or_else(|error| panic!("materialize: {error}"));
            registry.entries.insert(HANDLE, entry(product));
        }
        let pipeline = registry
            .state(HANDLE)
            .and_then(|state| state.compute_pipeline(0));
        let live = device.live_resource_count();
        let desired = request(&input(2));
        let key = desired.key.clone();
        registry.builds.request(HANDLE, desired).unwrap();
        registry.builds.slots.get_mut(&HANDLE).unwrap().phase = BuildPhase::Running;
        let (sender, receiver) = mpsc::sync_channel(1);
        drop(sender);
        registry.builds.active = Some(ActiveBuild {
            handle: HANDLE,
            key,
            receiver: Mutex::new(receiver),
            thread: std::thread::Builder::new()
                .spawn(|| {})
                .expect("test join handle"),
        });
        let mut status = EmberPrepareStatus::default();
        prepare(
            &mut registry,
            &extracted(input(2)),
            &ExtractedEmberExternalGpuResources::default(),
            &mut status,
            device.clone(),
            &queue,
            1,
        );
        assert!(registry.builds.active.is_none());
        assert!(matches!(
            registry.builds.slots[&HANDLE].phase,
            BuildPhase::Failed(_)
        ));
        assert!(status.error.as_deref().unwrap().contains("disconnected"));
        assert_eq!(status.fatal, !has_resident);
        assert_eq!(status.preserved_graphs, u32::from(has_resident));
        assert_eq!(status.initial_failures, u32::from(!has_resident));
        assert_eq!(status.error_kind, Some(EmberPrepareErrorKind::GpuCreation));
        assert_eq!(
            registry
                .state(HANDLE)
                .and_then(|state| state.compute_pipeline(0)),
            pipeline
        );
        assert_eq!(device.live_resource_count(), live);
        assert!(queue.writes.lock().unwrap().is_empty());
        assert!(queue.callbacks.lock().unwrap().is_empty());
        registry.destroy(&*device);
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn removed_or_lost_device_worker_finishes_without_publishing_or_leaking_its_permit() {
    let _serial = SCHEDULER_TEST
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for device_lost in [false, true] {
        let old_device = device();
        let replacement = device();
        let queue = DelayedQueue::new();
        let mut registry = EmberGpuAssetRegistry::default();
        registry.builds.generation = Some(1);
        let old_allowed = registry.builds.allowed.clone();
        registry.builds.request(HANDLE, request(&input(1))).unwrap();
        let (release, blocked) = mpsc::channel();
        registry
            .builds
            .start_with(old_device.clone(), &registry.entries, |job| {
                std::thread::Builder::new().spawn(move || {
                    blocked
                        .recv_timeout(Duration::from_secs(10))
                        .expect("release test worker");
                    job();
                })
            });
        assert!(registry.builds.active.is_some());
        assert!(WORKER_BUSY.load(Ordering::Acquire));
        let generation = if device_lost { 2 } else { 1 };
        let current_device = if device_lost {
            &replacement
        } else {
            &old_device
        };
        let removed = ExtractedEmberRenderAssets::default();
        let external = ExtractedEmberExternalGpuResources::default();
        let mut status = EmberPrepareStatus::default();
        prepare(
            &mut registry,
            &removed,
            &external,
            &mut status,
            current_device.clone(),
            &queue,
            generation,
        );
        assert_eq!(old_allowed.load(Ordering::Acquire), !device_lost);
        assert!(registry.builds.slots.is_empty());
        assert!(
            registry.builds.active.is_some(),
            "running backend work is not forcibly cancelled"
        );
        assert!(WORKER_BUSY.load(Ordering::Acquire));
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !registry
            .builds
            .active
            .as_ref()
            .unwrap()
            .thread
            .is_finished()
        {
            assert!(Instant::now() < deadline, "discarded worker did not finish");
            std::thread::yield_now();
        }
        prepare(
            &mut registry,
            &removed,
            &external,
            &mut status,
            current_device.clone(),
            &queue,
            generation,
        );
        assert!(registry.builds.active.is_none());
        assert!(!WORKER_BUSY.load(Ordering::Acquire));
        assert!(registry.entries.is_empty());
        assert!(registry.builds.retired.is_empty());
        assert!(queue.writes.lock().unwrap().is_empty());
        assert!(queue.callbacks.lock().unwrap().is_empty());
        assert_eq!(replacement.live_resource_count(), 0);
        assert_eq!(
            old_device.live_resource_count(),
            0,
            "healthy discard destroys ids; loss before construction prevents allocation"
        );
        registry.destroy(&**current_device);
    }
}

#[test]
fn generation_change_never_uploads_or_destroys_old_ids_on_replacement_device() {
    let old_device = device();
    let replacement = device();
    let queue = DelayedQueue::new();
    let mut registry = EmberGpuAssetRegistry::default();
    registry.builds.generation = Some(1);
    let old_allowed = registry.builds.allowed.clone();
    let product = materialize(old_device.clone(), request(&input(1)), old_allowed.clone())
        .unwrap_or_else(|error| panic!("materialize: {error}"));
    completed(&mut registry, product);
    let mut status = EmberPrepareStatus::default();
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        replacement.clone(),
        &queue,
        2,
    );
    assert!(!old_allowed.load(Ordering::Acquire));
    assert!(registry.builds.allowed.load(Ordering::Acquire));
    assert!(registry.builds.active.is_none());
    assert_eq!(registry.len(), 0);
    assert!(queue.writes.lock().unwrap().is_empty());
    assert_eq!(replacement.live_resource_count(), 0);
    // Device loss deliberately abandons old ids to backend teardown. Calling
    // destroy on old ids through a new device could alias its fresh ids.
    assert!(old_device.live_resource_count() > 0);
    registry.destroy(&*replacement);
    drop(old_device);
}

fn entry(product: Materialized) -> EmberGpuAsset {
    EmberGpuAsset {
        graph: product.request.key.graph,
        graph_revision: product.request.key.revision,
        compiled: (*product.request.compiled).clone(),
        state: product.state,
        stage_counts: Vec::new(),
        active: true,
        external_imports: Some(product.request.imports),
    }
}

#[test]
fn retirement_backpressure_hides_removed_resident_and_bounds_further_builds() {
    let device = device();
    let queue = DelayedQueue::new();
    let mut registry = EmberGpuAssetRegistry::default();
    for _ in 0..CAPACITY {
        let product = materialize(
            device.clone(),
            request(&input(1)),
            registry.builds.allowed.clone(),
        )
        .unwrap_or_else(|error| panic!("materialize: {error}"));
        registry.builds.retire(&queue, entry(product));
    }
    let product = materialize(
        device.clone(),
        request(&input(1)),
        registry.builds.allowed.clone(),
    )
    .unwrap_or_else(|error| panic!("materialize: {error}"));
    registry.entries.insert(HANDLE, entry(product));
    let mut status = EmberPrepareStatus::default();
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(
        registry.compute_pass_count(),
        0,
        "removed graph must stop rendering while retirement is full"
    );
    assert_eq!(registry.builds.retired.len(), CAPACITY);
    assert_eq!(registry.entries.len(), 1);
    registry
        .builds
        .request(EmberAssetHandle(8), request(&input(1)))
        .unwrap();
    registry
        .builds
        .start_with(device.clone(), &registry.entries, |_job| {
            panic!("full retirement backlog must backpressure worker admission")
        });
    queue.complete();
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert!(registry.entries.is_empty());
    assert_eq!(registry.builds.retired.len(), 1);
    queue.complete();
    prepare(
        &mut registry,
        &ExtractedEmberRenderAssets::default(),
        &ExtractedEmberExternalGpuResources::default(),
        &mut status,
        device.clone(),
        &queue,
        1,
    );
    assert_eq!(device.live_resource_count(), 0);
    registry.destroy(&*device);
}
