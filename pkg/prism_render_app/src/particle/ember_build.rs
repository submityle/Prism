//! Bounded compiled-graph GPU materialization, not the fixed particle renderer.
//!
//! Each asset has one latest desired variant (graph publication + exact external
//! bindings + device generation). There are at most CAPACITY tracked assets,
//! CAPACITY retired versions, one worker and one completed result. Admission is
//! backpressured rather than spawning or accumulating an unbounded work list.
//! Mutable buffers are per asset: equal variants of different instances must
//! not share simulation state. Unchanged variants of one instance deduplicate.
//!
//! The worker owns an Arc device, never a borrowed runtime queue. Compiled
//! defaults are staged and replayed on the render queue before publication.
//! Only exact-revision owner-leased external ids may enter the worker. Leases
//! survive queued/building/resident/retired versions. Device-loss removal is an
//! explicit abandonment boundary; healthy shutdown uses registry.destroy after
//! idle. Owners of external ids must themselves implement loss-safe teardown.

use super::*;
use core::ops::Deref;
use prism_render_driver as rhi;
use prism_render_driver::{CommandBuffer, ImageDataLayout, TextureWrite};
use prism_render_gpudriven::CompiledGraphGpuBinding;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

const CAPACITY: usize = 32;
// Also bounds orphan workers across replacement registries/device recovery.
static WORKER_BUSY: AtomicBool = AtomicBool::new(false);

impl EmberGpuAssetRegistry {
    /// Close the worker's allocation/destruction gate as soon as the host
    /// observes device loss, before recovery can defer registry replacement.
    pub(crate) fn abandon_materialization_device(&self) {
        self.builds.abandon_device();
    }
}

struct WorkerPermit;
impl Drop for WorkerPermit {
    fn drop(&mut self) {
        WORKER_BUSY.store(false, Ordering::Release);
    }
}

#[derive(Clone)]
pub(super) struct ExternalOwnerLease {
    pub binding: CompiledGraphGpuBinding,
    pub device_generation: u64,
    // The payload is intentionally opaque: retaining it, not inspecting it,
    // pins the external resource until its last GPU use completes.
    pub _owner: Arc<dyn core::any::Any + Send + Sync>,
}

type DestroyState = Arc<dyn Fn(CompiledGraphGpuState) + Send + Sync>;

/// The state drops before its owner leases, even when a completed result loses
/// its receiver. Legacy synchronous callers still explicitly supply a device.
pub(super) struct OwnedGraphState {
    state: Option<CompiledGraphGpuState>,
    destroy: Option<DestroyState>,
    _leases: Vec<ExternalOwnerLease>,
}

impl OwnedGraphState {
    pub fn unmanaged(state: CompiledGraphGpuState) -> Self {
        Self {
            state: Some(state),
            destroy: None,
            _leases: Vec::new(),
        }
    }

    pub fn destroy(mut self, device: &impl RenderDevice) {
        if let Some(state) = self.state.take() {
            state.destroy(device);
        }
    }
}

impl Deref for OwnedGraphState {
    type Target = CompiledGraphGpuState;
    fn deref(&self) -> &Self::Target {
        self.state
            .as_ref()
            .expect("owned graph state is present until destruction")
    }
}

impl core::ops::DerefMut for OwnedGraphState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.state
            .as_mut()
            .expect("owned graph state is present until destruction")
    }
}

impl Drop for OwnedGraphState {
    fn drop(&mut self) {
        if let (Some(state), Some(destroy)) = (self.state.take(), self.destroy.as_ref()) {
            destroy(state);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VariantKey {
    generation: u64,
    graph: GraphAssetRef,
    revision: EmberAssetRevision,
    external: Vec<CompiledGraphGpuBinding>,
}

impl VariantKey {
    fn supersedes(&self, current: &Self) -> bool {
        if self.generation != current.generation {
            return true;
        }
        if self.graph == current.graph && self.revision < current.revision {
            return false;
        }
        // Even a newer graph cannot roll a shared external slot backward or
        // silently reuse a revision for different concrete ids.
        !self.external.iter().any(|incoming| {
            current.external.iter().any(|old| {
                old.slot == incoming.slot
                    && (incoming.revision < old.revision
                        || (incoming.revision == old.revision && incoming.resource != old.resource))
            })
        })
    }
}

#[derive(Clone)]
struct BuildRequest {
    key: VariantKey,
    asset_revision: EmberAssetRevision,
    compiled: Arc<CompiledGraph>,
    registry: CompiledGraphGpuResourceRegistry,
    leases: Vec<ExternalOwnerLease>,
    imports: BTreeMap<CompiledGraphGpuResourceSlot, CompiledGraphGpuGraphImport>,
}

impl BuildRequest {
    fn new(
        input: &EmberRenderAsset,
        external: &ExtractedEmberExternalGpuResources,
        generation: u64,
    ) -> Result<Self, String> {
        let compiled = input
            .compiled
            .as_ref()
            .ok_or_else(|| String::from("compiled graph unavailable"))?;
        let revision = input
            .graph_revision
            .ok_or_else(|| String::from("compiled graph publication revision unavailable"))?;
        let mut registry = CompiledGraphGpuResourceRegistry::new();
        let mut leases = Vec::new();
        let mut imports = BTreeMap::new();
        for decl in &compiled.bindings {
            if decl.name == "ember_dispatch_counts"
                || compiled
                    .parameter_blocks
                    .iter()
                    .any(|block| block.group == decl.group && block.binding == decl.binding)
            {
                continue;
            }
            let slot = CompiledGraphGpuResourceSlot::new(decl.group, decl.binding);
            let binding = external
                .registry
                .get(slot)
                .ok_or_else(|| format!("missing external slot {slot:?}"))?;
            let lease = external.owner_leases.get(&slot).filter(|lease| {
                lease.binding == *binding && lease.device_generation == generation
            }).ok_or_else(|| format!("external slot {slot:?} needs an exact-revision generation {generation} owner lease"))?;
            registry
                .insert_exact_revision(*binding)
                .map_err(|error| format!("external slot: {error:?}"))?;
            leases.push(lease.clone());
            if let Some(import) = external.graph_imports.get(&slot) {
                imports.insert(slot, import.clone());
            }
        }
        Ok(Self {
            key: VariantKey {
                generation,
                graph: input.graph,
                revision,
                external: registry.snapshot(),
            },
            asset_revision: input.asset_revision,
            compiled: compiled.clone(),
            registry,
            leases,
            imports,
        })
    }
}

#[derive(Default)]
struct StagedUploads(Mutex<Vec<(BufferId, u64, Vec<u8>)>>);

impl RenderQueue for StagedUploads {
    fn write_buffer(&self, buffer: BufferId, offset: u64, bytes: &[u8]) {
        self.0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push((buffer, offset, bytes.to_vec()));
    }
    fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {
        // CompiledGraphGpuState creates only buffers and pipelines. Reject a
        // future contract extension instead of silently dropping an upload.
        panic!("compiled graph materialization cannot stage texture uploads");
    }
    fn submit(&self, _: &[CommandBuffer]) {
        panic!("compiled graph materialization cannot submit GPU work");
    }
}

struct Materialized {
    state: OwnedGraphState,
    uploads: Vec<(BufferId, u64, Vec<u8>)>,
    request: BuildRequest,
}

// Construction rollback must obey the same loss boundary as completed results.
// Passing the raw device to CompiledGraphGpuState::new would let its internal
// allocation guard destroy old ids after a concurrent generation was abandoned.
// Do not drain take_device_lost here: the render host owns that notification.
pub(super) struct LossAwareBuildDevice<D> {
    device: Arc<D>,
    allowed: Arc<AtomicBool>,
}

impl<D> LossAwareBuildDevice<D> {
    /// Shares the host's loss gate without consuming its loss notification.
    pub(super) fn new(device: Arc<D>, allowed: Arc<AtomicBool>) -> Self {
        Self { device, allowed }
    }
}

macro_rules! build_device_methods {
    (create { $($create:ident($($arg:ident: $kind:ty),*) -> $result:ty;)* }
     destroy { $($destroy:ident($id:ident: $id_kind:ty);)* }) => {
        $(fn $create(&self, $($arg: $kind),*) -> $result {
            assert!(self.allowed.load(Ordering::Acquire), "Ember build device abandoned");
            self.device.$create($($arg),*)
        })*
        $(fn $destroy(&self, $id: $id_kind) {
            if self.allowed.load(Ordering::Acquire) {
                self.device.$destroy($id);
            }
        })*
    };
}

impl<D: RenderDevice> RenderDevice for LossAwareBuildDevice<D> {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.device.capabilities()
    }

    build_device_methods! {
        create {
            create_buffer(descriptor: &rhi::BufferDescriptor) -> BufferId;
            create_texture(descriptor: &rhi::TextureDescriptor) -> rhi::TextureId;
            create_texture_view(texture: rhi::TextureId, descriptor: &rhi::TextureViewDescriptor) -> rhi::TextureViewId;
            create_sampler(descriptor: &rhi::SamplerDescriptor) -> rhi::SamplerId;
            create_shader_module(descriptor: &rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId;
            create_bind_group_layout(descriptor: &rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId;
            create_bind_group(descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId;
            create_pipeline_layout(descriptor: &rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId;
            create_render_pipeline(descriptor: &rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId;
            create_compute_pipeline(descriptor: &rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId;
        }
        destroy {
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
}

fn materialize<D: RenderDevice + Send + Sync + 'static>(
    device: Arc<D>,
    request: BuildRequest,
    allowed: Arc<AtomicBool>,
) -> Result<Materialized, String> {
    // The gpudriven construction guard rolls back all returned ids on errors
    // and unwind while healthy, abandoning them to backend teardown on loss.
    // RHI backends remain responsible for allocations they panic before
    // returning an id, and for non-panicking destroy operations.
    let device = LossAwareBuildDevice::new(device, allowed);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let staged = StagedUploads::default();
        let state =
            CompiledGraphGpuState::new(&device, &staged, &request.compiled, &request.registry)
                .map_err(|error| format!("GPU materialization failed: {error:?}"))?;
        let destroy: DestroyState = Arc::new(move |state| {
            state.destroy(&device);
        });
        let state = OwnedGraphState {
            state: Some(state),
            destroy: Some(destroy),
            _leases: request.leases.clone(),
        };
        let uploads = staged
            .0
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        Ok(Materialized {
            state,
            uploads,
            request,
        })
    }))
    .unwrap_or_else(|_| {
        Err(String::from(
            "GPU materialization panicked; returned allocations rolled back or abandoned on device loss",
        ))
    })
}

enum BuildPhase {
    Queued,
    Running,
    Resident,
    Failed(String),
    Blocked,
}
struct BuildSlot {
    request: BuildRequest,
    phase: BuildPhase,
    // Invalid newer publications must still prevent an older valid snapshot
    // from resurrecting an obsolete variant on the next frame.
    latest_asset_revision: EmberAssetRevision,
    latest_graph_revision: Option<(GraphAssetRef, EmberAssetRevision)>,
}

// Publication watermarks exist even when validation/owner leasing prevents a
// first build. They contain ids only, never access or retain external resources.
struct PublicationWatermark {
    asset: EmberAssetRevision,
    graph: Option<(GraphAssetRef, EmberAssetRevision)>,
    external: Vec<CompiledGraphGpuBinding>,
}

impl PublicationWatermark {
    fn check(
        &self,
        asset: EmberAssetRevision,
        graph: GraphAssetRef,
        revision: Option<EmberAssetRevision>,
        external: &[CompiledGraphGpuBinding],
    ) -> Result<(), String> {
        if asset < self.asset
            || self.graph.is_some_and(|(old_graph, old_revision)| {
                old_graph == graph && revision.is_some_and(|revision| revision < old_revision)
            })
            || external.iter().any(|incoming| {
                self.external.iter().any(|old| {
                    old.slot == incoming.slot
                        && (incoming.revision < old.revision
                            || (incoming.revision == old.revision
                                && incoming.resource != old.resource))
                })
            })
        {
            return Err(String::from("stale authored/graph/external publication"));
        }
        Ok(())
    }
}
struct ActiveBuild {
    handle: EmberAssetHandle,
    key: VariantKey,
    receiver: Mutex<mpsc::Receiver<Result<Materialized, String>>>,
    thread: JoinHandle<()>,
}
struct RetiredGraph {
    done: Arc<AtomicBool>,
    _entry: EmberGpuAsset,
    // A panicking upload can leave backend staging writes awaiting submit.
    // Such ids cannot use a completion callback covering only older submits.
    // A failed callback registration also keeps this flag set: retry both the
    // flush and registration without destroying resources or escaping Prepare.
    unsubmitted_uploads: bool,
}

fn register_retirement_completion(queue: &impl FrameSync, done: &Arc<AtomicBool>) -> bool {
    let done = done.clone();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        queue.on_submitted_work_done(Box::new(move || done.store(true, Ordering::Release)));
    }))
    .is_ok()
}

pub(super) struct EmberBuildScheduler {
    generation: Option<u64>,
    allowed: Arc<AtomicBool>,
    slots: BTreeMap<EmberAssetHandle, BuildSlot>,
    publications: BTreeMap<EmberAssetHandle, PublicationWatermark>,
    active: Option<ActiveBuild>,
    retired: Vec<RetiredGraph>,
    last_started: Option<EmberAssetHandle>,
}

impl Default for EmberBuildScheduler {
    fn default() -> Self {
        Self {
            generation: None,
            allowed: Arc::new(AtomicBool::new(true)),
            slots: BTreeMap::new(),
            publications: BTreeMap::new(),
            active: None,
            retired: Vec::new(),
            last_started: None,
        }
    }
}

impl EmberBuildScheduler {
    pub fn abandon_device(&self) {
        self.allowed.store(false, Ordering::Release);
    }

    pub fn shutdown(&mut self) {
        self.slots.clear();
        self.publications.clear();
        if let Some(active) = self.active.take() {
            // sync_channel has room for its single result, so joining cannot
            // deadlock on the receiver. Dropping it cleans unconsumed results.
            let _ = active.thread.join();
        }
        if self.retired.iter().any(|entry| entry.unsubmitted_uploads) {
            // A backend that still refuses the recovery flush cannot establish
            // a completion boundary for its staged writes. Leave these ids to
            // backend teardown rather than destroying pending upload targets.
            self.abandon_device();
        }
        self.retired.clear();
    }

    fn collect(&mut self, queue: &(impl RenderQueue + FrameSync)) {
        if self.retired.iter().any(|entry| entry.unsubmitted_uploads)
            && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| queue.submit(&[]))).is_ok()
        {
            for entry in &mut self.retired {
                if entry.unsubmitted_uploads {
                    entry.unsubmitted_uploads = !register_retirement_completion(queue, &entry.done);
                }
            }
        }
        self.retired
            .retain(|entry| !entry.done.load(Ordering::Acquire));
    }

    fn retire(&mut self, queue: &(impl RenderQueue + FrameSync), entry: EmberGpuAsset) {
        let done = Arc::new(AtomicBool::new(false));
        // Even successful uploads may remain staged when a frame is rejected
        // before submission. A callback covering older work is not sufficient.
        let flushed =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| queue.submit(&[]))).is_ok();
        // Callback only signals; destruction/owner drops happen in Prepare.
        let mut retired = RetiredGraph {
            done,
            _entry: entry,
            unsubmitted_uploads: !flushed,
        };
        if flushed {
            retired.unsubmitted_uploads = !register_retirement_completion(queue, &retired.done);
        }
        self.retired.push(retired);
    }

    fn retire_failed_upload(&mut self, entry: EmberGpuAsset) {
        self.retired.push(RetiredGraph {
            done: Arc::new(AtomicBool::new(false)),
            _entry: entry,
            unsubmitted_uploads: true,
        });
    }

    fn admit(&self, handle: EmberAssetHandle) -> Result<(), String> {
        let tracked = self.slots.len()
            + self
                .publications
                .keys()
                .filter(|key| !self.slots.contains_key(*key))
                .count();
        if !self.slots.contains_key(&handle)
            && !self.publications.contains_key(&handle)
            && tracked >= CAPACITY
        {
            return Err(format!(
                "Ember build admission capacity {CAPACITY} exhausted"
            ));
        }
        Ok(())
    }

    fn observe(
        &mut self,
        handle: EmberAssetHandle,
        input: &EmberRenderAsset,
        external: &ExtractedEmberExternalGpuResources,
    ) -> Result<(), String> {
        self.admit(handle)?;
        let previous = self.publications.get(&handle);
        let bindings: Vec<_> = input.compiled.as_ref().map_or_else(
            || previous.map_or_else(Vec::new, |old| old.external.clone()),
            |compiled| {
                compiled
                    .bindings
                    .iter()
                    .filter(|decl| {
                        decl.name != "ember_dispatch_counts"
                            && !compiled.parameter_blocks.iter().any(|block| {
                                block.group == decl.group && block.binding == decl.binding
                            })
                    })
                    .filter_map(|decl| {
                        let slot = CompiledGraphGpuResourceSlot::new(decl.group, decl.binding);
                        external.registry.get(slot).copied().or_else(|| {
                            previous.and_then(|old| {
                                old.external
                                    .iter()
                                    .find(|binding| binding.slot == slot)
                                    .copied()
                            })
                        })
                    })
                    .collect()
            },
        );
        if let Some(old) = self.publications.get(&handle) {
            old.check(
                input.asset_revision,
                input.graph,
                input.graph_revision,
                &bindings,
            )?;
        }
        let old = self.publications.remove(&handle);
        self.publications.insert(
            handle,
            PublicationWatermark {
                asset: input.asset_revision,
                graph: input
                    .graph_revision
                    .map(|revision| (input.graph, revision))
                    .or_else(|| old.as_ref().and_then(|old| old.graph)),
                // Known revisions survive missing resources, but obsolete slots
                // are discarded so graph churn cannot grow a history of ids.
                external: bindings,
            },
        );
        Ok(())
    }

    fn request(&mut self, handle: EmberAssetHandle, request: BuildRequest) -> Result<(), String> {
        self.admit(handle)?;
        if let Some(publication) = self.publications.get(&handle) {
            publication.check(
                request.asset_revision,
                request.key.graph,
                Some(request.key.revision),
                &request.key.external,
            )?;
        }
        if let Some(slot) = self.slots.get_mut(&handle) {
            if request.asset_revision < slot.latest_asset_revision {
                return Err(String::from("stale authored asset revision"));
            }
            if slot.latest_graph_revision.is_some_and(|(graph, revision)| {
                request.key.graph == graph && request.key.revision < revision
            }) {
                return Err(String::from("stale compiled graph publication revision"));
            }
            if request.key == slot.request.key {
                let asset_changed = request.asset_revision > slot.request.asset_revision;
                slot.latest_asset_revision = request.asset_revision;
                slot.latest_graph_revision = Some((request.key.graph, request.key.revision));
                // Metadata/leases may be republished without changing GPU ids.
                // Keep the latest snapshot even when no GPU rebuild is needed.
                slot.request = request;
                if matches!(slot.phase, BuildPhase::Blocked)
                    || (asset_changed && matches!(slot.phase, BuildPhase::Failed(_)))
                {
                    slot.phase = BuildPhase::Queued;
                }
                return Ok(());
            }
            if !request.key.supersedes(&slot.request.key) {
                return Err(String::from("stale graph/external resource revision"));
            }
        } else if self.slots.len() >= CAPACITY {
            return Err(format!(
                "Ember build admission capacity {CAPACITY} exhausted"
            ));
        }
        self.slots.insert(
            handle,
            BuildSlot {
                latest_asset_revision: request.asset_revision,
                latest_graph_revision: Some((request.key.graph, request.key.revision)),
                request,
                phase: BuildPhase::Queued,
            },
        );
        Ok(())
    }

    fn block(&mut self, handle: EmberAssetHandle, input: &EmberRenderAsset) {
        if let Some(slot) = self.slots.get_mut(&handle) {
            if input.asset_revision >= slot.latest_asset_revision {
                slot.latest_asset_revision = input.asset_revision;
                if let Some(revision) = input.graph_revision {
                    let revision = slot
                        .latest_graph_revision
                        .filter(|(graph, _)| *graph == input.graph)
                        .map_or(revision, |(_, old)| old.max(revision));
                    slot.latest_graph_revision = Some((input.graph, revision));
                }
            }
            slot.phase = BuildPhase::Blocked;
        }
    }

    fn start<D: RenderDevice + Send + Sync + 'static>(
        &mut self,
        device: Arc<D>,
        entries: &BTreeMap<EmberAssetHandle, EmberGpuAsset>,
    ) {
        self.start_with(device, entries, |job| {
            std::thread::Builder::new()
                .name(String::from("ember-graph-gpu-build"))
                .spawn(job)
        });
    }

    fn start_with<D, F>(
        &mut self,
        device: Arc<D>,
        entries: &BTreeMap<EmberAssetHandle, EmberGpuAsset>,
        spawn: F,
    ) where
        D: RenderDevice + Send + Sync + 'static,
        F: FnOnce(Box<dyn FnOnce() + Send>) -> std::io::Result<JoinHandle<()>>,
    {
        if !self.allowed.load(Ordering::Acquire)
            || self.active.is_some()
            || self.retired.len() >= CAPACITY
        {
            return;
        }
        let eligible = |handle: &EmberAssetHandle, slot: &BuildSlot| {
            matches!(slot.phase, BuildPhase::Queued)
                && (entries.contains_key(handle) || entries.len() < CAPACITY)
        };
        let next = self
            .slots
            .iter()
            .filter(|(handle, slot)| eligible(handle, slot))
            .find(|(handle, _)| self.last_started.is_none_or(|last| **handle > last))
            .or_else(|| {
                self.slots
                    .iter()
                    .find(|(handle, slot)| eligible(handle, slot))
            })
            .map(|(handle, slot)| (*handle, slot.request.clone()));
        let Some((handle, request)) = next else {
            return;
        };
        if WORKER_BUSY
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let permit = WorkerPermit;
        let key = request.key.clone();
        let allowed = self.allowed.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        match spawn(Box::new(move || {
            let _permit = permit;
            let result = materialize(device, request, allowed);
            // If recovery/cancellation dropped the receiver, result's owner
            // destroys never-submitted state (or abandons on a lost device).
            let _ = sender.send(result);
        })) {
            Ok(thread) => {
                if let Some(slot) = self.slots.get_mut(&handle) {
                    slot.phase = BuildPhase::Running;
                }
                self.active = Some(ActiveBuild {
                    handle,
                    key,
                    receiver: Mutex::new(receiver),
                    thread,
                });
                self.last_started = Some(handle);
            }
            Err(error) => {
                if let Some(slot) = self.slots.get_mut(&handle) {
                    slot.phase =
                        BuildPhase::Failed(format!("GPU build worker spawn failed: {error}"));
                }
            }
        }
    }
}

fn failure(
    status: &mut EmberPrepareStatus,
    resident: bool,
    kind: EmberPrepareErrorKind,
    error: String,
) {
    status.error = Some(error);
    status.error_kind = Some(kind);
    if resident {
        status.preserved_graphs = status.preserved_graphs.saturating_add(1);
        if status.outcome != EmberPrepareOutcome::InitialFailure {
            status.outcome = EmberPrepareOutcome::PreservedPrevious;
        }
    } else {
        status.initial_failures = status.initial_failures.saturating_add(1);
        status.fatal = true;
        status.outcome = EmberPrepareOutcome::InitialFailure;
    }
}

pub(super) fn prepare<D, Q>(
    registry: &mut EmberGpuAssetRegistry,
    extracted: &ExtractedEmberRenderAssets,
    external: &ExtractedEmberExternalGpuResources,
    status: &mut EmberPrepareStatus,
    device: Arc<D>,
    queue: &Q,
    generation: u64,
) where
    D: RenderDevice + Send + Sync + 'static,
    Q: RenderQueue + FrameSync,
{
    *status = EmberPrepareStatus::default();
    let builds = &mut registry.builds;
    if builds.generation.is_some_and(|old| old != generation) {
        builds.abandon_device();
        builds.allowed = Arc::new(AtomicBool::new(true));
        builds.slots.clear();
        builds.publications.clear();
        builds.retired.clear();
        registry.entries.clear();
    }
    builds.generation = Some(generation);
    // A loss frame normally skips Render entirely. Also reject accidental
    // same-generation Prepare calls without queue access or result publication.
    // Only a replacement generation may reopen the gate above.
    if !builds.allowed.load(Ordering::Acquire) {
        failure(
            status,
            false,
            EmberPrepareErrorKind::GpuCreation,
            String::from("GPU materialization device abandoned; waiting for recovery"),
        );
        return;
    }
    builds.collect(queue);
    builds
        .slots
        .retain(|handle, _| extracted.entries.contains_key(handle));
    builds
        .publications
        .retain(|handle, _| extracted.entries.contains_key(handle));
    let mut removed = Vec::new();
    for (handle, entry) in &mut registry.entries {
        entry.active = extracted.entries.contains_key(handle);
        if !entry.active && builds.retired.len() + removed.len() < CAPACITY {
            removed.push(*handle);
        }
    }
    for handle in removed {
        if let Some(entry) = registry.entries.remove(&handle) {
            builds.retire(queue, entry);
        }
    }
    for (handle, input) in &extracted.entries {
        match builds
            .observe(*handle, input, external)
            .and_then(|()| BuildRequest::new(input, external, generation))
            .and_then(|request| builds.request(*handle, request))
        {
            Ok(()) => {}
            Err(error) => {
                // An invalid latest publication must invalidate an in-flight
                // older request too; it may never publish behind that error.
                builds.block(*handle, input);
                let kind = if input.compiled.is_none() || input.graph_revision.is_none() {
                    EmberPrepareErrorKind::GraphUnavailable
                } else {
                    EmberPrepareErrorKind::ExternalResources
                };
                failure(status, registry.entries.contains_key(handle), kind, error);
            }
        }
    }

    // Poll only after updating desired keys. A result can never become resident
    // for one frame merely because the latest publication arrived with it.
    let mut published = None;
    if builds.retired.len() < CAPACITY {
        let result = builds.active.as_ref().and_then(|active| {
            match active
                .receiver
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .try_recv()
            {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err(String::from("GPU build worker disconnected")))
                }
            }
        });
        if let Some(result) = result {
            let active = builds.active.take().expect("polled active build");
            let _ = active.thread.join();
            let current = builds.slots.get(&active.handle).is_some_and(|slot| {
                slot.request.key == active.key
                    && active.key.generation == generation
                    && !matches!(slot.phase, BuildPhase::Blocked)
            });
            if current {
                match result {
                    Err(error) => {
                        if let Some(slot) = builds.slots.get_mut(&active.handle) {
                            slot.phase = BuildPhase::Failed(error);
                        }
                    }
                    Ok(product) => {
                        let Materialized {
                            state,
                            uploads,
                            request,
                        } = product;
                        let imports = builds.slots[&active.handle].request.imports.clone();
                        let mut entry = EmberGpuAsset {
                            graph: request.key.graph,
                            graph_revision: request.key.revision,
                            compiled: (*request.compiled).clone(),
                            state,
                            stage_counts: Vec::new(),
                            active: true,
                            external_imports: Some(imports),
                        };
                        let input = &extracted.entries[&active.handle];
                        let mut upload_attempted = false;
                        let ready = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            // Validate parameters/counts/attributes before publishing; a
                            // failed new variant cannot replace a last known-good state.
                            let staged = StagedUploads(Mutex::new(uploads));
                            prepare_entry(&mut entry, &staged, input)?;
                            for (buffer, offset, bytes) in staged
                                .0
                                .into_inner()
                                .unwrap_or_else(|error| error.into_inner())
                            {
                                upload_attempted = true;
                                queue.write_buffer(buffer, offset, &bytes);
                            }
                            Ok::<(), String>(())
                        }))
                        .unwrap_or_else(|_| {
                            Err(String::from("GPU build publication upload panicked"))
                        });
                        match ready {
                            Ok(()) => {
                                if let Some(previous) =
                                    registry.entries.insert(active.handle, entry)
                                {
                                    builds.retire(queue, previous);
                                }
                                if let Some(slot) = builds.slots.get_mut(&active.handle) {
                                    slot.phase = BuildPhase::Resident;
                                }
                                published = Some(active.handle);
                            }
                            Err(error) => {
                                if upload_attempted {
                                    builds.retire_failed_upload(entry);
                                }
                                // Otherwise no real upload/submission referenced this state.
                                if let Some(slot) = builds.slots.get_mut(&active.handle) {
                                    slot.phase = BuildPhase::Failed(error);
                                }
                            }
                        }
                    }
                }
            }
            // Non-current product drops here; never-submitted resources are
            // destroyed immediately, with external leases still held.
        }
    }

    for (handle, slot) in &builds.slots {
        match &slot.phase {
            BuildPhase::Failed(error) => failure(
                status,
                registry.entries.contains_key(handle),
                EmberPrepareErrorKind::GpuCreation,
                error.clone(),
            ),
            // Already reported while processing this frame's invalid request.
            BuildPhase::Blocked => {}
            BuildPhase::Resident => {
                if let Some(entry) = registry.entries.get_mut(handle) {
                    entry.external_imports = Some(slot.request.imports.clone());
                    let ready = if published == Some(*handle) {
                        Ok(())
                    } else {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            prepare_entry(entry, queue, &extracted.entries[handle])
                        }))
                        .unwrap_or_else(|_| Err(String::from("resident graph upload panicked")))
                    };
                    if let Err(error) = ready {
                        failure(status, true, EmberPrepareErrorKind::ParameterUpload, error);
                    } else {
                        status.updated_graphs = status.updated_graphs.saturating_add(1);
                        if status.outcome == EmberPrepareOutcome::Idle {
                            status.outcome = EmberPrepareOutcome::Updated;
                        }
                    }
                }
            }
            BuildPhase::Queued | BuildPhase::Running => {
                status.pending_graphs = status.pending_graphs.saturating_add(1);
                if registry.entries.contains_key(handle) {
                    status.preserved_graphs = status.preserved_graphs.saturating_add(1);
                    if status.outcome == EmberPrepareOutcome::Idle {
                        status.outcome = EmberPrepareOutcome::PreservedPrevious;
                    }
                }
            }
        }
    }
    builds.collect(queue);
    builds.start(device, &registry.entries);
}

fn prepare_entry(
    entry: &mut EmberGpuAsset,
    queue: &impl RenderQueue,
    input: &EmberRenderAsset,
) -> Result<(), String> {
    let prepared = entry
        .compiled
        .prepare_asset_parameters(&input.asset, &input.runtime_values)
        .map_err(|error| format!("parameters: {error:?}"))?;
    let mut counts = (*input.stage_counts).clone();
    if counts.is_empty() && !entry.compiled.dispatches.is_empty() {
        let slots = entry
            .compiled
            .dispatches
            .iter()
            .map(|dispatch| dispatch.stage_index + 1)
            .max()
            .unwrap_or(0);
        counts.resize(slots, 0);
        for dispatch in &entry.compiled.dispatches {
            counts[dispatch.stage_index] = dispatch.default_count;
        }
    }
    // Validate/stage the entire update before touching a resident buffer, so
    // malformed counts/attributes cannot leave half-updated parameters behind.
    let staged = StagedUploads::default();
    entry
        .state
        .update_parameters(&staged, &prepared)
        .map_err(|error| format!("parameter upload: {error:?}"))?;
    entry
        .state
        .update_dispatch_counts(&staged, &counts)
        .map_err(|error| format!("dispatch counts: {error:?}"))?;
    entry
        .state
        .upload_attribute_bytes(&staged, 0, &input.attribute_bytes)
        .map_err(|error| format!("attributes: {error:?}"))?;
    for (buffer, offset, bytes) in staged
        .0
        .into_inner()
        .unwrap_or_else(|error| error.into_inner())
    {
        queue.write_buffer(buffer, offset, &bytes);
    }
    entry.stage_counts = counts;
    Ok(())
}

#[cfg(test)]
mod tests;
