//! Automatic, queue-ordered Native camera, masked and GI feedback.
//!
//! Cleanup submits one auxiliary graph across all submitted views. The next
//! PrepareAssets polls at most two RHI tickets once and delivers their original
//! submission stamp to the scheduler. Every GPU owner retains its creator.

use std::{
    collections::{BTreeMap, BTreeSet},
    mem::{offset_of, size_of},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
};

use prism_ecs::prelude::{Res, ResMut, Resource, World};
use prism_render_architecture::ray_scene::NATIVE_GI_TRACE_HIT_WORDS;
use prism_render_architecture::texture_streaming::TexturePageKey;
use prism_render_driver::{self as rhi, FrameSync, Instance, RenderDevice, RenderQueue};
use prism_render_graph::{
    BufferDesc, ImportedBuffer, ImportedTexture, PassFlags, RenderGraph, SizeClass, TextureDesc,
};
use prism_render_material::directional_parameters::{
    DIRECTIONAL_PARAMETER_HEADER_WORDS, DIRECTIONAL_PARAMETER_OWNER_WORD,
    DIRECTIONAL_PARAMETER_TEXTURE_COUNT_WORD, DIRECTIONAL_PARAMETER_VERSION,
};
use prism_render_material::{
    shaders::MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE, GpuMaterialHeader, GpuMaterialTexture,
    MaterialSamplerPolicy, MaterialVtSourceDescriptor, NO_VIRTUAL_TEXTURE, PORTABLE_TEXTURE_ATLAS,
};

use super::masked_feedback::{MaskedFeedbackBatch, SAMPLES_PER_DRAW, SAMPLE_WORDS, STREAM_BYTES};
use super::{
    NativeMaterialVt, NativeVtFeedbackOrigin, NativeVtScheduler, NativeVtSources,
    MAX_NATIVE_VT_FEEDBACK,
};
type MaskedInput<D> = Option<(Arc<MaskedFeedbackBatch<D>>, u32)>;
use crate::{
    display_transform_gpu::OffscreenFrameOutput,
    lighting_trace_gpu::{
        gi_feedback::GiFeedbackPublication, LightingTraceState, TraceGraphBuffer,
    },
    material::{MaterialBufferSnapshot, MaterialParameterBuffers, RenderMaterials},
    runtime_resource::RenderRuntimeResource,
    surface_view_targets::{SurfaceViewOutput, SurfaceViewTargets},
    target::TextureTargetRegistry,
    NativeFrameExecution, NativeFramePhase, RenderRecord, RenderTarget, SurfaceViewQueues,
    WindowFrameStatus, WindowRenderRequests, WindowRenderTargets,
};

const MAX_PENDING: usize = 2;
const RECORD_BYTES: usize = 16;
const PARAM_BYTES: u64 = 48;
const WORKGROUP: u32 = 64;
// One pixel/material-row lane reserves two mips with four texels each. These
// are records within the existing global budget, not eight extra samples.
// Directional sampling reserves this many records for EACH anisotropic tap.
const RECORDS_PER_LANE: usize = 8;
const WORKING_SET_TTL: u64 = 32;

/// Physical binding identity only: a cached recipe must not own a trace frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GiInputKey {
    view: usize,
    mode: u32,
    buffer: TraceGraphBuffer,
    offset_words: u32,
    samples: u32,
}

impl GiInputKey {
    fn new(view: usize, buffer: TraceGraphBuffer, offset_words: u32, samples: u32) -> Option<Self> {
        let words = buffer.size_bytes / 4;
        let expected_offset = u64::from(samples).checked_mul(NATIVE_GI_TRACE_HIT_WORDS as u64)?;
        let end = u64::from(offset_words).checked_add(u64::from(samples) * SAMPLE_WORDS as u64)?;
        if samples == 0
            || u64::from(offset_words) != expected_offset
            || buffer.size_bytes % 4 != 0
            || words > u64::from(u32::MAX)
            || end > words
        {
            return None;
        }
        Some(Self {
            view,
            mode: 2,
            buffer,
            offset_words,
            samples,
        })
    }
}

fn gi_fits_limits(device: &impl RenderDevice, buffer: TraceGraphBuffer) -> bool {
    let limits = &device.capabilities().limits;
    buffer.size_bytes <= limits.max_storage_buffer_binding_size
        && buffer.size_bytes <= limits.max_buffer_size
}

/// One exact submission identity owns the aggregate. A page retains its last
/// observed submission frame, never the frame of an unrelated later readback.
#[derive(Default)]
struct FeedbackWorkingSet {
    origin: Option<NativeVtFeedbackOrigin>,
    pages: BTreeMap<TexturePageKey, u64>,
    oldest: BTreeSet<(u64, TexturePageKey)>,
}

impl FeedbackWorkingSet {
    fn set_origin(&mut self, origin: Option<NativeVtFeedbackOrigin>) -> bool {
        if self.origin == origin {
            return false;
        }
        self.origin = origin;
        self.pages.clear();
        self.oldest.clear();
        true
    }

    fn expire(&mut self, frame: u64) -> bool {
        let mut changed = false;
        while let Some(&(seen, page)) = self.oldest.first() {
            if frame.saturating_sub(seen) <= WORKING_SET_TTL {
                break;
            }
            self.oldest.pop_first();
            self.pages.remove(&page);
            changed = true;
        }
        changed
    }

    fn merge(
        &mut self,
        origin: &NativeVtFeedbackOrigin,
        captured: u64,
        frame: u64,
        pages: impl IntoIterator<Item = TexturePageKey>,
    ) -> bool {
        if self.origin.as_ref() != Some(origin) || frame.saturating_sub(captured) > WORKING_SET_TTL
        {
            return false;
        }
        for page in pages.into_iter().take(MAX_NATIVE_VT_FEEDBACK) {
            let seen = if let Some(&previous) = self.pages.get(&page) {
                self.oldest.remove(&(previous, page));
                previous.max(captured)
            } else {
                if self.pages.len() == MAX_NATIVE_VT_FEEDBACK {
                    let &(old_frame, old_page) = self.oldest.first().expect("full working set");
                    // Equal-age eviction is key ordered, independent of input
                    // traversal. Never grow either index past the fixed cap.
                    if (captured, page) <= (old_frame, old_page) {
                        continue;
                    }
                    self.oldest.pop_first();
                    self.pages.remove(&old_page);
                }
                captured
            };
            self.pages.insert(page, seen);
            self.oldest.insert((seen, page));
        }
        true
    }

    fn demand(&self) -> Vec<TexturePageKey> {
        self.pages.keys().copied().collect()
    }
}

/// Observable production feedback evidence. Counters never count fabricated
/// requests; `supported` becomes known after an actual RHI readback admission.
#[derive(Clone, Debug, Default, Resource)]
pub struct NativeVtFeedbackStatus {
    /// Default Cleanup invocations, including frames without eligible views.
    pub capture_checks: u64,
    /// Last normal admission wait, without allocating a diagnostic each frame.
    pub last_skip: Option<&'static str>,
    /// Auxiliary graphs successfully submitted on the Native runtime.
    pub submissions: u64,
    /// Submitted auxiliary graphs that actually selected the GI logical input.
    pub gi_submissions: u64,
    /// Ray sample positions selected by those graphs, before GPU validity checks;
    /// excludes material-row/tap expansion and unsampled producer capacity.
    pub gi_samples: u64,
    /// Successfully delivered and decoded readbacks, including empty batches.
    pub completed: u64,
    /// Unique requests delivered to the scheduler, before its stale filtering.
    pub requests: u64,
    /// Admission, submission, readback, or malformed-payload failures.
    pub errors: u64,
    /// Records rejected by the bounded parser (background is not an error).
    pub rejected_records: u64,
    /// Completed batches superseded by newer frames or device recovery.
    pub discarded_batches: u64,
    /// Captures skipped because both asynchronous slots are occupied.
    pub backpressure: u64,
    /// GPU buffer/bind-group batch allocations (at most two cached at a time).
    pub allocations: u64,
    /// Idle cached batches reused without GPU resource allocation.
    pub reuses: u64,
    /// Replacements caused by changed physical material snapshot bindings.
    pub material_binding_changes: u64,
    /// Replacements caused by a different pre-discard stream allocation.
    pub masked_binding_changes: u64,
    /// Number of currently retained readback tickets, always at most two.
    pub pending: usize,
    /// None until attempted; false explicitly identifies an unsupported RHI.
    pub supported: Option<bool>,
    pub last_submitted_frame: Option<u64>,
    pub last_completed_frame: Option<u64>,
    pub last_error: Option<String>,
}

impl NativeVtFeedbackStatus {
    fn error(&mut self, error: impl core::fmt::Debug) {
        self.errors = self.errors.saturating_add(1);
        self.last_error = Some(format!("{error:?}"));
    }
}

struct Pending<D: RenderDevice> {
    ticket: Box<dyn rhi::BufferReadback>,
    owner: Arc<Batch<D>>,
    // Delivery and queue completion independently pin the exact trace allocation.
    _gi_owner: Option<Arc<GiFeedbackPublication>>,
    origin: NativeVtFeedbackOrigin,
    sources: BTreeMap<u32, MaterialVtSourceDescriptor>,
    generation: u64,
    frame: u64,
    records: usize,
}

pub(crate) struct NativeVtFeedbackState<D: RenderDevice> {
    pending: Vec<Pending<D>>,
    pipeline: Option<Arc<Pipeline<D>>>,
    batches: Vec<Arc<Batch<D>>>,
    unsupported: Option<(Arc<D>, u64)>,
    last_polled: Option<u64>,
    last_capture: Option<u64>,
    last_delivered: Option<(u64, u64)>,
    working_set: FeedbackWorkingSet,
}

impl<D: RenderDevice> Default for NativeVtFeedbackState<D> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            pipeline: None,
            batches: Vec::new(),
            unsupported: None,
            last_polled: None,
            last_capture: None,
            last_delivered: None,
            working_set: FeedbackWorkingSet::default(),
        }
    }
}
impl<D: RenderDevice + Send + Sync + 'static> Resource for NativeVtFeedbackState<D> {}

pub(crate) fn init_feedback<D: RenderDevice + Send + Sync + 'static>(world: &mut World) {
    world.init_resource::<NativeVtFeedbackState<D>>();
    world.init_resource::<NativeVtFeedbackStatus>();
    world.init_resource::<super::masked_feedback::MaskedFeedbackPool<D>>();
}

/// Each ticket is polled once per extraction; completion does not require a
/// subsequent capture, and unsupported/no-image frames never allocate a ticket.
pub(crate) fn poll_feedback<I>(
    runtime: Res<RenderRuntimeResource<I>>,
    record: Res<RenderRecord>,
    mut state: ResMut<NativeVtFeedbackState<I::Device>>,
    mut status: ResMut<NativeVtFeedbackStatus>,
    mut trace: ResMut<LightingTraceState>,
    mut scheduler: Option<ResMut<NativeVtScheduler>>,
    vt: Option<Res<NativeMaterialVt<I::Device>>>,
    sources: Option<Res<NativeVtSources>>,
    materials: Res<RenderMaterials>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    if state.last_polled == Some(record.frame_index) {
        return;
    }
    state.last_polled = Some(record.frame_index);
    let runtime = runtime.runtime();
    let device = runtime.device_handle();
    let generation = runtime.device_generation();
    let origin = match (scheduler.as_deref(), vt.as_deref(), sources.as_deref()) {
        (Some(scheduler), Some(vt), Some(sources)) => scheduler
            .feedback_origin(runtime, vt, sources, &materials)
            .ok(),
        _ => None,
    };
    let previous = state.working_set.origin.clone();
    let changed = state.working_set.set_origin(origin);
    let expired = state.working_set.expire(record.frame_index);
    if changed || expired {
        if let (Some(scheduler), Some(origin)) = (
            scheduler.as_mut(),
            state.working_set.origin.clone().or(previous),
        ) {
            // On identity loss this is an empty demand stamped with its old
            // identity; old pages can never acquire the new origin.
            scheduler.set_feedback(origin, state.working_set.demand());
        }
    }
    // Old-device batches may remain pinned by graph/copy callbacks. Eviction
    // only removes the cache's reference; their creator is retained with them.
    state.batches.retain(|batch| {
        batch.pipeline.generation == generation && Arc::ptr_eq(&batch.pipeline.device, &device)
    });
    for mut pending in core::mem::take(&mut state.pending) {
        if pending.generation != generation
            || !Arc::ptr_eq(&pending.owner.pipeline.device, &device)
            || state.working_set.origin.as_ref() != Some(&pending.origin)
        {
            // The queue callback and runtime graph owner still retain resources
            // after cancellation; a cancelled ticket never authorizes feedback.
            status.discarded_batches = status.discarded_batches.saturating_add(1);
            continue;
        }
        match pending.ticket.try_complete() {
            Ok(None) => state.pending.push(pending),
            Err(error) => status.error(error),
            Ok(Some(ranges)) => {
                if state
                    .last_delivered
                    .is_some_and(|(epoch, frame)| epoch == generation && frame >= pending.frame)
                {
                    status.discarded_batches = status.discarded_batches.saturating_add(1);
                    continue;
                }
                match parse_feedback(&ranges, pending.records, &pending.sources) {
                    Ok((pages, rejected)) => {
                        let Some(scheduler) = scheduler.as_mut() else {
                            status.error("NativeVtScheduler missing at feedback completion");
                            continue;
                        };
                        status.rejected_records =
                            status.rejected_records.saturating_add(rejected as u64);
                        if !state.working_set.merge(
                            &pending.origin,
                            pending.frame,
                            record.frame_index,
                            pages,
                        ) {
                            status.discarded_batches = status.discarded_batches.saturating_add(1);
                            continue;
                        }
                        status.requests = status.requests.saturating_add(
                            scheduler.set_feedback(
                                state
                                    .working_set
                                    .origin
                                    .clone()
                                    .expect("matching feedback origin"),
                                state.working_set.demand(),
                            ) as u64,
                        );
                        status.completed = status.completed.saturating_add(1);
                        status.last_completed_frame = Some(pending.frame);
                        state.last_delivered = Some((generation, pending.frame));
                    }
                    Err(error) => status.error(error),
                }
            }
        }
    }
    status.pending = state.pending.len();
    // The auxiliary copy's owners were processed above. Retire only slots
    // without any graph/readback reader, before VT Prepare tries either slice.
    trace.retire_feedback_inputs(record.frame_index, generation);
}

/// Runs after Phase on the same device/queue. One batch and origin cover the
/// union of views; no per-camera set_feedback can erase another camera's demand.
pub(crate) fn capture_feedback<I>(
    (runtime, record, queues, buffers, materials, scheduler, vt, sources): (
        Res<RenderRuntimeResource<I>>,
        Res<RenderRecord>,
        Res<SurfaceViewQueues>,
        Res<MaterialParameterBuffers>,
        Res<RenderMaterials>,
        Option<Res<NativeVtScheduler>>,
        Option<Res<NativeMaterialVt<I::Device>>>,
        Option<Res<NativeVtSources>>,
    ),
    (mut targets, mut execution, mut state, mut status): (
        ResMut<SurfaceViewTargets<I::Device>>,
        ResMut<NativeFrameExecution>,
        ResMut<NativeVtFeedbackState<I::Device>>,
        ResMut<NativeVtFeedbackStatus>,
    ),
    (windows, requests, offscreen, textures): (
        Res<WindowRenderTargets<I>>,
        Res<WindowRenderRequests<I>>,
        Res<OffscreenFrameOutput>,
        Res<TextureTargetRegistry<I::Device>>,
    ),
    trace: Res<LightingTraceState>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    let runtime = runtime.runtime();
    let frame = record.frame_index;
    let generation = runtime.device_generation();
    status.capture_checks = status.capture_checks.saturating_add(1);
    status.last_skip = None;
    if execution.frame_index() != frame
        || !matches!(
            execution.phase(),
            NativeFramePhase::Submitted | NativeFramePhase::Completed
        )
        || !queues.is_ready()
        || queues.frame_index != frame
        || queues.device_generation != generation
        || state.last_capture == Some(frame)
    {
        status.last_skip = Some("frame or camera queues were not submitted for this extraction");
        return;
    }
    let (Some(scheduler), Some(vt), Some(sources)) =
        (scheduler.as_deref(), vt.as_deref(), sources.as_deref())
    else {
        status.last_skip = Some("VT scheduler, owner or sources absent");
        return;
    };
    if !scheduler.is_ready() {
        status.last_skip = Some("VT residency is not ready");
        return;
    }
    let source_metadata: BTreeMap<_, _> = materials
        .referenced_texture_images()
        .values()
        .filter_map(|slot| sources.get(slot.index))
        .map(|source| {
            let descriptor = source.layout().descriptor();
            (descriptor.texture_id(), descriptor)
        })
        .collect();
    // This gate precedes GPU allocation, snapshots and pipeline creation. The
    // existing no-image/one-mip frame graph and submission counts stay intact.
    if !source_metadata
        .values()
        .any(|source| source.mip_count() > 1)
    {
        status.last_skip = Some("no referenced multi-mip source");
        return;
    }
    let device = runtime.device_handle();
    if state
        .unsupported
        .as_ref()
        .is_some_and(|(creator, epoch)| *epoch == generation && Arc::ptr_eq(creator, &device))
    {
        return;
    }
    if state.pending.len() == MAX_PENDING {
        status.backpressure = status.backpressure.saturating_add(1);
        return;
    }
    let Some(snapshot) = buffers.snapshot() else {
        status.error("Native VT feedback requires an owned material snapshot");
        return;
    };
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    if !Arc::ptr_eq(&erased, &snapshot.device_identity()) {
        status.error("Native VT feedback material creator mismatch");
        return;
    }
    let origin = match scheduler.feedback_origin(runtime, vt, sources, &materials) {
        Ok(origin) => origin,
        Err(error) => {
            status.error(error);
            return;
        }
    };
    // Desired targets can include a window whose acquisition was skipped.
    // Require the actual output's submission evidence before reading its GBuffer.
    let submitted_views: Vec<_> = targets
        .iter(runtime)
        .filter(|(key, _)| {
            queues.get(key.camera).is_some()
                && match key.output {
                    SurfaceViewOutput::Offscreen(0) => offscreen.latest().is_some_and(|receipt| {
                        receipt.frame_index() == frame && receipt.device_generation() == generation
                    }),
                    SurfaceViewOutput::Offscreen(route) => textures
                        .resolve(runtime, route)
                        .and_then(|(handle, _)| textures.receipt(handle))
                        .is_some_and(|receipt| receipt.frame_index == frame && receipt.submitted),
                    SurfaceViewOutput::Window(id) => {
                        requests
                            .render_outputs()
                            .is_some_and(|outputs| outputs.iter().any(|(window, _)| *window == id))
                            && matches!(
                                windows.status(id),
                                Some(WindowFrameStatus::Presented { .. })
                            )
                    }
                }
        })
        .map(|(key, target)| (key.camera, *target))
        .collect();
    if submitted_views.is_empty() {
        status.last_skip = Some("no camera target has a current output submission receipt");
        return;
    }
    let mut views = Vec::new();
    let mut masked = Vec::<MaskedInput<I::Device>>::new();
    let mut extents = Vec::new();
    for (camera, target) in submitted_views {
        views.push(target);
        masked.push(None);
        extents.push([target.viewport().width, target.viewport().height]);
        // A separate logical input per selected draw preserves demand even
        // behind a visible background or another cold masked material.
        let queues = &queues.get(camera).expect("submitted camera queue").queues;
        for (index, _) in queues.phase(crate::RenderPhase::Opaque).iter().enumerate() {
            for binding in queues.dynamic_bind_groups(crate::RenderPhase::Opaque, index) {
                if binding.index != 2 {
                    continue;
                }
                for owner in &binding.external_owners {
                    let Ok(stream) = owner.clone().downcast::<MaskedFeedbackBatch<I::Device>>()
                    else {
                        continue;
                    };
                    if stream.frame() != frame
                        || stream.generation != generation
                        || !Arc::ptr_eq(&stream.device, &device)
                    {
                        continue;
                    }
                    let Some(draw) = stream.draw_index(binding.bind_group) else {
                        continue;
                    };
                    views.push(target);
                    masked.push(Some((stream, (draw * SAMPLES_PER_DRAW) as u32)));
                    extents.push([SAMPLES_PER_DRAW as u32, 1]);
                }
            }
        }
    }
    // A stale, mismatched or oversized GI stream omits only this input. The
    // camera and pre-discard masked inputs retain their existing admission.
    let gi = trace
        .feedback_publication()
        .filter(|publication| {
            publication.matches(&erased, generation, frame, &snapshot)
                && GiInputKey::new(
                    views.len(),
                    publication.buffer,
                    publication.offset_words,
                    publication.samples,
                )
                .is_some()
                && gi_fits_limits(&*device, publication.buffer)
        })
        .cloned();
    let gi_key = gi.as_ref().and_then(|publication| {
        GiInputKey::new(
            views.len(),
            publication.buffer,
            publication.offset_words,
            publication.samples,
        )
    });
    if let Some(input) = gi_key {
        // Raw input does not sample these textures, but all layout entries
        // still need valid bindings from an actually submitted view.
        views.push(views[0]);
        masked.push(None);
        extents.push([input.samples, 1]);
    }
    let (max_rows, tap_budget) = capture_shape(&materials);
    let sampling = plan_samples_with_tap_budget(&extents, max_rows, frame, tap_budget);
    let records = sampling
        .iter()
        .map(|sample| sample.slots as usize)
        .sum::<usize>();
    if records == 0 {
        return;
    }
    if let Err(error) = validate_limits(&*device, &snapshot, &extents) {
        status.error(error);
        return;
    }
    if state.pipeline.as_ref().is_none_or(|pipeline| {
        pipeline.generation != generation || !Arc::ptr_eq(&pipeline.device, &device)
    }) {
        state.unsupported = None;
        status.supported = None;
        match catch_unwind(AssertUnwindSafe(|| {
            Pipeline::new(device.clone(), generation)
        })) {
            Ok(pipeline) => state.pipeline = Some(Arc::new(pipeline)),
            Err(_) => {
                status.error("Native VT feedback pipeline creation failed");
                return;
            }
        }
    }
    let mut key = BatchKey::new(&snapshot, &views, &sampling);
    key.masked = masked
        .iter()
        .map(|input| {
            input
                .as_ref()
                .map(|(batch, offset)| (batch.stream, *offset))
        })
        .collect();
    key.gi = gi_key;
    let batch = match batch_slot(&state.batches, &key) {
        BatchSlot::Reuse(slot) => {
            status.reuses = status.reuses.saturating_add(1);
            state.batches[slot].clone()
        }
        BatchSlot::Busy => {
            status.backpressure = status.backpressure.saturating_add(1);
            return;
        }
        decision => {
            if let BatchSlot::Replace(slot) = decision {
                let previous = &state.batches[slot].key;
                status.material_binding_changes += u64::from(
                    previous.headers != key.headers
                        || previous.rows != key.rows
                        || previous.parameters != key.parameters,
                );
                status.masked_binding_changes += u64::from(previous.masked != key.masked);
            }
            let pipeline = state
                .pipeline
                .as_ref()
                .expect("feedback pipeline admitted")
                .clone();
            let batch = match catch_unwind(AssertUnwindSafe(|| {
                Batch::new_mixed(pipeline, snapshot, key, &views, &sampling, records, &masked)
            })) {
                Ok(batch) => Arc::new(batch),
                Err(_) => {
                    status.error("Native VT feedback batch allocation failed");
                    return;
                }
            };
            if let BatchSlot::Replace(slot) = decision {
                state.batches[slot] = batch.clone();
            } else {
                state.batches.push(batch.clone());
            }
            status.allocations = status.allocations.saturating_add(1);
            batch
        }
    };
    // Eligibility was proven before cloning the cache reference. A pending
    // ticket, graph lease or completion callback prevents entering this path.
    batch.last_used.store(frame, Ordering::Relaxed);
    batch.write_uniforms(&views, &sampling, runtime.queue());
    let graph = batch.graph_with_gi(&views, &sampling, gi.as_ref());
    // Only selected GI work contributes to evidence or pins a pending ticket.
    let gi_samples = selected_gi_samples(gi_key, &sampling);
    let gi_owner = gi.filter(|_| gi_samples != 0);
    state.last_capture = Some(frame);
    let submitted = crate::native_frame::execute_native_graph(&mut execution, runtime, graph);
    let ticket = match submitted {
        Ok(_) => {
            status.submissions = status.submissions.saturating_add(1);
            record_gi_submission(&mut status, gi_samples);
            status.last_submitted_frame = Some(frame);
            runtime.queue().request_buffer_readback(
                &[rhi::BufferReadbackRange {
                    buffer: batch.output.expect("allocated feedback output"),
                    offset: 0,
                    size: (records * RECORD_BYTES) as u64,
                }],
                (MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES) as u64,
            )
        }
        Err(error) => {
            status.error(error);
            // Register retention even when submission reported failure: a
            // backend may already have consumed recorded commands.
            retain_through_completion(runtime.queue(), batch.clone());
            retain_gi_through_completion(runtime.queue(), gi_owner);
            if let Err(error) = targets.seal_submissions(runtime) {
                status.error(error);
            }
            return;
        }
    };
    // This callback is AFTER the readback copy, including failed admission.
    // Dropping state/ticket or recovering cannot retire submitted GPU objects.
    retain_through_completion(runtime.queue(), batch.clone());
    retain_gi_through_completion(runtime.queue(), gi_owner.clone());
    if let Err(error) = targets.seal_submissions(runtime) {
        status.error(error);
        return;
    }
    match ticket {
        Ok(ticket) => {
            status.supported = Some(true);
            state.pending.push(Pending {
                ticket,
                owner: batch,
                _gi_owner: gi_owner,
                origin,
                sources: source_metadata,
                generation,
                frame,
                records,
            });
        }
        Err(error) => {
            readback_failure(&mut state, &mut status, device, generation, error);
        }
    }
    status.pending = state.pending.len();
}

fn record_gi_submission(status: &mut NativeVtFeedbackStatus, samples: u32) {
    if samples != 0 {
        status.gi_submissions = status.gi_submissions.saturating_add(1);
        status.gi_samples = status.gi_samples.saturating_add(u64::from(samples));
    }
}

fn selected_gi_samples(input: Option<GiInputKey>, sampling: &[Sampling]) -> u32 {
    input
        .and_then(|input| {
            sampling
                .iter()
                .find(|sample| sample.view == input.view)
                .map(|sample| sample.samples)
        })
        .unwrap_or(0)
}

fn retain_gi_through_completion(queue: &impl FrameSync, owner: Option<Arc<GiFeedbackPublication>>) {
    if let Some(owner) = owner {
        queue.on_submitted_work_done(Box::new(move || drop(owner)));
    }
}

fn retain_through_completion<D: RenderDevice + Send + Sync + 'static>(
    queue: &impl FrameSync,
    owner: Arc<Batch<D>>,
) {
    queue.on_submitted_work_done(Box::new(move || drop(owner)));
}

fn readback_failure<D: RenderDevice>(
    state: &mut NativeVtFeedbackState<D>,
    status: &mut NativeVtFeedbackStatus,
    device: Arc<D>,
    generation: u64,
    error: rhi::BufferReadbackError,
) {
    status.error(error);
    if error == rhi::BufferReadbackError::Unsupported {
        status.supported = Some(false);
        state.unsupported = Some((device, generation));
    }
}

#[derive(Clone, Copy, Debug)]
struct Sampling {
    view: usize,
    offset: u32,
    slots: u32,
    samples: u32,
    lanes: u32,      // Logical material-row lanes per sampled pixel.
    tap_budget: u32, // Each lane reserves eight records per directional tap.
    row_phase: u32,
    sample_phase: u32,
}

fn capture_shape(materials: &RenderMaterials) -> (u32, u32) {
    let mut max_rows = 0;
    let mut tap_budget = 1;
    for record in (0..materials.registry().capacity())
        .filter_map(|index| materials.registry().record_at(index))
    {
        max_rows = max_rows.max(record.textures.len() as u32);
        for row in &record.textures {
            if row.virtual_texture_id < PORTABLE_TEXTURE_ATLAS
                && row.virtual_texture_width > 0
                && row.virtual_texture_height > 0
                && row.virtual_texture_width <= 0x00ff_ffff
                && row.virtual_texture_height <= 0x00ff_ffff
                && row.virtual_texture_page_size > 0
                && row.sampler_policy().is_valid()
            {
                tap_budget = tap_budget.max(row.sampler_anisotropy);
            }
        }
    }
    (max_rows, tap_budget)
}

#[cfg(test)]
fn plan_samples(extents: &[[u32; 2]], rows: u32, frame: u64) -> Vec<Sampling> {
    plan_samples_with_tap_budget(extents, rows, frame, 1)
}

fn plan_samples_with_tap_budget(
    extents: &[[u32; 2]],
    rows: u32,
    frame: u64,
    tap_budget: u32,
) -> Vec<Sampling> {
    if extents.is_empty()
        || rows == 0
        || !(1..=MaterialSamplerPolicy::MAX_ANISOTROPY).contains(&tap_budget)
    {
        return Vec::new();
    }
    let records_per_lane = RECORDS_PER_LANE * tap_budget as usize;
    let lane_budget = MAX_NATIVE_VT_FEEDBACK / records_per_lane;
    let count = extents.len().min(lane_budget);
    let first = if extents.len() > count {
        (frame % extents.len() as u64) as usize
    } else {
        0
    };
    let mut offset = 0;
    (0..count)
        .filter_map(|index| {
            let view = (first + index) % extents.len();
            let quota = (lane_budget / count + usize::from(index < lane_budget % count)) as u32;
            let lanes = rows.min(quota);
            let pixels = u64::from(extents[view][0]) * u64::from(extents[view][1]);
            let samples = pixels.min(u64::from(quota / lanes)) as u32;
            if samples == 0 {
                return None;
            }
            let slots = samples * lanes * records_per_lane as u32;
            // When views rotate, advance a view's row only when that view is
            // sampled. Using frame % rows can permanently starve rows when
            // the view count and row count share a period.
            let visits = if extents.len() > count {
                let cycle = frame / extents.len() as u64;
                let position = (frame % extents.len() as u64) as usize;
                let end = view + 1;
                let start = (end + extents.len() - count) % extents.len();
                let before = if start < end {
                    position.min(end).saturating_sub(start)
                } else {
                    position.min(end) + position.saturating_sub(start)
                };
                cycle * count as u64 + before as u64
            } else {
                frame
            };
            let sample = Sampling {
                view,
                offset,
                slots,
                samples,
                lanes,
                tap_budget,
                row_phase: (visits % u64::from(rows)) as u32,
                // If rows need multiple captures, finish a complete row sweep
                // before moving pixels so row/stratum periods cannot alias.
                sample_phase: ((if lanes < rows {
                    visits / u64::from(rows)
                } else {
                    visits
                }) % pixels) as u32,
            };
            offset += slots;
            Some(sample)
        })
        .collect()
}

fn parse_feedback(
    ranges: &[Vec<u8>],
    records: usize,
    sources: &BTreeMap<u32, MaterialVtSourceDescriptor>,
) -> Result<(Vec<TexturePageKey>, usize), &'static str> {
    if records == 0
        || records > MAX_NATIVE_VT_FEEDBACK
        || ranges.len() != 1
        || ranges[0].len() != records * RECORD_BYTES
    {
        return Err("Native VT feedback readback length/budget mismatch");
    }
    let mut seen = BTreeSet::new();
    let mut rejected = 0;
    for record in ranges[0].chunks_exact(RECORD_BYTES) {
        let word = |index: usize| {
            u32::from_le_bytes(
                record[index * 4..index * 4 + 4]
                    .try_into()
                    .expect("four-byte word"),
            )
        };
        let texture = word(0);
        if texture == NO_VIRTUAL_TEXTURE {
            continue;
        }
        let (mip, x, y) = (word(1), word(2), word(3));
        let valid = sources.get(&texture).is_some_and(|source| {
            if texture == PORTABLE_TEXTURE_ATLAS
                || mip >= u32::from(source.mip_count())
                || x > u16::MAX.into()
                || y > u16::MAX.into()
            {
                return false;
            }
            let width = (source.width() >> mip).max(1);
            let height = (source.height() >> mip).max(1);
            x < width.div_ceil(source.page_size()) && y < height.div_ceil(source.page_size())
        });
        if !valid {
            rejected += 1;
            continue;
        }
        let page = TexturePageKey {
            texture,
            mip: mip as u8,
            layer: 0,
            x: x as u16,
            y: y as u16,
        };
        seen.insert(page);
    }
    Ok((seen.into_iter().collect(), rejected))
}

fn feedback_shader() -> String {
    let constants = [
        ("$HEADER_WORDS", size_of::<GpuMaterialHeader>() / 4),
        (
            "$HEADER_ACTIVE",
            offset_of!(GpuMaterialHeader, is_active) / 4,
        ),
        (
            "$HEADER_OFFSET",
            offset_of!(GpuMaterialHeader, texture_offset) / 4,
        ),
        (
            "$HEADER_COUNT",
            offset_of!(GpuMaterialHeader, texture_count) / 4,
        ),
        (
            "$HEADER_OPTICAL_OFFSET",
            offset_of!(GpuMaterialHeader, optical_parameter_offset) / 4,
        ),
        (
            "$HEADER_OPTICAL_SIZE",
            offset_of!(GpuMaterialHeader, optical_parameter_size) / 4,
        ),
        (
            "$HEADER_PARAMETER_OFFSET",
            offset_of!(GpuMaterialHeader, parameter_offset) / 4,
        ),
        (
            "$HEADER_GENERATION",
            offset_of!(GpuMaterialHeader, generation) / 4,
        ),
        (
            "$HEADER_REVISION",
            offset_of!(GpuMaterialHeader, revision) / 4,
        ),
        ("$OPTICAL_HEADER_WORDS", DIRECTIONAL_PARAMETER_HEADER_WORDS),
        ("$OPTICAL_OWNER_WORD", DIRECTIONAL_PARAMETER_OWNER_WORD),
        (
            "$OPTICAL_TEXTURE_COUNT_WORD",
            DIRECTIONAL_PARAMETER_TEXTURE_COUNT_WORD,
        ),
        ("$OPTICAL_VERSION", DIRECTIONAL_PARAMETER_VERSION as usize),
        (
            "$MATERIAL_ABI_VERSION",
            prism_render_material::MATERIAL_ABI_VERSION as usize,
        ),
        ("$ROW_WORDS", size_of::<GpuMaterialTexture>() / 4),
        (
            "$ROW_ID",
            offset_of!(GpuMaterialTexture, virtual_texture_id) / 4,
        ),
        (
            "$ROW_WIDTH",
            offset_of!(GpuMaterialTexture, virtual_texture_width) / 4,
        ),
        (
            "$ROW_HEIGHT",
            offset_of!(GpuMaterialTexture, virtual_texture_height) / 4,
        ),
        (
            "$ROW_PAGE_SIZE",
            offset_of!(GpuMaterialTexture, virtual_texture_page_size) / 4,
        ),
        (
            "$ROW_SAMPLER_FLAGS",
            offset_of!(GpuMaterialTexture, sampler_flags) / 4,
        ),
        (
            "$ROW_SAMPLER_LOD_MIN",
            offset_of!(GpuMaterialTexture, sampler_lod_min) / 4,
        ),
        (
            "$ROW_SAMPLER_LOD_MAX",
            offset_of!(GpuMaterialTexture, sampler_lod_max) / 4,
        ),
        (
            "$ROW_SAMPLER_ANISOTROPY",
            offset_of!(GpuMaterialTexture, sampler_anisotropy) / 4,
        ),
        ("$RECORDS_PER_LANE", RECORDS_PER_LANE),
        ("$MASKED_SAMPLE_WORDS", SAMPLE_WORDS),
        ("$GI_HIT_WORDS", NATIVE_GI_TRACE_HIT_WORDS),
    ];
    // Raster, sampling and demand use the exact same footprint implementation.
    let mut source = String::from(MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE);
    source.push('\n');
    source.push_str(include_str!("feedback.wgsl"));
    for (name, value) in constants {
        source = source.replace(name, &value.to_string());
    }
    source
}

fn validate_limits(
    device: &impl RenderDevice,
    snapshot: &MaterialBufferSnapshot,
    extents: &[[u32; 2]],
) -> Result<(), &'static str> {
    let limits = &device.capabilities().limits;
    if limits.max_storage_buffers_per_shader_stage < 5
        || limits.max_bindings_per_bind_group < 10
        || limits.max_compute_invocations_per_workgroup < WORKGROUP
        || limits.max_compute_workgroups_per_dimension
            < (MAX_NATIVE_VT_FEEDBACK as u32).div_ceil(WORKGROUP)
        || limits.max_uniform_buffer_binding_size < PARAM_BYTES
        || [
            u64::from(snapshot.header_capacity()) * size_of::<GpuMaterialHeader>() as u64,
            u64::from(snapshot.texture_capacity_rows()) * size_of::<GpuMaterialTexture>() as u64,
            u64::from(snapshot.parameter_capacity_words()) * 4,
            (MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES) as u64,
        ]
        .into_iter()
        .any(|size| {
            size == 0
                || size > limits.max_storage_buffer_binding_size
                || size > limits.max_buffer_size
        })
        || extents.iter().any(|extent| {
            extent.contains(&0) || u64::from(extent[0]) * u64::from(extent[1]) > u64::from(u32::MAX)
        })
    {
        return Err("Native VT feedback exceeds creator device limits");
    }
    Ok(())
}

// Optional IDs make partial construction unwind-safe on backends that panic
// during resource creation. Every destroy uses the original creator device.
struct Pipeline<D: RenderDevice> {
    device: Arc<D>,
    generation: u64,
    layout: Option<rhi::BindGroupLayoutId>,
    pipeline_layout: Option<rhi::PipelineLayoutId>,
    shader: Option<rhi::ShaderModuleId>,
    pipeline: Option<rhi::ComputePipelineId>,
}
impl<D: RenderDevice> Pipeline<D> {
    fn new(device: Arc<D>, generation: u64) -> Self {
        let mut owner = Self {
            device,
            generation,
            layout: None,
            pipeline_layout: None,
            shader: None,
            pipeline: None,
        };
        let buffer = |binding, ty, size| rhi::BindGroupLayoutEntry {
            binding,
            visibility: rhi::ShaderStages::COMPUTE,
            ty: rhi::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: size,
            },
            count: None,
        };
        let texture = |binding, sample_type| rhi::BindGroupLayoutEntry {
            binding,
            visibility: rhi::ShaderStages::COMPUTE,
            ty: rhi::BindingType::Texture {
                sample_type,
                view_dimension: rhi::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = owner
            .device
            .create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
                label: Some("native-vt-feedback".into()),
                entries: vec![
                    texture(0, rhi::TextureSampleType::Uint),
                    texture(1, rhi::TextureSampleType::Float),
                    buffer(2, rhi::BufferBindingType::Storage { read_only: true }, None),
                    buffer(3, rhi::BufferBindingType::Storage { read_only: true }, None),
                    buffer(
                        4,
                        rhi::BufferBindingType::Storage { read_only: false },
                        None,
                    ),
                    buffer(5, rhi::BufferBindingType::Uniform, Some(PARAM_BYTES)),
                    buffer(6, rhi::BufferBindingType::Storage { read_only: true }, None),
                    texture(7, rhi::TextureSampleType::Float),
                    texture(8, rhi::TextureSampleType::Uint),
                    buffer(9, rhi::BufferBindingType::Storage { read_only: true }, None),
                ],
            });
        owner.layout = Some(layout);
        let pipeline_layout = owner
            .device
            .create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
                label: Some("native-vt-feedback".into()),
                bind_group_layouts: vec![layout],
                push_constant_ranges: vec![],
            });
        owner.pipeline_layout = Some(pipeline_layout);
        let shader = owner
            .device
            .create_shader_module(&rhi::ShaderModuleDescriptor {
                label: Some("native-vt-feedback".into()),
                source: rhi::ShaderSource::Wgsl(feedback_shader().into()),
            });
        owner.shader = Some(shader);
        owner.pipeline = Some(owner.device.create_compute_pipeline(
            &rhi::ComputePipelineDescriptor {
                label: Some("native-vt-feedback".into()),
                layout: Some(pipeline_layout),
                module: shader,
                entry_point: "main".into(),
            },
        ));
        owner
    }
}
impl<D: RenderDevice> Drop for Pipeline<D> {
    fn drop(&mut self) {
        if let Some(id) = self.pipeline {
            self.device.destroy_compute_pipeline(id);
        }
        if let Some(id) = self.shader {
            self.device.destroy_shader_module(id);
        }
        if let Some(id) = self.pipeline_layout {
            self.device.destroy_pipeline_layout(id);
        }
        if let Some(id) = self.layout {
            self.device.destroy_bind_group_layout(id);
        }
    }
}

/// Uniform row and pixel rotations are excluded: they change requests without
/// changing any binding or allocation. Physical material IDs pin exact bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BatchKey {
    headers: rhi::BufferId,
    rows: rhi::BufferId,
    parameters: rhi::BufferId,
    // The full target identity includes both A gradients and C certification,
    // their texture/view IDs and formats. Creator/generation is the pipeline's.
    views: Vec<RenderTarget>,
    sampling: Vec<(usize, u32, u32, u32, u32, u32)>,
    masked: Vec<Option<(rhi::BufferId, u32)>>,
    gi: Option<GiInputKey>,
}
impl BatchKey {
    fn new(
        snapshot: &MaterialBufferSnapshot,
        views: &[RenderTarget],
        sampling: &[Sampling],
    ) -> Self {
        Self {
            headers: snapshot.headers(),
            rows: snapshot.textures(),
            parameters: snapshot.parameters(),
            masked: vec![],
            gi: None,
            views: views.to_vec(),
            sampling: sampling
                .iter()
                .map(|s| (s.view, s.offset, s.slots, s.samples, s.lanes, s.tap_budget))
                .collect(),
        }
    }
}

struct Batch<D: RenderDevice> {
    key: BatchKey,
    pipeline: Arc<Pipeline<D>>,
    snapshot: MaterialBufferSnapshot,
    output: Option<rhi::BufferId>,
    uniforms: Vec<rhi::BufferId>,
    groups: Vec<rhi::BindGroupId>,
    records: usize,
    last_used: AtomicU64,
    // Idle bind-group caches must not prevent the raster pool reusing a
    // completed stream. The consuming graph upgrades and retains these leases.
    masked: Vec<Option<(Weak<MaskedFeedbackBatch<D>>, u32)>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BatchSlot {
    Reuse(usize),
    Replace(usize),
    Allocate,
    Busy,
}

fn batch_slot<D: RenderDevice>(batches: &[Arc<Batch<D>>], key: &BatchKey) -> BatchSlot {
    if let Some(index) = batches
        .iter()
        .position(|batch| Arc::strong_count(batch) == 1 && batch.key == *key)
    {
        BatchSlot::Reuse(index)
    } else if batches.len() < MAX_PENDING {
        // Two rotating raster streams need two idle binding recipes. Evicting
        // the first idle recipe before filling the fixed cache causes a new
        // bind group every frame, even after all GPU work has completed.
        BatchSlot::Allocate
    } else if let Some((index, _)) = batches
        .iter()
        .enumerate()
        .filter(|(_, batch)| Arc::strong_count(batch) == 1)
        .min_by_key(|(_, batch)| batch.last_used.load(Ordering::Relaxed))
    {
        BatchSlot::Replace(index)
    } else {
        BatchSlot::Busy
    }
}

impl<D: RenderDevice + Send + Sync + 'static> Batch<D> {
    #[cfg(test)]
    fn new(
        pipeline: Arc<Pipeline<D>>,
        snapshot: MaterialBufferSnapshot,
        key: BatchKey,
        views: &[RenderTarget],
        sampling: &[Sampling],
        records: usize,
    ) -> Self {
        Self::new_mixed(pipeline, snapshot, key, views, sampling, records, &[])
    }

    fn new_mixed(
        pipeline: Arc<Pipeline<D>>,
        snapshot: MaterialBufferSnapshot,
        key: BatchKey,
        views: &[RenderTarget],
        sampling: &[Sampling],
        records: usize,
        masked: &[MaskedInput<D>],
    ) -> Self {
        let mut batch = Self {
            key,
            pipeline,
            snapshot,
            output: None,
            uniforms: Vec::new(),
            groups: Vec::new(),
            records,
            last_used: AtomicU64::new(0),
            masked: masked
                .iter()
                .map(|input| {
                    input
                        .as_ref()
                        .map(|(batch, offset)| (Arc::downgrade(batch), *offset))
                })
                .collect(),
        };
        let device = &batch.pipeline.device;
        let output = device.create_buffer(&rhi::BufferDescriptor::new(
            (records * RECORD_BYTES) as u64,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_SRC,
        ));
        batch.output = Some(output);
        for sample in sampling {
            let target = &views[sample.view];
            let raw = batch.raw_binding(sample.view);
            let uniform = device.create_buffer(&rhi::BufferDescriptor::new(
                PARAM_BYTES,
                rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
            ));
            batch.uniforms.push(uniform);
            let entry = |binding, buffer, size| rhi::BindGroupEntry {
                binding,
                resource: rhi::BindingResource::Buffer {
                    buffer,
                    offset: 0,
                    size: Some(size),
                },
            };
            let group = device.create_bind_group(&rhi::BindGroupDescriptor {
                label: Some("native-vt-feedback".into()),
                layout: batch.pipeline.layout,
                entries: vec![
                    rhi::BindGroupEntry {
                        binding: 0,
                        resource: rhi::BindingResource::TextureView(target.surface_id_view()),
                    },
                    rhi::BindGroupEntry {
                        binding: 1,
                        resource: rhi::BindingResource::TextureView(target.surface_data_view()),
                    },
                    entry(
                        2,
                        batch.snapshot.headers(),
                        u64::from(batch.snapshot.header_capacity())
                            * size_of::<GpuMaterialHeader>() as u64,
                    ),
                    entry(
                        3,
                        batch.snapshot.textures(),
                        u64::from(batch.snapshot.texture_capacity_rows())
                            * size_of::<GpuMaterialTexture>() as u64,
                    ),
                    entry(4, output, (records * RECORD_BYTES) as u64),
                    entry(5, uniform, PARAM_BYTES),
                    entry(
                        6,
                        batch.snapshot.parameters(),
                        u64::from(batch.snapshot.parameter_capacity_words()) * 4,
                    ),
                    rhi::BindGroupEntry {
                        binding: 7,
                        resource: rhi::BindingResource::TextureView(
                            target.surface_material_a_view(),
                        ),
                    },
                    rhi::BindGroupEntry {
                        binding: 8,
                        resource: rhi::BindingResource::TextureView(
                            target.surface_material_c_view(),
                        ),
                    },
                    entry(9, raw.0, raw.1),
                ],
            });
            batch.groups.push(group);
        }
        batch
    }

    fn raw_binding(&self, view: usize) -> (rhi::BufferId, u64) {
        if let Some(input) = self.key.gi.filter(|input| input.view == view) {
            return (input.buffer.id, input.buffer.size_bytes);
        }
        if let Some((owner, _)) = self.masked.get(view).and_then(Option::as_ref) {
            if let Some(owner) = owner.upgrade() {
                return (owner.stream, STREAM_BYTES);
            }
        }
        (
            self.snapshot.headers(),
            u64::from(self.snapshot.header_capacity()) * size_of::<GpuMaterialHeader>() as u64,
        )
    }

    fn write_uniforms(
        &self,
        views: &[RenderTarget],
        sampling: &[Sampling],
        queue: &impl RenderQueue,
    ) {
        for (index, sample) in sampling.iter().enumerate() {
            let target = &views[sample.view];
            let raw_offset = self
                .masked
                .get(sample.view)
                .and_then(Option::as_ref)
                .map(|(_, offset)| *offset);
            let gi = self.key.gi.filter(|input| input.view == sample.view);
            queue.write_buffer(
                self.uniforms[index],
                0,
                bytemuck::cast_slice(&[
                    if let Some(input) = gi {
                        input.samples
                    } else if raw_offset.is_some() {
                        SAMPLES_PER_DRAW as u32
                    } else {
                        target.viewport().width
                    },
                    if gi.is_some() || raw_offset.is_some() {
                        1
                    } else {
                        target.viewport().height
                    },
                    sample.samples,
                    sample.lanes,
                    sample.offset,
                    sample.slots,
                    sample.row_phase,
                    sample.sample_phase,
                    sample.tap_budget,
                    gi.map_or(u32::from(raw_offset.is_some()), |input| input.mode),
                    gi.map_or(raw_offset.unwrap_or(0), |input| input.offset_words),
                    0,
                ]),
            );
        }
    }

    /// Legacy/no-GI tests own any bare external buffers in their fixtures.
    #[cfg(test)]
    fn graph(self: &Arc<Self>, views: &[RenderTarget], sampling: &[Sampling]) -> RenderGraph {
        self.graph_with_gi(views, sampling, None)
    }

    fn graph_with_gi(
        self: &Arc<Self>,
        views: &[RenderTarget],
        sampling: &[Sampling],
        gi: Option<&Arc<GiFeedbackPublication>>,
    ) -> RenderGraph {
        let mut graph = RenderGraph::new(views[sampling[0].view].viewport().extent());
        graph.retain_external_owner(self.clone());
        let buffer = |graph: &mut RenderGraph, name, id, size, usage| {
            graph.import_buffer(
                name,
                BufferDesc::new(size, usage),
                ImportedBuffer {
                    buffer: id,
                    entry_state: rhi::BufferState::initial(),
                },
            )
        };
        let headers = buffer(
            &mut graph,
            "native-vt-headers",
            self.snapshot.headers(),
            u64::from(self.snapshot.header_capacity()) * size_of::<GpuMaterialHeader>() as u64,
            rhi::BufferUsages::STORAGE,
        );
        let rows = buffer(
            &mut graph,
            "native-vt-rows",
            self.snapshot.textures(),
            u64::from(self.snapshot.texture_capacity_rows())
                * size_of::<GpuMaterialTexture>() as u64,
            rhi::BufferUsages::STORAGE,
        );
        let parameters = buffer(
            &mut graph,
            "native-vt-parameters",
            self.snapshot.parameters(),
            u64::from(self.snapshot.parameter_capacity_words()) * 4,
            rhi::BufferUsages::STORAGE,
        );
        let mut output = buffer(
            &mut graph,
            "native-vt-feedback-output",
            self.output.expect("feedback output"),
            (self.records * RECORD_BYTES) as u64,
            rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_SRC,
        );
        let gi = self
            .key
            .gi
            .filter(|input| sampling.iter().any(|sample| sample.view == input.view))
            .map(|input| {
                let owner = gi.expect("selected GI demand requires the current publication");
                debug_assert_eq!(
                    Some(input),
                    GiInputKey::new(input.view, owner.buffer, owner.offset_words, owner.samples),
                );
                let handle = graph.import_buffer(
                    "native-vt-gi-demand",
                    BufferDesc::new(input.buffer.size_bytes, rhi::BufferUsages::STORAGE),
                    ImportedBuffer {
                        buffer: input.buffer.id,
                        entry_state: rhi::BufferState::storage_write(
                            rhi::PipelineStages::COMPUTE_SHADER,
                        ),
                    },
                );
                graph.retain_external_owner(owner.clone());
                (input.view, handle)
            });
        for (index, sample) in sampling.iter().enumerate() {
            let target = &views[sample.view];
            let raw = self
                .masked
                .get(sample.view)
                .and_then(Option::as_ref)
                .map(|(owner, _)| {
                    let owner = owner
                        .upgrade()
                        .expect("captured raster demand owner must remain live");
                    let handle = graph.import_buffer(
                        "native-vt-masked-demand",
                        BufferDesc::new(STREAM_BYTES, rhi::BufferUsages::STORAGE),
                        ImportedBuffer {
                            buffer: owner.stream,
                            entry_state: rhi::BufferState::storage_write(
                                rhi::PipelineStages::FRAGMENT_SHADER,
                            ),
                        },
                    );
                    graph.retain_external_owner(owner);
                    handle
                });
            let texture = |graph: &mut RenderGraph, name, texture, default_view, format| {
                let mut desc =
                    TextureDesc::color(format).with_usage(rhi::TextureUsages::TEXTURE_BINDING);
                desc.size =
                    SizeClass::absolute_2d(target.viewport().width, target.viewport().height);
                let state = rhi::TextureState::shader_read(rhi::PipelineStages::COMPUTE_SHADER);
                graph.import_texture(
                    name,
                    desc,
                    ImportedTexture {
                        texture,
                        default_view,
                        entry_state: state,
                        exit_state: state,
                        mip_levels: 1,
                        array_layers: 1,
                    },
                )
            };
            let id = texture(
                &mut graph,
                "native-vt-surface-id",
                target.surface_id_texture(),
                target.surface_id_view(),
                target.surface_id_format(),
            );
            let data = texture(
                &mut graph,
                "native-vt-surface-data",
                target.surface_data_texture(),
                target.surface_data_view(),
                target.surface_data_format(),
            );
            let gradients = texture(
                &mut graph,
                "native-vt-surface-gradients",
                target.surface_material_a_texture(),
                target.surface_material_a_view(),
                target.surface_material_a_format(),
            );
            let certification = texture(
                &mut graph,
                "native-vt-surface-gradient-certification",
                target.surface_material_c_texture(),
                target.surface_material_c_view(),
                target.surface_material_c_format(),
            );
            let uniform = buffer(
                &mut graph,
                "native-vt-feedback-params",
                self.uniforms[index],
                PARAM_BYTES,
                rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
            );
            let group = self.groups[index];
            let pipeline = self.pipeline.pipeline.expect("feedback pipeline");
            let dispatch = sample.slots.div_ceil(WORKGROUP);
            graph.add_compute_pass("native-vt-feedback", PassFlags::SIDE_EFFECT, |builder| {
                builder.sample(id);
                builder.sample(data);
                builder.sample(gradients);
                builder.sample(certification);
                builder.read_storage_buffer(headers);
                builder.read_storage_buffer(rows);
                builder.read_storage_buffer(parameters);
                if let Some(raw) = raw {
                    builder.read_storage_buffer(raw);
                }
                if let Some((_, handle)) = gi.filter(|(view, _)| *view == sample.view) {
                    builder.read_storage_buffer(handle);
                }
                builder.read_uniform(uniform);
                output = builder.write_storage_buffer(output);
                move |ctx| {
                    ctx.set_compute_pipeline(pipeline)
                        .set_compute_bind_group(0, group, Vec::new())
                        .dispatch(dispatch, 1, 1);
                }
            });
        }
        graph
    }
}
impl<D: RenderDevice> Drop for Batch<D> {
    fn drop(&mut self) {
        let device = &self.pipeline.device;
        for id in self.groups.drain(..) {
            device.destroy_bind_group(id);
        }
        for id in self.uniforms.drain(..) {
            device.destroy_buffer(id);
        }
        if let Some(id) = self.output {
            device.destroy_buffer(id);
        }
    }
}

#[cfg(test)]
mod tests {
    include!("feedback_tests.rs");
    mod gi_vt_feedback {
        include!("../../../text/unit/gi_vt_feedback.rs");
    }
}

#[cfg(test)]
#[path = "masked_cache_tests.rs"]
mod masked_cache_tests;
