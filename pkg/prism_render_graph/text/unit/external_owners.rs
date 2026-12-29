//! External-owner pins cover unsubmitted graphs as well as recorded packets.
//! Null RHI/drop sentinels verify CPU ownership, not actual GPU completion.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::panic::{catch_unwind, AssertUnwindSafe};

use prism_render_driver as rhi;
use prism_render_driver::{FrameSync, RenderDevice, RenderQueue};
use prism_render_driver_null::{NullDevice, NullQueue};

use super::{GraphSubmissionToken, PreparedGraph, RecordedGraph, RenderGraph};
use crate::{BufferDesc, CompileError, ImportedBuffer, PassFlags, TextureDesc};

struct DropSentinel {
    drops: Arc<AtomicUsize>,
    device: NullDevice,
    imported: Option<rhi::BufferId>,
}

impl Drop for DropSentinel {
    fn drop(&mut self) {
        // An imported owner must outlive every graph-created allocation, even
        // during partial-realization or callback unwinding.
        assert_eq!(
            self.device.live_resource_count(),
            usize::from(self.imported.is_some()),
            "release graph resources before dropping external owners"
        );
        if let Some(buffer) = self.imported {
            self.device.destroy_buffer(buffer);
        }
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

struct OwnerCapture(Weak<DropSentinel>);

impl Drop for OwnerCapture {
    fn drop(&mut self) {
        assert!(self.0.upgrade().is_some());
    }
}

struct SubmissionCapture(Weak<GraphSubmissionToken>);

impl Drop for SubmissionCapture {
    fn drop(&mut self) {
        assert!(!self.0.upgrade().unwrap().is_submitted());
    }
}

fn device() -> NullDevice {
    NullDevice::new_with_capabilities(rhi::DeviceCapabilities {
        backend: rhi::Backend::Noop,
        features: rhi::Features::NONE,
        limits: rhi::Limits::default(),
    })
}

fn graph() -> RenderGraph {
    RenderGraph::new(rhi::Extent3d::new_2d(64, 32))
}

fn buffer() -> BufferDesc {
    BufferDesc::new(256, rhi::BufferUsages::STORAGE)
}

fn pin(
    graph: &mut RenderGraph,
    device: &NullDevice,
    drops: &Arc<AtomicUsize>,
) -> Weak<DropSentinel> {
    let owner = Arc::new(DropSentinel {
        drops: drops.clone(),
        device: device.clone(),
        imported: None,
    });
    let weak = Arc::downgrade(&owner);
    graph.retain_external_owner(owner);
    weak
}

fn add_allocations(graph: &mut RenderGraph) {
    graph.add_compute_pass("owned buffers", PassFlags::SIDE_EFFECT, |b| {
        let transient = b.create_buffer("transient", buffer());
        b.write_storage_buffer(transient);
        let persistent = b.create_persistent_buffer("persistent", buffer());
        b.write_storage_buffer(persistent);
        |ctx| {
            ctx.dispatch(1, 1, 1);
        }
    });
}

fn record(prepared: PreparedGraph, device: &NullDevice, sequential: bool) -> RecordedGraph {
    if sequential {
        prepared.record_sequential(device)
    } else {
        // With `parallel` enabled this executes the actual worker-pool path.
        prepared.record(device)
    }
}

struct SubmissionProbeQueue {
    inner: NullQueue,
    token: Weak<GraphSubmissionToken>,
    fail: bool,
}

impl RenderQueue for SubmissionProbeQueue {
    fn write_buffer(&self, buffer: rhi::BufferId, offset: u64, data: &[u8]) {
        self.inner.write_buffer(buffer, offset, data);
    }

    fn write_texture(
        &self,
        destination: rhi::TextureWrite,
        data: &[u8],
        layout: rhi::ImageDataLayout,
    ) {
        self.inner.write_texture(destination, data, layout);
    }

    fn submit(&self, commands: &[rhi::CommandBuffer]) {
        assert!(!self.token.upgrade().unwrap().is_submitted());
        assert!(!self.fail, "injected submit failure before actual submit");
        self.inner.submit(commands);
        assert!(!self.token.upgrade().unwrap().is_submitted());
    }
}

// Injects failure after a texture ID is returned but before its view exists.
// All other calls use the Null RHI's actual generation-checked resource tables.
struct ViewFailureDevice(NullDevice);

macro_rules! forward_resources {
    ($($create:ident($descriptor:ty) -> $id:ty, $destroy:ident;)*) => {
        $(
            fn $create(&self, descriptor: &$descriptor) -> $id {
                self.0.$create(descriptor)
            }
            fn $destroy(&self, id: $id) {
                self.0.$destroy(id);
            }
        )*
    };
}

impl RenderDevice for ViewFailureDevice {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.0.capabilities()
    }

    fn create_texture_view(
        &self,
        _: rhi::TextureId,
        _: &rhi::TextureViewDescriptor,
    ) -> rhi::TextureViewId {
        panic!("injected view creation failure");
    }

    fn destroy_texture_view(&self, id: rhi::TextureViewId) {
        self.0.destroy_texture_view(id);
    }

    forward_resources! {
        create_buffer(rhi::BufferDescriptor) -> rhi::BufferId, destroy_buffer;
        create_texture(rhi::TextureDescriptor) -> rhi::TextureId, destroy_texture;
        create_sampler(rhi::SamplerDescriptor) -> rhi::SamplerId, destroy_sampler;
        create_shader_module(rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId, destroy_shader_module;
        create_bind_group_layout(rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId, destroy_bind_group_layout;
        create_bind_group(rhi::BindGroupDescriptor) -> rhi::BindGroupId, destroy_bind_group;
        create_pipeline_layout(rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId, destroy_pipeline_layout;
        create_render_pipeline(rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId, destroy_render_pipeline;
        create_compute_pipeline(rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId, destroy_compute_pipeline;
    }
}

#[test]
fn graph_and_prepared_cancellation_drop_pins_without_recording() {
    for prepare in [false, true] {
        let device = device();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut graph = graph();
        add_allocations(&mut graph);
        let weak = pin(&mut graph, &device, &drops);
        let submission = graph.submission_token();
        assert!(Weak::ptr_eq(&submission, &graph.submission_token()));
        // Pure compilation only borrows the owner; it does not retire pins.
        graph.compile().unwrap();
        assert_eq!(weak.strong_count(), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert!(!submission.upgrade().unwrap().is_submitted());
        if prepare {
            drop(graph.prepare().unwrap());
        } else {
            drop(graph);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(weak.upgrade().is_none());
        assert!(submission.upgrade().is_none());
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn cancellation_keeps_pins_until_callback_and_blackboard_captures_are_dropped() {
    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    let weak = pin(&mut graph, &device, &drops);
    let submission = graph.submission_token();
    graph.blackboard_mut().set(OwnerCapture(weak.clone()));
    graph
        .blackboard_mut()
        .set(SubmissionCapture(submission.clone()));
    let captured = (
        OwnerCapture(weak.clone()),
        SubmissionCapture(submission.clone()),
    );
    graph.add_compute_pass("cancelled capture", PassFlags::SIDE_EFFECT, move |_| {
        move |_| drop(captured)
    });
    drop(graph.prepare().unwrap());
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(weak.upgrade().is_none());
    assert!(submission.upgrade().is_none());
}

#[test]
fn record_retains_real_import_until_packet_release_in_both_strategies() {
    for sequential in [true, false] {
        let device = device();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut graph = graph();
        let submission = graph.submission_token();
        let imported_id = device.create_buffer(&buffer().lower(rhi::BufferUsages::NONE));
        let owner = Arc::new(DropSentinel {
            drops: drops.clone(),
            device: device.clone(),
            imported: Some(imported_id),
        });
        let weak = Arc::downgrade(&owner);
        graph.retain_external_owner(owner);
        let imported = graph.import_buffer(
            "pinned import",
            buffer(),
            ImportedBuffer {
                buffer: imported_id,
                entry_state: rhi::BufferState::initial(),
            },
        );
        let recording_owner = weak.clone();
        let recording_submission = submission.clone();
        graph.add_compute_pass("read import", PassFlags::SIDE_EFFECT, move |b| {
            let input = b.read_storage_buffer(imported);
            move |ctx| {
                assert!(recording_owner.upgrade().is_some());
                assert!(!recording_submission.upgrade().unwrap().is_submitted());
                assert_eq!(ctx.buffer(input), imported_id);
                ctx.dispatch(1, 1, 1);
            }
        });
        add_allocations(&mut graph);
        let recorded = record(graph.prepare().unwrap(), &device, sequential);
        assert_eq!(recorded.allocations().external_owner_count(), 1);
        assert_eq!(device.live_resource_count(), 3);
        assert_eq!(weak.strong_count(), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(submission.strong_count(), 1);
        assert!(!submission.upgrade().unwrap().is_submitted());
        recorded.release(&device);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(weak.upgrade().is_none());
        assert!(submission.upgrade().is_none());
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn into_parts_moves_pins_only_with_allocations_and_partial_release_keeps_them() {
    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    add_allocations(&mut graph);
    let weak = pin(&mut graph, &device, &drops);
    let submission = graph.submission_token();
    let (commands, plan, mut allocations) = graph.record(&device).unwrap().into_parts();
    drop(commands);
    drop(plan);
    assert_eq!(weak.strong_count(), 1);
    assert_eq!(allocations.external_owner_count(), 1);
    allocations.release_transients(&device);
    allocations.release_transients(&device);
    assert_eq!(device.live_resource_count(), 1);
    assert_eq!(allocations.external_owner_count(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(submission.strong_count(), 1);
    assert!(!submission.upgrade().unwrap().is_submitted());
    allocations.release(&device);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(weak.upgrade().is_none());
    assert!(submission.upgrade().is_none());
}

#[test]
fn pin_only_allocations_are_not_empty_and_are_not_dropped_by_partial_release() {
    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    let weak = pin(&mut graph, &device, &drops);
    let submission = graph.submission_token();
    let (commands, _, mut allocations) = graph.record(&device).unwrap().into_parts();
    drop(commands);
    assert!(allocations.textures().is_empty());
    assert!(allocations.buffers().is_empty());
    assert!(!allocations.is_empty());
    allocations.release_transients(&device);
    assert!(!allocations.is_empty());
    assert_eq!(weak.strong_count(), 1);
    assert!(!submission.upgrade().unwrap().is_submitted());
    allocations.release(&device);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(submission.upgrade().is_none());
}

#[test]
fn duplicate_pins_and_culled_passes_do_not_lose_owner_references() {
    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    let weak = pin(&mut graph, &device, &drops);
    graph.retain_external_owner(weak.upgrade().unwrap());
    graph.add_compute_pass("culled", PassFlags::EMPTY, |_| {
        |_| panic!("culled callback must not run")
    });
    let recorded = graph.record(&device).unwrap();
    assert!(recorded.plan().order.is_empty());
    assert_eq!(recorded.allocations().external_owner_count(), 2);
    assert_eq!(weak.strong_count(), 2);
    recorded.release(&device);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn independent_graphs_hold_independent_pins_until_last_retirement() {
    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut first = graph();
    let weak = pin(&mut first, &device, &drops);
    let mut second = graph();
    second.retain_external_owner(weak.upgrade().unwrap());
    let mut cancelled = graph();
    cancelled.retain_external_owner(weak.upgrade().unwrap());
    let first = first.record(&device).unwrap();
    let second = second.record(&device).unwrap();
    drop(cancelled);
    assert_eq!(weak.strong_count(), 2);
    first.release(&device);
    assert_eq!(weak.strong_count(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    second.release(&device);
    assert!(weak.upgrade().is_none());
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn completion_of_prior_work_does_not_retire_an_unsubmitted_graph() {
    let device = device();
    let queue = NullQueue::new();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    let weak = pin(&mut graph, &device, &drops);
    let submission = graph.submission_token();
    let callbacks = Arc::new(AtomicUsize::new(0));
    let completed = callbacks.clone();
    queue.on_submitted_work_done(Box::new(move || {
        completed.fetch_add(1, Ordering::SeqCst);
    }));
    assert_eq!(callbacks.load(Ordering::SeqCst), 1);
    assert!(!submission.upgrade().unwrap().is_submitted());
    assert_eq!(weak.strong_count(), 1);
    let recorded = graph.record(&device).unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    let token = queue.submit_tracked(core::slice::from_ref(recorded.commands()));
    assert!(queue.wait_for(token.as_ref()));
    // Neither native completion nor callback registration marks the graph.
    assert!(!submission.upgrade().unwrap().is_submitted());
    recorded.allocations().mark_submitted();
    assert!(submission.upgrade().unwrap().is_submitted());
    // Even confirmed completion needs explicit ownership retirement.
    assert_eq!(weak.strong_count(), 1);
    recorded.release(&device);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn compile_failure_releases_pins_on_prepare_record_and_execute() {
    for path in 0..3 {
        let device = device();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut graph = graph();
        let weak = pin(&mut graph, &device, &drops);
        let submission = graph.submission_token();
        graph.add_compute_pass("overflow", PassFlags::SIDE_EFFECT, |b| {
            let overflow = b.create_buffer(
                "overflow",
                BufferDesc::new(u64::MAX, rhi::BufferUsages::STORAGE),
            );
            b.write_storage_buffer(overflow);
            |_| panic!("compilation failure must not run a callback")
        });
        match path {
            0 => assert!(matches!(graph.prepare(), Err(CompileError::MemoryOverflow))),
            1 => assert!(matches!(
                graph.record(&device),
                Err(CompileError::MemoryOverflow)
            )),
            _ => assert!(matches!(
                graph.execute(&device, &NullQueue::new()),
                Err(CompileError::MemoryOverflow)
            )),
        }
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(weak.upgrade().is_none());
        assert!(submission.upgrade().is_none());
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn callback_unwinding_releases_allocations_before_pins_in_both_strategies() {
    for sequential in [true, false] {
        let device = device();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut graph = graph();
        add_allocations(&mut graph);
        let weak = pin(&mut graph, &device, &drops);
        let submission = graph.submission_token();
        graph.blackboard_mut().set(OwnerCapture(weak.clone()));
        graph
            .blackboard_mut()
            .set(SubmissionCapture(submission.clone()));
        let captured = (
            OwnerCapture(weak.clone()),
            SubmissionCapture(submission.clone()),
        );
        graph.add_compute_pass("culled capture", PassFlags::EMPTY, move |_| {
            move |_| drop(captured)
        });
        let recording_owner = weak.clone();
        graph.add_compute_pass("failing callback", PassFlags::SIDE_EFFECT, move |_| {
            move |_| {
                assert!(recording_owner.upgrade().is_some());
                panic!("injected recording failure");
            }
        });
        let result = catch_unwind(AssertUnwindSafe(|| {
            record(graph.prepare().unwrap(), &device, sequential)
        }));
        assert!(result.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(weak.upgrade().is_none());
        assert!(submission.upgrade().is_none());
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn empty_recording_still_holds_submission_guard_until_owner_drop() {
    let device = device();
    let graph = graph();
    let submission = graph.submission_token();
    let (commands, plan, allocations) = graph.record(&device).unwrap().into_parts();
    assert!(allocations.is_empty());
    assert!(!submission.upgrade().unwrap().is_submitted());
    drop(commands);
    drop(plan);
    drop(allocations);
    assert!(submission.upgrade().is_none());
    // A standalone default allocation owner does not represent any graph.
    let allocations = super::GraphAllocations::default();
    allocations.mark_submitted();
    assert!(allocations.is_empty());
    allocations.release(&device);
}

#[test]
fn realization_failure_releases_pending_texture_before_pins() {
    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    let weak = pin(&mut graph, &device, &drops);
    let submission = graph.submission_token();
    graph.blackboard_mut().set(OwnerCapture(weak.clone()));
    graph.add_raster_pass("failing view", PassFlags::SIDE_EFFECT, |b| {
        let target = b.create_texture("target", TextureDesc::color(rhi::TextureFormat::Rgba8Unorm));
        b.color_attachment(target);
        |_| panic!("view creation must fail before recording")
    });
    let result = catch_unwind(AssertUnwindSafe(|| {
        graph.record(&ViewFailureDevice(device.clone()))
    }));
    assert!(result.is_err());
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(weak.upgrade().is_none());
    assert!(submission.upgrade().is_none());
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn culled_capture_destructor_unwinding_does_not_leak_pins() {
    struct FailingCapture(Weak<DropSentinel>);
    impl Drop for FailingCapture {
        fn drop(&mut self) {
            assert!(self.0.upgrade().is_some());
            panic!("injected culled capture destructor failure");
        }
    }

    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    add_allocations(&mut graph);
    let weak = pin(&mut graph, &device, &drops);
    let submission = graph.submission_token();
    let captured = FailingCapture(weak.clone());
    graph.add_compute_pass("culled", PassFlags::EMPTY, move |_| move |_| drop(captured));
    let result = catch_unwind(AssertUnwindSafe(|| graph.record(&device)));
    assert!(result.is_err());
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(weak.upgrade().is_none());
    assert!(submission.upgrade().is_none());
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn dropping_recorded_packet_or_parts_cannot_release_potentially_in_flight_pins() {
    for into_parts in [false, true] {
        let device = device();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut graph = graph();
        let weak = pin(&mut graph, &device, &drops);
        let submission = graph.submission_token();
        let recorded = graph.record(&device).unwrap();
        if into_parts {
            let (commands, plan, allocations) = recorded.into_parts();
            drop(commands);
            drop(plan);
            drop(allocations);
        } else {
            drop(recorded);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(weak.strong_count(), 1);
        // CPU submission tracking expires even though forgotten GPU pins leak.
        assert!(submission.upgrade().is_none());
        // Intentional tiny leak: there is no safe way to reclaim a forgotten
        // reference. Production must use release, not Drop, after completion.
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn manual_submit_marks_only_on_explicit_acknowledgement_and_keeps_owner_pinned() {
    for sequential in [true, false] {
        let device = device();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut graph = graph();
        let submission = graph.submission_token();
        let owner = pin(&mut graph, &device, &drops);
        let other = super::RenderGraph::new(rhi::Extent3d::new_2d(64, 32));
        let other_submission = other.submission_token();
        assert!(!Weak::ptr_eq(&submission, &other_submission));
        let (commands, _, mut allocations) =
            record(graph.prepare().unwrap(), &device, sequential).into_parts();
        let queue = SubmissionProbeQueue {
            inner: NullQueue::new(),
            token: submission.clone(),
            fail: false,
        };
        queue.submit(core::slice::from_ref(&commands));
        assert!(!submission.upgrade().unwrap().is_submitted());
        allocations.mark_submitted();
        allocations.mark_submitted();
        assert!(submission.upgrade().unwrap().is_submitted());
        assert!(!other_submission.upgrade().unwrap().is_submitted());
        allocations.release_transients(&device);
        assert!(submission.upgrade().unwrap().is_submitted());
        assert!(owner.upgrade().is_some());
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(commands);
        allocations.release(&device);
        assert!(submission.upgrade().is_none());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        drop(other);
        assert!(other_submission.upgrade().is_none());
    }
}

#[test]
fn pending_weak_gate_unblocks_on_submit_while_both_external_owners_remain_pinned() {
    let device = device();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut graph = graph();
    // Match append's contract: acquire both resource pins before registering
    // the weak declaration gate. Neither pin is released by submission.
    let core = pin(&mut graph, &device, &drops);
    let renderer = pin(&mut graph, &device, &drops);
    let submission = graph.submission_token();
    let pending = || {
        submission
            .upgrade()
            .is_some_and(|token| !token.is_submitted())
    };
    assert!(pending());
    let prepared = graph.prepare().unwrap();
    assert!(pending());
    let recorded = prepared.record_sequential(&device);
    assert!(pending());
    let (commands, _, allocations) = recorded.into_parts();
    let queue = SubmissionProbeQueue {
        inner: NullQueue::new(),
        token: submission.clone(),
        fail: false,
    };
    queue.submit(core::slice::from_ref(&commands));
    assert!(pending());
    allocations.mark_submitted();
    assert!(!pending());
    assert!(core.upgrade().is_some());
    assert!(renderer.upgrade().is_some());
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(commands);
    allocations.release(&device);
    assert!(!pending());
    assert!(submission.upgrade().is_none());
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn execute_marks_after_actual_submit_returns_in_both_strategies() {
    for sequential in [true, false] {
        let device = device();
        let graph = graph();
        let submission = graph.submission_token();
        let queue = SubmissionProbeQueue {
            inner: NullQueue::new(),
            token: submission.clone(),
            fail: false,
        };
        let recorded = if sequential {
            graph.execute_sequential(&device, &queue).unwrap()
        } else {
            graph.execute(&device, &queue).unwrap()
        };
        assert!(submission.upgrade().unwrap().is_submitted());
        recorded.release(&device);
        assert!(submission.upgrade().is_none());
    }
}

#[test]
fn failed_submit_never_marks_and_dropping_packet_expires_guard() {
    for sequential in [true, false] {
        let device = device();
        let graph = graph();
        let submission = graph.submission_token();
        // Keep a temporary observer to inspect the value after unwind, then
        // release it to verify no graph/recording owner was stranded.
        let observer = submission.upgrade().unwrap();
        let queue = SubmissionProbeQueue {
            inner: NullQueue::new(),
            token: submission.clone(),
            fail: true,
        };
        assert!(catch_unwind(AssertUnwindSafe(|| {
            if sequential {
                graph.execute_sequential(&device, &queue)
            } else {
                graph.execute(&device, &queue)
            }
        }))
        .is_err());
        assert!(!observer.is_submitted());
        assert_eq!(submission.strong_count(), 1);
        drop(observer);
        assert!(submission.upgrade().is_none());
    }
}
