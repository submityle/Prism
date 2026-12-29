//! Production ECS integration, using real VT publication and the null backend.
//! Completion can be held across frames by a test-local queue; these tests do
//! not validate shader sampling or physical GPU execution.

use super::*;
use crate::material::{virtual_texture::NativeVtSourceRequest, TextureRequest};
use crate::surface_view_frame::{SurfaceViewQueueError, SurfaceViewQueues};
use prism_asset::{AssetId, AssetIndex};
use prism_image::Image;
use prism_render_architecture::abi::GenerationalHandle;
use prism_render_architecture::texture_streaming::TexturePageKey;
use prism_render_driver as rhi;
use prism_render_driver::RenderQueue;
use prism_render_driver::{Extent3d, TextureFormat};
use prism_render_driver_null::{NullAdapter, NullDevice, NullInstance, NullQueue, NullSurface};
use prism_render_material::{fallback_material_record, inactive_material_header};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Weak,
};

type DeferredCallback = Box<dyn FnOnce() + Send + 'static>;

#[derive(Default)]
struct DeferredWork {
    submitted: u64,
    completed: u64,
    callbacks: Vec<DeferredCallback>,
}

/// NullQueue completes immediately. This headless fixture retains callbacks
/// until the test explicitly completes submitted work, including across waits.
#[derive(Default)]
struct DeferredCompletion {
    work: Mutex<DeferredWork>,
    buffer_writes: Mutex<Vec<rhi::BufferId>>,
    texture_writes: AtomicUsize,
    waits: AtomicUsize,
}

impl DeferredCompletion {
    fn complete_submitted(&self) -> usize {
        let callbacks = {
            let mut work = self.work.lock().unwrap();
            work.completed = work.submitted;
            std::mem::take(&mut work.callbacks)
        };
        let count = callbacks.len();
        // Completion may release creator-device resources: never run under
        // the queue lock, just as a backend callback may reenter its owner.
        for callback in callbacks {
            callback();
        }
        count
    }

    fn writes_to(&self, buffers: &[rhi::BufferId]) -> usize {
        self.buffer_writes
            .lock()
            .unwrap()
            .iter()
            .filter(|id| buffers.contains(id))
            .count()
    }
}

struct DeferredToken(Weak<DeferredCompletion>, u64);
struct DeferredQueue(Arc<DeferredCompletion>);

impl RenderQueue for DeferredQueue {
    fn write_buffer(&self, buffer: rhi::BufferId, offset: u64, data: &[u8]) {
        self.0.buffer_writes.lock().unwrap().push(buffer);
        NullQueue.write_buffer(buffer, offset, data);
    }

    fn write_texture(
        &self,
        destination: rhi::TextureWrite,
        data: &[u8],
        layout: rhi::ImageDataLayout,
    ) {
        self.0.texture_writes.fetch_add(1, Ordering::SeqCst);
        NullQueue.write_texture(destination, data, layout);
    }

    fn submit(&self, commands: &[rhi::CommandBuffer]) {
        drop(self.submit_tracked(commands));
    }
}

impl FrameSync for DeferredQueue {
    fn submit_tracked(&self, commands: &[rhi::CommandBuffer]) -> rhi::CompletionToken {
        NullQueue.submit(commands);
        let mut work = self.0.work.lock().unwrap();
        work.submitted += 1;
        Box::new(DeferredToken(Arc::downgrade(&self.0), work.submitted))
    }

    fn wait_for(&self, token: &(dyn core::any::Any + Send + Sync)) -> bool {
        self.0.waits.fetch_add(1, Ordering::SeqCst);
        token.downcast_ref::<DeferredToken>().is_some_and(|token| {
            token.0.ptr_eq(&Arc::downgrade(&self.0))
                && token.1 <= self.0.work.lock().unwrap().completed
        })
    }

    fn wait_idle(&self) -> bool {
        self.0.waits.fetch_add(1, Ordering::SeqCst);
        let work = self.0.work.lock().unwrap();
        work.completed == work.submitted
    }

    fn on_submitted_work_done(&self, callback: DeferredCallback) {
        let mut work = self.0.work.lock().unwrap();
        if work.completed < work.submitted {
            work.callbacks.push(callback);
        } else {
            drop(work);
            callback();
        }
    }
}

struct DeferredInstance(Arc<DeferredCompletion>);

impl Instance for DeferredInstance {
    type Adapter = NullAdapter;
    type Device = NullDevice;
    type Queue = DeferredQueue;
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
    ) -> Result<(NullDevice, DeferredQueue), rhi::DeviceError> {
        let (device, _) = NullInstance::new().create_device(adapter, descriptor)?;
        Ok((device, DeferredQueue(self.0.clone())))
    }

    fn create_surface<W>(
        &self,
        _window: Arc<W>,
        _device: &NullDevice,
        _queue: &DeferredQueue,
    ) -> Result<NullSurface, rhi::SurfaceError> {
        Err(rhi::SurfaceError::Unsupported)
    }
}

fn delayed_app() -> (App, Arc<DeferredCompletion>) {
    let completion = Arc::new(DeferredCompletion::default());
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::new(DeferredInstance(completion.clone())));
    app.finish();
    (app, completion)
}

fn app() -> App {
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::new(NullInstance::new()));
    app
}

fn publish_textured(world: &mut World) -> GenerationalHandle {
    let image_id = AssetId::new(AssetIndex::from_parts(9001, 1));
    let (handle, slot) = {
        let materials = world.resource_mut::<RenderMaterials>();
        let handle = materials.registry_mut().allocate().unwrap();
        let mut record = fallback_material_record(handle, u64::from(u32::MAX));
        record.textures = materials
            .resolve_textures(handle.index, [(17, TextureRequest::Image(image_id))])
            .expect("fixture image fits the texture heap");
        let slot = materials.texture_slot(image_id).unwrap();
        materials.publish(record).unwrap();
        (handle, slot)
    };
    let page_size = world
        .resource::<NativeMaterialVt<NullDevice>>()
        .config()
        .page_size;
    let image = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureFormat::Rgba8Unorm,
        vec![255; 4],
    )
    .unwrap();
    world
        .resource_mut::<NativeVtSources>()
        .capture_image(
            image_id,
            &image,
            NativeVtSourceRequest {
                texture_id: slot.index,
                page_size,
            },
        )
        .unwrap();
    handle
}

fn run_prepare_sync(world: &mut World) {
    let mut schedule = Schedule::new();
    schedule.add_systems(
        (
            prepare_native_vt::<NullInstance>,
            sync_material_buffers::<NullInstance>,
        )
            .chain(),
    );
    schedule.run(world);
}

#[test]
fn native_vt_plugin_delayed_completion_preserves_dirty_until_same_owner_publishes() {
    let (mut app, completion) = delayed_app();
    let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let textured = publish_textured(world);
    // Publication can re-dirty the textured row. This independent authored row
    // must also survive the wait; VT publication cannot mask its lost dirty bit.
    let plain = {
        let materials = world.resource_mut::<RenderMaterials>();
        let handle = materials.registry_mut().allocate().unwrap();
        materials
            .publish(fallback_material_record(handle, 7))
            .unwrap();
        handle
    };
    let snapshot = world.resource::<RenderMaterials>().snapshot();
    let origin = world
        .resource::<NativeVtScheduler>()
        .feedback_origin(
            world
                .resource::<RenderRuntimeResource<DeferredInstance>>()
                .runtime(),
            world.resource::<NativeMaterialVt<NullDevice>>(),
            world.resource::<NativeVtSources>(),
            world.resource::<RenderMaterials>(),
        )
        .unwrap();
    let tail = TexturePageKey {
        texture: world
            .resource::<RenderMaterials>()
            .registry()
            .get(textured)
            .unwrap()
            .textures[0]
            .index,
        mip: 0,
        layer: 0,
        x: 0,
        y: 0,
    };
    let material_buffers = {
        let buffers = world.resource::<MaterialParameterBuffers>();
        [
            buffers.headers().unwrap(),
            buffers.parameters().unwrap(),
            buffers.textures().unwrap(),
        ]
    };
    let writes_before = completion.writes_to(&material_buffers);
    let texture_writes_before = completion.texture_writes.load(Ordering::SeqCst);
    // `Plugin::build` installs the zeroed disabled slice at cold start because
    // surface encoding always binds one fixed VT bind group. That placeholder is
    // the active binding before any authored source is resident, so the wait
    // guard is "no certified residency and no new publication generation" rather
    // than "no binding at all".
    let cold_generation = world
        .resource::<NativeMaterialVt<NullDevice>>()
        .publication_generation();
    assert!(cold_generation >= 1);
    let mut staged_texture_writes = None;
    for _ in 0..3 {
        // Exercise the installed production chain, not a test-built substitute.
        // Running only Render preserves the source captured directly above.
        world.run_schedule(Render);
        let owner = world.resource::<NativeMaterialVt<NullDevice>>();
        assert!(owner.has_pending_upload());
        let active = owner
            .active_binding(
                world
                    .resource::<RenderRuntimeResource<DeferredInstance>>()
                    .runtime()
            )
            .unwrap();
        assert!(
            active.is_some(),
            "cold start always publishes the zeroed binding surface encoding binds"
        );
        assert!(
            owner.active_residency().is_none(),
            "an empty binding certifies no resident source"
        );
        assert_eq!(
            owner.publication_generation(),
            cold_generation,
            "a pending upload must not advance the publication generation"
        );
        assert!(!world.resource::<NativeVtScheduler>().is_ready());
        let stats = world.resource::<MaterialUploadStats>();
        assert!(!stats.native_vt_ready);
        assert!(!stats.native_vt_missing_resources);
        assert!(stats.native_vt_errors.is_empty());
        assert_eq!(stats.last.headers_written, 0);
        assert_eq!(stats.last.parameters_written, 0);
        assert_eq!(stats.last.textures_written, 0);
        assert_eq!(world.resource::<RenderMaterials>().snapshot(), snapshot);
        assert_eq!(completion.writes_to(&material_buffers), writes_before);
        let buffers = world.resource::<MaterialParameterBuffers>();
        for handle in [textured, plain] {
            assert_eq!(
                buffers.header(handle.index),
                Some(&inactive_material_header(0))
            );
            assert!(buffers.parameters_of(handle.index).is_none());
            assert!(buffers.textures_of(handle.index).is_none());
        }
        let writes = completion.texture_writes.load(Ordering::SeqCst);
        assert!(
            writes > texture_writes_before,
            "the VT upload must really be staged"
        );
        assert_eq!(
            *staged_texture_writes.get_or_insert(writes),
            writes,
            "waiting frames must not rebuild/re-upload the pending residency"
        );
        assert!(!completion.work.lock().unwrap().callbacks.is_empty());
    }
    assert!(
        completion.waits.load(Ordering::SeqCst) >= 2,
        "the production pending-upload completion pump must be exercised"
    );

    assert!(completion.complete_submitted() > 0);
    // Callback delivery alone must not publish rows outside the prepare chain.
    assert_eq!(world.resource::<RenderMaterials>().snapshot(), snapshot);
    assert!(world
        .resource::<NativeMaterialVt<NullDevice>>()
        .has_pending_upload());
    // The pre-upload origin is an incarnation-aware witness: replacing even an
    // owner at the same ECS address would reject this feedback. The tail is
    // already selected, so accepted feedback must not require another upload.
    assert_eq!(
        world
            .resource_mut::<NativeVtScheduler>()
            .set_feedback(origin, [tail]),
        1
    );
    world.run_schedule(Render);
    let owner = world.resource::<NativeMaterialVt<NullDevice>>();
    assert!(!owner.has_pending_upload());
    assert!(owner
        .active_binding(
            world
                .resource::<RenderRuntimeResource<DeferredInstance>>()
                .runtime()
        )
        .unwrap()
        .is_some());
    assert!(
        owner.publication_generation() > cold_generation,
        "the completed upload must publish a new generation"
    );
    assert!(
        owner.active_residency().is_some(),
        "the published binding must certify the staged residency"
    );
    let scheduler = world.resource::<NativeVtScheduler>();
    assert!(scheduler.is_ready());
    let plan = scheduler.plan().unwrap();
    assert_eq!(
        plan.stats.unique_demand, 1,
        "the original owner identity must survive"
    );
    assert_eq!(plan.stats.satisfied_demand, 1);
    let stats = world.resource::<MaterialUploadStats>();
    assert!(stats.native_vt_ready);
    assert!(stats.native_vt_errors.is_empty());
    assert!(stats.last.headers_written >= 2);
    let materials = world.resource::<RenderMaterials>();
    let record = materials.registry().get(textured).unwrap();
    assert_eq!(record.revision, u32::MAX);
    assert_eq!(record.textures[0].virtual_texture_id, tail.texture);
    let buffers = world.resource::<MaterialParameterBuffers>();
    assert_eq!(
        buffers.textures_of(textured.index),
        Some(record.textures.as_slice())
    );
    for (handle, revision) in [(textured, u32::MAX), (plain, 7)] {
        let header = buffers.header(handle.index).unwrap();
        assert_eq!(header.revision, revision);
        assert_ne!(header.is_active, 0);
        assert!(buffers.parameters_of(handle.index).is_some());
    }
    assert!(completion.writes_to(&material_buffers) > writes_before);
    assert!(world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .take_dirty()
        .is_empty());
    completion.complete_submitted();
}

#[test]
fn native_vt_plugin_waiting_completion_keeps_dirty_in_registry() {
    let (mut app, completion) = delayed_app();
    let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let handle = publish_textured(world);
    world.run_schedule(Render);
    world.run_schedule(Render);
    assert!(!world.resource::<NativeVtScheduler>().is_ready());
    assert!(world
        .resource::<NativeMaterialVt<NullDevice>>()
        .has_pending_upload());
    // This fixture ends here: inspecting dirty must not reinsert/re-mark rows
    // and conceal a regression in the continuous completion test above.
    assert!(world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .take_dirty()
        .contains(&handle.index));
    assert!(!completion.work.lock().unwrap().callbacks.is_empty());
    completion.complete_submitted();
}

#[test]
fn plugin_installs_complete_native_vt_resources_not_ready_until_prepare() {
    let app = app();
    let world = &app.get_sub_app(RenderApp).unwrap().world;
    assert!(world
        .get_resource::<NativeMaterialVt<NullDevice>>()
        .is_some());
    assert!(world.get_resource::<NativeVtSources>().is_some());
    assert!(!world.resource::<NativeVtScheduler>().is_ready());
    assert!(!world.resource::<MaterialUploadStats>().native_vt_ready);
}

#[test]
fn native_vt_prepare_publishes_before_sync_and_quiet_frame_preserves_epoch() {
    let mut app = app();
    let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let handle = publish_textured(world);
    run_prepare_sync(world);
    assert!(world.resource::<NativeVtScheduler>().is_ready());
    let stats = world.resource::<MaterialUploadStats>();
    assert!(stats.native_vt_ready);
    assert!(!stats.native_vt_missing_resources);
    assert!(stats.native_vt_errors.is_empty());
    let materials = world.resource::<RenderMaterials>();
    let record = materials.registry().get(handle).unwrap();
    assert_eq!(record.revision, u32::MAX);
    assert_eq!(
        record.textures[0].virtual_texture_id,
        record.textures[0].index
    );
    assert_eq!(record.textures[0].semantic, 17);
    assert_eq!(
        world
            .resource::<MaterialParameterBuffers>()
            .textures_of(handle.index),
        Some(record.textures.as_slice())
    );
    let snapshot = materials.snapshot();
    let plan = world.resource::<NativeVtScheduler>().plan().unwrap();
    assert_eq!(plan.stats.tail_pages, 1);
    assert_eq!(
        plan.stats.detail_pages, 0,
        "no feedback must not invent detail demand"
    );
    run_prepare_sync(world);
    assert_eq!(world.resource::<RenderMaterials>().snapshot(), snapshot);
    assert!(world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .take_dirty()
        .is_empty());
}

#[test]
fn native_vt_unready_sync_preserves_dirty_for_next_successful_prepare() {
    let mut app = app();
    let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let handle = publish_textured(world);
    let mut sync = Schedule::new();
    sync.add_systems(sync_material_buffers::<NullInstance>);
    sync.run(world);
    assert_eq!(
        world
            .resource::<MaterialParameterBuffers>()
            .header(handle.index),
        Some(&inactive_material_header(0))
    );
    assert!(world
        .resource::<MaterialParameterBuffers>()
        .textures_of(handle.index)
        .is_none());
    run_prepare_sync(world);
    assert_eq!(
        world
            .resource::<MaterialParameterBuffers>()
            .header(handle.index)
            .unwrap()
            .revision,
        u32::MAX
    );
}

#[test]
fn native_vt_missing_resources_fail_closed_without_consuming_dirty() {
    for missing in 0..3 {
        let mut app = app();
        let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
        let handle = publish_textured(world);
        match missing {
            0 => {
                world.remove_resource::<NativeVtScheduler>();
            }
            1 => {
                world.remove_resource::<NativeMaterialVt<NullDevice>>();
            }
            _ => {
                world.remove_resource::<NativeVtSources>();
            }
        }
        run_prepare_sync(world);
        assert!(
            world
                .resource::<MaterialUploadStats>()
                .native_vt_missing_resources
        );
        assert!(!world.resource::<MaterialUploadStats>().native_vt_ready);
        assert_eq!(
            world
                .resource::<MaterialParameterBuffers>()
                .header(handle.index),
            Some(&inactive_material_header(0))
        );
        assert!(world
            .resource::<MaterialParameterBuffers>()
            .textures_of(handle.index)
            .is_none());
        let mut queue = Schedule::new();
        queue.add_systems(fill_queues::<NullInstance>);
        queue.run(world);
        let frame = world.resource::<SurfaceViewQueues>();
        assert!(!frame.is_ready());
        assert!(frame.is_empty());
        assert_eq!(frame.error(), Some(SurfaceViewQueueError::MaterialBuffers));
        assert!(world
            .resource_mut::<RenderMaterials>()
            .registry_mut()
            .take_dirty()
            .contains(&handle.index));
    }
}

#[test]
fn native_vt_queue_replaces_ready_snapshot_when_scheduler_invalidates() {
    let mut app = app();
    let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
    run_prepare_sync(world);
    let mut queue = Schedule::new();
    queue.add_systems(fill_queues::<NullInstance>);
    queue.run(world);
    assert!(world.resource::<SurfaceViewQueues>().is_ready());
    world.resource_mut::<NativeVtScheduler>().invalidate();
    queue.run(world);
    let frame = world.resource::<SurfaceViewQueues>();
    assert!(!frame.is_ready());
    assert!(frame.is_empty());
    assert_eq!(frame.error(), Some(SurfaceViewQueueError::MaterialBuffers));
}

#[test]
fn native_vt_gate_allows_only_complete_ready_or_explicit_standalone_legacy() {
    let scheduler = NativeVtScheduler::default();
    assert!(native_vt_resources_ready(false, None, false, false));
    assert!(!native_vt_resources_ready(true, None, false, false));
    assert!(!native_vt_resources_ready(false, None, true, false));
    assert!(!native_vt_resources_ready(false, None, false, true));
    assert!(!native_vt_resources_ready(
        false,
        Some(&scheduler),
        true,
        true
    ));
}

#[test]
fn native_vt_healthy_shutdown_removes_owner_scheduler_and_sources() {
    let mut app = app();
    {
        let world = &mut app.sub_app_mut(RenderApp).unwrap().world;
        publish_textured(world);
        run_prepare_sync(world);
    }
    PrismRenderPlugin::new(NullInstance::new()).shutdown(&mut app);
    let world = &app.get_sub_app(RenderApp).unwrap().world;
    assert!(world
        .get_resource::<NativeMaterialVt<NullDevice>>()
        .is_none());
    assert!(world.get_resource::<NativeVtScheduler>().is_none());
    assert!(world.get_resource::<NativeVtSources>().is_none());
}
