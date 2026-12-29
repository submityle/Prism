use super::*;
use core::cell::RefCell;
use prism_ecs::prelude::{Entity, World};
use prism_ecs::schedule::Schedule;
use prism_render_architecture::abi::GenerationalHandle;
use prism_render_driver::{
    BufferId, BufferUsages, CommandBuffer, DeviceDescriptor, ImageDataLayout,
    RequestAdapterOptions, TextureWrite,
};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_visibility::{GpuViewRecord, ViewFlags};

#[derive(Default)]
struct Uploads(RefCell<Vec<(BufferId, u64, Vec<u8>)>>);

impl RenderQueue for Uploads {
    fn write_buffer(&self, buffer: BufferId, offset: u64, bytes: &[u8]) {
        self.0.borrow_mut().push((buffer, offset, bytes.to_vec()));
    }

    fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {
        panic!("queue preflight must not upload textures");
    }

    fn submit(&self, _: &[CommandBuffer]) {
        panic!("queue preflight must not submit camera work");
    }
}

fn device() -> (NullDevice, NullQueue) {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap()
}

fn view(index: u32) -> ExtractedVisibilityView {
    let camera = Entity::from_bits((1_u64 << 32) | u64::from(index)).unwrap();
    let identity = prism_math::Mat4::IDENTITY;
    let mut clip = [
        identity.x_axis.to_array(),
        identity.y_axis.to_array(),
        identity.z_axis.to_array(),
        identity.w_axis.to_array(),
    ];
    clip[3][0] = index as f32;
    let surface = crate::SurfaceView {
        camera,
        target: prism_camera::RenderTarget::PrimaryWindow,
        clear: prism_camera::ClearMode::ColorAndDepth,
        order: 0,
        clip_from_world: clip,
        view_position: [0.0; 3],
        previous_clip_from_world: clip,
        viewport: [index * 8, 0, 8, 8],
        history_epoch: 1,
        history_valid: true,
        resolution_scale: 1.0,
        history_frames: 0,
        exposure_stops: 0.0,
    };
    ExtractedVisibilityView {
        camera,
        surface,
        view: GpuViewRecord {
            handle: GenerationalHandle::new(index, 1),
            clip_from_world: clip,
            previous_clip_from_world: clip,
            world_position: [0.0; 3],
            lod_scale: 1.0,
            viewport: surface.viewport,
            frustum_planes: [[0.0, 0.0, 0.0, 1.0]; 6],
            layer_mask: 1,
            flags: ViewFlags::REVERSE_Z,
            history_epoch: 1,
        },
        work: Vec::new(),
    }
}

#[test]
fn frame_slot_count_is_checked_without_truncation() {
    assert_eq!(checked_frame_slots(0), Ok(0));
    assert_eq!(checked_frame_slots(3), Ok(3));
    assert_eq!(checked_frame_slots(u32::MAX as usize), Ok(u32::MAX));
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        checked_frame_slots(u32::MAX as usize + 1),
        Err(SurfaceViewQueueError::FrameSlotOverflow)
    );
}

#[test]
fn required_native_vt_resources_fail_closed_when_any_owner_input_is_missing() {
    // Standalone legacy schedules may omit VT entirely, but the production
    // plugin marks the resource set as required. None of these partial states
    // may reach queue admission with stale virtual-texture rows.
    assert!(crate::plugin::native_vt_resources_ready(
        false, None, false, false
    ));
    assert!(!crate::plugin::native_vt_resources_ready(
        true, None, false, false
    ));
    assert!(!crate::plugin::native_vt_resources_ready(
        true, None, true, false
    ));
    assert!(!crate::plugin::native_vt_resources_ready(
        true, None, false, true
    ));
}

#[test]
fn batch_preflight_uploads_every_view_before_shared_material_bindings() {
    let (device, queue) = device();
    let pipelines = MeshPipelines::surface_encode(&device);
    let layout = pipelines.surface_bind_group_layout();
    let mut arena = CanonicalMaterialBindings::new(1);
    let mut materials = MaterialParameterBuffers::new(&device, 32, 256, 32, BufferUsages::NONE);
    let mut registry = prism_render_material::MaterialRegistry::new(32);
    let handle = registry.allocate().unwrap();
    let record = prism_render_material::fallback_material_record(handle, 3);
    registry.publish(record.clone()).unwrap();
    materials.sync_registry(&device, &queue, &registry, [handle.index]);
    let writes = Uploads::default();
    let a = view(1);
    let b = view(2);
    let c = view(3); // Empty work is still a real prepared camera slot.
    assert_eq!(
        prepare_view_bindings(
            &mut arena,
            &device,
            &writes,
            0,
            layout,
            None,
            &materials,
            &[&a]
        ),
        Ok(())
    );
    let single = arena
        .binding_for_frame_slot(&writes, 0, handle, &record, &materials)
        .unwrap();

    writes.0.borrow_mut().clear();
    assert_eq!(
        prepare_view_bindings(
            &mut arena,
            &device,
            &writes,
            0,
            layout,
            None,
            &materials,
            &[&a, &b, &c]
        ),
        Ok(())
    );
    let uploads = writes.0.borrow();
    assert_eq!(
        uploads.len(),
        3,
        "all frame uploads precede the first material binding"
    );
    let stride = uploads[1].1;
    assert!(stride >= crate::forward_lit::SurfaceFrame::SIZE_BYTES);
    assert_eq!(
        stride
            % u64::from(
                device
                    .capabilities()
                    .limits
                    .min_uniform_buffer_offset_alignment
                    .max(1)
            ),
        0
    );
    for (slot, camera) in [&a, &b, &c].iter().enumerate() {
        assert_eq!(uploads[slot].0, uploads[0].0);
        assert_eq!(uploads[slot].1, slot as u64 * stride);
        assert_eq!(
            uploads[slot].2.as_slice(),
            bytemuck::bytes_of(&crate::forward_lit::SurfaceFrame::from_view(
                &camera.surface
            ))
        );
    }
    drop(uploads);
    let first = arena
        .binding_for_frame_slot(&writes, 0, handle, &record, &materials)
        .unwrap();
    assert_ne!(
        first.bind_group, single.bind_group,
        "growth happens during preflight"
    );
    for slot in [2, 1, 0] {
        let binding = arena
            .binding_for_frame_slot(&writes, slot, handle, &record, &materials)
            .unwrap();
        assert_eq!(binding.bind_group, first.bind_group);
        assert_eq!(binding.buffers, first.buffers);
        assert_eq!(binding.dynamic_offsets[0], slot * stride as u32);
        assert_eq!(binding.dynamic_offsets[1], first.dynamic_offsets[1]);
    }
    assert_eq!(
        writes.0.borrow().len(),
        4,
        "one shared material identity upload, no frame overwrite"
    );
    assert_eq!(
        arena.binding_for_frame_slot(&writes, 0, handle, &record, &materials),
        Some(first)
    );
}

#[test]
fn preflight_removal_zero_views_and_device_generation_require_fresh_slots() {
    let (device, queue) = device();
    let pipelines = MeshPipelines::surface_encode(&device);
    let layout = pipelines.surface_bind_group_layout();
    let mut arena = CanonicalMaterialBindings::new(1);
    let mut materials = MaterialParameterBuffers::new(&device, 4, 64, 4, BufferUsages::NONE);
    let mut registry = prism_render_material::MaterialRegistry::new(4);
    let handle = registry.allocate().unwrap();
    let record = prism_render_material::fallback_material_record(handle, 1);
    registry.publish(record.clone()).unwrap();
    materials.sync_registry(&device, &queue, &registry, [handle.index]);
    let writes = Uploads::default();
    let a = view(1);
    let b = view(2);
    prepare_view_bindings(
        &mut arena,
        &device,
        &writes,
        0,
        layout,
        None,
        &materials,
        &[&a, &b],
    )
    .unwrap();
    let old = arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &materials)
        .unwrap();
    prepare_view_bindings(
        &mut arena,
        &device,
        &writes,
        0,
        layout,
        None,
        &materials,
        &[&b],
    )
    .unwrap();
    assert!(arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &materials)
        .is_none());
    assert_eq!(
        arena
            .binding_for_frame_slot(&writes, 0, handle, &record, &materials)
            .unwrap()
            .dynamic_offsets[0],
        0
    );
    prepare_view_bindings(
        &mut arena,
        &device,
        &writes,
        0,
        layout,
        None,
        &materials,
        &[],
    )
    .unwrap();
    assert!(arena
        .binding_for_frame_slot(&writes, 0, handle, &record, &materials)
        .is_none());
    writes.0.borrow_mut().clear();
    prepare_view_bindings(
        &mut arena,
        &device,
        &writes,
        1,
        layout,
        None,
        &materials,
        &[&b, &a],
    )
    .unwrap();
    assert_eq!(
        writes.0.borrow().len(),
        2,
        "new generation reuploads every active frame"
    );
    let retried = arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &materials)
        .unwrap();
    assert_ne!(retried.bind_group, old.bind_group);
    assert_eq!(retried.dynamic_offsets, old.dynamic_offsets);
}

#[test]
fn preflight_failure_and_unbound_provider_never_reuse_stale_bindings() {
    let (device, _) = device();
    let pipelines = MeshPipelines::surface_encode(&device);
    let layout = pipelines.surface_bind_group_layout();
    let mut materials = MaterialParameterBuffers::new(&device, 4, 64, 4, BufferUsages::NONE);
    let writes = Uploads::default();
    let a = view(1);
    let mut impossible = CanonicalMaterialBindings::new(u32::MAX);
    assert_eq!(
        prepare_view_bindings(
            &mut impossible,
            &device,
            &writes,
            0,
            layout,
            None,
            &materials,
            &[&a]
        ),
        Err(SurfaceViewQueueError::Layout)
    );
    assert!(writes.0.borrow().is_empty());
    let mut arena = CanonicalMaterialBindings::new(1);
    materials.release(&device);
    assert_eq!(
        prepare_view_bindings(
            &mut arena,
            &device,
            &writes,
            0,
            layout,
            None,
            &materials,
            &[&a]
        ),
        Err(SurfaceViewQueueError::MaterialBuffers)
    );
    assert!(
        writes.0.borrow().is_empty(),
        "a failed preflight emits no frame or draw upload"
    );
    assert_eq!(
        prepare_view_bindings(
            &mut arena,
            &device,
            &writes,
            0,
            None,
            None,
            &materials,
            &[&a]
        ),
        Ok(())
    );
    assert!(!arena.prepare_frame_slot(&writes, 0, Some(&a.surface)));
    let replacement = MaterialParameterBuffers::new(&device, 4, 64, 4, BufferUsages::NONE);
    assert_eq!(
        prepare_view_bindings(
            &mut arena,
            &device,
            &writes,
            0,
            layout,
            None,
            &replacement,
            &[&a]
        ),
        Ok(())
    );
    assert_eq!(
        writes.0.borrow().len(),
        1,
        "retry restores this frame, not an old snapshot"
    );
}

#[derive(prism_ecs::prelude::Resource)]
struct NextBatch(SurfaceViewQueues);

fn publish_batch(mut commands: Commands, next: Res<NextBatch>) {
    publish_frame(&mut commands, next.0.clone());
}

fn manual_queue(order: u64) -> RenderQueues {
    let mut queues = RenderQueues::new();
    queues.push(
        crate::RenderPhase::Opaque,
        crate::PhaseItem {
            pipeline: prism_render_driver::RenderPipelineId::from_parts(7, 1),
            draw: canonical::MESH_UNBOUND,
            geometry: GenerationalHandle::new(1, 1),
            vertices: Vec::new(),
            vertex_sizes: Vec::new(),
            indices: None,
            index_size: None,
            first: 0,
            count: 3,
            base_vertex: 0,
            indirect: None,
            lod_level: 0,
            material: GenerationalHandle::new(1, 1),
            scene: GenerationalHandle::new(1, 1),
            order,
        },
    );
    queues
}

#[test]
fn deferred_publication_replaces_old_snapshot_and_keeps_manual_producers() {
    let mut world = World::new();
    let mut previous = SurfaceViewQueues::pending(7, 2);
    previous.publish(vec![SurfaceViewQueue {
        surface: view(1).surface,
        frame_slot: 0,
        queues: RenderQueues::new(),
    }]);
    world.insert_resource(previous);
    // Persistent global/window queues (including an explicit empty override)
    // are separate producers, not fallbacks for a failed automatic snapshot.
    world.insert_resource(manual_queue(19));
    let mut windows = crate::WindowRenderQueues::default();
    windows
        .0
        .insert(prism_window::WindowId(1), manual_queue(23));
    windows
        .0
        .insert(prism_window::WindowId(2), RenderQueues::new());
    world.insert_resource(windows);
    let mut failed = SurfaceViewQueues::pending(8, 2);
    failed.fail(SurfaceViewQueueError::CompletionUnconfirmed);
    world.insert_resource(NextBatch(failed));
    let mut schedule = Schedule::new();
    schedule.add_systems(publish_batch);
    schedule.run(&mut world);
    let frame = world.resource::<SurfaceViewQueues>();
    assert_eq!((frame.frame_index, frame.device_generation), (8, 2));
    assert!(!frame.is_ready());
    assert!(frame.is_empty());
    assert_eq!(
        frame.error(),
        Some(SurfaceViewQueueError::CompletionUnconfirmed)
    );
    let mut empty = SurfaceViewQueues::pending(9, 2);
    empty.publish(Vec::new());
    world.insert_resource(NextBatch(empty));
    schedule.run(&mut world);
    let frame = world.resource::<SurfaceViewQueues>();
    assert!(frame.is_ready());
    assert!(frame.is_empty());
    assert_eq!(frame.error(), None);
    let mut retry = SurfaceViewQueues::pending(10, 3);
    retry.publish(vec![SurfaceViewQueue {
        surface: view(2).surface,
        frame_slot: 0,
        queues: RenderQueues::new(),
    }]);
    world.insert_resource(NextBatch(retry));
    schedule.run(&mut world);
    let frame = world.resource::<SurfaceViewQueues>();
    assert!(frame.is_ready());
    assert_eq!(frame.iter().next().unwrap().camera(), view(2).camera);
    assert!(frame.get(view(1).camera).is_none());
    assert_eq!(
        world
            .resource::<RenderQueues>()
            .phase(crate::RenderPhase::Opaque)[0]
            .order,
        19
    );
    let windows = world.resource::<crate::WindowRenderQueues>();
    assert_eq!(windows.0.len(), 2);
    assert_eq!(
        windows.0[&prism_window::WindowId(1)].phase(crate::RenderPhase::Opaque)[0].order,
        23
    );
    assert!(windows.0[&prism_window::WindowId(2)].is_empty());
}
