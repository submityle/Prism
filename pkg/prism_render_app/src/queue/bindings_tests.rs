use super::*;
use core::cell::RefCell;
use prism_render_driver::{
    CommandBuffer, DeviceDescriptor, ImageDataLayout, Instance, Limits, RequestAdapterOptions,
    TextureWrite,
};
use prism_render_driver_null::NullInstance;

#[derive(Default)]
struct Uploads(RefCell<Vec<(BufferId, u64, Vec<u8>)>>);

impl RenderQueue for Uploads {
    fn write_buffer(&self, buffer: BufferId, offset: u64, bytes: &[u8]) {
        self.0.borrow_mut().push((buffer, offset, bytes.to_vec()));
    }

    fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {
        panic!("surface uniform owner must not upload textures");
    }

    fn submit(&self, _: &[CommandBuffer]) {
        panic!("surface uniform owner must not submit commands");
    }
}

fn view() -> crate::surface_views::SurfaceView {
    let identity = prism_math::Mat4::IDENTITY;
    let clip = [
        identity.x_axis.to_array(),
        identity.y_axis.to_array(),
        identity.z_axis.to_array(),
        identity.w_axis.to_array(),
    ];
    crate::surface_views::SurfaceView {
        camera: prism_ecs::prelude::Entity::from_bits(1_u64 << 32).unwrap(),
        target: prism_camera::RenderTarget::PrimaryWindow,
        clear: prism_camera::ClearMode::ColorAndDepth,
        order: 0,
        clip_from_world: clip,
        view_position: [0.0; 3],
        previous_clip_from_world: clip,
        viewport: [0, 0, 8, 8],
        history_frames: 1,
        exposure_stops: 0.0,
        history_epoch: 0,
        history_valid: true,
        resolution_scale: 1.0,
    }
}

#[test]
fn canonical_arena_checks_alignment_exact_limits_and_dynamic_offset_overflow() {
    assert_eq!(SurfaceMaterial::SIZE_BYTES, 16);
    let mut limits = Limits::baseline();
    assert_eq!(material_allocation(&limits, 3), Some((256, 4)));
    limits.max_buffer_size = 3 * 256;
    assert_eq!(material_allocation(&limits, 3), Some((256, 3)));
    assert_eq!(material_allocation(&limits, 4), None);
    limits.max_uniform_buffer_binding_size = SurfaceMaterial::SIZE_BYTES - 1;
    assert_eq!(material_allocation(&limits, 1), None);
    limits = Limits::baseline();
    limits.max_buffer_size = u64::MAX;
    let max_rows = u32::MAX / 256 + 1;
    assert_eq!(
        material_allocation(&limits, max_rows),
        Some((256, max_rows))
    );
    assert_eq!(material_allocation(&limits, max_rows + 1), None);
    limits.min_uniform_buffer_offset_alignment = u32::MAX;
    assert_eq!(material_allocation(&limits, 2), Some((u32::MAX, 2)));
    assert_eq!(material_allocation(&limits, 3), None);
    limits.min_uniform_buffer_offset_alignment = 0;
    assert_eq!(material_allocation(&limits, 1), Some((16, 1)));
    limits.max_buffer_size = SurfaceMaterial::SIZE_BYTES - 1;
    assert_eq!(material_allocation(&limits, 1), None);
}

#[test]
fn canonical_surface_group_zero_declares_the_texture_row_storage_buffer() {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let (device, queue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap();
    let pipelines = crate::mesh_pipelines::MeshPipelines::surface_encode(&device);
    let mut arena = CanonicalMaterialBindings::new(1);
    assert!(arena.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
    assert!(arena.prepare_capacity(&device, 1));
    let writes = Uploads::default();
    assert!(arena.prepare_frame(&writes, Some(&view())));

    let mut registry = prism_render_material::MaterialRegistry::new(1);
    let handle = registry.allocate().unwrap();
    let record = prism_render_material::fallback_material_record(handle, 1);
    registry.publish(record.clone()).unwrap();
    let mut buffers = crate::MaterialParameterBuffers::new(&device, 1, 256, 1, BufferUsages::NONE);
    buffers.sync_registry(&device, &queue, &registry, [handle.index]);
    assert!(arena.prepare_material_buffers(&device, &buffers));
    assert!(arena.bind_group.is_some());
    assert_eq!(
        arena.canonical_buffers,
        Some([
            buffers.headers().unwrap(),
            buffers.parameters().unwrap(),
            buffers.textures().unwrap(),
        ]),
        "the default group-0 binding must include its canonical texture-row table"
    );
}

#[test]
fn canonical_arena_reserves_before_draws_and_preserves_every_queued_binding() {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let (device, queue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap();
    let pipelines = crate::mesh_pipelines::MeshPipelines::surface_encode(&device);
    let mut arena = CanonicalMaterialBindings::new(1);
    assert!(arena.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
    assert!(arena.prepare_capacity(&device, 18));
    let writes = Uploads::default();
    assert!(arena.prepare_frame(&writes, Some(&view())));
    let mut registry = prism_render_material::MaterialRegistry::new(32);
    let handles: Vec<_> = (0..17).map(|_| registry.allocate().unwrap()).collect();
    let low = handles[0];
    let high = handles[16];
    let low_record = prism_render_material::fallback_material_record(low, 3);
    let high_record = prism_render_material::fallback_material_record(high, 8);
    let mut buffers =
        crate::MaterialParameterBuffers::new(&device, 32, 256, 32, BufferUsages::NONE);
    registry.publish(low_record.clone()).unwrap();
    registry.publish(high_record.clone()).unwrap();
    buffers.sync_registry(&device, &queue, &registry, [low.index, high.index]);
    assert!(
        arena.bind_group.is_none(),
        "capacity alone creates no group"
    );
    assert!(arena
        .binding_for(&writes, low, &low_record, &buffers)
        .is_none());
    assert!(arena.prepare_material_buffers(&device, &buffers));
    let first = arena
        .binding_for(&writes, low, &low_record, &buffers)
        .unwrap();
    let second = arena
        .binding_for(&writes, high, &high_record, &buffers)
        .unwrap();
    assert_eq!(first.bind_group, second.bind_group);
    assert_eq!(first.buffers, second.buffers);
    assert_eq!(second.dynamic_offsets, vec![0, 17 * 256]);
    assert_eq!(first.buffers.len(), 5);
    assert_eq!(
        first.buffers,
        vec![
            RenderBindGroupBuffer {
                buffer: arena.frame.unwrap(),
                access: RenderBindGroupBufferAccess::Uniform,
            },
            RenderBindGroupBuffer {
                buffer: arena.materials.unwrap(),
                access: RenderBindGroupBufferAccess::Uniform,
            },
            RenderBindGroupBuffer {
                buffer: buffers.headers().unwrap(),
                access: RenderBindGroupBufferAccess::Storage,
            },
            RenderBindGroupBuffer {
                buffer: buffers.parameters().unwrap(),
                access: RenderBindGroupBufferAccess::Storage,
            },
            RenderBindGroupBuffer {
                buffer: buffers.textures().unwrap(),
                access: RenderBindGroupBufferAccess::Storage,
            },
        ]
    );
    {
        let uploads = writes.0.borrow();
        for (upload, handle, record) in [
            (&uploads[1], low, &low_record),
            (&uploads[2], high, &high_record),
        ] {
            assert_eq!(upload.0, arena.materials.unwrap());
            assert_eq!(upload.1, u64::from(handle.index) * 256);
            let identity: Vec<_> = [
                handle.index,
                handle.generation,
                record.revision,
                buffers.header(handle.index).unwrap().execution_plan_index,
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect();
            assert_eq!(upload.2, identity, "only the 16-byte identity is uploaded");
        }
    }
    assert_eq!(
        writes.0.borrow().len(),
        3,
        "one frame and two material uploads"
    );
    assert!(arena.prepare_capacity(&device, 18));
    assert!(arena.prepare_material_buffers(&device, &buffers));
    assert!(arena.prepare_frame(&writes, Some(&view())));
    assert_eq!(
        arena.binding_for(&writes, low, &low_record, &buffers),
        Some(first.clone())
    );
    assert_eq!(
        writes.0.borrow().len(),
        3,
        "unchanged values must not be uploaded again"
    );
    let mut recolored_record = low_record.clone();
    recolored_record.surface.base_color = [0.125, 0.25, 0.5, 0.75];
    recolored_record.surface.geometry_opacity = 0.25;
    assert_eq!(
        arena.binding_for(&writes, low, &recolored_record, &buffers),
        Some(first.clone()),
        "surface values come from canonical storage, not the identity uniform"
    );
    assert_eq!(
        writes.0.borrow().len(),
        3,
        "color changes do not upload identity"
    );
    let mut stale_revision = low_record.clone();
    stale_revision.revision += 1;
    assert!(arena
        .binding_for(&writes, low, &stale_revision, &buffers)
        .is_none());
    let stale_handle = SceneMaterialHandle::new(low.index, low.generation + 1);
    let stale_generation = prism_render_material::fallback_material_record(stale_handle, 3);
    assert!(arena
        .binding_for(&writes, stale_handle, &stale_generation, &buffers)
        .is_none());
    assert_eq!(
        writes.0.borrow().len(),
        3,
        "header generation/revision mismatches must not upload identity"
    );
    let outside = SceneMaterialHandle::new(arena.material_capacity, 1);
    let outside_record = prism_render_material::fallback_material_record(outside, 1);
    assert!(arena
        .binding_for(&writes, outside, &outside_record, &buffers)
        .is_none());
    assert_eq!(arena.bind_group, Some(first.bind_group));
    assert_eq!(
        writes.0.borrow().len(),
        3,
        "binding cannot allocate or upload out of range"
    );

    assert!(arena.prepare_capacity(&device, 65));
    assert!(arena.bind_group.is_none(), "growth defers group creation");
    assert!(arena.prepare_material_buffers(&device, &buffers));
    assert_ne!(arena.bind_group, Some(first.bind_group));
    assert!(
        arena
            .binding_for(&writes, low, &low_record, &buffers)
            .is_none(),
        "new frame buffer must be initialized before drawing"
    );
    assert!(arena.prepare_frame(&writes, Some(&view())));
    assert!(arena
        .binding_for(&writes, low, &low_record, &buffers)
        .is_some());
    assert_eq!(
        writes.0.borrow().len(),
        5,
        "growth reuploads frame and only the live requested row"
    );
    assert!(!arena.prepare_capacity(&device, u32::MAX));
    let live_group = arena.bind_group;
    assert!(arena.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
    assert_eq!(
        arena.bind_group, live_group,
        "failed reserve preserves valid resources"
    );
    assert!(arena.ensure_layout(&device, 0, None));
    assert!(arena.bind_group.is_none());
    assert!(!arena.prepare_capacity(&device, 1));
    assert!(arena.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
    assert!(arena.frame_values.is_empty());
    assert!(arena.material_values.is_empty());
    assert!(arena.prepare_capacity(&device, 65));
    assert!(arena.prepare_material_buffers(&device, &buffers));
    assert!(arena.prepare_frame(&writes, Some(&view())));
    assert!(arena
        .binding_for(&writes, low, &low_record, &buffers)
        .is_some());
    arena.destroy(&device);
    assert!(arena.frame.is_none() && arena.materials.is_none() && arena.bind_group.is_none());
    assert!(arena.material_values.is_empty());
}

#[test]
fn canonical_uniform_rebuild_reuploads_unchanged_live_identities() {
    assert_canonical_uniform_rebuild_reuploads_unchanged_live_identities(false);
}

#[test]
fn canonical_uniform_layout_reinstall_reuploads_unchanged_live_identities() {
    assert_canonical_uniform_rebuild_reuploads_unchanged_live_identities(true);
}

fn assert_canonical_uniform_rebuild_reuploads_unchanged_live_identities(remove_layout: bool) {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let (device, queue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap();
    let pipelines = crate::mesh_pipelines::MeshPipelines::surface_encode(&device);
    let layout = pipelines.surface_bind_group_layout();
    let mut arena = CanonicalMaterialBindings::new(8);
    let mut buffers = crate::MaterialParameterBuffers::new(&device, 8, 256, 8, BufferUsages::NONE);
    let mut registry = prism_render_material::MaterialRegistry::new(8);
    let handle = registry.allocate().unwrap();
    let record = prism_render_material::fallback_material_record(handle, 7);
    registry.publish(record.clone()).unwrap();
    buffers.sync_registry(&device, &queue, &registry, [handle.index]);
    let writes = Uploads::default();
    let view = view();
    let expected_frame = SurfaceFrame::from_view(&view);
    let expected_identity = SurfaceMaterial {
        index: handle.index,
        generation: handle.generation,
        revision: record.revision,
        execution_plan_index: buffers.header(handle.index).unwrap().execution_plan_index,
    };
    let mut previous_frame_buffer = None;
    let mut previous_material_buffer = None;
    let mut previous_bind_group = None;

    for rebuild in 0..3 {
        // Keep the layout installed across direct generation changes. Exercise
        // provider removal separately, without changing the device generation.
        let generation = if remove_layout { 0 } else { rebuild };
        let upload_start = writes.0.borrow().len();
        if remove_layout && rebuild != 0 {
            assert!(arena.ensure_layout(&device, generation, None));
            assert!(arena.layout.is_none());
            assert!(arena.frame.is_none());
            assert!(arena.materials.is_none());
            assert!(arena.bind_group.is_none());
            assert!(arena.frame_values.is_empty());
            assert!(arena.material_values.is_empty());
            assert_eq!(writes.0.borrow().len(), upload_start);
        } else if rebuild != 0 {
            assert_eq!(arena.layout, layout);
            assert_eq!(arena.generation, Some(generation - 1));
            assert_eq!(arena.frame_values.get(&0), Some(&expected_frame));
            assert_eq!(arena.material_values.len(), 1);
            assert_eq!(
                arena.material_values.get(&handle.index),
                Some(&expected_identity)
            );
        }
        assert!(arena.ensure_layout(&device, generation, layout));
        assert!(arena.frame_values.is_empty());
        assert!(arena.material_values.is_empty());
        assert!(arena.bind_group.is_none());
        let frame_buffer = arena.frame.unwrap();
        let material_buffer = arena.materials.unwrap();
        assert_ne!(Some(frame_buffer), previous_frame_buffer);
        assert_ne!(Some(material_buffer), previous_material_buffer);
        previous_frame_buffer = Some(frame_buffer);
        previous_material_buffer = Some(material_buffer);
        assert!(arena.prepare_material_buffers(&device, &buffers));
        assert_ne!(arena.bind_group, previous_bind_group);
        previous_bind_group = arena.bind_group;
        assert_eq!(writes.0.borrow().len(), upload_start);
        assert!(arena.prepare_frame(&writes, Some(&view)));
        assert_eq!(writes.0.borrow().len(), upload_start + 1);
        let binding = arena
            .binding_for(&writes, handle, &record, &buffers)
            .unwrap();
        assert_eq!(binding.buffers[0].buffer, frame_buffer);
        assert_eq!(binding.buffers[1].buffer, material_buffer);
        assert_eq!(
            binding.dynamic_offsets,
            vec![0, handle.index * arena.material_stride]
        );
        let uploads = writes.0.borrow();
        assert_eq!(uploads.len(), upload_start + 2);
        let frame = &uploads[upload_start];
        assert_eq!(frame.0, frame_buffer);
        assert_eq!(frame.1, 0);
        assert_eq!(frame.2, bytemuck::bytes_of(&expected_frame));
        let identity = &uploads[upload_start + 1];
        assert_eq!(identity.0, material_buffer);
        assert_eq!(
            identity.1,
            u64::from(handle.index) * u64::from(arena.material_stride)
        );
        assert_eq!(identity.2, bytemuck::bytes_of(&expected_identity));
        drop(uploads);

        assert!(arena.ensure_layout(&device, generation, layout));
        assert_eq!(arena.frame, Some(frame_buffer));
        assert_eq!(arena.materials, Some(material_buffer));
        assert_eq!(arena.bind_group, previous_bind_group);
        assert!(arena.prepare_material_buffers(&device, &buffers));
        assert!(arena.prepare_frame(&writes, Some(&view)));
        assert_eq!(
            arena.binding_for(&writes, handle, &record, &buffers),
            Some(binding)
        );
        assert_eq!(arena.bind_group, previous_bind_group);
        assert_eq!(
            writes.0.borrow().len(),
            upload_start + 2,
            "an unchanged repeat must not upload frame or identity again"
        );
    }
    arena.destroy(&device);
    buffers.release(&device);
}

#[test]
fn canonical_storage_reallocation_rejects_stale_ids_until_group_refresh() {
    for (label, header_capacity, parameter_words) in
        [("header growth", 2, 4096), ("parameter growth", 8, 1)]
    {
        let instance = NullInstance::new();
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .unwrap();
        let pipelines = crate::mesh_pipelines::MeshPipelines::surface_encode(&device);
        let mut arena = CanonicalMaterialBindings::new(8);
        assert!(arena.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
        assert!(arena.prepare_capacity(&device, 8));
        let mut buffers = crate::MaterialParameterBuffers::new(
            &device,
            header_capacity,
            parameter_words,
            8,
            BufferUsages::NONE,
        );
        let mut registry = prism_render_material::MaterialRegistry::new(8);
        let handles: Vec<_> = (0..4).map(|_| registry.allocate().unwrap()).collect();
        let low = handles[0];
        let high = handles[3];
        let low_record = prism_render_material::fallback_material_record(low, 3);
        let high_record = prism_render_material::fallback_material_record(high, 8);
        registry.publish(low_record.clone()).unwrap();
        buffers.sync_registry(&device, &queue, &registry, [low.index]);
        assert!(arena.prepare_material_buffers(&device, &buffers));
        let writes = Uploads::default();
        assert!(arena.prepare_frame(&writes, Some(&view())));
        let first = arena
            .binding_for(&writes, low, &low_record, &buffers)
            .unwrap();
        let old_headers = buffers.headers().unwrap();
        let old_parameters = buffers.parameters().unwrap();
        let old_header_capacity = buffers.header_capacity();
        let old_parameter_capacity = buffers.parameter_capacity_words();
        assert_eq!(writes.0.borrow().len(), 2);

        registry.publish(high_record.clone()).unwrap();
        let report = buffers.sync_registry(&device, &queue, &registry, [low.index, high.index]);
        assert!(
            report.grew,
            "{label}: fixture must really reallocate storage"
        );
        if label == "header growth" {
            assert!(buffers.header_capacity() > old_header_capacity);
            assert_eq!(buffers.parameter_capacity_words(), old_parameter_capacity);
        } else {
            assert_eq!(buffers.header_capacity(), old_header_capacity);
            assert!(buffers.parameter_capacity_words() > old_parameter_capacity);
        }
        assert_ne!(buffers.headers(), Some(old_headers));
        assert_ne!(buffers.parameters(), Some(old_parameters));
        assert!(arena.prepare_capacity(&device, 8));
        assert!(
            arena
                .binding_for(&writes, low, &low_record, &buffers)
                .is_none(),
            "{label}: cached group still points at destroyed canonical buffer IDs"
        );
        assert_eq!(writes.0.borrow().len(), 2, "stale bindings must not upload");

        assert!(arena.prepare_material_buffers(&device, &buffers));
        let refreshed = arena
            .binding_for(&writes, low, &low_record, &buffers)
            .unwrap();
        assert_ne!(refreshed.bind_group, first.bind_group, "{label}");
        assert_eq!(refreshed.dynamic_offsets, first.dynamic_offsets);
        assert_eq!(refreshed.buffers[..2], first.buffers[..2]);
        assert_eq!(
            refreshed.buffers[2..],
            [
                RenderBindGroupBuffer {
                    buffer: buffers.headers().unwrap(),
                    access: RenderBindGroupBufferAccess::Storage,
                },
                RenderBindGroupBuffer {
                    buffer: buffers.parameters().unwrap(),
                    access: RenderBindGroupBufferAccess::Storage,
                },
                RenderBindGroupBuffer {
                    buffer: buffers.textures().unwrap(),
                    access: RenderBindGroupBufferAccess::Storage,
                },
            ]
        );
        assert_eq!(
            writes.0.borrow().len(),
            2,
            "group refresh needs no uniform upload"
        );
        let higher = arena
            .binding_for(&writes, high, &high_record, &buffers)
            .unwrap();
        assert_eq!(higher.bind_group, refreshed.bind_group);
        assert_eq!(writes.0.borrow().len(), 3);

        let quiet = buffers.sync_registry(&device, &queue, &registry, [low.index, high.index]);
        assert!(!quiet.grew);
        assert_eq!(quiet.headers_written, 0);
        assert_eq!(quiet.parameters_written, 0);
        assert_eq!(quiet.textures_written, 0);
        assert!(arena.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
        assert!(arena.prepare_capacity(&device, 8));
        assert!(arena.prepare_material_buffers(&device, &buffers));
        assert!(arena.prepare_frame(&writes, Some(&view())));
        assert_eq!(
            arena.binding_for(&writes, low, &low_record, &buffers),
            Some(refreshed)
        );
        assert_eq!(
            arena.binding_for(&writes, high, &high_record, &buffers),
            Some(higher.clone())
        );
        assert_eq!(
            writes.0.borrow().len(),
            3,
            "{label}: quiet frame stays quiet"
        );

        buffers.release(&device);
        assert!(arena
            .binding_for(&writes, low, &low_record, &buffers)
            .is_none());
        assert!(!arena.prepare_material_buffers(&device, &buffers));
        buffers.recover(&device, &queue);
        assert!(arena
            .binding_for(&writes, low, &low_record, &buffers)
            .is_none());
        assert!(arena.prepare_material_buffers(&device, &buffers));
        let recovered = arena
            .binding_for(&writes, low, &low_record, &buffers)
            .unwrap();
        assert_ne!(recovered.bind_group, higher.bind_group);
        assert_eq!(recovered.buffers[2].buffer, buffers.headers().unwrap());
        assert_eq!(recovered.buffers[3].buffer, buffers.parameters().unwrap());
        assert_eq!(
            writes.0.borrow().len(),
            3,
            "buffer recreation preserves identity uploads"
        );
        assert!(buffers.remove(&queue, low.index, low.generation));
        assert!(arena
            .binding_for(&writes, low, &low_record, &buffers)
            .is_none());
        assert_eq!(
            writes.0.borrow().len(),
            3,
            "inactive headers must not upload"
        );
        arena.destroy(&device);
        buffers.release(&device);
    }
}

struct FrameArenaFixture {
    device: prism_render_driver_null::NullDevice,
    arena: CanonicalMaterialBindings,
    buffers: crate::MaterialParameterBuffers,
    handle: SceneMaterialHandle,
    record: MaterialRecord,
    writes: Uploads,
}

impl FrameArenaFixture {
    fn new(slots: u32) -> Self {
        let instance = NullInstance::new();
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .unwrap();
        let pipelines = crate::mesh_pipelines::MeshPipelines::surface_encode(&device);
        let mut arena = CanonicalMaterialBindings::new(8);
        assert!(arena.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
        assert!(arena.prepare_capacities(&device, 8, slots));
        let mut buffers =
            crate::MaterialParameterBuffers::new(&device, 8, 256, 8, BufferUsages::NONE);
        let mut registry = prism_render_material::MaterialRegistry::new(8);
        let handle = registry.allocate().unwrap();
        let record = prism_render_material::fallback_material_record(handle, 7);
        registry.publish(record.clone()).unwrap();
        buffers.sync_registry(&device, &queue, &registry, [handle.index]);
        assert!(arena.prepare_material_buffers(&device, &buffers));
        Self {
            device,
            arena,
            buffers,
            handle,
            record,
            writes: Uploads::default(),
        }
    }
}

#[test]
fn canonical_frame_arena_checks_alignment_compact_tail_and_offset_limits() {
    // Two mat4 values (128B), two scalar controls (8B), and two reserved
    // f32 lanes (8B) make the current SurfaceFrame uniform ABI 144B.
    assert_eq!(SurfaceFrame::SIZE_BYTES, 144);
    let mut limits = Limits::baseline();
    assert_eq!(frame_allocation(&limits, 0), Some((256, 1)));
    assert_eq!(frame_allocation(&limits, 3), Some((256, 4)));
    limits.max_buffer_size = 2 * 256 + SurfaceFrame::SIZE_BYTES;
    assert_eq!(frame_allocation(&limits, 3), Some((256, 3)));
    assert_eq!(frame_allocation(&limits, 4), None);
    limits.max_buffer_size -= 1;
    assert_eq!(frame_allocation(&limits, 3), None);
    limits.max_buffer_size = SurfaceFrame::SIZE_BYTES;
    assert_eq!(frame_allocation(&limits, 1), Some((256, 1)));
    assert_eq!(frame_allocation(&limits, 2), None);
    limits.max_buffer_size = SurfaceFrame::SIZE_BYTES - 1;
    assert_eq!(frame_allocation(&limits, 1), None);

    limits = Limits::baseline();
    limits.max_uniform_buffer_binding_size = SurfaceFrame::SIZE_BYTES - 1;
    assert_eq!(frame_allocation(&limits, 1), None);
    limits.max_uniform_buffer_binding_size = SurfaceFrame::SIZE_BYTES;
    limits.max_buffer_size = u64::MAX;
    let max_slots = u32::MAX / 256 + 1;
    assert_eq!(frame_allocation(&limits, max_slots), Some((256, max_slots)));
    assert_eq!(frame_allocation(&limits, max_slots + 1), None);
    assert_eq!(frame_allocation(&limits, u32::MAX), None);
    limits.min_uniform_buffer_offset_alignment = u32::MAX;
    assert_eq!(frame_allocation(&limits, 2), Some((u32::MAX, 2)));
    assert_eq!(frame_allocation(&limits, 3), None);
    limits.min_uniform_buffer_offset_alignment = 0;
    assert_eq!(
        frame_allocation(&limits, 1),
        Some((SurfaceFrame::SIZE_BYTES as u32, 1))
    );
    limits.min_uniform_buffer_offset_alignment = 192;
    assert_eq!(frame_allocation(&limits, 3), Some((192, 4)));

    // Check offset arithmetic without attempting a huge physical allocation.
    let mut arena = CanonicalMaterialBindings::new(1);
    arena.frame_stride = 256;
    arena.frame_capacity = max_slots;
    arena.frame_slots = max_slots;
    assert_eq!(arena.frame_offset(max_slots - 1), Some(u32::MAX - 255));
    arena.frame_capacity = max_slots + 1;
    arena.frame_slots = max_slots + 1;
    assert_eq!(arena.frame_offset(max_slots), None);
}

#[test]
fn canonical_frame_arena_isolates_views_and_shares_material_bindings() {
    let FrameArenaFixture {
        device,
        mut arena,
        mut buffers,
        handle,
        record,
        writes,
    } = FrameArenaFixture::new(3);
    assert_eq!(arena.frame_capacity, 4);
    let mut views = [view(); 3];
    for (slot, view) in views.iter_mut().enumerate() {
        view.clip_from_world[3][0] = slot as f32 + 1.0;
        view.previous_clip_from_world[3][1] = -(slot as f32) - 2.0;
    }
    let resources = device.live_resource_count();
    for slot in [0, 1, 2, 3, u32::MAX] {
        assert!(arena
            .binding_for_frame_slot(&writes, slot, handle, &record, &buffers)
            .is_none());
    }
    assert!(!arena.prepare_frame_slot(&writes, 0, None));
    assert!(!arena.prepare_frame_slot(&writes, 3, Some(&views[0])));
    assert!(!arena.prepare_frame_slot(&writes, u32::MAX, Some(&views[0])));
    assert!(writes.0.borrow().is_empty());

    let mut bindings = Vec::new();
    for slot in [2, 0, 1] {
        assert!(arena.prepare_frame_slot(&writes, slot, Some(&views[slot as usize])));
        bindings.push(
            arena
                .binding_for_frame_slot(&writes, slot, handle, &record, &buffers)
                .unwrap(),
        );
    }
    for (binding, slot) in bindings.iter().zip([2, 0, 1]) {
        assert_eq!(binding.bind_group, bindings[0].bind_group);
        assert_eq!(binding.buffers, bindings[0].buffers);
        assert_eq!(
            binding.dynamic_offsets,
            vec![slot * 256, handle.index * 256]
        );
    }
    assert_eq!(
        arena.binding_for(&writes, handle, &record, &buffers),
        Some(bindings[1].clone())
    );
    assert!(arena.prepare_frame(&writes, Some(&views[0])));
    assert_eq!(
        device.live_resource_count(),
        resources,
        "upload/lookup must not allocate GPU resources"
    );
    let uploads = writes.0.borrow();
    assert_eq!(
        uploads.len(),
        4,
        "three frames and one shared material identity"
    );
    let frame_uploads: Vec<_> = uploads
        .iter()
        .filter(|upload| Some(upload.0) == arena.frame)
        .collect();
    assert_eq!(frame_uploads.len(), 3);
    for (upload, slot) in frame_uploads.into_iter().zip([2, 0, 1]) {
        assert_eq!(upload.1, slot as u64 * 256);
        assert_eq!(
            upload.2,
            bytemuck::bytes_of(&SurfaceFrame::from_view(&views[slot]))
        );
    }
    drop(uploads);

    let mut changed = views[0];
    changed.previous_clip_from_world[3][1] += 1.0;
    assert!(
        !arena.prepare_frame_slot(&writes, 0, Some(&changed)),
        "do not overwrite a queued view"
    );
    assert_eq!(writes.0.borrow().len(), 4);
    assert_eq!(
        arena.binding_for(&writes, handle, &record, &buffers),
        Some(bindings[1].clone())
    );

    // A failed material lookup must not freeze an otherwise editable slot.
    assert!(arena.prepare_capacities(&device, 8, 3));
    assert!(arena.prepare_frame_slot(&writes, 0, Some(&views[0])));
    let mut stale = record.clone();
    stale.revision += 1;
    assert!(arena
        .binding_for_frame_slot(&writes, 0, handle, &stale, &buffers)
        .is_none());
    assert!(arena.prepare_frame_slot(&writes, 0, Some(&changed)));
    assert!(arena
        .binding_for_frame_slot(&writes, 0, handle, &record, &buffers)
        .is_some());
    assert_eq!(writes.0.borrow().len(), 5);
    arena.destroy(&device);
    buffers.release(&device);
}

#[test]
fn canonical_frame_arena_batch_readiness_removal_retry_and_legacy_slot_zero() {
    let FrameArenaFixture {
        device,
        mut arena,
        mut buffers,
        handle,
        record,
        writes,
    } = FrameArenaFixture::new(2);
    let view = view();
    for slot in 0..2 {
        assert!(arena.prepare_frame_slot(&writes, slot, Some(&view)));
        assert!(arena
            .binding_for_frame_slot(&writes, slot, handle, &record, &buffers)
            .is_some());
    }
    assert_eq!(writes.0.borrow().len(), 3);
    let frame = arena.frame;
    let group = arena.bind_group;
    assert!(arena.prepare_capacities(&device, 8, 2));
    assert_eq!(arena.frame, frame);
    assert_eq!(arena.bind_group, group);
    for slot in 0..2 {
        assert!(arena
            .binding_for_frame_slot(&writes, slot, handle, &record, &buffers)
            .is_none());
    }
    assert!(!arena.prepare_frame_slot(&writes, 1, None));
    assert!(arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &buffers)
        .is_none());
    assert!(arena.prepare_frame_slot(&writes, 1, Some(&view)));
    assert!(arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &buffers)
        .is_some());
    assert_eq!(
        writes.0.borrow().len(),
        3,
        "unchanged resident bytes need no upload, but do need preparation"
    );

    assert!(arena.prepare_capacities(&device, 8, 1));
    assert!(!arena.frame_values.contains_key(&1));
    assert!(!arena.prepare_frame_slot(&writes, 1, Some(&view)));
    assert!(arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &buffers)
        .is_none());
    assert!(arena.prepare_capacities(&device, 8, 2));
    assert!(arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &buffers)
        .is_none());
    assert!(arena.prepare_frame_slot(&writes, 1, Some(&view)));
    assert_eq!(
        writes.0.borrow().len(),
        4,
        "re-added slot cannot inherit a removed view's mirror"
    );

    assert!(arena.prepare_capacities(&device, 0, 0));
    assert!(arena.frame_values.is_empty());
    assert!(arena.prepared_frame_slots.is_empty());
    assert!(!arena.prepare_frame(&writes, Some(&view)));
    assert!(arena
        .binding_for(&writes, handle, &record, &buffers)
        .is_none());
    assert_eq!(writes.0.borrow().len(), 4);
    assert!(arena.prepare_capacity(&device, 8));
    assert!(arena.prepare_frame(&writes, Some(&view)));
    assert!(arena
        .binding_for(&writes, handle, &record, &buffers)
        .is_some());
    assert_eq!(writes.0.borrow().len(), 5);

    // Retain legacy single-view writes and storage-refresh behavior, including
    // direct updates without an explicit multiview batch/preflight boundary.
    let mut changed = view;
    changed.clip_from_world[3][0] += 2.0;
    assert!(arena.prepare_frame(&writes, Some(&changed)));
    let binding = arena
        .binding_for(&writes, handle, &record, &buffers)
        .unwrap();
    assert!(arena.prepare_capacity(&device, 8));
    assert_eq!(
        arena.binding_for(&writes, handle, &record, &buffers),
        Some(binding)
    );
    assert_eq!(writes.0.borrow().len(), 6);
    assert_eq!(arena.frame, frame);
    assert_eq!(arena.bind_group, group);
    arena.destroy(&device);
    buffers.release(&device);
}

#[test]
fn canonical_frame_arena_combined_reserve_is_transactional_and_growth_invalidates_uploads() {
    let FrameArenaFixture {
        device,
        mut arena,
        mut buffers,
        handle,
        record,
        writes,
    } = FrameArenaFixture::new(2);
    let view = view();
    for slot in 0..2 {
        assert!(arena.prepare_frame_slot(&writes, slot, Some(&view)));
    }
    let original = arena
        .binding_for_frame_slot(&writes, 1, handle, &record, &buffers)
        .unwrap();
    let original_ids = (
        arena.frame,
        arena.materials,
        arena.bind_group,
        arena.canonical_buffers,
    );
    let original_values = arena.frame_values.clone();
    let original_material_values = arena.material_values.clone();
    let resources = device.live_resource_count();
    for (materials, slots) in [(32, u32::MAX), (u32::MAX, 65)] {
        assert!(!arena.prepare_capacities(&device, materials, slots));
        assert_eq!(
            (
                arena.frame,
                arena.materials,
                arena.bind_group,
                arena.canonical_buffers
            ),
            original_ids
        );
        assert_eq!(arena.frame_values, original_values);
        assert_eq!(arena.material_values, original_material_values);
        assert_eq!(arena.frame_slots, 2);
        assert_eq!(arena.frame_capacity, 2);
        assert_eq!(arena.material_capacity, 8);
        assert_eq!(arena.prepared_frame_slots.len(), 2);
        assert_eq!(arena.bound_frame_slots.len(), 1);
        assert_eq!(
            arena.binding_for_frame_slot(&writes, 1, handle, &record, &buffers),
            Some(original.clone())
        );
        assert_eq!(device.live_resource_count(), resources);
        assert_eq!(writes.0.borrow().len(), 3);
    }
    let mut changed = view;
    changed.clip_from_world[3][0] += 1.0;
    assert!(
        !arena.prepare_frame_slot(&writes, 1, Some(&changed)),
        "failed reserve must preserve the bound-slot guard"
    );

    // Either arena's growth invalidates the whole physical group and mirrors.
    for (materials, slots) in [(8, 65), (32, 65)] {
        let previous_frame = arena.frame;
        let previous_materials = arena.materials;
        let upload_start = writes.0.borrow().len();
        assert!(arena.prepare_capacities(&device, materials, slots));
        assert_ne!(arena.frame, previous_frame);
        assert_ne!(arena.materials, previous_materials);
        assert!(arena.bind_group.is_none());
        assert!(arena.canonical_buffers.is_none());
        assert!(arena.frame_values.is_empty());
        assert!(arena.material_values.is_empty());
        assert!(arena.prepared_frame_slots.is_empty());
        assert!(arena.bound_frame_slots.is_empty());
        assert_eq!(device.live_resource_count(), resources - 1);
        assert!(arena.prepare_material_buffers(&device, &buffers));
        assert_eq!(device.live_resource_count(), resources);
        assert!(arena
            .binding_for_frame_slot(&writes, 64, handle, &record, &buffers)
            .is_none());
        assert!(arena.prepare_frame_slot(&writes, 64, Some(&view)));
        let binding = arena
            .binding_for_frame_slot(&writes, 64, handle, &record, &buffers)
            .unwrap();
        assert_eq!(binding.dynamic_offsets, vec![64 * 256, handle.index * 256]);
        assert!(arena.prepare_frame(&writes, Some(&view)));
        assert!(arena
            .binding_for(&writes, handle, &record, &buffers)
            .is_some());
        assert_eq!(
            writes.0.borrow().len(),
            upload_start + 3,
            "reupload two live slots and one identity after growth"
        );
    }
    assert_eq!(arena.frame_capacity, 128);
    assert_eq!(arena.material_capacity, 32);
    assert!(arena.prepare_capacities(&device, 8, 1));
    assert_eq!(
        arena.frame_capacity, 128,
        "a quiet reserve keeps physical high-water capacity"
    );
    assert!(
        !arena.prepare_frame_slot(&writes, 64, Some(&view)),
        "physical capacity does not authorize inactive slots"
    );
    arena.destroy(&device);
    buffers.release(&device);
}

#[test]
fn canonical_frame_arena_layout_and_device_lifecycle_clear_every_slot() {
    let FrameArenaFixture {
        device,
        mut arena,
        mut buffers,
        handle,
        record,
        writes,
    } = FrameArenaFixture::new(3);
    let view = view();
    let layout = arena.layout;
    for slot in 0..3 {
        assert!(arena.prepare_frame_slot(&writes, slot, Some(&view)));
        assert!(arena
            .binding_for_frame_slot(&writes, slot, handle, &record, &buffers)
            .is_some());
    }
    assert_eq!(writes.0.borrow().len(), 4);
    let resources = device.live_resource_count();
    assert!(arena.ensure_layout(&device, 0, layout));
    assert_eq!(
        arena.frame_values.len(),
        3,
        "a no-op installation keeps mirrors and readiness"
    );
    assert_eq!(arena.prepared_frame_slots.len(), 3);
    assert_eq!(arena.bound_frame_slots.len(), 3);
    assert!(arena.ensure_layout(&device, 0, None));
    assert_eq!(device.live_resource_count(), resources - 3);
    assert!(arena.frame_values.is_empty());
    assert!(arena.prepared_frame_slots.is_empty());
    assert!(arena.bound_frame_slots.is_empty());
    assert!(!arena.prepare_capacities(&device, 8, 3));
    assert!(!arena.prepare_frame_slot(&writes, 2, Some(&view)));
    assert!(!arena.prepare_material_buffers(&device, &buffers));
    assert!(arena
        .binding_for_frame_slot(&writes, 2, handle, &record, &buffers)
        .is_none());
    assert_eq!(writes.0.borrow().len(), 4);

    assert!(arena.ensure_layout(&device, 0, layout));
    assert!(arena.prepare_capacities(&device, 8, 3));
    assert!(arena.prepare_material_buffers(&device, &buffers));
    for slot in 0..3 {
        assert!(arena
            .binding_for_frame_slot(&writes, slot, handle, &record, &buffers)
            .is_none());
        assert!(arena.prepare_frame_slot(&writes, slot, Some(&view)));
        assert!(arena
            .binding_for_frame_slot(&writes, slot, handle, &record, &buffers)
            .is_some());
    }
    assert_eq!(writes.0.borrow().len(), 8);
    assert_eq!(device.live_resource_count(), resources);

    // Device-local IDs may collide. Never destroy old-generation IDs through
    // the replacement device, or accidentally remove its unrelated buffers.
    let old_frame = arena.frame.unwrap();
    let old_materials = arena.materials.unwrap();
    let old_group = arena.bind_group.unwrap();
    let replacement = FrameArenaFixture::new(3);
    let replacement_resources = replacement.device.live_resource_count();
    let replacement_layout = replacement.arena.layout;
    assert!(arena.ensure_layout(&replacement.device, 1, replacement_layout));
    assert_eq!(
        device.live_resource_count(),
        resources,
        "old device owns its retired allocations"
    );
    assert_eq!(
        replacement.device.live_resource_count(),
        replacement_resources + 2
    );
    assert!(arena.frame_values.is_empty());
    assert!(arena.material_values.is_empty());
    assert!(arena.prepared_frame_slots.is_empty());
    assert!(arena.bound_frame_slots.is_empty());
    assert!(arena.prepare_capacities(&replacement.device, 8, 3));
    assert!(arena.prepare_material_buffers(&replacement.device, &replacement.buffers));
    for slot in 0..3 {
        assert!(arena
            .binding_for_frame_slot(
                &writes,
                slot,
                replacement.handle,
                &replacement.record,
                &replacement.buffers
            )
            .is_none());
        assert!(arena.prepare_frame_slot(&writes, slot, Some(&view)));
        assert!(arena
            .binding_for_frame_slot(
                &writes,
                slot,
                replacement.handle,
                &replacement.record,
                &replacement.buffers
            )
            .is_some());
    }
    assert_eq!(
        writes.0.borrow().len(),
        12,
        "unchanged bytes are not resident on a new device"
    );
    arena.destroy(&replacement.device);
    assert_eq!(
        replacement.device.live_resource_count(),
        replacement_resources
    );
    arena.destroy(&replacement.device);
    assert_eq!(
        replacement.device.live_resource_count(),
        replacement_resources,
        "destroy is idempotent"
    );
    assert!(arena.frame_values.is_empty());
    assert!(arena.prepared_frame_slots.is_empty());
    assert!(arena.bound_frame_slots.is_empty());
    assert!(arena.material_values.is_empty());
    assert!(!arena.prepare_frame_slot(&writes, 2, Some(&view)));
    assert!(!arena.prepare_capacities(&replacement.device, 8, 3));

    // Explicit cleanup uses each allocation's original device only.
    device.destroy_bind_group(old_group);
    device.destroy_buffer(old_frame);
    device.destroy_buffer(old_materials);
    buffers.release(&device);
    let FrameArenaFixture {
        device,
        mut arena,
        mut buffers,
        ..
    } = replacement;
    arena.destroy(&device);
    buffers.release(&device);
}
