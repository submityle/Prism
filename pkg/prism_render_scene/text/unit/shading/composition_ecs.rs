//! Runs the real prepare and resident systems against a real GPU render world.

use super::*;
use bevy_camera::{CameraOutputMode, ClearColorConfig, MsaaWriteback};
use bevy_ecs::{schedule::ScheduleLabel, system::RunSystemOnce};
use bevy_platform::future::block_on;
use bevy_render::{
    camera::ExtractedCamera,
    renderer::{CurrentView, PendingCommandBuffers, RenderAdapter, RenderQueue},
};
use core::ops::Deref;

fn device() -> Option<(
    wgpu::Device,
    wgpu::Queue,
    RenderDevice,
    crate::gpu::rhi::SceneRhi,
)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        flags: Default::default(),
        memory_budget_thresholds: Default::default(),
        display: None,
        backend_options: Default::default(),
    });
    let adapter = match block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) => adapter,
        Err(error) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "required GPU: {error}"
            );
            eprintln!("resident ECS GPU skipped: {error}");
            return None;
        }
    };
    eprintln!("resident ECS adapter: {:?}", adapter.get_info());
    let physical = matches!(
        adapter.get_info().device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
    );
    if !physical {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "required physical GPU, got {:?}",
            adapter.get_info()
        );
        eprintln!("resident ECS GPU skipped: not a physical adapter");
        return None;
    }
    let limits = adapter.limits();
    let hdr_usage = adapter
        .get_texture_format_features(SCENE_COLOR_FORMAT)
        .allowed_usages;
    let visibility_usage = adapter
        .get_texture_format_features(VISIBILITY_ID_FORMAT)
        .allowed_usages;
    let motion_usage = adapter
        .get_texture_format_features(super::super::resources::MOTION_VECTOR_FORMAT)
        .allowed_usages;
    if let Some(error) = capability_error(
        adapter.features(),
        limits,
        hdr_usage,
        visibility_usage,
        motion_usage,
    ) {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "PRISM_REQUIRE_GPU set: resident ECS capability gate failed: {error}"
        );
        eprintln!("resident ECS GPU skipped: {error}");
        return None;
    }
    // prepare_visibility_buffers allocates the production Rg16Float storage
    // texture as well as the composition targets. Match Bevy's format feature
    // request; default WebGPU features alone do not admit that storage format.
    let descriptor = wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
        ..Default::default()
    };
    let (device, queue) = match block_on(adapter.request_device(&descriptor)) {
        Ok(device_queue) => device_queue,
        Err(error) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU set: resident ECS device request failed: {error}"
            );
            eprintln!("resident ECS GPU skipped: device request failed: {error}");
            return None;
        }
    };
    let render_device = RenderDevice::from(device.clone());
    let bridge = crate::gpu::rhi::SceneRhi::from_bevy(
        &RenderAdapter::new(adapter),
        &render_device,
        &RenderQueue::new(queue.clone()),
    );
    Some((device, queue, render_device, bridge))
}

fn capability_error(
    features: wgpu::Features,
    limits: Limits,
    hdr_usage: TextureUsages,
    visibility_usage: TextureUsages,
    motion_usage: TextureUsages,
) -> Option<String> {
    let required_visibility = TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT;
    let required_storage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
    if !features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
        return Some("Rg16Float storage needs TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES".into());
    }
    if limits.max_compute_invocations_per_workgroup < 64
        || limits.max_compute_workgroup_size_x < 64
        || limits.max_compute_workgroup_size_y < 8
    {
        return Some(format!(
            "resident ECS composition needs compute workgroup 64x1 and HDR bridge 8x8; adapter limits are {limits:?}"
        ));
    }
    if !hdr_usage.contains(required_storage) {
        return Some(format!(
            "Rgba16Float lacks TEXTURE_BINDING|STORAGE_BINDING; allowed usages are {hdr_usage:?}"
        ));
    }
    if !visibility_usage.contains(required_visibility) {
        return Some(format!(
            "Rgba32Uint lacks TEXTURE_BINDING|RENDER_ATTACHMENT; allowed usages are {visibility_usage:?}"
        ));
    }
    if !motion_usage.contains(required_storage | TextureUsages::RENDER_ATTACHMENT) {
        return Some(format!(
            "Rg16Float lacks TEXTURE_BINDING|STORAGE_BINDING|RENDER_ATTACHMENT; allowed usages are {motion_usage:?}"
        ));
    }
    None
}

#[test]
fn resident_ecs_capability_gate_rejects_undersized_workgroups() {
    let mut limits = Limits::default();
    limits.max_compute_workgroup_size_x = 63;
    let error = capability_error(
        wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
        limits,
        TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
        TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
        TextureUsages::TEXTURE_BINDING
            | TextureUsages::STORAGE_BINDING
            | TextureUsages::RENDER_ATTACHMENT,
    )
    .expect("workgroup x=63 must be rejected before device use");
    assert!(error.contains("workgroup"));
}

#[test]
fn resident_ecs_capability_gate_requires_motion_storage_feature_and_usage() {
    let storage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
    let visibility = TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT;
    let feature = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    let missing_feature = capability_error(
        wgpu::Features::empty(),
        Limits::default(),
        storage,
        visibility,
        storage | TextureUsages::RENDER_ATTACHMENT,
    )
    .unwrap();
    assert!(missing_feature.contains("TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES"));
    let missing_usage = capability_error(
        feature,
        Limits::default(),
        storage,
        visibility,
        TextureUsages::TEXTURE_BINDING,
    )
    .unwrap();
    assert!(missing_usage.contains("Rg16Float lacks"));
    assert!(capability_error(feature, Limits::default(), storage, visibility, storage).is_some());
    assert!(capability_error(
        feature,
        Limits::default(),
        storage,
        visibility,
        storage | TextureUsages::RENDER_ATTACHMENT,
    )
    .is_none());
}

fn camera(size: UVec2) -> ExtractedCamera {
    ExtractedCamera {
        target: None,
        physical_viewport_size: Some(size),
        physical_target_size: Some(size),
        viewport: None,
        schedule: bevy_core_pipeline::Core3d.intern(),
        order: 0,
        output_mode: CameraOutputMode::default(),
        msaa_writeback: MsaaWriteback::default(),
        clear_color: ClearColorConfig::default(),
        sorted_camera_index_for_target: 0,
        exposure: 1.0,
        hdr: true,
    }
}

fn committed_surface_frame(frame: u64) -> RenderFabricFrame {
    use crate::{
        buffers::GpuSceneBuffers, extract::ExtractedSceneInstance,
        geometry::RenderGeometryRegistry, scene::RenderGpuScene,
    };
    use bevy_asset::{Assets, RenderAssetUsages};
    use bevy_ecs::world::FromWorld;
    use bevy_mesh::{Mesh, Mesh3d, PrimitiveTopology};
    use bevy_render::sync_world::MainEntity;
    use bevy_transform::components::GlobalTransform;
    use prism_render_architecture::{
        geometry::{GeometryLodRecord, GeometryRecord},
        gpu_scene::{
            GeometryHandle, InstanceRecord, SceneMaterialHandle, SceneOperation,
            SceneTransactionBuilder, SceneTransform,
        },
    };

    let mut assets = Assets::<Mesh>::default();
    let mesh = assets.add(Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    ));
    let geometry_handle = GeometryHandle::new(7, 1);
    let material = SceneMaterialHandle::new(11, 3);
    let mut geometry = RenderGeometryRegistry::default();
    assert!(geometry.upsert(
        mesh.id(),
        GeometryRecord {
            handle: geometry_handle,
            lods: vec![GeometryLodRecord {
                level: 0,
                resident: true,
                fallback: true,
                ..Default::default()
            }],
            ..Default::default()
        }
    ));
    let mut scene = RenderGpuScene::new(16);
    let handle = scene.allocate().unwrap();
    assert!(scene.bind_geometry_mesh(geometry_handle, mesh.id()));
    let mut transaction = SceneTransactionBuilder::for_producer(1, 1, 1);
    transaction.push(SceneOperation::Create {
        handle,
        record: InstanceRecord {
            current_transform: SceneTransform::IDENTITY,
            previous_transform: SceneTransform::IDENTITY,
            bounds: prism_render_architecture::gpu_scene::SceneBounds {
                center: [2.0, 3.0, 4.0],
                radius: 5.0,
                half_extents: [1.0, 2.0, 3.0],
                _padding: 0.0,
            },
            geometry: geometry_handle,
            material,
            render_layers: 1,
            flags: 0,
        },
    });
    let mut world = World::new();
    let mut buffers = GpuSceneBuffers::from_world(&mut world);
    assert!(scene
        .apply_transaction(&mut buffers, &transaction.finish())
        .errors
        .is_empty());
    let instance = ExtractedSceneInstance {
        main_entity: MainEntity::from(Entity::from_raw_u32(42).unwrap()),
        handle: Some(handle),
        transform: GlobalTransform::IDENTITY,
        bounds: None,
        mesh: Mesh3d(mesh),
        lod_meshes: Vec::new(),
        geometry: Some(geometry_handle),
        material,
        material_asset: None,
        flags: 0,
        render_layers: 1,
    };
    RenderFabricFrame::from_instances(frame, [&instance], &scene, &geometry).unwrap()
}

#[test]
fn composition_shared_selection_preserves_nonempty_surface_frame() {
    let frame = committed_surface_frame(41);
    assert_eq!(frame.frame(), 41);
    assert_eq!(frame.len(), 1);
    let fabric = scene_fabric(CapabilitySet::WEBGPU_BASELINE);
    let catalog = prism_render_architecture::render_fabric::builtin_catalog().unwrap();
    let roots = prism_render_architecture::render_fabric::builtin_roots(&catalog).unwrap();
    assert_eq!(fabric.0.selection().roots().responses(), roots.responses());
    assert!(fabric
        .0
        .selection()
        .roots()
        .subsystems()
        .contains(&COMPOSITION_FEATURE_ID));
}

/// Real view preparation must cache targets, render HDR once, reject stale
/// frames, and invalidate the old bind group when a view/response is resized.
#[test]
fn resident_composition_ecs_prepares_executes_and_invalidates_targets() {
    let Some((device, queue, render_device, bridge)) = device() else {
        return;
    };
    let size = UVec2::new(3, 2);
    let pipelines = ResidentCompositionPipelines::new(&render_device);
    let responses = ViewResponseComposition::new(&render_device, &pipelines, size, 0).unwrap();
    let mut world = World::new();
    world.insert_resource(render_device.clone());
    crate::gpu::fabric::init_scene_fabric(&mut world);
    let frame = committed_surface_frame(41);
    world.insert_resource(frame.clone());
    world.insert_resource(pipelines);
    world.insert_resource(PrismShadingSettings {
        enable_visibility_buffer: true,
        frame_index: 9,
        ..Default::default()
    });
    world.insert_resource(bridge);
    world.init_resource::<PendingCommandBuffers>();
    let view = world.spawn((camera(size), responses)).id();
    world.insert_resource(CurrentView(view));
    world
        .run_system_once(super::super::resources::prepare_visibility_buffers)
        .unwrap();
    let visibility = world.get::<ViewVisibilityBuffer>(view).unwrap();
    assert_eq!(
        world
            .resource::<crate::gpu::rhi::SceneRhi>()
            .device()
            .wgpu_texture(visibility.scene_color_rhi().id()),
        *visibility.scene_color_texture().deref(),
        "composition must consume the RHI allocation, not a mirror"
    );
    world
        .run_system_once(prepare_response_composition_targets)
        .unwrap();
    let target_id = world
        .get::<ResponseCompositionTarget>(view)
        .unwrap()
        .group
        .id();
    world
        .run_system_once(prepare_response_composition_targets)
        .unwrap();
    assert_eq!(
        world
            .get::<ResponseCompositionTarget>(view)
            .unwrap()
            .group
            .id(),
        target_id
    );

    let responses = world.get::<ViewResponseComposition>(view).unwrap();
    let count = responses.layout.pixel_count() as usize;
    queue.write_buffer(
        &responses.left,
        0,
        bytemuck::cast_slice(&vec![GpuResponseOutput { words: [1.0; 16] }; count]),
    );
    queue.write_buffer(
        &responses.right,
        0,
        bytemuck::cast_slice(&vec![GpuResponseOutput { words: [5.0; 16] }; count]),
    );
    queue.write_buffer(
        &responses.controls,
        0,
        bytemuck::cast_slice(&vec![
            GpuCompositionControl {
                mask: 0.25,
                channels: 31,
                shared_alpha: 0.75,
                alpha_rule: 0,
            };
            count
        ]),
    );
    // Production visibility textures are render attachments, not COPY_DST.
    // Clear them through that actual usage to mark every fixture pixel covered.
    let visibility = world.get::<ViewVisibilityBuffer>(view).unwrap();
    let (ids, metadata, _) = visibility.feedback_sources();
    let mut clear = device.create_command_encoder(&Default::default());
    for texture in [ids, metadata] {
        let texture_view = texture.create_view(&Default::default());
        let attachment = wgpu::RenderPassColorAttachment {
            view: &texture_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        };
        let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(attachment)],
            ..Default::default()
        });
    }
    queue.submit([clear.finish()]);
    world
        .get_mut::<ViewResponseComposition>(view)
        .unwrap()
        .publish(9);
    // A builtin-only frozen selection must fail, never secretly create a
    // second composition authority or consume the producer's publication.
    let shared = world.remove_resource::<SceneFabric>().unwrap();
    let roots = shared.0.selection().roots().clone();
    let catalog = prism_render_architecture::render_fabric::builtin_catalog().unwrap();
    let builtin_roots = prism_render_architecture::render_fabric::builtin_roots(&catalog).unwrap();
    world.insert_resource(SceneFabric(
        DeviceFabric::new(
            catalog,
            builtin_roots,
            CapabilitySet::WEBGPU_BASELINE,
            RenderQualityTier::High,
        )
        .unwrap(),
    ));
    world.run_system_once(response_composition_pass).unwrap();
    assert!(world.resource::<PendingCommandBuffers>().is_empty());
    assert_eq!(
        world
            .get::<ViewResponseComposition>(view)
            .unwrap()
            .publication
            .0,
        Some(9)
    );
    assert_eq!(world.resource::<RenderFabricFrame>(), &frame);
    world.insert_resource(shared);
    world.run_system_once(response_composition_pass).unwrap();
    assert_eq!(world.resource::<PendingCommandBuffers>().len(), 1);
    assert_eq!(
        world
            .get::<ViewResponseComposition>(view)
            .unwrap()
            .publication
            .0,
        None
    );
    assert_eq!(world.resource::<RenderFabricFrame>(), &frame);
    assert_eq!(
        world.resource::<SceneFabric>().0.selection().roots(),
        &roots
    );
    queue.submit(world.resource_mut::<PendingCommandBuffers>().finish());
    world.run_system_once(response_composition_pass).unwrap();
    assert!(world.resource::<PendingCommandBuffers>().is_empty());
    assert!(world
        .get::<ViewResponseComposition>(view)
        .unwrap()
        .last_error()
        .is_none());

    // Read through TEXTURE_BINDING, the same consumer usage as the production
    // composite; scene_color deliberately does not have COPY_SRC usage.
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("resident ECS HDR readback"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<vec4<f32>>;
@compute @workgroup_size(1)
fn read_hdr(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(hdr);
    if id.x < size.x && id.y < size.y {
        pixels[id.y * size.x + id.x] = textureLoad(hdr, vec2<i32>(id.xy), 0);
    }
}
"#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("resident ECS HDR readback"),
        layout: None,
        module: &shader,
        entry_point: Some("read_hdr"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = count as u64 * 16;
    let storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let hdr_view = world
        .get::<ViewVisibilityBuffer>(view)
        .unwrap()
        .scene_color_texture()
        .create_view(&Default::default());
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: storage.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size.x, size.y, 1);
    }
    encoder.copy_buffer_to_buffer(&storage, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.expect("map HDR"));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    assert_eq!(
        bytemuck::cast_slice::<u8, [f32; 4]>(&mapped),
        vec![[10.0, 10.0, 10.0, 0.75]; count]
    );
    drop(mapped);
    readback.unmap();

    let resized = UVec2::new(4, 2);
    world.entity_mut(view).insert(camera(resized));
    world
        .run_system_once(super::super::resources::prepare_visibility_buffers)
        .unwrap();
    world
        .run_system_once(prepare_response_composition_targets)
        .unwrap();
    assert!(world.get::<ResponseCompositionTarget>(view).is_none());
    assert!(matches!(
        world
            .get::<ViewResponseComposition>(view)
            .unwrap()
            .last_error(),
        Some(CompositionResourceError::InvalidTarget { .. })
    ));
    let replacement = ViewResponseComposition::new(
        &render_device,
        world.resource::<ResidentCompositionPipelines>(),
        resized,
        0,
    )
    .unwrap();
    world.entity_mut(view).insert(replacement);
    world
        .run_system_once(prepare_response_composition_targets)
        .unwrap();
    assert_ne!(
        world
            .get::<ResponseCompositionTarget>(view)
            .unwrap()
            .group
            .id(),
        target_id
    );
    assert!(world
        .get::<ViewResponseComposition>(view)
        .unwrap()
        .last_error()
        .is_none());
    world
        .get_mut::<ViewResponseComposition>(view)
        .unwrap()
        .publish(8);
    world.run_system_once(response_composition_pass).unwrap();
    assert!(world.resource::<PendingCommandBuffers>().is_empty());
    assert_eq!(world.resource::<RenderFabricFrame>(), &frame);
    assert_eq!(
        world.resource::<SceneFabric>().0.selection().roots(),
        &roots
    );
}

/// Exercises the production allocator, without TextureCache, across all view
/// admission transitions. Native IDs alone must never hide a different table.
/// All nine attachments, including the two Rgba32Uint integer targets, retain
/// leases in the same host-device RHI table.
#[test]
fn visibility_rhi_owners_reuse_isolate_resize_and_retire() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Arc;

    let Some((_device, _queue, render_device, bridge)) = device() else {
        return;
    };
    let table = Arc::clone(bridge.device());
    let size = UVec2::new(3, 2);
    let mut world = World::new();
    world.insert_resource(render_device);
    world.insert_resource(bridge);
    world.insert_resource(PrismShadingSettings {
        enable_visibility_buffer: true,
        ..Default::default()
    });
    let first = world.spawn(camera(size)).id();
    let second = world.spawn(camera(size)).id();
    let prepare = |world: &mut World| {
        world
            .run_system_once(super::super::resources::prepare_visibility_buffers)
            .unwrap();
    };
    prepare(&mut world);
    let first_owner = world.get::<ViewVisibilityBuffer>(first).unwrap();
    let original = first_owner.scene_color_rhi().id();
    let native = first_owner.scene_color_texture().clone();
    let original_ids = first_owner.feedback_sources().0.id();
    assert_eq!(
        first_owner.feedback_sources().0.format(),
        VISIBILITY_ID_FORMAT
    );
    assert_ne!(
        original_ids,
        world
            .get::<ViewVisibilityBuffer>(second)
            .unwrap()
            .feedback_sources()
            .0
            .id()
    );
    let other = world
        .get::<ViewVisibilityBuffer>(second)
        .unwrap()
        .scene_color_rhi()
        .id();
    assert_ne!(
        original, other,
        "equal view extents must not alias live owners"
    );
    assert_eq!(table.wgpu_texture(original), *native.deref());
    prepare(&mut world);
    assert_eq!(
        world
            .get::<ViewVisibilityBuffer>(first)
            .unwrap()
            .feedback_sources()
            .0
            .id(),
        original_ids
    );
    assert_eq!(
        world
            .get::<ViewVisibilityBuffer>(first)
            .unwrap()
            .scene_color_rhi()
            .id(),
        original
    );

    world.entity_mut(first).insert(camera(UVec2::new(5, 3)));
    prepare(&mut world);
    let resized = world.get::<ViewVisibilityBuffer>(first).unwrap();
    assert_ne!(resized.scene_color_rhi().id(), original);
    assert_ne!(resized.feedback_sources().0.id(), original_ids);
    assert_eq!(
        resized.feedback_sources().0.size(),
        resized.scene_color_texture().size()
    );
    assert_eq!(
        resized.scene_color_texture().size(),
        wgpu::Extent3d {
            width: 5,
            height: 3,
            depth_or_array_layers: 1
        }
    );
    assert_eq!(
        world
            .get::<ViewVisibilityBuffer>(second)
            .unwrap()
            .scene_color_rhi()
            .id(),
        other
    );
    assert!(catch_unwind(AssertUnwindSafe(|| table.wgpu_texture(original))).is_err());
    // Table retirement does not explicitly destroy host-native clones.
    let _old_view = native.create_view(&Default::default());

    for invalid_size in [None, Some(UVec2::new(0, 3)), Some(UVec2::new(3, 0))] {
        let mut invalid_camera = camera(size);
        invalid_camera.physical_viewport_size = invalid_size;
        world.entity_mut(first).insert(invalid_camera);
        prepare(&mut world);
        assert!(world.get::<ViewVisibilityBuffer>(first).is_none());
        world.entity_mut(first).insert(camera(size));
        prepare(&mut world);
        assert!(world.get::<ViewVisibilityBuffer>(first).is_some());
    }

    world
        .entity_mut(first)
        .insert(bevy_render::view::Msaa::Sample4);
    prepare(&mut world);
    assert!(world.get::<ViewVisibilityBuffer>(first).is_none());
    world.entity_mut(first).insert(bevy_render::view::Msaa::Off);
    prepare(&mut world);
    assert!(world.get::<ViewVisibilityBuffer>(first).is_some());
    world
        .resource_mut::<PrismShadingSettings>()
        .enable_visibility_buffer = false;
    prepare(&mut world);
    assert!(world.get::<ViewVisibilityBuffer>(first).is_none());
    assert!(world.get::<ViewVisibilityBuffer>(second).is_none());
    world
        .resource_mut::<PrismShadingSettings>()
        .enable_visibility_buffer = true;
    prepare(&mut world);

    // A replacement host/table invalidates resources even at the same extent.
    let old_native = world
        .get::<ViewVisibilityBuffer>(first)
        .unwrap()
        .scene_color_texture()
        .id();
    let Some((_new_device, _new_queue, replacement_device, replacement)) = device() else {
        panic!("physical adapter disappeared during host replacement test");
    };
    world.insert_resource(replacement_device);
    world.insert_resource(replacement);
    prepare(&mut world);
    let replaced = world.get::<ViewVisibilityBuffer>(first).unwrap();
    assert_ne!(replaced.scene_color_texture().id(), old_native);
    assert!(Arc::ptr_eq(
        replaced.scene_color_rhi().device(),
        world.resource::<crate::gpu::rhi::SceneRhi>().device()
    ));
    assert!(!Arc::ptr_eq(replaced.scene_color_rhi().device(), &table));
    let retired = replaced.scene_color_rhi().id();
    let new_table = Arc::clone(replaced.scene_color_rhi().device());
    world.despawn(first);
    assert!(catch_unwind(AssertUnwindSafe(|| new_table.wgpu_texture(retired))).is_err());
}
