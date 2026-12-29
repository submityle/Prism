use crate::{
    DeviceRecoveryStatus, LightingLightScene, LightingSceneInputs, LightingSurfaceInput,
    PrismRenderPlugin, RenderApp, RenderAppConfig, RenderAssets, RenderFrameStats, RenderMesh,
    RenderRuntimeResource, RenderSystems, RenderTarget, RenderTransformBinding, RenderTransforms,
    VisibilityWorkList,
};
use prism_app::lifecycle::{AppLifecycle, DeviceLost, DeviceRestored};
use prism_app::App;
use prism_ecs::event::{EventCursor, Events};
use prism_ecs::schedule::{IntoSystemConfigs, Schedules};
use prism_ecs::system::ResMut;
use prism_ecs::world::World;
use prism_render_driver::{BufferUsages, RenderDevice, RenderQueue};
use prism_render_driver_wgpu::{
    require_hardware_gpu, HardwareDeviceError, WgpuDevice, WgpuInstance,
};
use prism_render_material::{GpuMaterialHeader, GpuMaterialTexture};
use prism_render_runtime::RenderRuntime;
use prism_render_visibility::GpuRenderWorkItem;
use prism_transform::Transform;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const SIZE: u32 = 16;

fn pixel(pixels: &[[f32; 4]], x: u32, y: u32) -> &[f32; 4] {
    &pixels[(y * SIZE + x) as usize]
}

fn read_target(world: &World) -> Vec<[f32; 4]> {
    let runtime = world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    let target = world.resource::<RenderTarget>();
    let extent = target.viewport().extent();
    let pixels = runtime
        .queue()
        .read_texture_rgba16f(target.texture(), extent.width, extent.height)
        .expect("recovery target readback must complete");
    assert_eq!(pixels.len(), (extent.width * extent.height) as usize);
    pixels
}

fn read_composited_native_lighting(world: &World) -> Vec<[f32; 4]> {
    // Read the artifact the production frame composited from the recovered
    // native lighting bundle. Re-dispatching the prepared lighting pass here
    // would exercise a one-shot bundle the frame consumed before this helper
    // ran, so the only truthful assertion is the composited HDR target itself.
    let hdr = read_target(world);
    let lit = hdr
        .iter()
        .any(|pixel| pixel[3] == 1.0 && pixel[..3].iter().any(|channel| *channel > 0.0));
    assert!(
        lit,
        "the recovered native light reaches a covered texel of the composited HDR target"
    );
    hdr
}

fn read_material_buffers(world: &World) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let runtime = world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    let buffers = world.resource::<crate::MaterialParameterBuffers>();
    let queue = runtime.queue();
    let headers = queue
        .read_buffer(
            buffers.headers().expect("header buffer"),
            u64::from(buffers.header_capacity()) * core::mem::size_of::<GpuMaterialHeader>() as u64,
        )
        .expect("recovery material headers readback must complete");
    let parameters = queue
        .read_buffer(
            buffers.parameters().expect("parameter buffer"),
            u64::from(buffers.parameter_capacity_words()) * 4,
        )
        .expect("recovery material parameters readback must complete");
    let textures = queue
        .read_buffer(
            buffers.textures().expect("texture buffer"),
            u64::from(buffers.texture_capacity_rows())
                * core::mem::size_of::<GpuMaterialTexture>() as u64,
        )
        .expect("recovery material textures readback must complete");
    (headers, parameters, textures)
}

fn wait_for_callback(world: &World) {
    for _ in 0..200 {
        let runtime = world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        if runtime.device_lost().is_some() {
            return;
        }
        let _ = runtime.wait_idle();
        thread::sleep(Duration::from_millis(5));
    }
}

fn gpu_available() -> bool {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok((device, _queue)) => {
            eprintln!(
                "GPU recovery REAL HARDWARE GPU: {:?}",
                device.wgpu_adapter().get_info()
            );
            true
        }
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no wgpu adapter was found"
            );
            false
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 requires a physical GPU; observed {evidence}"
            );
            eprintln!(
                "SOFTWARE/VIRTUAL adapter; skipped physical-GPU recovery evidence: {evidence}"
            );
            false
        }
        Err(HardwareDeviceError::Device(error)) => {
            panic!("physical GPU adapter was found but device creation failed: {error}");
        }
    }
}

#[test]
fn gpu_recovery_rebuilds_resources_and_restores_pixels() {
    if !gpu_available() {
        eprintln!("SKIPPED GPU recovery: no adapter");
        return;
    }

    let extent = prism_render_driver::Extent3d::new_2d(SIZE, SIZE);
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    // The pixel assertions below read the whole 16x16 target, so the fixture
    // camera must cover it: the legacy `[0, 0, 8, 8]` viewport would map the
    // quad into the top-left quarter at half scale.
    let geometry = crate::tests::queue_scene_fixture_with_viewport(&mut app, [0, 0, SIZE, SIZE]);
    let fixture_scene = crate::tests::queue_scene_handle(&app);
    let transform_entity = app.world_mut().spawn((
        Transform::from_xyz(0.75, 0.0, 0.0),
        RenderTransformBinding(fixture_scene),
    ));

    let work_item: GpuRenderWorkItem = {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        render.world.resource::<VisibilityWorkList>().items()[0]
    };
    {
        let render = app.sub_app_mut(RenderApp).expect("render sub-app");
        let schedule = render
            .world
            .resource_mut::<Schedules>()
            .get_mut(crate::Render)
            .expect("render schedule");
        schedule.add_systems(
            (move |mut work: ResMut<VisibilityWorkList>| {
                work.set(vec![work_item]);
            })
            .in_set(RenderSystems::PrepareViews),
        );
    }

    // Make the material ABI buffers readable so recovery can be checked by
    // bytes, while keeping the production prepare path unchanged.
    {
        let render = app.sub_app_mut(RenderApp).expect("render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        let device = runtime.runtime().device_handle();
        let old = render
            .world
            .remove_resource::<crate::MaterialParameterBuffers>()
            .expect("material buffers");
        let header_capacity = old.header_capacity();
        let parameter_words = old.parameter_capacity_words();
        let texture_rows = old.texture_capacity_rows();
        let mut old = old;
        old.release(device.as_ref());
        // `new_owned` is the production constructor: it retains the creating
        // device so the allocation generation can be retired only after the
        // graph releases it. `MaterialParameterBuffers::new` leaves
        // `allocation_owner` unset, and `snapshot()` then reports no publishable
        // material generation at all, which the admission gate correctly
        // refuses for every frame.
        render
            .world
            .insert_resource(crate::MaterialParameterBuffers::new_owned(
                device.clone(),
                header_capacity,
                parameter_words,
                texture_rows,
                BufferUsages::COPY_SRC,
            ));
        render
            .world
            .resource_mut::<crate::RenderMaterials>()
            .registry_mut()
            .mark_all_dirty();
    }

    let replay = {
        let render = app.sub_app_mut(RenderApp).expect("render sub-app");
        render
            .world
            .resource_mut::<RenderRuntimeResource<WgpuInstance>>()
            .runtime_mut()
            .register_replay("recovery readback", |device, queue| {
                let buffer = device.create_buffer(&prism_render_driver::BufferDescriptor {
                    label: Some("recovery readback".into()),
                    size: 16,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                queue.write_buffer(buffer, 0, &[9, 8, 7, 6]);
                Ok(buffer)
            })
            .expect("replay registration")
    };

    // The native execution tables are published by a real queue upload, so the
    // first frame after plugin setup fails closed before any pass. Warm that
    // cold publication once and reset the counters so the frames under test
    // still assert the production contract.
    crate::tests::warm_native_execution_tables(&mut app);
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        assert!(runtime.runtime().wait_idle());
    }
    let (right_pixels, right_materials, right_replay) = {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        let replay_id = *replay.current();
        let replay_bytes = runtime
            .runtime()
            .queue()
            .read_buffer(replay_id, 16)
            .expect("recovery replay readback must complete");
        (
            read_target(&render.world),
            read_material_buffers(&render.world),
            replay_bytes,
        )
    };
    assert_eq!(pixel(&right_pixels, 13, 8), &[1.0; 4]);
    // Clearing the frame color target is transparent, not opaque black.
    assert_eq!(pixel(&right_pixels, 8, 8), &[0.0, 0.0, 0.0, 0.0]);

    // Record the expected post-recovery image before destroying the device.
    app.world_mut().increment_change_tick();
    *app.world_mut()
        .get_mut::<Transform>(transform_entity)
        .expect("transform") = Transform::from_xyz(-0.75, 0.0, 0.0);
    app.update();
    let left_pixels = {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        assert!(runtime.runtime().wait_idle());
        read_target(&render.world)
    };
    assert_eq!(pixel(&left_pixels, 2, 8), &[1.0; 4]);
    assert_eq!(pixel(&left_pixels, 8, 8), &[0.0, 0.0, 0.0, 0.0]);

    // Restore the right-hand baseline, then destroy the actual wgpu device.
    app.world_mut().increment_change_tick();
    *app.world_mut()
        .get_mut::<Transform>(transform_entity)
        .expect("transform") = Transform::from_xyz(0.75, 0.0, 0.0);
    app.update();
    let frames_before = app
        .get_sub_app(RenderApp)
        .expect("render sub-app")
        .world
        .resource::<RenderFrameStats>()
        .frames_submitted;
    let old_device: Arc<WgpuDevice> = app
        .get_sub_app(RenderApp)
        .expect("render sub-app")
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime()
        .device_handle();
    let old_replay = replay.current();
    old_device.wgpu_device().destroy();
    wait_for_callback(&app.get_sub_app(RenderApp).expect("render sub-app").world);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .expect("render sub-app")
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime()
            .device_lost(),
        Some(prism_render_driver::DeviceLostReason::Destroyed)
    );

    let mut lost = EventCursor::<DeviceLost>::new();
    let mut restored = EventCursor::<DeviceRestored>::new();
    app.update();
    assert_eq!(
        app.get_sub_app(RenderApp)
            .expect("render sub-app")
            .world
            .resource::<RenderFrameStats>()
            .frames_submitted,
        frames_before,
        "the loss frame does not submit against the destroyed device"
    );

    // The latest main-world publication must win even though it was changed
    // after the callback and before recovery's resource rebuild.
    app.world_mut().increment_change_tick();
    *app.world_mut()
        .get_mut::<Transform>(transform_entity)
        .expect("transform") = Transform::from_xyz(-0.75, 0.0, 0.0);

    let mut saw_recovering = false;
    let mut replayed_transform = false;
    let mut rebuilt = false;
    let mut lost_events = 0;
    let mut restored_events = 0;
    for _ in 0..24 {
        app.update();
        // Lifecycle events live in a two-frame double buffer and the main world
        // forwards the render-side outcome one frame after it happens, so they
        // are latched per frame instead of read once after the loop.
        lost_events += lost
            .read(app.world().resource::<Events<DeviceLost>>())
            .count();
        restored_events += restored
            .read(app.world().resource::<Events<DeviceRestored>>())
            .count();
        if app.world().resource::<DeviceRecoveryStatus>().recovering {
            saw_recovering = true;
            assert_eq!(
                *app.world().resource::<AppLifecycle>(),
                AppLifecycle::Recovering
            );
        }
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let ready = render
            .world
            .resource::<RenderAssets<RenderMesh>>()
            .iter()
            .next()
            .is_some();
        let transforms = render.world.resource::<RenderTransforms>();
        // `TransformUploadStats` describes one preparation, so the replay
        // upload is only observable on the recovery frame itself, one frame
        // before the main-world status publishes `!recovering`.
        replayed_transform |= transforms.stats().uploaded_bytes == crate::transforms::STRIDE as u64;
        // Recovery frames intentionally skip the whole Render schedule
        // (`systems.rs` `drive_render_schedule` returns before
        // `run_schedule(Render)` while `recover_before_render` reports work),
        // so the mesh preparation this assertion inspects can only become
        // observable once the replacement generation has finished recovering.
        if render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime()
            .device_generation()
            == 1
            && ready
            && !app.world().resource::<DeviceRecoveryStatus>().recovering
            && *app.world().resource::<AppLifecycle>() == AppLifecycle::Running
        {
            rebuilt = true;
            break;
        }
    }
    assert!(
        rebuilt,
        "recovery rebuilt resources before normal rendering resumed"
    );
    assert!(saw_recovering, "the real callback entered App Recovering");
    assert!(
        replayed_transform,
        "recovery replayed the latest transform onto the replacement device"
    );
    assert_eq!(lost_events, 1, "the loss is published exactly once");
    assert_eq!(
        restored_events, 1,
        "the update that resumes rendering publishes DeviceRestored once"
    );
    assert_eq!(
        app.get_sub_app(RenderApp)
            .expect("render sub-app")
            .world
            .resource::<RenderFrameStats>()
            .frames_submitted,
        frames_before,
        "recovery uploads do not run a normal frame"
    );

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>();
    assert!(runtime.runtime().wait_idle());
    let (_, recovered_materials, recovered_replay, _) = {
        let replay_id = *replay.current();
        let replay_bytes = runtime
            .runtime()
            .queue()
            .read_buffer(replay_id, 16)
            .expect("recovered replay readback must complete");
        (
            read_target(&render.world),
            read_material_buffers(&render.world),
            replay_bytes,
            render.world.resource::<RenderFrameStats>().frames_submitted,
        )
    };
    assert_eq!(right_materials, recovered_materials);
    assert_eq!(right_replay, recovered_replay);
    assert!(!Arc::ptr_eq(
        &old_device,
        &runtime.runtime().device_handle()
    ));
    assert!(!Arc::ptr_eq(&old_replay, &replay.current()));
    assert_eq!(runtime.runtime().device_generation(), 1);

    app.update();
    assert!(!app.world().resource::<DeviceRecoveryStatus>().recovering);
    assert_eq!(
        *app.world().resource::<AppLifecycle>(),
        AppLifecycle::Running
    );
    assert_eq!(
        restored
            .read(app.world().resource::<Events<DeviceRestored>>())
            .count(),
        0,
        "DeviceRestored is not published twice"
    );
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>();
    assert!(runtime.runtime().wait_idle());
    let pixels = read_target(&render.world);
    assert_eq!(pixels, left_pixels);
    assert_eq!(pixel(&pixels, 2, 8), &[1.0; 4]);
    assert_eq!(pixel(&pixels, 8, 8), &[0.0, 0.0, 0.0, 0.0]);
    assert!(
        render.world.resource::<RenderFrameStats>().frames_submitted > frames_before,
        "normal rendering resumes only after DeviceRestored"
    );

    // Keep the geometry handle live in the test's source-of-truth assertion.
    assert!(render
        .world
        .resource::<crate::SceneRegistry>()
        .geometry_mesh(geometry)
        .is_some());
}

/// Device recovery must replay the native lighting bundle as well as the
/// generic render resources. This is intentionally a physical-GPU test: a
/// null/software adapter cannot provide evidence that a destroyed wgpu device
/// rebuilt the lighting pipelines and storage buffers.
#[test]
fn gpu_recovery_rebuilds_native_lighting_bundle_and_restores_output() {
    if !gpu_available() {
        eprintln!("SKIPPED native lighting recovery: no physical GPU adapter");
        return;
    }

    let extent = prism_render_driver::Extent3d::new_2d(4, 4);
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));

    // Keep the normal render-world recovery path active. The lighting pass is
    // independent of visibility, but a live mesh makes this gate exercise the
    // same recovery ordering as the shipping render app.
    let _geometry = crate::tests::queue_scene_fixture_with_viewport(&mut app, [0, 0, 4, 4]);
    app.world_mut()
        .insert_resource(LightingLightScene::default());
    app.world_mut()
        .resource_mut::<LightingSceneInputs>()
        .surfaces = vec![LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.8, 0.6, 0.4],
        ambient: [0.0; 3],
    }];
    {
        use prism_render_architecture::lighting::{
            LightClass, LightClassification, LightEmission, LightGeometry, LightMobility,
            LightRecord, LightUnit,
        };

        app.world_mut()
            .resource_mut::<LightingLightScene>()
            .scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Point,
                        mobility: LightMobility::Dynamic,
                    },
                    LightEmission::new([4.0, 8.0, 16.0], 1.0, LightUnit::Candela),
                    LightGeometry::Point {
                        position: [0.0, 2.0, 0.0],
                        radius: 0.0,
                        range: 0.0,
                    },
                ),
                7,
            )
            .expect("insert native lighting recovery point light");
    }

    crate::tests::warm_native_execution_tables(&mut app);
    app.update();
    let (old_device, old_generation, old_hdr, frames_before) = {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        assert!(runtime.runtime().wait_idle());
        let pass_count = render
            .world
            .resource::<RenderFrameStats>()
            .lighting_gpu_passes_recorded;
        assert!(pass_count >= 1, "native lighting composite ran");
        let hdr = read_composited_native_lighting(&render.world);
        (
            runtime.runtime().device_handle(),
            runtime.runtime().device_generation(),
            hdr,
            render.world.resource::<RenderFrameStats>().frames_submitted,
        )
    };
    assert_eq!(old_generation, 0);

    old_device.wgpu_device().destroy();
    wait_for_callback(&app.get_sub_app(RenderApp).expect("render sub-app").world);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .expect("render sub-app")
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime()
            .device_lost(),
        Some(prism_render_driver::DeviceLostReason::Destroyed)
    );

    let mut saw_recovery = false;
    for _ in 0..16 {
        app.update();
        saw_recovery |= app.world().resource::<DeviceRecoveryStatus>().recovering;
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        if runtime.runtime().device_generation() == 1
            && !app.world().resource::<DeviceRecoveryStatus>().recovering
            && runtime.runtime().device_lost().is_none()
            && render.world.resource::<RenderFrameStats>().frames_submitted > frames_before
        {
            break;
        }
    }

    assert!(saw_recovery, "native lighting recovery entered Recovering");
    assert_eq!(
        *app.world().resource::<AppLifecycle>(),
        AppLifecycle::Running,
        "normal rendering resumes only after lighting replay succeeds"
    );
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>();
    assert_eq!(runtime.runtime().device_generation(), 1);
    assert!(runtime.runtime().wait_idle());

    // The update that resumes rendering submits a frame before the native
    // lighting composite for the replacement bundle is recorded, so the
    // composited artifact is only readable on the following frame.
    app.update();
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>();
    assert!(runtime.runtime().wait_idle());
    let recovered_hdr = read_composited_native_lighting(&render.world);
    assert_eq!(
        old_hdr, recovered_hdr,
        "RenderTarget HDR lighting survived device recreation and pipeline replay"
    );
    assert!(
        render.world.resource::<RenderFrameStats>().frames_submitted > frames_before,
        "a normal frame was submitted after native lighting recovery"
    );
}
