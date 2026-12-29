//! Exercise the production visibility-work → mesh queue → draw path, not a
//! synthetic buffer-copy consumer. Hardware checks are opt-in-required via
//! PRISM_REQUIRE_GPU, just like the other renderer hardware tests.

use super::*;
use crate::ecs_columns::{
    EcsColumnUploadError, EcsColumnUploadStats, EcsResidentColumns, GpuColumnSyncReport,
};
use crate::{GpuColumnAppExt, PrismRenderPlugin, RenderApp, RenderAppConfig, RenderFrameStats};
use bytemuck::{Pod, Zeroable};
use prism_app::App;
use prism_render_driver as rhi;
use prism_render_driver_null::NullInstance;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Affine([[f32; 4]; 3]);
impl Component for Affine {}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OtherAffine(Affine);
impl Component for OtherAffine {}

struct Extra;
impl Component for Extra {}

fn affine(x: f32) -> Affine {
    Affine([
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
}

fn handle(index: u32) -> SceneHandle {
    SceneHandle::new(index, 1)
}

fn visible_scene(app: &App) -> SceneHandle {
    app.world()
        .resource::<crate::tests::QueueSceneFixtureIdentity>()
        .scene
}

fn entities(app: &mut App) -> (Entity, Entity) {
    let visible_scene = visible_scene(app);
    // Keep a preceding row in the SAME archetype, to catch accidentally binding
    // offset zero or a packed scene-order row instead of the physical ECS row.
    let first = app
        .world_mut()
        .spawn((affine(-0.75), RenderTransformBinding(handle(9))));
    let visible = app
        .world_mut()
        .spawn((affine(0.75), RenderTransformBinding(visible_scene)));
    (first, visible)
}

fn app() -> (App, Entity, Entity) {
    let mut app = App::new();
    app.register_gpu_transform_column::<Affine>().unwrap();
    app.add_plugins(PrismRenderPlugin::new(NullInstance::new()));
    // Idempotent registration works on both sides of plugin installation.
    app.register_gpu_transform_column::<Affine>().unwrap();
    crate::tests::queue_scene_fixture(&mut app);
    let (first, visible) = entities(&mut app);
    (app, first, visible)
}

fn request(world: &World) -> DrawRequest {
    let work = world
        .resource::<crate::VisibilityWorkList>()
        .items()
        .first()
        .expect("the queue fixture must have a visible work item");
    let mut request = world
        .resource::<crate::SceneRegistry>()
        .resolve_passes(
            &work,
            world.resource::<crate::RenderAssets<crate::RenderMesh>>(),
            Some(crate::RENDER_DEPTH_FORMAT),
            1,
            crate::draw::canonical::MESH,
        )
        .unwrap()
        .remove(0);
    request
}

fn item(request: DrawRequest) -> crate::PhaseItem {
    crate::PhaseItem {
        pipeline: rhi::RenderPipelineId::from_parts(0, 0),
        draw: request.draw,
        geometry: request.geometry,
        vertices: request.vertices,
        vertex_sizes: request.vertex_sizes,
        indices: request.indices,
        index_size: request.index_size,
        first: request.first,
        count: request.count,
        base_vertex: request.base_vertex,
        indirect: None,
        lod_level: request.lod_level,
        material: request.material,
        scene: request.scene,
        order: request.order,
    }
}

#[derive(Default)]
struct Commands {
    bind_groups: Vec<(u32, rhi::BindGroupId)>,
    vertices: Vec<(u32, BufferId, u64, Option<core::num::NonZeroU64>)>,
    draws: usize,
}
impl crate::MeshRecorder for Commands {
    fn set_pipeline(&mut self, _: rhi::RenderPipelineId) {}
    fn set_render_bind_group(
        &mut self,
        index: u32,
        bind_group: rhi::BindGroupId,
        _: Vec<u32>,
    ) {
        self.bind_groups.push((index, bind_group));
    }
    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: BufferId,
        offset: u64,
        size: Option<core::num::NonZeroU64>,
    ) {
        assert_eq!(
            self.bind_groups.len(),
            2,
            "the transform draw's surface contract must be bound before geometry"
        );
        self.vertices.push((slot, buffer, offset, size));
    }
    fn set_index_buffer(
        &mut self,
        _: BufferId,
        _: rhi::IndexFormat,
        _: u64,
        _: Option<core::num::NonZeroU64>,
    ) {
    }
    fn draw(&mut self, _: core::ops::Range<u32>, instances: core::ops::Range<u32>) {
        assert_eq!(instances, 0..1);
        self.draws += 1;
    }
    fn draw_indexed(&mut self, _: core::ops::Range<u32>, _: i32, instances: core::ops::Range<u32>) {
        assert_eq!(instances, 0..1);
        self.draws += 1;
    }
    fn draw_indexed_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64) {
        panic!("unexpected indirect draw");
    }
    fn multi_draw_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64, _: u32, _: u32) {
        panic!("unexpected indirect draw");
    }
}

/// The per-item groups the transform draw's surface contract requires: the
/// canonical material group at 0 and the Material-VT group at 1, in that order.
/// Production resolves them in `queue_stage`; this direct recording path must
/// supply the same list or the fail-closed contract rejects it.
fn contract_bindings() -> Vec<crate::draw::RenderBindGroupBinding> {
    use crate::draw::{canonical, BindGroupBindingId, RenderBindGroupBinding};
    [
        (canonical::SURFACE_MATERIAL, canonical::SURFACE_GROUP),
        (BindGroupBindingId(1), 1),
    ]
    .into_iter()
    .map(|(identity, index)| RenderBindGroupBinding {
        identity,
        index,
        bind_group: rhi::BindGroupId::from_parts(index + 1, 1),
        dynamic_offsets: Vec::new(),
        buffers: Vec::new(),
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    })
    .collect()
}

fn assert_direct_row(app: &mut App, entity: Entity) -> BufferId {
    let location = app.world().entities().location(entity).unwrap();
    let render = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let column = render
        .resource::<EcsResidentColumns<Affine>>()
        .column(location.archetype_id)
        .unwrap();
    let mut request = request(render);
    let mut transforms = render.remove_resource::<RenderTransforms>().unwrap();
    assert!(transforms
        .decorate(&mut request, render.resource::<MeshPipelines>())
        .unwrap());
    assert_eq!(request.vertices.last(), column.buffer_id().as_ref());
    assert_eq!(
        request.layout.last().unwrap().array_stride,
        RESIDENT_STRIDE as u64
    );
    let item = item(request);
    let mut commands = Commands::default();
    let bindings = contract_bindings();
    render
        .resource::<DrawFunctions>()
        .call_with_bindings(item.draw, &item, &bindings, &mut commands);
    assert_eq!(
        commands
            .bind_groups
            .iter()
            .map(|(index, _)| *index)
            .collect::<Vec<_>>(),
        vec![0, 1],
        "the material and Material-VT groups must be recorded in contract order"
    );
    assert_eq!(
        commands.vertices.last(),
        Some(&(
            2,
            column.buffer_id().unwrap(),
            u64::from(location.row) * RESIDENT_STRIDE as u64,
            core::num::NonZeroU64::new(RESIDENT_STRIDE as u64),
        ))
    );
    assert_eq!(commands.draws, 1);
    assert!(
        transforms.buffer().is_none(),
        "no legacy packed GPU transform buffer"
    );
    assert_eq!(transforms.stats().uploaded_bytes, 0);
    render.insert_resource(transforms);
    column.buffer_id().unwrap()
}

#[test]
fn production_draw_binds_resident_physical_row_and_static_frames_upload_nothing() {
    let (mut app, _, visible) = app();
    app.update();
    assert!(app
        .world()
        .resource::<PublishedTransforms>()
        .bytes()
        .is_empty());
    assert!(app
        .world()
        .resource::<PublishedTransforms>()
        .last_error()
        .is_none());
    let buffer = assert_direct_row(&mut app, visible);
    let render = app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        1
    );
    assert_eq!(
        render
            .world
            .resource::<GpuColumnSyncReport<Affine>>()
            .result
            .unwrap()
            .uploaded_bytes,
        96
    );
    let functions = render.world.resource::<DrawFunctions>().len();
    app.update();
    assert_eq!(assert_direct_row(&mut app, visible), buffer);
    let render = app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render
            .world
            .resource::<GpuColumnSyncReport<Affine>>()
            .result
            .unwrap(),
        EcsColumnUploadStats::default()
    );
    assert_eq!(render.world.resource::<DrawFunctions>().len(), functions);
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        2
    );
}

#[test]
fn changed_affine_reuses_the_direct_column_then_returns_to_clean_uploads() {
    let (mut app, _, visible) = app();
    app.update();
    let buffer = assert_direct_row(&mut app, visible);
    app.world_mut().increment_change_tick();
    *app.world_mut().get_mut::<Affine>(visible).unwrap() = affine(-0.5);
    app.update();
    assert_eq!(assert_direct_row(&mut app, visible), buffer);
    let report = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<GpuColumnSyncReport<Affine>>()
        .result
        .unwrap();
    // The resident ABI row is 48B, but the native ECS column uploader writes
    // its containing two-row physical chunk, so one-row edits account for 96B.
    assert_eq!(report.uploaded_bytes, 2 * RESIDENT_STRIDE as u64);
    assert_eq!(report.allocations, 0);
    app.update();
    assert_eq!(assert_direct_row(&mut app, visible), buffer);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<GpuColumnSyncReport<Affine>>()
            .result
            .unwrap(),
        EcsColumnUploadStats::default()
    );
}

#[test]
fn scene_generation_and_binding_removal_do_not_reuse_a_stale_draw_row() {
    let (mut app, first, visible) = app();
    app.update();
    assert_direct_row(&mut app, visible);
    let render = &app.get_sub_app(RenderApp).unwrap().world;
    let mut stale = request(render);
    let scene = visible_scene(&app);
    let draw = render.resource::<RenderTransforms>().draw.unwrap();
    stale.vertices.push(
        render.resource::<RenderTransforms>().resident.0[&scene]
            .as_ref()
            .unwrap()
            .column
            .buffer_id()
            .unwrap(),
    );
    stale.draw = draw;
    let stale = item(stale);
    *app.world_mut()
        .get_mut::<RenderTransformBinding>(visible)
        .unwrap() = RenderTransformBinding(SceneHandle::new(scene.index, scene.generation + 1));
    app.update();
    let render = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let mut old_request = request(render);
    let mut current_request = request(render);
    current_request.scene = SceneHandle::new(scene.index, scene.generation + 1);
    let mut transforms = render.remove_resource::<RenderTransforms>().unwrap();
    assert!(!transforms
        .decorate(&mut old_request, render.resource::<MeshPipelines>())
        .unwrap());
    assert!(transforms
        .decorate(&mut current_request, render.resource::<MeshPipelines>())
        .unwrap());
    render.insert_resource(transforms);
    let mut commands = Commands::default();
    let bindings = contract_bindings();
    render
        .resource::<DrawFunctions>()
        .call_with_bindings(draw, &stale, &bindings, &mut commands);
    assert_eq!(
        commands.draws, 0,
        "old scene generation has no resident row"
    );
    assert!(
        commands.vertices.is_empty(),
        "a rejected item records no geometry"
    );

    app.world_mut().despawn(first);
    app.world_mut().despawn(visible);
    app.update();
    let render = &app.get_sub_app(RenderApp).unwrap().world;
    assert!(render.resource::<RenderTransforms>().resident.0.is_empty());
    assert_eq!(render.resource::<RenderTransforms>().draw, Some(draw));
    let mut commands = Commands::default();
    render
        .resource::<DrawFunctions>()
        .call_with_bindings(draw, &stale, &bindings, &mut commands);
    assert_eq!(commands.draws, 0, "unbound draw closure is cleared");
    assert!(
        commands.vertices.is_empty(),
        "the cleared draw must not bind geometry"
    );
}

#[test]
fn resident_row_errors_reject_the_draw_and_a_valid_next_extract_recovers() {
    let (mut app, _, visible) = app();
    app.update();
    let buffer = assert_direct_row(&mut app, visible);
    let scene_handle = visible_scene(&app);
    let render = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let rows = render.resource::<ResidentTransformRows>().clone();
    render.resource_mut::<ResidentTransformRows>().0.insert(
        scene_handle,
        Err("resident transform upload: DeviceLost".into()),
    );
    prepare_transform_buffer::<NullInstance>(render).unwrap();
    let mut request = request(render);
    let mut transforms = render.remove_resource::<RenderTransforms>().unwrap();
    assert!(transforms
        .decorate(&mut request, render.resource::<MeshPipelines>())
        .unwrap_err()
        .contains("DeviceLost"));
    assert_eq!(transforms.stats().draws_rejected, 1);
    render.insert_resource(transforms);
    render.insert_resource(rows);
    prepare_transform_buffer::<NullInstance>(render).unwrap();
    assert_eq!(assert_direct_row(&mut app, visible), buffer);
}

#[test]
fn failed_preparation_rejects_new_scene_bindings_without_releasing_old_views() {
    let (mut app, _, visible) = app();
    app.update();
    let old_buffer = assert_direct_row(&mut app, visible);
    let old_handle = visible_scene(&app);
    let render = &mut app.sub_app_mut(RenderApp).unwrap().world;
    let mut next = render.resource::<ResidentTransformRows>().clone();
    let row = next.0.remove(&old_handle).unwrap();
    let new_handle = SceneHandle::new(old_handle.index, old_handle.generation + 1);
    next.0.insert(new_handle, row);
    let mut request = request(render);
    request.scene = new_handle;
    let mut transforms = render.remove_resource::<RenderTransforms>().unwrap();
    transforms.reject_preparation(
        render.resource::<ExtractedTransforms>().0.clone(),
        next,
        "injected retirement wait failure".into(),
    );
    assert_eq!(
        transforms.resident.0[&old_handle]
            .as_ref()
            .unwrap()
            .column
            .buffer_id(),
        Some(old_buffer),
        "old submitted views must survive until successful retirement"
    );
    assert!(transforms
        .decorate(&mut request, render.resource::<MeshPipelines>())
        .unwrap_err()
        .contains("retirement wait failure"));
    assert_eq!(transforms.stats().draws_rejected, 1);
    render.insert_resource(transforms);
    prepare_transform_buffer::<NullInstance>(render).unwrap();
    assert!(render
        .resource::<RenderTransforms>()
        .pending_resident
        .0
        .is_empty());
    assert_eq!(assert_direct_row(&mut app, visible), old_buffer);
}

#[test]
fn resident_retirement_only_drains_replaced_allocations_on_the_same_device() {
    let (mut app, first, visible) = app();
    app.update();
    let render = &app.get_sub_app(RenderApp).unwrap().world;
    let old = render.resource::<ResidentTransformRows>().clone();
    let device: Arc<dyn RenderDevice + Send + Sync> = render
        .resource::<RenderRuntimeResource<NullInstance>>()
        .runtime()
        .device_handle();
    assert!(!old.releases_on_device(&old, &device));
    let mut shared = old.clone();
    shared.0.remove(&handle(9));
    assert!(
        !old.releases_on_device(&shared, &device),
        "another row keeps the same allocation reachable"
    );
    assert!(old.releases_on_device(&ResidentTransformRows::default(), &device));

    app.world_mut().insert(first, Extra);
    app.world_mut().insert(visible, Extra);
    app.update();
    let render = &app.get_sub_app(RenderApp).unwrap().world;
    let new = render.resource::<ResidentTransformRows>();
    assert!(old.releases_on_device(new, &device));
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&rhi::RequestAdapterOptions::default())
        .unwrap();
    let (other_device, _) = instance
        .create_device(&adapter, &rhi::DeviceDescriptor::default())
        .unwrap();
    let other_device: Arc<dyn RenderDevice + Send + Sync> = Arc::new(other_device);
    assert!(
        !old.releases_on_device(new, &other_device),
        "lost/replaced devices do not wait on the replacement queue"
    );
}

#[test]
fn resident_draw_remaps_swap_remove_migration_and_snapshot_restore() {
    let (mut app, first, visible) = app();
    app.world_mut().register_snapshot_component::<Affine>();
    app.world_mut()
        .register_snapshot_component::<RenderTransformBinding>();
    app.world_mut()
        .register_snapshot_component::<crate::visibility::PrismCamera>();
    app.world_mut()
        .register_snapshot_component::<crate::visibility::PrismFrustum>();
    app.world_mut()
        .register_snapshot_component::<crate::visibility::PrismRenderable>();
    app.world_mut()
        .register_snapshot_component::<crate::visibility::PrismViewVisibility>();
    app.world_mut()
        .register_snapshot_component::<prism_transform::ecs::LocalBounds>();
    app.world_mut()
        .register_snapshot_component::<prism_transform::GlobalTransform>();
    let snapshot = app.world().snapshot();
    app.update();
    let initial = assert_direct_row(&mut app, visible);
    app.world_mut().despawn(first);
    app.update();
    assert_eq!(app.world().entities().location(visible).unwrap().row, 0);
    assert_eq!(assert_direct_row(&mut app, visible), initial);
    app.world_mut().insert(visible, Extra);
    app.update();
    let migrated = assert_direct_row(&mut app, visible);
    assert_ne!(migrated, initial);
    app.world_mut().restore(&snapshot);
    app.update();
    let restored = assert_direct_row(&mut app, visible);
    assert_ne!(restored, migrated);
    assert_eq!(app.world().entities().location(visible).unwrap().row, 1);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<GpuColumnSyncReport<Affine>>()
            .result
            .unwrap()
            .uploaded_bytes,
        96
    );
}

#[test]
fn duplicate_sources_and_missing_column_fail_closed_and_recover() {
    let (mut app, _, visible) = app();
    app.register_gpu_transform_column::<OtherAffine>().unwrap();
    app.world_mut().insert(visible, OtherAffine(affine(-0.75)));
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        0
    );
    assert!(render
        .world
        .resource::<RenderTransforms>()
        .last_error()
        .unwrap()
        .contains("duplicate resident"));
    app.world_mut().remove::<OtherAffine>(visible);
    app.update();
    assert_direct_row(&mut app, visible);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderFrameStats>()
            .draws_recorded,
        1
    );
    app.world_mut().remove::<Affine>(visible);
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        1
    );
    assert!(render
        .world
        .resource::<RenderTransforms>()
        .last_error()
        .unwrap()
        .contains("missing global"));
    app.world_mut().insert(visible, affine(0.25));
    app.update();
    assert_direct_row(&mut app, visible);
}

#[test]
fn legacy_and_resident_sources_coexist_but_duplicate_scene_bindings_are_rejected() {
    let (mut app, _, visible) = app();
    let legacy = app.world_mut().spawn((
        prism_transform::Transform::IDENTITY,
        RenderTransformBinding(handle(20)),
    ));
    app.update();
    assert_eq!(
        app.world().resource::<PublishedTransforms>().bytes().len(),
        STRIDE
    );
    let render = app.get_sub_app(RenderApp).unwrap();
    assert!(render
        .world
        .resource::<RenderTransforms>()
        .buffer()
        .is_some());
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        1
    );
    *app.world_mut()
        .get_mut::<RenderTransformBinding>(legacy)
        .unwrap() = RenderTransformBinding(visible_scene(&app));
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        1
    );
    assert!(render
        .world
        .resource::<RenderTransforms>()
        .last_error()
        .unwrap()
        .contains("duplicate"));
    app.world_mut().despawn(legacy);
    app.update();
    assert_direct_row(&mut app, visible);
}

#[test]
fn generic_column_registration_does_not_opt_into_mesh_transform_semantics() {
    let mut app = App::new();
    app.register_gpu_column::<Affine>().unwrap();
    app.add_plugins(PrismRenderPlugin::new(NullInstance::new()));
    crate::tests::queue_scene_fixture(&mut app);
    let scene = visible_scene(&app);
    app.world_mut().spawn((
        affine(0.75),
        prism_transform::Transform::IDENTITY,
        RenderTransformBinding(scene),
    ));
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    assert!(render
        .world
        .resource::<RenderTransforms>()
        .resident
        .0
        .is_empty());
    assert_eq!(
        render
            .world
            .resource::<RenderTransforms>()
            .stats()
            .uploaded_bytes,
        STRIDE as u64
    );
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        1
    );
}

#[test]
fn invalid_affine_layout_is_rejected_without_registering_a_column() {
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct Short([f32; 4]);
    impl Component for Short {}
    let mut app = App::new();
    assert!(matches!(
        app.register_gpu_transform_column::<Short>(),
        Err(EcsColumnUploadError::InvalidTransformStride { stride: 16 })
    ));
    assert!(app.world().components().id_of::<Short>().is_none());
}

#[test]
fn hardware_resident_column_changes_pixels_and_clean_frames_keep_draws_without_uploads() {
    use prism_render_driver_wgpu::WgpuInstance;
    const SIZE: u32 = 16;
    let extent = rhi::Extent3d::new_2d(SIZE, SIZE);
    let runtime = match prism_render_runtime::RenderRuntime::<WgpuInstance>::wgpu(extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "required GPU is unavailable: {error}"
            );
            eprintln!("SKIPPED resident-column production draw: no adapter: {error}");
            return;
        }
    };
    if !runtime.adapter().supports_immediates() {
        eprintln!("SKIPPED resident-column production draw: adapter lacks IMMEDIATES");
        return;
    }
    drop(runtime);
    fn pixels(app: &App) -> Vec<[f32; 4]> {
        let world = &app.get_sub_app(RenderApp).unwrap().world;
        let runtime = world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime();
        assert!(runtime.wait_idle());
        assert_eq!(world.resource::<RenderFrameStats>().frames_failed, 0);
        let pixels = runtime
            .queue()
            .read_texture_rgba16f(
                world.resource::<crate::RenderTarget>().texture(),
                SIZE,
                SIZE,
            )
            .expect("resident transform output readback must complete");
        assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
        pixels
    }
    fn pixel(pixels: &[[f32; 4]], x: usize) -> &[f32; 4] {
        &pixels[8 * SIZE as usize + x]
    }
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    app.register_gpu_transform_column::<Affine>().unwrap();
    // These assertions read the whole 16x16 target: the fixture camera must
    // cover it instead of the legacy `[0, 0, 8, 8]` corner viewport.
    crate::tests::queue_scene_fixture_with_viewport(&mut app, [0, 0, SIZE, SIZE]);
    // Cold native execution tables need one real queue publication before the
    // admission gate lets the frame through; the measured frames below still
    // assert `frames_failed == 0`.
    crate::tests::warm_native_execution_tables(&mut app);
    let (first, visible) = entities(&mut app);
    app.update();
    let right = pixels(&app);
    assert_eq!(pixel(&right, 13), &[1.0; 4]);
    // The frame color target is cleared transparent (`Color::TRANSPARENT`),
    // so uncovered texels keep alpha zero even though the quad writes alpha one.
    assert_eq!(pixel(&right, 8), &[0.0, 0.0, 0.0, 0.0]);
    let buffer = assert_direct_row(&mut app, visible);

    app.update();
    assert_eq!(pixels(&app), right);
    assert_eq!(assert_direct_row(&mut app, visible), buffer);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<GpuColumnSyncReport<Affine>>()
            .result
            .unwrap(),
        EcsColumnUploadStats::default()
    );

    app.world_mut().increment_change_tick();
    *app.world_mut().get_mut::<Affine>(visible).unwrap() = affine(-0.75);
    app.update();
    let left = pixels(&app);
    assert_eq!(pixel(&left, 2), &[1.0; 4]);
    assert_eq!(pixel(&left, 13), &[0.0, 0.0, 0.0, 0.0]);
    assert_ne!(left, right);
    assert_eq!(assert_direct_row(&mut app, visible), buffer);
    let changed = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<GpuColumnSyncReport<Affine>>()
        .result
        .unwrap();
    assert_eq!(changed.uploaded_bytes, 2 * RESIDENT_STRIDE as u64);
    assert_eq!(changed.allocations, 0);

    app.world_mut().despawn(first);
    app.update();
    assert_eq!(
        pixels(&app),
        left,
        "swap removal must update the draw's physical row"
    );
    assert_direct_row(&mut app, visible);
    app.world_mut().insert(visible, Extra);
    app.update();
    assert_eq!(
        pixels(&app),
        left,
        "archetype migration must rebind the new column"
    );
    assert_ne!(assert_direct_row(&mut app, visible), buffer);
    app.update();
    assert_eq!(pixels(&app), left);
    let render = app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render
            .world
            .resource::<GpuColumnSyncReport<Affine>>()
            .result
            .unwrap(),
        EcsColumnUploadStats::default()
    );
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        6
    );
    assert!(render
        .world
        .resource::<ExtractedTransforms>()
        .bytes()
        .is_empty());
}
