//! M1 acceptance coverage for the offscreen HDR/GBuffer target and lighting binding lifecycle.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use prism_app::App;
use prism_ecs::world::World;
use prism_math::{Frustum, Mat4, Plane, Vec3};
use prism_render_app::visibility::{
    sync_scene, PrismCamera, PrismFrustum, PrismRenderScene, PrismVisibilityPlugin,
};
use prism_render_app::{
    DeviceRecoveryStatus, PrismRenderPlugin, RenderApp, RenderAppConfig, RenderFrameStats,
    RenderIntent, RenderMaterials, RenderRuntimeResource, RenderTarget, RenderViewport,
};
use prism_render_driver as rhi;
use prism_render_driver::{FrameSync, Instance, RenderDevice, RenderQueue};
use prism_render_driver_null::{NullAdapter, NullDevice, NullInstance, NullQueue, NullSurface};
use prism_render_material::{
    fallback_material_record, BuiltinProgram, DynamicChannels, MaterialExecutionTables, ShadingPlan,
};
use prism_transform::GlobalTransform;

const INITIAL: rhi::Extent3d = rhi::Extent3d::new_2d(24, 16);
const RESIZED: rhi::Extent3d = rhi::Extent3d::new_2d(31, 19);
const TARGET_GROUP_LABEL: &str = "lighting-composite-target-bind-group";

#[derive(Default)]
struct Probe {
    loss: Mutex<Option<rhi::DeviceLostReason>>,
    textures: Mutex<HashMap<rhi::TextureId, rhi::TextureDescriptor>>,
    views: Mutex<HashMap<rhi::TextureViewId, (rhi::TextureId, rhi::TextureViewDescriptor)>>,
    bind_groups: Mutex<HashMap<rhi::BindGroupId, rhi::BindGroupDescriptor>>,
    destroyed_textures: Mutex<Vec<rhi::TextureId>>,
    destroyed_views: Mutex<Vec<rhi::TextureViewId>>,
    destroyed_bind_groups: Mutex<Vec<rhi::BindGroupId>>,
}

impl Probe {
    fn target_groups(&self) -> Vec<(rhi::BindGroupId, rhi::BindGroupDescriptor)> {
        self.bind_groups
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, descriptor)| descriptor.label.as_deref() == Some(TARGET_GROUP_LABEL))
            .map(|(id, descriptor)| (*id, descriptor.clone()))
            .collect()
    }
}

#[derive(Default)]
struct Controls {
    devices: Mutex<Vec<Arc<Probe>>>,
}

impl Controls {
    fn current(&self) -> Arc<Probe> {
        self.devices.lock().unwrap().last().unwrap().clone()
    }

    fn lose_current(&self) {
        *self.current().loss.lock().unwrap() = Some(rhi::DeviceLostReason::Destroyed);
    }
}

struct Device {
    inner: NullDevice,
    probe: Arc<Probe>,
}

macro_rules! delegate_create {
    ($($method:ident($descriptor:ty) -> $id:ty;)*) => {
        $(
            fn $method(&self, descriptor: &$descriptor) -> $id {
                self.inner.$method(descriptor)
            }
        )*
    };
}

macro_rules! delegate_destroy {
    ($($method:ident($id:ty);)*) => {
        $(
            fn $method(&self, id: $id) {
                self.inner.$method(id);
            }
        )*
    };
}

impl RenderDevice for Device {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.inner.capabilities()
    }

    delegate_create! {
        create_buffer(rhi::BufferDescriptor) -> rhi::BufferId;
        create_sampler(rhi::SamplerDescriptor) -> rhi::SamplerId;
        create_shader_module(rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId;
        create_bind_group_layout(rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId;
        create_pipeline_layout(rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId;
        create_render_pipeline(rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId;
        create_compute_pipeline(rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId;
    }

    fn create_texture(&self, descriptor: &rhi::TextureDescriptor) -> rhi::TextureId {
        let id = self.inner.create_texture(descriptor);
        self.probe
            .textures
            .lock()
            .unwrap()
            .insert(id, descriptor.clone());
        id
    }

    fn create_texture_view(
        &self,
        texture: rhi::TextureId,
        descriptor: &rhi::TextureViewDescriptor,
    ) -> rhi::TextureViewId {
        let id = self.inner.create_texture_view(texture, descriptor);
        self.probe
            .views
            .lock()
            .unwrap()
            .insert(id, (texture, descriptor.clone()));
        id
    }

    fn create_bind_group(&self, descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId {
        let id = self.inner.create_bind_group(descriptor);
        self.probe
            .bind_groups
            .lock()
            .unwrap()
            .insert(id, descriptor.clone());
        id
    }

    fn take_device_lost(&self) -> Option<rhi::DeviceLostReason> {
        self.probe.loss.lock().unwrap().take()
    }

    fn destroy_texture(&self, id: rhi::TextureId) {
        self.inner.destroy_texture(id);
        self.probe.destroyed_textures.lock().unwrap().push(id);
    }

    fn destroy_texture_view(&self, id: rhi::TextureViewId) {
        self.inner.destroy_texture_view(id);
        self.probe.destroyed_views.lock().unwrap().push(id);
    }

    fn destroy_bind_group(&self, id: rhi::BindGroupId) {
        self.inner.destroy_bind_group(id);
        self.probe.destroyed_bind_groups.lock().unwrap().push(id);
    }

    delegate_destroy! {
        destroy_buffer(rhi::BufferId);
        destroy_sampler(rhi::SamplerId);
        destroy_shader_module(rhi::ShaderModuleId);
        destroy_bind_group_layout(rhi::BindGroupLayoutId);
        destroy_pipeline_layout(rhi::PipelineLayoutId);
        destroy_render_pipeline(rhi::RenderPipelineId);
        destroy_compute_pipeline(rhi::ComputePipelineId);
    }
}

#[derive(Clone, Copy)]
struct Queue(NullQueue);

impl RenderQueue for Queue {
    fn write_buffer(&self, buffer: rhi::BufferId, offset: u64, data: &[u8]) {
        self.0.write_buffer(buffer, offset, data);
    }

    fn write_texture(
        &self,
        destination: rhi::TextureWrite,
        data: &[u8],
        layout: rhi::ImageDataLayout,
    ) {
        self.0.write_texture(destination, data, layout);
    }

    fn submit(&self, commands: &[rhi::CommandBuffer]) {
        self.0.submit(commands);
    }
}

impl FrameSync for Queue {
    fn submit_tracked(&self, commands: &[rhi::CommandBuffer]) -> rhi::CompletionToken {
        self.0.submit_tracked(commands)
    }

    fn wait_for(&self, token: &(dyn core::any::Any + Send + Sync)) -> bool {
        self.0.wait_for(token)
    }

    fn wait_idle(&self) -> bool {
        self.0.wait_idle()
    }

    fn on_submitted_work_done(&self, callback: Box<dyn FnOnce() + Send + 'static>) {
        self.0.on_submitted_work_done(callback);
    }
}

struct Backend(Arc<Controls>);

impl Instance for Backend {
    type Adapter = NullAdapter;
    type Device = Device;
    type Queue = Queue;
    type Surface = NullSurface;

    fn enumerate_adapters(&self) -> Vec<Self::Adapter> {
        NullInstance::new().enumerate_adapters()
    }

    fn request_adapter(&self, options: &rhi::RequestAdapterOptions) -> Option<Self::Adapter> {
        NullInstance::new().request_adapter(options)
    }

    fn request_adapter_for_surface(
        &self,
        options: &rhi::RequestAdapterOptions,
        surface: &Self::Surface,
    ) -> Option<Self::Adapter> {
        NullInstance::new().request_adapter_for_surface(options, surface)
    }

    fn create_device(
        &self,
        adapter: &Self::Adapter,
        descriptor: &rhi::DeviceDescriptor,
    ) -> Result<(Self::Device, Self::Queue), rhi::DeviceError> {
        let (inner, queue) = NullInstance::new().create_device(adapter, descriptor)?;
        let probe = Arc::new(Probe::default());
        self.0.devices.lock().unwrap().push(probe.clone());
        Ok((Device { inner, probe }, Queue(queue)))
    }

    fn create_surface<W>(
        &self,
        _window: Arc<W>,
        _device: &Self::Device,
        _queue: &Self::Queue,
    ) -> Result<Self::Surface, rhi::SurfaceError> {
        Err(rhi::SurfaceError::Unsupported)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TargetSnapshot {
    textures: [rhi::TextureId; 8],
    views: [rhi::TextureViewId; 8],
    /// The compact surface-descriptor plane sampled by the composite.
    surface_data_view: rhi::TextureViewId,
    /// The three sampled material planes, bound after the descriptor plane.
    surface_material_a_view: rhi::TextureViewId,
    surface_material_b_view: rhi::TextureViewId,
    surface_material_c_view: rhi::TextureViewId,
    /// Per-pixel surface identity storage read by the composite.
    surface_identity_buffer: rhi::BufferId,
    surface_identity_size_bytes: u64,
    viewport: RenderViewport,
}

impl TargetSnapshot {
    fn read(target: &RenderTarget) -> Self {
        Self {
            textures: [
                target.texture(),
                target.position_x_texture(),
                target.position_y_texture(),
                target.position_z_texture(),
                target.normal_texture(),
                target.albedo_texture(),
                target.surface_id_texture(),
                target.depth_texture(),
            ],
            views: [
                target.view(),
                target.position_x_view(),
                target.position_y_view(),
                target.position_z_view(),
                target.normal_view(),
                target.albedo_view(),
                target.surface_id_view(),
                target.depth_view(),
            ],
            surface_data_view: target.surface_data_view(),
            surface_material_a_view: target.surface_material_a_view(),
            surface_material_b_view: target.surface_material_b_view(),
            surface_material_c_view: target.surface_material_c_view(),
            surface_identity_buffer: target.surface_identity_buffer(),
            surface_identity_size_bytes: target.surface_identity_size_bytes(),
            viewport: target.viewport(),
        }
    }
}

fn app() -> (App, Arc<Controls>) {
    let controls = Arc::new(Controls::default());
    let config = RenderAppConfig::new(INITIAL)
        .with_material_capacity(4)
        .with_material_parameter_words(64)
        .with_material_texture_rows(4)
        .with_particle_capacity(4);
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        Backend(controls.clone()),
        config,
    ));
    // The composite only admits a view when exactly one camera is routed to the
    // primary output: it needs that camera's finite view position for the
    // camera uniform. A camera-less fixture therefore stops before the target
    // pass, so the canonical offscreen view comes from the real visibility
    // pipeline instead of being faked here.
    app.add_plugins(PrismVisibilityPlugin);
    // The composite target bind group only exists once the frame admits a
    // material snapshot. A fixture with no published material fails the frame
    // with `MaterialSnapshotUnavailable` before any lighting pass is recorded,
    // which would leave `target_groups()` empty and make every binding
    // assertion below vacuous. Publish one canonical `Lit` material through the
    // production main-world scene, then warm the publication the same way the
    // hardware frame tests do.
    app.init_resource::<PrismRenderScene>();
    publish_canonical_lit_material(&mut app);
    spawn_offscreen_camera(&mut app);
    warm_material_publication(&mut app);
    (app, controls)
}

/// Spawns the single camera that routes the canonical offscreen output.
fn spawn_offscreen_camera(app: &mut App) {
    let extent = INITIAL;
    app.world_mut().spawn((
        PrismCamera::new(
            Mat4::IDENTITY,
            [0, 0, extent.width, extent.height],
        ),
        PrismFrustum(Frustum::from_planes([
            Plane::new(Vec3::X, 10.0),
            Plane::new(-Vec3::X, 10.0),
            Plane::new(Vec3::Y, 10.0),
            Plane::new(-Vec3::Y, 10.0),
            Plane::new(Vec3::Z, 10.0),
            Plane::new(-Vec3::Z, 10.0),
        ])),
        GlobalTransform::IDENTITY,
    ));
    sync_scene(app.world_mut());
}

/// Publishes one canonical `BuiltinProgram::Lit` material bundle.
///
/// The handle comes from the canonical registry so the ABI row index and the
/// material handle agree, exactly like production content.
fn publish_canonical_lit_material(app: &mut App) {
    let material = app
        .sub_app_mut(RenderApp)
        .expect("render sub-app")
        .world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .allocate()
        .expect("the material registry allocates a stable row");
    let mut record = fallback_material_record(material, 2);
    record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Lit);
    record.surface.base_color = [1.0; 4];
    app.world_mut()
        .resource_mut::<PrismRenderScene>()
        .publish_material_bundle(
            record,
            DynamicChannels::NONE,
            MaterialExecutionTables::builtin(),
        )
        .expect("the canonical Lit material bundle publishes");
}

/// Runs frames until the published material reaches the composite, then resets
/// the per-frame counters so each test measures only its own frames.
///
/// Publication is completion-gated: the first frame can only submit the
/// material/execution-table upload, and the composite is admitted on a later
/// one. Waiting for a recorded pass here keeps every test's first assertion
/// about the target binding group meaningful instead of racing the upload.
fn warm_material_publication(app: &mut App) {
    let mut recorded = 0;
    for _ in 0..8 {
        app.update();
        recorded = render(app)
            .resource::<RenderFrameStats>()
            .lighting_gpu_passes_recorded;
        if recorded > 0 {
            break;
        }
    }
    assert!(
        recorded > 0,
        "a published canonical material must admit the composite pass; \
         a missing pass means the fixture never left MaterialSnapshotUnavailable"
    );
    assert!(
        render(app)
            .resource::<RenderRuntimeResource<Backend>>()
            .runtime()
            .wait_idle(),
        "the material publication completes before the measured frames"
    );
    app.sub_app_mut(RenderApp)
        .expect("render sub-app")
        .world
        .insert_resource(RenderFrameStats::default());
}

fn render(app: &App) -> &World {
    &app.get_sub_app(RenderApp).expect("render sub-app").world
}

fn snapshot(app: &App) -> TargetSnapshot {
    TargetSnapshot::read(render(app).resource::<RenderTarget>())
}

fn generation(app: &App) -> u64 {
    render(app)
        .resource::<RenderRuntimeResource<Backend>>()
        .runtime()
        .device_generation()
}

/// Every offscreen target the composite target pass can bind: the canonical
/// `RenderTarget` loaded by the frame, plus one target per routed camera view.
///
/// The lighting composite is no longer a single canonical-only binding: a view
/// that owns a surface view target composites into that target and therefore
/// creates its own target group. The expectation has to name both targets so a
/// missing per-view group cannot hide behind a count.
fn rendered_targets(app: &App) -> Vec<TargetSnapshot> {
    use prism_render_app::surface_view_targets::SurfaceViewTargets;

    let world = render(app);
    let runtime = world
        .resource::<RenderRuntimeResource<Backend>>()
        .runtime();
    let mut targets = vec![TargetSnapshot::read(world.resource::<RenderTarget>())];
    targets.extend(
        world
            .resource::<SurfaceViewTargets<Device>>()
            .iter(runtime)
            .map(|(_, target)| TargetSnapshot::read(target)),
    );
    targets
}

/// The composite target groups that still own live GPU resources.
fn live_target_groups(probe: &Probe) -> Vec<(rhi::BindGroupId, rhi::BindGroupDescriptor)> {
    let destroyed = probe.destroyed_bind_groups.lock().unwrap();
    probe
        .target_groups()
        .into_iter()
        .filter(|(id, _)| !destroyed.contains(id))
        .collect()
}

/// Whether this group writes `target`'s HDR plane and reads its surface
/// identity buffer, which is what makes it *that* target's group.
fn group_binds_target(descriptor: &rhi::BindGroupDescriptor, target: TargetSnapshot) -> bool {
    let bound = |binding: u32| {
        descriptor
            .entries
            .iter()
            .find(|entry| entry.binding == binding)
            .map(|entry| entry.resource.clone())
    };
    bound(7) == Some(rhi::BindingResource::TextureView(target.views[0]))
        && bound(6)
            == Some(rhi::BindingResource::Buffer {
                buffer: target.surface_identity_buffer,
                offset: 0,
                size: Some(target.surface_identity_size_bytes),
            })
}

fn target_group(probe: &Probe, target: TargetSnapshot) -> rhi::BindGroupId {
    let mut matches = live_target_groups(probe)
        .into_iter()
        .filter(|(_, descriptor)| group_binds_target(descriptor, target));
    let group = matches
        .next()
        .expect("every composited offscreen target owns one live composite target group")
        .0;
    assert!(
        matches.next().is_none(),
        "one offscreen target must not own two live composite target groups"
    );
    group
}

/// Asserts that the live composite target groups are exactly one per target in
/// `targets`, each with the full layout, and that every one of them is bound to
/// the target it was declared for.
fn assert_target_groups(probe: &Probe, targets: &[TargetSnapshot]) {
    let live = live_target_groups(probe);
    assert_eq!(
        live.len(),
        targets.len(),
        "the composite must own one live target group per composited offscreen target \
         (the canonical target plus every routed camera view)"
    );
    for target in targets {
        let (id, descriptor) = live
            .iter()
            .find(|(_, descriptor)| group_binds_target(descriptor, *target))
            .expect("each composited offscreen target owns a live target group");
        let _ = id;
        assert_target_group(probe, descriptor, *target);
    }
}

fn assert_target_descriptors(
    probe: &Probe,
    target: TargetSnapshot,
    expected_extent: rhi::Extent3d,
) {
    let textures = probe.textures.lock().unwrap();
    let expected = [
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureFormat::R32Float,
        rhi::TextureFormat::R32Float,
        rhi::TextureFormat::R32Float,
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureFormat::Rgba8UnormSrgb,
        rhi::TextureFormat::R32Uint,
        rhi::TextureFormat::Depth32Float,
    ];
    let color_usage = rhi::TextureUsages::RENDER_ATTACHMENT
        | rhi::TextureUsages::COPY_SRC
        | rhi::TextureUsages::COPY_DST
        | rhi::TextureUsages::TEXTURE_BINDING;
    for (index, (id, format)) in target.textures.into_iter().zip(expected).enumerate() {
        let descriptor = textures.get(&id).expect("target texture was recorded");
        assert_eq!(
            descriptor.size, expected_extent,
            "target plane {index} extent"
        );
        assert_eq!(descriptor.format, format, "target plane {index} format");
        // The composite samples every plane it owns and writes the HDR plane
        // through a storage texture, so both need TEXTURE_BINDING (and the HDR
        // plane STORAGE_BINDING). The GBuffer planes also carry the copy
        // usages because the target is cleared and pre-filled through copies.
        // The depth plane is never copied: it is rendered and then sampled by
        // the trace, which is exactly RENDER_ATTACHMENT | TEXTURE_BINDING.
        let usage = match index {
            0 => color_usage | rhi::TextureUsages::STORAGE_BINDING,
            7 => rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::TEXTURE_BINDING,
            _ => color_usage,
        };
        assert_eq!(
            descriptor.usage, usage,
            "target plane {index} usage"
        );
    }
    drop(textures);

    let views = probe.views.lock().unwrap();
    for (texture, view) in target.textures.into_iter().zip(target.views) {
        assert_eq!(
            views.get(&view).map(|(source, _)| *source),
            Some(texture),
            "target view must reference its matching plane"
        );
    }
}

fn assert_target_group(
    probe: &Probe,
    descriptor: &rhi::BindGroupDescriptor,
    target: TargetSnapshot,
) {
    // Group 1 is the composite target layout. It has fourteen entries in this
    // declaration order: the six compact GBuffer planes (position x/y/z,
    // normal, albedo, surface id), the descriptor and three sampled material
    // planes at bindings 9..=12, the surface-identity storage buffer at 6, the
    // HDR output view at 7, the AOV plane stack at 8 and the forward+ tile list
    // at 13. The order below is the group's own declaration order, not sorted,
    // so a reordering shows up here.
    let bound = descriptor
        .entries
        .iter()
        .map(|entry| (entry.binding, entry.resource.clone()))
        .collect::<Vec<_>>();
    let expected = vec![
        (0, rhi::BindingResource::TextureView(target.views[1])),
        (1, rhi::BindingResource::TextureView(target.views[2])),
        (2, rhi::BindingResource::TextureView(target.views[3])),
        (3, rhi::BindingResource::TextureView(target.views[4])),
        (4, rhi::BindingResource::TextureView(target.views[5])),
        (5, rhi::BindingResource::TextureView(target.views[6])),
        (
            9,
            rhi::BindingResource::TextureView(target.surface_data_view),
        ),
        (
            10,
            rhi::BindingResource::TextureView(target.surface_material_a_view),
        ),
        (
            11,
            rhi::BindingResource::TextureView(target.surface_material_b_view),
        ),
        (
            12,
            rhi::BindingResource::TextureView(target.surface_material_c_view),
        ),
        (
            6,
            rhi::BindingResource::Buffer {
                buffer: target.surface_identity_buffer,
                offset: 0,
                size: Some(target.surface_identity_size_bytes),
            },
        ),
        // The composite writes the HDR plane, which is the target's own view.
        (7, rhi::BindingResource::TextureView(target.views[0])),
    ];
    assert_eq!(
        bound.len(),
        14,
        "the composite target group must bind every declared plane: {descriptor:?}"
    );
    assert_eq!(&bound[..expected.len()], expected.as_slice());

    // Binding 8 is the AOV plane stack. This fixture captures no AOV output, so
    // the group binds the reserved 1x1 placeholder instead of an incomplete
    // group; it must never alias a real target plane.
    let (binding, resource) = &bound[expected.len()];
    assert_eq!(*binding, 8, "the last composite target binding is the AOV stack");
    let aov = match resource {
        rhi::BindingResource::TextureView(view) => *view,
        other => panic!("AOV binding 8 is not a texture view: {other:?}"),
    };
    assert!(
        !target.views.contains(&aov),
        "a target without AOV capture must not bind one of its own planes as the AOV stack"
    );
    let views = probe.views.lock().unwrap();
    let (aov_texture, _) = views
        .get(&aov)
        .expect("the AOV placeholder view is recorded by the probe");
    let textures = probe.textures.lock().unwrap();
    let aov_texture = textures
        .get(aov_texture)
        .expect("the AOV placeholder texture is recorded by the probe");
    assert_eq!(
        aov_texture.label.as_deref(),
        Some("lighting-composite-aov-placeholder"),
        "binding 8 must be the reserved AOV placeholder"
    );
    assert_eq!(
        aov_texture.size,
        rhi::Extent3d::new_2d(1, 1),
        "the AOV placeholder is a 1x1 texture"
    );

    // Binding 13 is the forward+ tile list. This fixture holds no punctual
    // lights, so it binds the reserved 1x1 placeholder: the group stays complete
    // and the shader's `params.cull.x == 0` branch never loads the texture.
    let (binding, resource) = &bound[expected.len() + 1];
    assert_eq!(
        *binding, 13,
        "the last composite target binding is the tile list"
    );
    let cull = match resource {
        rhi::BindingResource::TextureView(view) => *view,
        other => panic!("tile-list binding 13 is not a texture view: {other:?}"),
    };
    assert!(
        !target.views.contains(&cull),
        "a frame that does not cull must not bind one of its own planes as the tile list"
    );
    let (cull_texture, _) = views
        .get(&cull)
        .expect("the tile-list placeholder view is recorded by the probe");
    let cull_texture = textures
        .get(cull_texture)
        .expect("the tile-list placeholder texture is recorded by the probe");
    assert_eq!(
        cull_texture.label.as_deref(),
        Some("lighting-light-cull-placeholder"),
        "binding 13 must be the reserved tile-list placeholder"
    );
    assert_eq!(
        cull_texture.size,
        rhi::Extent3d::new_2d(1, 1),
        "the tile-list placeholder is a 1x1 texture"
    );
}

#[test]
fn creates_hdr_depth_and_compact_gbuffer_planes() {
    let (mut app, controls) = app();
    let initial = snapshot(&app);
    assert_eq!(initial.viewport, RenderViewport::from_extent(INITIAL));
    // Eight distinct planes: the HDR output, three independent position planes
    // (the compact GBuffer no longer packs position into one RGBA texture, so
    // x/y/z are three separate R32Float textures), normal, albedo, surface id
    // and depth. Every plane owns its own view as well.
    assert_eq!(
        initial
            .textures
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        8
    );
    assert_eq!(
        initial
            .views
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        8
    );
    assert_target_descriptors(&controls.current(), initial, INITIAL);

    app.update();
    let stats = render(&app).resource::<RenderFrameStats>();
    assert!(stats.lighting_gpu_passes_recorded > 0);
    let probe = controls.current();
    let targets = rendered_targets(&app);
    assert_eq!(
        targets.len(),
        2,
        "the fixture routes exactly one camera view, so the canonical offscreen \
         target and one surface view target are composited"
    );
    assert_eq!(targets[0], initial);
    assert_target_groups(&probe, &targets);
}

#[test]
fn resize_replaces_target_and_retires_target_specific_binding() {
    let (mut app, controls) = app();
    app.update();
    let probe = controls.current();
    let initial = snapshot(&app);
    let initial_targets = rendered_targets(&app);
    assert_target_groups(&probe, &initial_targets);
    let initial_group = target_group(&probe, initial);
    let initial_view_group = target_group(&probe, initial_targets[1]);

    let stable = live_target_groups(&probe);
    app.update();
    assert_eq!(
        live_target_groups(&probe),
        stable,
        "a stable frame reuses both target bindings"
    );
    *app.world_mut().resource_mut::<RenderIntent>() = RenderIntent::from_extent(INITIAL);
    app.update();
    assert_eq!(snapshot(&app), initial, "same-size intent is a no-op");
    assert_eq!(live_target_groups(&probe), stable);

    *app.world_mut().resource_mut::<RenderIntent>() = RenderIntent::from_extent(RESIZED);
    app.update();
    let resized = snapshot(&app);
    assert_eq!(resized.viewport, RenderViewport::from_extent(RESIZED));
    assert!(initial
        .textures
        .iter()
        .zip(resized.textures)
        .all(|(old, new)| *old != new));
    assert!(initial
        .views
        .iter()
        .zip(resized.views)
        .all(|(old, new)| *old != new));
    assert_target_descriptors(&probe, resized, RESIZED);
    // The resize only replaces the canonical offscreen output: the camera still
    // routes a 24x16 view, so its view target and its target group survive and
    // only the canonical group is rebuilt for the new planes.
    let resized_targets = rendered_targets(&app);
    assert_eq!(
        resized_targets[1], initial_targets[1],
        "the routed camera view keeps its extent across an output resize"
    );
    assert_target_groups(&probe, &resized_targets);
    let resized_group = target_group(&probe, resized);
    assert_ne!(
        resized_group, initial_group,
        "resize creates one replacement composite binding for the new planes"
    );
    assert_eq!(
        target_group(&probe, initial_targets[1]),
        initial_view_group,
        "the surviving view target reuses its composite binding"
    );

    app.update();
    assert_target_groups(&probe, &resized_targets);
    assert_eq!(target_group(&probe, resized), resized_group);
    for id in initial.textures {
        assert!(probe.destroyed_textures.lock().unwrap().contains(&id));
    }
    for id in initial.views {
        assert!(probe.destroyed_views.lock().unwrap().contains(&id));
    }
    assert!(
        probe
            .destroyed_bind_groups
            .lock()
            .unwrap()
            .contains(&initial_group),
        "resize must retire the target-aware composite binding for the destroyed views"
    );
}

#[test]
fn shutdown_releases_target_then_app_drop_releases_composite_binding() {
    let (mut app, controls) = app();
    app.update();
    let probe = controls.current();
    let target = snapshot(&app);
    let targets = rendered_targets(&app);
    assert_target_groups(&probe, &targets);
    let group = target_group(&probe, target);

    app.run_shutdown();
    for id in target.textures {
        assert!(probe.destroyed_textures.lock().unwrap().contains(&id));
    }
    for id in target.views {
        assert!(probe.destroyed_views.lock().unwrap().contains(&id));
    }
    drop(app);
    assert!(probe.destroyed_bind_groups.lock().unwrap().contains(&group));
}

#[test]
fn recovery_rebuilds_target_and_binding_in_a_new_device_generation() {
    let (mut app, controls) = app();
    app.update();
    let old_probe = controls.current();
    let old_target = snapshot(&app);
    let old_group = target_group(&old_probe, old_target);
    let passes_before = render(&app)
        .resource::<RenderFrameStats>()
        .lighting_gpu_passes_recorded;
    assert_eq!(generation(&app), 0);

    controls.lose_current();
    for _ in 0..8 {
        app.update();
        if generation(&app) == 1
            && !app.world().resource::<DeviceRecoveryStatus>().recovering
            && render(&app)
                .resource::<RenderFrameStats>()
                .lighting_gpu_passes_recorded
                > passes_before
        {
            break;
        }
    }

    assert_eq!(generation(&app), 1);
    let status = app.world().resource::<DeviceRecoveryStatus>();
    assert!(!status.recovering);
    assert_eq!(
        status.last_report.expect("successful recovery").generation,
        1
    );
    let replacement = controls.current();
    assert!(!Arc::ptr_eq(&old_probe, &replacement));
    assert_eq!(controls.devices.lock().unwrap().len(), 2);

    let recovered = snapshot(&app);
    assert_target_descriptors(&replacement, recovered, INITIAL);
    let targets = rendered_targets(&app);
    assert_eq!(targets[0], recovered);
    assert_eq!(
        targets.len(),
        2,
        "the replacement device rebuilds the canonical target and the routed view target"
    );
    assert_target_groups(&replacement, &targets);
    let recovered_group = target_group(&replacement, recovered);
    app.update();
    assert_target_groups(&replacement, &targets);
    assert_eq!(target_group(&replacement, recovered), recovered_group);

    assert!(
        old_target.textures.iter().all(|id| !old_probe
            .destroyed_textures
            .lock()
            .unwrap()
            .contains(id)),
        "lost-generation target ids are abandoned, not destroyed through the replacement"
    );
    assert!(
        !old_probe
            .destroyed_bind_groups
            .lock()
            .unwrap()
            .contains(&old_group),
        "lost-generation bind groups are not destroyed through another device generation"
    );
}
