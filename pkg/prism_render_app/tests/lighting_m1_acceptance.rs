//! M1 acceptance coverage for the offscreen HDR/GBuffer target and lighting binding lifecycle.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use prism_app::App;
use prism_ecs::world::World;
use prism_render_app::{
    DeviceRecoveryStatus, PrismRenderPlugin, RenderApp, RenderAppConfig, RenderFrameStats,
    RenderIntent, RenderRuntimeResource, RenderTarget, RenderViewport,
};
use prism_render_driver as rhi;
use prism_render_driver::{FrameSync, Instance, RenderDevice, RenderQueue};
use prism_render_driver_null::{NullAdapter, NullDevice, NullInstance, NullQueue, NullSurface};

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
            viewport: target.viewport(),
        }
    }

    fn composite_views(self) -> [rhi::TextureViewId; 7] {
        [
            self.views[1],
            self.views[2],
            self.views[3],
            self.views[4],
            self.views[5],
            self.views[6],
            self.views[0],
        ]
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
    (app, controls)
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
        assert_eq!(
            descriptor.usage,
            if index == 5 {
                rhi::TextureUsages::RENDER_ATTACHMENT
            } else if index == 0 {
                color_usage | rhi::TextureUsages::STORAGE_BINDING
            } else {
                color_usage
            },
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

fn assert_target_group(descriptor: &rhi::BindGroupDescriptor, target: TargetSnapshot) {
    let bound = descriptor
        .entries
        .iter()
        .map(|entry| match entry.resource {
            rhi::BindingResource::TextureView(view) => (entry.binding, view),
            ref other => panic!(
                "target binding {} is not a texture view: {other:?}",
                entry.binding
            ),
        })
        .collect::<Vec<_>>();
    assert_eq!(
        bound,
        target
            .composite_views()
            .into_iter()
            .enumerate()
            .map(|(binding, view)| (binding as u32, view))
            .collect::<Vec<_>>()
    );
}

#[test]
fn creates_hdr_depth_and_compact_gbuffer_planes() {
    let (mut app, controls) = app();
    let initial = snapshot(&app);
    assert_eq!(initial.viewport, RenderViewport::from_extent(INITIAL));
    assert_eq!(
        initial
            .textures
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        6
    );
    assert_eq!(
        initial
            .views
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        6
    );
    assert_target_descriptors(&controls.current(), initial, INITIAL);

    app.update();
    let stats = render(&app).resource::<RenderFrameStats>();
    assert!(stats.lighting_gpu_passes_recorded > 0);
    let groups = controls.current().target_groups();
    assert_eq!(groups.len(), 1);
    assert_target_group(&groups[0].1, initial);
}

#[test]
fn resize_replaces_target_and_retires_target_specific_binding() {
    let (mut app, controls) = app();
    app.update();
    let probe = controls.current();
    let initial = snapshot(&app);
    let initial_groups = probe.target_groups();
    assert_eq!(initial_groups.len(), 1);
    let initial_group = initial_groups[0].0;

    app.update();
    assert_eq!(
        probe.target_groups().len(),
        1,
        "stable frame reuses binding"
    );
    *app.world_mut().resource_mut::<RenderIntent>() = RenderIntent::from_extent(INITIAL);
    app.update();
    assert_eq!(snapshot(&app), initial, "same-size intent is a no-op");
    assert_eq!(probe.target_groups().len(), 1);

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
    let groups = probe.target_groups();
    assert_eq!(groups.len(), 2, "resize creates one replacement binding");
    assert_target_group(
        &groups
            .iter()
            .find(|(id, _)| *id != initial_group)
            .unwrap()
            .1,
        resized,
    );

    app.update();
    assert_eq!(
        probe.target_groups().len(),
        2,
        "replacement binding is reused"
    );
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
    let group = probe.target_groups().into_iter().next().unwrap().0;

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
    let old_group = old_probe.target_groups().into_iter().next().unwrap().0;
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
    let groups = replacement.target_groups();
    assert_eq!(groups.len(), 1);
    assert_target_group(&groups[0].1, recovered);
    app.update();
    assert_eq!(replacement.target_groups().len(), 1);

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
