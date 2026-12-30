//! Real-device evidence for the **window presentation path**.
//!
//! `pkg/prism_render_app/src/presentation.rs` drives a frame through
//! [`WindowRenderTargets::drive_with_surface_views`](super::WindowRenderTargets::drive_with_surface_views)
//! instead of the offscreen frame path. That branch is where the light-cull
//! fallback counter is read back one frame late (commit `d3627f9ff9`), and it is
//! also where the AOV capture deliberately *does not* run (design §11: AOV
//! coverage is a property of the offscreen/graph path, not of composite-and-present).
//! Both of those are claims about production code that only a real device can
//! confirm, so this module drives the production [`PrismRenderPlugin`] with a
//! real Metal adapter and observes:
//!
//! 1. the forward+ cull pass **dispatches on the window frame** — the punctual
//!    count is above [`LIGHT_CULL_TOKEN_CAP`] and the frame that recorded the
//!    pass is the one the window presented,
//! 2. that frame's fallback counter is visible to the host **one frame later** as
//!    `Some(0)` — a real number, read back from a real GPU copy, not "non-`None`",
//! 3. the window path never captures an AOV: [`AovStatus`] stays `Idle` on every
//!    frame and no file is created.
//!
//! ## Why there is no OS window
//!
//! The window path only needs a [`Surface`]; it never touches a window handle
//! itself. [`WindowlessSurface`] is the double the multiview Ember fixture
//! already uses (`particle/multiview_ember_gpu.rs`): a real device texture
//! wrapped in the RHI surface interface, presented into nothing. Everything
//! downstream of the surface — the swapchain image, the composite, the cull, the
//! readback — is the production code path on real hardware. The one thing that
//! is *not* exercised is the platform compositor handoff, which cannot be
//! observed from a test anyway.
//!
//! [`AovStatus`]: crate::aov::export::AovStatus
//! [`Surface`]: prism_render_driver::Surface
//! [`LIGHT_CULL_TOKEN_CAP`]: crate::lighting_gpu::LIGHT_CULL_TOKEN_CAP

use std::sync::Arc;

use prism_app::App;
use prism_asset::{AssetId, Assets};
use prism_math::{Aabb3, Frustum, Mat4, Plane, Vec3};
use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};
use prism_render_architecture::geometry::{
    GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
};
use prism_render_architecture::gpu_scene::SceneHandle;
use prism_render_architecture::lighting::contract::ChangeFields;
use prism_render_architecture::lighting::{
    LightClass, LightClassification, LightEmission, LightGeometry, LightMobility, LightRecord,
    LightUnit,
};
use prism_render_driver as rhi;
use prism_render_driver::{
    Adapter, DeviceDescriptor, DeviceError, FrameSync, Instance, RenderDevice,
    RequestAdapterOptions, SurfaceConfig, SurfaceError, SurfaceImage, TextureFormat, TextureUsages,
    TextureViewDescriptor,
};
use prism_render_driver_wgpu::{
    require_hardware_gpu, AdapterEvidence, WgpuAdapter, WgpuDevice, WgpuInstance, WgpuQueue,
};
use prism_render_material::{
    fallback_material_record, BuiltinProgram, ClosureKind, DynamicChannels, GpuSurfaceParameters,
    MaterialExecutionTables, ShadingPlan,
};
use prism_render_visibility::{
    GeometryLod, GeometryLodChain, GpuRenderWorkItem, RenderPassMask, VisibilityStageMask,
    WorkSortKey,
};
use prism_transform::GlobalTransform;

use crate::aov::export::{AovCapture, AovStatus};
use crate::label::RenderApp;
use crate::lighting_gpu::LIGHT_CULL_TOKEN_CAP;
use crate::visibility::{
    sync_scene, LocalBounds, PrismCamera, PrismFrustum, PrismRenderScene, PrismRenderable,
    PrismViewVisibility, PrismVisibilityPlugin,
};
use crate::{
    ExtractedLightingInputs, LightingLightScene, LightingSceneInputs, LightingSurfaceInput,
    PrismRenderPlugin, RenderAppConfig, RenderFrameStats, RenderMaterials, RenderRuntimeResource,
    RenderViewport, SceneRegistry, VisibilityWorkList,
};

use super::{WindowFrameStatus, WindowId, WindowRenderRequests, WindowRenderTargets};

/// The window's pixel extent. Eight by eight is one light-cull tile, which is
/// what makes "no tile exceeded its token budget" a single, checkable number.
const WINDOW_EXTENT: u32 = 8;

/// The single window this fixture attaches.
const WINDOW: WindowId = WindowId(1);

/// Frames the loop may spend before the material residency publishes and the
/// composite admits a Lit frame at all.
const FRAME_BUDGET: usize = 16;

/// The punctual count the cull must see. One over the cap is exactly the
/// boundary the acceptance test uses: at the cap the pass must not exist, above
/// it the pass must exist.
const PUNCTUALS: u32 = LIGHT_CULL_TOKEN_CAP + 1;

// ---------------------------------------------------------------------------
// A windowless surface: a real device texture behind the RHI surface interface
// ---------------------------------------------------------------------------

/// The production wgpu instance with its surface type swapped for a headless one.
///
/// `WgpuInstance::create_surface` needs a real window handle, so the window path
/// could not be driven without an OS window. Only that one associated type and
/// method differ; adapters, device bring-up, and the queue are the shipped ones.
struct PresentationInstance(WgpuInstance);

impl Instance for PresentationInstance {
    type Adapter = WgpuAdapter;
    type Device = WgpuDevice;
    type Queue = WgpuQueue;
    type Surface = WindowlessSurface;

    fn enumerate_adapters(&self) -> Vec<WgpuAdapter> {
        <WgpuInstance as Instance>::enumerate_adapters(&self.0)
            .into_iter()
            .filter(|adapter| AdapterEvidence::from_info(adapter.info()).is_hardware())
            .collect()
    }

    fn request_adapter(&self, options: &RequestAdapterOptions) -> Option<WgpuAdapter> {
        // A software fallback would make every observation below meaningless.
        if options.force_fallback {
            return None;
        }
        self.enumerate_adapters().into_iter().next()
    }

    fn request_adapter_for_surface(
        &self,
        options: &RequestAdapterOptions,
        _surface: &WindowlessSurface,
    ) -> Option<WgpuAdapter> {
        self.request_adapter(options)
    }

    fn create_device(
        &self,
        adapter: &WgpuAdapter,
        descriptor: &DeviceDescriptor,
    ) -> Result<(WgpuDevice, WgpuQueue), DeviceError> {
        <WgpuInstance as Instance>::create_device(&self.0, adapter, descriptor)
    }

    fn create_surface<W>(
        &self,
        _window: Arc<W>,
        _device: &WgpuDevice,
        _queue: &WgpuQueue,
    ) -> Result<WindowlessSurface, SurfaceError>
    where
        W: raw_window_handle::HasWindowHandle
            + raw_window_handle::HasDisplayHandle
            + Send
            + Sync
            + 'static,
    {
        Err(SurfaceError::Unsupported)
    }
}

/// A [`Surface`](rhi::Surface) backed by a device texture instead of a swapchain.
///
/// Identical in shape to the multiview fixture's surface: `configure` allocates
/// one `RENDER_ATTACHMENT | COPY_SRC` texture, `acquire` hands it back every
/// frame, and `present` is a no-op because there is no compositor to hand off
/// to. The GPU work is real; only the handoff is not.
struct WindowlessSurface {
    device: WgpuDevice,
    image: Option<SurfaceImage>,
}

impl WindowlessSurface {
    fn new(device: WgpuDevice) -> Self {
        Self {
            device,
            image: None,
        }
    }

    fn release(&mut self) {
        if let Some(image) = self.image.take() {
            self.device.destroy_texture_view(image.view);
            self.device.destroy_texture(image.texture);
        }
    }
}

impl rhi::Surface for WindowlessSurface {
    type Frame = SurfaceImage;

    fn capabilities(&self) -> rhi::SurfaceCapabilities {
        rhi::SurfaceCapabilities {
            formats: vec![TextureFormat::Rgba8Unorm],
            present_modes: vec![rhi::PresentMode::Fifo],
            alpha_modes: vec![rhi::CompositeAlphaMode::Auto],
        }
    }

    fn configure(&mut self, config: &SurfaceConfig) -> Result<(), SurfaceError> {
        self.release();
        let size = rhi::Extent3d::new_2d(config.width, config.height);
        let texture = self.device.create_texture(&rhi::TextureDescriptor::new_2d(
            size,
            config.format,
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ));
        let view = self
            .device
            .create_texture_view(texture, &TextureViewDescriptor::default());
        self.image = Some(SurfaceImage {
            texture,
            view,
            format: config.format,
            size,
        });
        Ok(())
    }

    fn acquire(&self) -> Result<SurfaceImage, SurfaceError> {
        self.image.ok_or(SurfaceError::Outdated)
    }

    fn image(&self, frame: &SurfaceImage) -> SurfaceImage {
        *frame
    }

    fn discard(&self, _frame: SurfaceImage) {}

    fn present(&self, _frame: SurfaceImage) -> Result<(), SurfaceError> {
        Ok(())
    }

    fn size(&self) -> rhi::Extent3d {
        self.image
            .map_or(rhi::Extent3d::new_2d(0, 0), |image| image.size)
    }
}

impl Drop for WindowlessSurface {
    fn drop(&mut self) {
        self.release();
    }
}

/// `FrameSync` is a plugin bound on the queue; assert the shipped queue still
/// satisfies it through the wrapper instead of discovering it at the call site.
const _: fn() = || {
    fn assert_frame_sync<T: FrameSync>() {}
    assert_frame_sync::<WgpuQueue>();
};

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

/// A unique scratch directory so parallel invocations cannot collide.
fn scratch(label: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    std::env::temp_dir().join(format!("prism-window-path-{label}-{nonce}"))
}

fn broad_frustum() -> PrismFrustum {
    PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, 10.0),
        Plane::new(-Vec3::X, 10.0),
        Plane::new(Vec3::Y, 10.0),
        Plane::new(-Vec3::Y, 10.0),
        Plane::new(Vec3::Z, 10.0),
        Plane::new(-Vec3::Z, 10.0),
    ]))
}

/// Whether this machine exposes a physical adapter.
fn hardware_adapter_available() -> bool {
    let instance = WgpuInstance::new();
    <WgpuInstance as Instance>::enumerate_adapters(&instance)
        .iter()
        .any(|adapter| {
            matches!(
                adapter.info().device_type,
                rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
            )
        })
}

/// Skips when there is no physical adapter, and fails when the run demanded one.
fn skip_without_hardware() -> bool {
    if hardware_adapter_available() {
        return false;
    }
    assert!(
        !require_hardware_gpu(),
        "PRISM_REQUIRE_GPU=1 but no hardware adapter was found"
    );
    eprintln!("SKIPPED window presentation path evidence: no hardware adapter");
    true
}

/// The smallest real scene the composite admits: one quad, one Lit material, one
/// camera, one directional light, and [`PUNCTUALS`] point lights.
///
/// Returns the material row index the lighting plan maps the surface to.
fn scene_fixture(app: &mut App) -> u32 {
    let mesh = Mesh::new(rhi::PrimitiveTopology::TriangleList)
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Position", rhi::VertexFormat::Float32x3, 0),
            VertexAttributeValues::Float32x3(vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ]),
        )
        .expect("positions fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Normal", rhi::VertexFormat::Float32x3, 1),
            VertexAttributeValues::Float32x3(vec![[0.0, 0.0, 1.0]; 4]),
        )
        .expect("normals fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Uv", rhi::VertexFormat::Float32x2, 2),
            VertexAttributeValues::Float32x2(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        )
        .expect("UVs fit")
        .indexed(Indices::Uint16(vec![0, 1, 2, 0, 2, 3]));
    let mut meshes = Assets::new();
    let mesh_id: AssetId<Mesh> = meshes.insert(mesh).id();
    app.world_mut().insert_resource(meshes);

    let geometry = crate::visibility::GeometryHandle::new(1, 1);
    let material = app
        .sub_app_mut(RenderApp)
        .expect("the native render sub-app")
        .world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .allocate()
        .expect("the native material fixture allocates a stable handle");
    let mut record = fallback_material_record(material, 1);
    record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Lit);
    record.closure_mask = 1 << ClosureKind::Diffuse as u32;
    record.surface = GpuSurfaceParameters {
        base_color: [1.0; 4],
        ..GpuSurfaceParameters::default()
    };
    {
        let scene = app.world_mut().resource_mut::<PrismRenderScene>();
        scene.insert_geometry(GeometryLodChain {
            geometry,
            lods: vec![GeometryLod {
                level: 0,
                screen_error: 0.0,
                resident: true,
                fallback: true,
            }],
        });
        scene
            .publish_material_bundle(
                record,
                DynamicChannels::NONE,
                MaterialExecutionTables::builtin(),
            )
            .expect("the builtin Lit material bundle publishes");
    }

    let camera = PrismCamera::new(Mat4::IDENTITY, [0, 0, WINDOW_EXTENT, WINDOW_EXTENT]);
    app.world_mut()
        .spawn((camera, broad_frustum(), GlobalTransform::IDENTITY));
    let instance = app.world_mut().spawn((
        PrismRenderable::new(geometry, material),
        LocalBounds(Aabb3::from_center_half_extents(
            Vec3::ZERO,
            Vec3::splat(0.5),
        )),
        GlobalTransform::IDENTITY,
        PrismViewVisibility::default(),
    ));
    sync_scene(app.world_mut());
    let scene_handle: SceneHandle = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(instance)
        .expect("the renderable receives a stable native scene identity");

    let render = app
        .sub_app_mut(RenderApp)
        .expect("the native render sub-app");
    render
        .world
        .resource_mut::<SceneRegistry>()
        .insert_geometry(GeometryRecord {
            handle: geometry,
            revision: 1,
            vertex_buffer_class: 5,
            index_buffer_class: 0,
            primitive_start: 0,
            primitive_count: 1,
            lods: vec![GeometryLodRecord {
                level: 0,
                primitive_kind: GeometryPrimitiveKind::Indexed,
                element_count: 6,
                first_element: 0,
                base_vertex: 0,
                vertex_count: 4,
                screen_error: 0.0,
                resident: true,
                fallback: false,
            }],
        });
    render
        .world
        .resource_mut::<SceneRegistry>()
        .bind_geometry_mesh(geometry, mesh_id);
    render
        .world
        .resource_mut::<VisibilityWorkList>()
        .set(vec![GpuRenderWorkItem {
            scene: scene_handle,
            geometry,
            material,
            lod_or_cluster: 0,
            pass_mask: RenderPassMask::OPAQUE,
            visibility_stages: VisibilityStageMask::EARLY,
            sort_key: WorkSortKey::new(0, 0, 0, 0, 3),
        }]);

    // The lighting authority: the same "one directional + N point" shape the
    // offscreen range fixture uses, so the cull decision is comparable.
    app.world_mut()
        .insert_resource(LightingLightScene::default());
    {
        let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
        inputs.surfaces = vec![LightingSurfaceInput {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [1.0; 3],
            ambient: [0.0; 3],
        }];
        inputs.surface_material_indices = vec![material.index];
        inputs.gi_candidates = vec![Vec::new()];
        inputs.mark_changed(1, ChangeFields::LIGHTING);
    }
    {
        let lights = app.world_mut().resource_mut::<LightingLightScene>();
        lights
            .scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Directional,
                        mobility: LightMobility::Static,
                    },
                    LightEmission::new([0.5; 3], 1.0, LightUnit::Lux),
                    LightGeometry::Directional {
                        direction: [0.0, 0.0, -1.0],
                    },
                ),
                1,
            )
            .expect("the fixture directional light inserts");
        for index in 0..PUNCTUALS {
            let angle = index as f32 * 0.7;
            let radius = 1.0 + (index % 8) as f32 * 0.75;
            lights
                .scene
                .insert(
                    LightRecord::new(
                        LightClassification {
                            class: LightClass::Point,
                            mobility: LightMobility::Static,
                        },
                        LightEmission::new([1.0; 3], 1.0, LightUnit::Candela),
                        LightGeometry::Point {
                            position: [
                                radius * angle.cos(),
                                radius * angle.sin(),
                                0.5 + (index % 4) as f32 * 0.25,
                            ],
                            radius: 0.1,
                            range: 3.0,
                        },
                    ),
                    100 + u64::from(index),
                )
                .expect("the fixture punctual light inserts");
        }
    }

    material.index
}

/// The production app with one window attached to a [`WindowlessSurface`].
fn evidence_app(aov_output: Option<&std::path::Path>) -> App {
    let extent = rhi::Extent3d::new_2d(WINDOW_EXTENT, WINDOW_EXTENT);
    let mut app = App::new();
    let plugin = PrismRenderPlugin::with_config(
        PresentationInstance(WgpuInstance::new()),
        RenderAppConfig::new(extent).with_max_frames_in_flight(2),
    );
    let plugin = match aov_output {
        Some(path) => plugin.with_aov_output(path),
        None => plugin,
    };
    app.add_plugins(plugin);
    app.add_plugins(PrismVisibilityPlugin);
    scene_fixture(&mut app);

    // Attaching the window is what makes the next frame take the presentation
    // branch: `render_outputs()` answers `Some` and every `PrismCamera` in this
    // crate extracts with `RenderTarget::PrimaryWindow`.
    let mut requests = WindowRenderRequests::<PresentationInstance>::default();
    requests.attach_factory(WINDOW, RenderViewport::from_extent(extent), |runtime| {
        Ok(WindowlessSurface::new(runtime.device().clone()))
    });
    assert!(
        requests.render_outputs().is_some(),
        "the fixture must actually enable the window path"
    );
    app.insert_resource(requests);
    app
}

// ---------------------------------------------------------------------------
// Observations
// ---------------------------------------------------------------------------

fn runtime_device_wait(app: &App) -> bool {
    app.get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .resource::<RenderRuntimeResource<PresentationInstance>>()
        .runtime()
        .wait_idle()
}

fn poll_device(app: &App) {
    app.get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .resource::<RenderRuntimeResource<PresentationInstance>>()
        .runtime()
        .device()
        .poll_wait();
}

fn stats(app: &App) -> &RenderFrameStats {
    app.get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .resource::<RenderFrameStats>()
}

fn window_status(app: &App) -> Option<WindowFrameStatus> {
    app.get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .resource::<WindowRenderTargets<PresentationInstance>>()
        .status(WINDOW)
        .cloned()
}

// ---------------------------------------------------------------------------
// Evidence 1+2: the cull dispatches on the window frame, its fallback counter
// comes back a frame later, and the numbers are real
// ---------------------------------------------------------------------------

/// The window path must run the forward+ cull and publish its fallback counter.
///
/// Three separate things are observed, and each one is the thing it names:
///
/// * the frame the cull was recorded on is the frame the *window presented*
///   (window status `Presented` + `outcome == Presented` + exactly one submitted
///   frame in the same update), so the pass cannot have come from another path,
/// * the recorded pass delta is strictly positive while
///   `ExtractedLightingInputs` carries `LIGHT_CULL_TOKEN_CAP + 1` punctual lights,
/// * after one completed copy and one more submitted frame,
///   `light_cull_overflow_tiles` is `Some(0)` — the GPU-written number, read
///   back through `request_light_cull_overflow_readback` /
///   `poll_light_cull_overflow` on the presentation path.
#[test]
fn window_path_records_the_cull_dispatch_and_reads_the_fallback_counter() {
    if skip_without_hardware() {
        return;
    }
    let mut app = evidence_app(None);

    // The surface does not exist before the first drive, so the window's
    // negotiated configuration is observed once a frame has run.
    assert!(
        app.get_sub_app(RenderApp)
            .expect("render sub-app")
            .world
            .resource::<WindowRenderTargets<PresentationInstance>>()
            .surface_config(WINDOW)
            .is_none(),
        "a window that was never driven cannot have a surface configuration"
    );

    let mut cull_frame: Option<(u64, u64)> = None;
    for _ in 0..FRAME_BUDGET {
        poll_device(&app);
        let passes_before = stats(&app).light_cull_passes_recorded;
        let submitted_before = stats(&app).frames_submitted;
        app.update();
        let passes_after = stats(&app).light_cull_passes_recorded;
        let delta = passes_after - passes_before;
        let submitted_delta = stats(&app).frames_submitted - submitted_before;
        eprintln!(
            "window frame: cull passes +{delta}, submitted +{submitted_delta}, status {:?}",
            window_status(&app),
        );
        if delta == 0 {
            continue;
        }
        // The pass is attributed to the presentation frame, not to some other
        // path that happened to record it in the same update.
        let submission = match window_status(&app) {
            Some(WindowFrameStatus::Presented { submission }) => submission,
            other => panic!("the cull frame must be the frame the window presented, got {other:?}"),
        };
        assert!(
            submission > submitted_before,
            "the presented submission {submission} must be newer than the previously \
             submitted frame {submitted_before}"
        );
        eprintln!(
            "window cull frame: submission {submission}, cull passes {delta}, overflow {:?}",
            stats(&app).light_cull_overflow_tiles,
        );
        assert_eq!(
            submitted_delta, 1,
            "a presented window frame submits exactly once"
        );
        assert_eq!(
            stats(&app).execution_trace.outcome,
            crate::systems::FrameExecutionOutcome::Presented,
            "the presentation branch is what executed this frame"
        );
        cull_frame = Some((delta, passes_after));
        break;
    }
    // The negotiated surface has to be the headless texture we handed in, at the
    // window extent: that is the size and format every number above is about.
    {
        let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
        let windows = world.resource::<WindowRenderTargets<PresentationInstance>>();
        assert_eq!(windows.len(), 1, "exactly one window is attached");
        let config = windows
            .surface_config(WINDOW)
            .expect("the driven window negotiates a surface configuration");
        eprintln!(
            "window surface: {}x{} {:?} {:?} {:?}",
            config.width, config.height, config.format, config.present_mode, config.alpha_mode,
        );
        assert_eq!(
            (config.width, config.height),
            (WINDOW_EXTENT, WINDOW_EXTENT),
            "the surface must be the window extent"
        );
        assert_eq!(
            config.format,
            TextureFormat::Rgba8Unorm,
            "the presentation target is the windowless surface's only format"
        );
        assert_eq!(
            windows
                .target(WINDOW)
                .expect("the window owns a target")
                .viewport(),
            RenderViewport::new(WINDOW_EXTENT, WINDOW_EXTENT),
            "the window target must be the surface extent"
        );
    }
    let (delta, total) = cull_frame.expect(
        "the window path must dispatch the forward+ cull above the token cap; \
         it never recorded a pass in the whole frame budget",
    );
    assert!(
        delta > 0,
        "the presentation frame recorded no cull pass (total {total})"
    );

    // The cull decision saw more lights than one tile can hold in one list.
    {
        let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
        let extracted = world.resource::<ExtractedLightingInputs>();
        assert_eq!(
            extracted.punctuals.len() as u32,
            PUNCTUALS,
            "the fixture must publish every punctual light to the render world"
        );
        assert!(
            extracted.punctuals.len() > LIGHT_CULL_TOKEN_CAP as usize,
            "the cull only exists above the cap, but the frame carries {} lights",
            extracted.punctuals.len()
        );
    }
    assert!(
        stats(&app).light_cull_area_epsilon > 0.0,
        "a frame that dispatched the cull must publish the area epsilon too"
    );

    // The counter is a GPU-written buffer: one completed copy, then one more
    // submitted frame before the host may see it.
    assert!(
        runtime_device_wait(&app),
        "the cull counter copy must complete before it can be polled"
    );
    app.update();
    let overflow = stats(&app).light_cull_overflow_tiles;
    eprintln!(
        "window frame after the copy: overflow {overflow:?}, cull passes {}",
        stats(&app).light_cull_passes_recorded
    );
    assert_eq!(
        overflow,
        Some(0),
        "the paginated cull must report a real count for the window frame; \
         `None` means the host never saw the counter at all"
    );
}

// ---------------------------------------------------------------------------
// Evidence 3: the window path never captures an AOV
// ---------------------------------------------------------------------------

/// A plugin configured *with* AOV output must not export anything from a window
/// frame.
///
/// Design §11 makes AOV coverage a property of the offscreen/graph path: the
/// window composite passes `None` for the capture, and none of `begin_frame`,
/// `after_submit`, or `poll` is reachable from the presentation branch. The
/// observable consequence is that the status stays `Idle` on every frame and no
/// file exists afterwards — checked by reading the resource each frame *and* by
/// looking at the directory, so a silent partial write cannot pass.
#[test]
fn window_path_never_captures_an_aov_and_never_writes_a_file() {
    if skip_without_hardware() {
        return;
    }
    let root = scratch("window-aov");
    let output = root.join("frame.aov.exr");
    let mut app = evidence_app(Some(&output));

    let mut submitted = 0_u64;
    let mut presented = 0_usize;
    for frame in 0..FRAME_BUDGET {
        poll_device(&app);
        app.update();
        let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
        let capture = world
            .get_resource::<AovCapture>()
            .expect("a plugin configured with AOV output installs capture state");
        eprintln!(
            "window aov frame {frame}: submitted {}, captures {}, pending {}, status {:?}, skip {:?}",
            world.resource::<RenderFrameStats>().frames_submitted,
            capture.captures(),
            capture.is_pending(),
            capture.status(),
            capture.last_skip(),
        );
        // Observed on every single frame, not just the last one: the window path
        // has no route to the capture, so it can never move out of `Idle`.
        assert_eq!(
            capture.status(),
            &AovStatus::Idle,
            "the window presentation path must not begin, submit, or poll a capture"
        );
        assert_eq!(
            capture.captures(),
            0,
            "the window presentation path must never record a captured frame"
        );
        assert!(
            !capture.is_pending(),
            "the window presentation path must never queue a capture"
        );
        assert!(
            !output.exists(),
            "no capture file may appear while only window frames run: {output:?}"
        );
        submitted = world.resource::<RenderFrameStats>().frames_submitted;
        if matches!(
            window_status(&app),
            Some(WindowFrameStatus::Presented { .. })
        ) {
            presented += 1;
        }
        if submitted > 0 && presented > 0 {
            break;
        }
    }
    assert!(
        submitted > 0 && presented > 0,
        "the negative result only means something if the window path really presented frames \
         (submitted {submitted}, presented {presented})"
    );

    // Let the deferred machinery run out: a capture that was only late would
    // land on one of these frames.
    for _ in 0..3 {
        assert!(runtime_device_wait(&app), "the device drains");
        app.update();
        let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
        let capture = world
            .get_resource::<AovCapture>()
            .expect("capture state stays installed");
        assert_eq!(capture.status(), &AovStatus::Idle);
        assert_eq!(capture.captures(), 0);
    }

    // Both the named output and the directory around it must be untouched.
    assert!(
        !output.exists(),
        "the window path wrote an AOV file at {output:?}"
    );
    assert!(
        root.is_dir(),
        "the capture output directory is created when capture state is installed, \
         so a missing directory would mean the switch never reached the render world"
    );
    let entries = std::fs::read_dir(&root).map_or(0, |dir| dir.count());
    assert_eq!(
        entries, 0,
        "the capture directory must stay empty, found {entries} entries in {root:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}
