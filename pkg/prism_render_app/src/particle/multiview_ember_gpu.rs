//! Real compiled Ember execution through the production multi-window driver.
//! Only the OS swapchain is replaced: acquisition supplies a real Wgpu texture,
//! and the real device/queue execute every compute, raster and present pass.

use super::*;
use crate::presentation::{
    SurfaceViewDriveContext, WindowFrameStatus, WindowId, WindowRenderQueues, WindowRenderRequests,
    WindowRenderTargets,
};
use crate::surface_view_frame::{SurfaceViewQueue, SurfaceViewQueues};
use crate::surface_view_targets::{SurfaceViewOutput, SurfaceViewTargetKey, SurfaceViewTargets};
use crate::{RenderFrameStats, RenderViewport};
use prism_render_architecture::particle::{
    attributes::AttributeSemantic,
    authoring::{RendererConfig, RendererConfigId, SerializationFormat, ShadingSettings},
    compiler::{compile_with_data_interfaces, StageModule},
    graph::{GraphIr, PlatformProfile, StageIr},
    modules::{CodegenCtx, EmberModule, ResourceDecl, StageKind},
    EmberShadingModel, IterationDomain,
};
use prism_render_driver::{
    Adapter, BufferDescriptor, CompositeAlphaMode, DeviceDescriptor, DeviceError, PresentMode,
    RequestAdapterOptions, Surface, SurfaceCapabilities, SurfaceConfig, SurfaceError, SurfaceImage,
    TextureDescriptor, TextureFormat, TextureUsages, TextureViewDescriptor,
};
use prism_render_driver_wgpu::{AdapterEvidence, WgpuAdapter};
use prism_render_runtime::RenderRuntime;

/// Restrict the runtime to a physical adapter, retaining its ordinary Wgpu
/// device/queue. Surface creation uses attach_factory, never dummy OS handles.
struct OffscreenInstance(WgpuInstance);

impl Instance for OffscreenInstance {
    type Adapter = WgpuAdapter;
    type Device = WgpuDevice;
    type Queue = ObservedQueue;
    type Surface = OffscreenSurface;

    fn enumerate_adapters(&self) -> Vec<WgpuAdapter> {
        <WgpuInstance as Instance>::enumerate_adapters(&self.0)
            .into_iter()
            .filter(|adapter| AdapterEvidence::from_info(adapter.info()).is_hardware())
            .collect()
    }

    fn request_adapter(&self, options: &RequestAdapterOptions) -> Option<WgpuAdapter> {
        if options.force_fallback {
            return None;
        }
        self.enumerate_adapters().into_iter().next()
    }

    fn request_adapter_for_surface(
        &self,
        options: &RequestAdapterOptions,
        _surface: &OffscreenSurface,
    ) -> Option<WgpuAdapter> {
        self.request_adapter(options)
    }

    fn create_device(
        &self,
        adapter: &WgpuAdapter,
        _descriptor: &DeviceDescriptor,
    ) -> Result<(WgpuDevice, ObservedQueue), DeviceError> {
        // Use the backend's full bring-up so supported `IMMEDIATES` is
        // actually enabled; the frozen RHI feature set deliberately does not
        // expose this backend-specific shader ABI bit.
        let (device, inner) = self
            .0
            .create_device(adapter.wgpu_adapter())
            .map_err(|error| DeviceError::Request(error.to_string()))?;
        Ok((
            device,
            ObservedQueue {
                inner,
                submissions: Mutex::new(Submissions::default()),
                waits: AtomicUsize::new(0),
            },
        ))
    }

    fn create_surface<W>(
        &self,
        _window: Arc<W>,
        _device: &WgpuDevice,
        _queue: &ObservedQueue,
    ) -> Result<OffscreenSurface, SurfaceError>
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

struct OffscreenSurface {
    device: WgpuDevice,
    image: Option<SurfaceImage>,
}

impl OffscreenSurface {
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

impl Surface for OffscreenSurface {
    type Frame = SurfaceImage;

    fn capabilities(&self) -> SurfaceCapabilities {
        SurfaceCapabilities {
            formats: vec![TextureFormat::Rgba8Unorm],
            present_modes: vec![PresentMode::Fifo],
            alpha_modes: vec![CompositeAlphaMode::Auto],
        }
    }

    fn configure(&mut self, config: &SurfaceConfig) -> Result<(), SurfaceError> {
        // The production driver proves idle before reconfiguration/removal.
        self.release();
        let size = Extent3d::new_2d(config.width, config.height);
        let texture = self.device.create_texture(&TextureDescriptor::new_2d(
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
        // GPU presentation rendering is real; native compositor handoff is not
        // part of this acceptance test and deliberately requires no OS window.
        Ok(())
    }

    fn size(&self) -> Extent3d {
        self.image
            .map_or(Extent3d::new_2d(0, 0), |image| image.size)
    }
}

impl Drop for OffscreenSurface {
    fn drop(&mut self) {
        self.release();
    }
}

const EXECUTIONS: ResourceDecl = ResourceDecl::storage_rw("multioutput_execution_count", 2, 0);

/// Compiled by the real Ember compiler, not a hand-authored CompiledGraph.
/// Exactly one invocation is admitted by the compiler's dispatch-count guard.
struct CountExecution;

impl EmberModule for CountExecution {
    fn stage(&self) -> StageKind {
        StageKind::Update
    }

    fn required_attributes(&self) -> &[AttributeSemantic] {
        &[]
    }

    fn resources(&self) -> &[ResourceDecl] {
        &[EXECUTIONS]
    }

    fn emit_wesl(&self, ctx: &mut CodegenCtx) {
        ctx.declare_binding(EXECUTIONS);
        ctx.push_fragment("multioutput_execution_count[0] = multioutput_execution_count[0] + 1u;");
    }
}

fn counter_asset() -> EmberAsset {
    EmberAsset {
        format_version: 1,
        graph: GraphAssetRef(1),
        params: Vec::new(),
        renderer_config: RendererConfig {
            id: RendererConfigId(0),
            kind: prism_render_architecture::particle::authoring::RendererKind::Sprite,
            writes_motion_vectors: false,
        },
        shading: ShadingSettings {
            model: EmberShadingModel::Unlit,
            receive_shadows: false,
            cast_shadows: false,
        },
        format: SerializationFormat::Binary,
    }
}

fn camera_key(id: WindowId, surface: &SurfaceView) -> SurfaceViewTargetKey {
    SurfaceViewTargetKey::new(
        surface.camera,
        SurfaceViewOutput::Window(id),
        RenderViewport::new(surface.viewport[2], surface.viewport[3]),
    )
}

#[test]
fn physical_gpu_compiled_ember_runs_once_for_all_outputs_and_cameras() {
    let instance = OffscreenInstance(WgpuInstance::new());
    let Some(adapter) = instance.request_adapter(&RequestAdapterOptions::default()) else {
        assert!(
            !require_hardware_gpu(),
            "PRISM_REQUIRE_GPU=1 but no physical adapter for compiled Ember multioutput test"
        );
        eprintln!("SKIPPED physical compiled Ember multioutput test: no physical adapter");
        return;
    };
    if !adapter.supports_immediates() {
        assert!(
            !require_hardware_gpu(),
            "PRISM_REQUIRE_GPU=1 but physical adapter lacks IMMEDIATES for compiled Ember multioutput test"
        );
        eprintln!("SKIPPED physical compiled Ember multioutput test: adapter lacks IMMEDIATES");
        return;
    }
    eprintln!(
        "compiled Ember multioutput hardware: {:?}",
        AdapterEvidence::from_info(adapter.info())
    );
    let extent = Extent3d::new_2d(OUTPUT_EXTENT[0], OUTPUT_EXTENT[1]);
    let runtime = RenderRuntime::with_frames_in_flight(instance, extent, 8).unwrap();
    let device = runtime.device();
    let queue = runtime.queue();
    let (mut app, mut render, mut state, mut inputs, surfaces) =
        fixture_with_generation(device, queue, runtime.device_generation());

    let ir = GraphIr::new(1, EmberShadingModel::Unlit, PlatformProfile::Desktop)
        .with_stage(StageIr::new("count_frame", IterationDomain::PerParticle, 1));
    let compiled = compile_with_data_interfaces(
        &ir,
        &[StageModule {
            stage_index: 0,
            module: &CountExecution,
        }],
        &[],
    )
    .expect("real Ember module must compile and validate");
    assert_eq!(compiled.dispatches.len(), 1);
    assert_eq!(compiled.dispatches[0].default_count, 1);
    let counter = device.create_buffer(&BufferDescriptor::new(
        4,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    ));
    queue.write_buffer(counter, 0, &0u32.to_le_bytes());
    let mut bindings = CompiledGraphGpuResourceRegistry::default();
    bindings
        .set_storage_buffer(CompiledGraphGpuResourceSlot::new(2, 0), counter, Some(4))
        .unwrap();
    let mut ember = EmberGpuAssetRegistry::default();
    let handle = EmberAssetHandle(7);
    ember
        .upsert(
            device,
            queue,
            handle,
            GraphAssetRef(1),
            EmberAssetRevision::from_value(1),
            compiled,
            &bindings,
        )
        .unwrap();
    ember
        .prepare(queue, handle, &counter_asset(), &[], &[1], &[])
        .unwrap();
    assert_eq!(ember.compute_pass_count(), 1);

    let ids = [WindowId(1), WindowId(2)];
    let mut requests = WindowRenderRequests::<OffscreenInstance>::default();
    for id in ids {
        requests.attach_factory(id, RenderViewport::from_extent(extent), |runtime| {
            Ok(OffscreenSurface::new(runtime.device().clone()))
        });
    }
    // Neither a skipped first output nor a pre-submit failure may consume the
    // once-per-frame work. Exercise both through the production output loop.
    requests.attach_factory(
        WindowId(0),
        RenderViewport::from_extent(extent),
        |_runtime| Err(SurfaceError::Unsupported),
    );
    assert!(requests.update(WindowId(0), RenderViewport::from_extent(extent), false));
    let keys: Vec<_> = ids
        .into_iter()
        .flat_map(|id| surfaces.iter().map(move |surface| camera_key(id, surface)))
        .collect();
    let mut camera_targets = SurfaceViewTargets::default();
    camera_targets
        .reconcile(&runtime, &keys, |_, _, _| true)
        .unwrap();
    let mut targets = WindowRenderTargets::default();
    let functions = DrawFunctions::new();
    let manual = RenderQueues::new();
    let overrides = WindowRenderQueues::default();
    let texture_imports = FrameGraphTextureImports::default();
    let external = ExtractedEmberExternalGpuResources::default();
    let mut stats = RenderFrameStats::default();
    let mut previous_images: Option<[Vec<[f32; 4]>; 2]> = None;

    for tick in 1..=2 {
        queue.reset();
        render.insert_resource(inputs);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .spawn_count = u32::from(tick == 1);
        app.world_mut().run_schedule(FixedPreUpdate);
        extract_particle_simulation_inputs(app.world_mut(), &mut render);
        inputs = render
            .remove_resource::<ParticleGpuSimulationInputs>()
            .unwrap();
        let frame = 99 + tick;
        state
            .prepare_gpu_snapshot(queue, &RenderAppConfig::default(), &mut inputs, frame)
            .unwrap();
        assert_eq!(state.applied_steps, tick);
        if tick == 2 {
            assert!(requests.update(WindowId(0), RenderViewport::from_extent(extent), true));
        }
        let mut cameras = SurfaceViewQueues::pending(frame, runtime.device_generation());
        cameras.publish(
            ids.into_iter()
                .flat_map(|id| {
                    surfaces.iter().enumerate().map(move |(index, surface)| {
                        let mut routed = *surface;
                        routed.target = prism_camera::RenderTarget::Window(id.0);
                        SurfaceViewQueue {
                            surface: routed,
                            frame_slot: index as u32,
                            queues: RenderQueues::new(),
                        }
                    })
                })
                .collect(),
        );
        let before_ember = stats.ember_compute_passes_recorded;
        let before_submit = stats.frames_submitted;
        let receipt = targets.drive_with_surface_views(
            &runtime,
            &requests,
            &overrides,
            &manual,
            &functions,
            None,
            None,
            Some(&state),
            SurfaceViewDriveContext {
                cameras: &cameras,
                targets: &mut camera_targets,
                frame_index: frame,
                taa_history: &mut crate::TaaHistoryCache::default(),
                live_taa_keys: &mut alloc::collections::BTreeSet::new(),
                texture_imports: &texture_imports,
                composite_material_buffers: None,
                registered_response_wgsl: None,
                ember: Some(&ember),
                ember_external: &external,
                fabric_frame: None,
                fabric_device: &mut crate::fabric_frame::NativeRenderFabricDevice::new(
                    runtime.device_generation(),
                ),
            },
            &mut stats,
        );
        assert!(receipt.handled);
        assert!(receipt.first_submission.is_some());
        for id in ids {
            assert!(
                matches!(
                    targets.status(id),
                    Some(WindowFrameStatus::Presented { .. })
                ),
                "output {id:?} did not present: {:?}",
                targets.status(id)
            );
        }
        if tick == 1 {
            assert!(matches!(
                targets.status(WindowId(0)),
                Some(WindowFrameStatus::Skipped)
            ));
        } else {
            assert!(matches!(
                targets.status(WindowId(0)),
                Some(WindowFrameStatus::Failed(_))
            ));
        }
        assert_eq!(stats.frames_submitted - before_submit, 2);
        assert_eq!(stats.ember_compute_passes_recorded - before_ember, 1);
        assert!(stats.surface_view_error.is_none());
        let last = stats.execution_trace.surface_graph.as_ref().unwrap();
        assert_eq!(
            last.ember_compute_passes, 0,
            "later output repeats no Ember"
        );
        assert_eq!(last.manual.particle_passes, 0, "no headless fallback");
        assert_eq!(last.cameras.len(), 2);
        assert!(last
            .cameras
            .iter()
            .all(|(_, camera)| camera.particle_passes == 2));

        let submitted = queue.snapshot();
        assert_eq!(submitted.simulations, 1);
        assert_bridge_once(&submitted);
        let expected_args: BTreeSet<_> = state
            .native_views
            .as_ref()
            .unwrap()
            .active
            .values()
            .flat_map(|view| {
                view.renderer
                    .emitters()
                    .iter()
                    .map(|stage| stage.sprite_args())
            })
            .collect();
        assert_eq!(expected_args.len(), 4);
        assert_eq!(submitted.output_draws.len(), 2);
        for draws in &submitted.output_draws {
            assert_eq!(draws.len(), 4, "two materials per camera per output");
            assert_eq!(
                draws.iter().copied().collect::<BTreeSet<_>>(),
                expected_args
            );
        }
        assert_eq!(
            queue.waits.load(Ordering::Relaxed),
            0,
            "consumer output must reuse the bridge without a GPU retirement wait"
        );

        // First synchronization is after BOTH actual output submissions. Never
        // reset this GPU-written counter: cumulative 1, 2 proves real execution
        // once per frame, not just pass recording or a skipped compute shader.
        assert_eq!(
            word(
                &queue
                    .inner
                    .read_buffer(counter, 4)
                    .expect("particle ember counter readback must complete"),
                0
            ),
            tick as u32
        );
        let world_x = assert_gpu_buffers(&state, &queue.inner, tick);
        let images: Vec<_> = ids
            .into_iter()
            .map(|id| {
                // Borrowed copies: these targets remain owned by the caches.
                let target = targets.target(id).unwrap();
                let cameras = core::array::from_fn(|index| {
                    *camera_targets
                        .get(&runtime, camera_key(id, &surfaces[index]))
                        .unwrap()
                });
                read_output(&queue.inner, target, &cameras, world_x)
            })
            .collect();
        assert_eq!(
            images[0], images[1],
            "both outputs must receive both cameras"
        );
        if let Some(previous) = previous_images.replace(images[0].clone()) {
            for camera in 0..2 {
                assert_ne!(
                    previous[camera], images[0][camera],
                    "next frame must publish new simulation/bridge output"
                );
            }
        }
        assert!(runtime.wait_idle());
    }
    assert!(runtime.wait_idle());
    assert!(targets.release(&runtime));
    camera_targets
        .reconcile(&runtime, &[], |_, _, _| true)
        .unwrap();
    ember.destroy(device);
    state.destroy();
    device.destroy_buffer(counter);
}
