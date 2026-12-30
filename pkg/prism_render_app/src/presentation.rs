//! Per-window ownership and the single acquire → render → present driver.
//!
//! The main world publishes owned window handles and desired physical sizes.
//! Extraction copies that intent; GPU surfaces and textures stay in RenderApp.
//! Each window has its own color/depth pair and format-specific final pass.
//! Device replacement is observed through the runtime generation, without
//! participating in (or duplicating) the renderer's device recovery protocol.

use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};

use prism_app::presentation::{
    FeedbackSupport, PresentationBridge, PresentationClockDomain, PresentationConfig,
    PresentationHostClock, PresentationPacing, PresentationTarget, UnsupportedFeedback,
};
use prism_app::{App, Plugin};
use prism_ecs::prelude::Resource;
use prism_ecs::world::World;
use prism_render_architecture::lighting::contract::LightingPlan;
use prism_render_architecture::lighting::ocio::OcioConfig;
use prism_render_driver::{
    CompositeAlphaMode, FrameSync, Instance, PresentMode, RenderDevice, Surface, SurfaceConfig,
    SurfaceError, TextureFormat,
};
use prism_render_runtime::RenderRuntime;
pub use prism_window::WindowId;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::display_transform_gpu::DisplayTransformGpu;
use crate::lighting_gpu::{LightingGpuPass, LightingGpuState};
use crate::lighting_trace_gpu::TraceGraphRecorder;
use crate::surface_view_targets::{SurfaceViewOutput, SurfaceViewTargetKey, SurfaceViewTargets};
use crate::{
    DrawFunctions, RenderApp, RenderFrameStats, RenderQueues, RenderTarget, RenderViewport,
};

mod blit;
use blit::PresentPipeline;

type SurfaceFactory<I> =
    Arc<dyn Fn(&RenderRuntime<I>) -> Result<<I as Instance>::Surface, SurfaceError> + Send + Sync>;

/// Preferred swapchain settings. Unsupported preferences fall back to advertised
/// capabilities; an empty capability list is an explicit per-window failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowSurfaceOptions {
    /// Prefer this format, otherwise use the surface's first advertised format.
    pub format: Option<TextureFormat>,
    /// Preferred presentation mode (FIFO by default).
    pub present_mode: PresentMode,
    /// Preferred platform alpha composition.
    pub alpha_mode: CompositeAlphaMode,
    /// Backend frame latency hint, clamped to at least one.
    pub maximum_frame_latency: u32,
}

impl Default for WindowSurfaceOptions {
    fn default() -> Self {
        Self {
            format: None,
            present_mode: PresentMode::Fifo,
            alpha_mode: CompositeAlphaMode::Auto,
            maximum_frame_latency: 2,
        }
    }
}

struct WindowRequest<I: Instance + 'static> {
    factory: SurfaceFactory<I>,
    viewport: RenderViewport,
    visible: bool,
    options: WindowSurfaceOptions,
}

impl<I: Instance + 'static> Clone for WindowRequest<I> {
    fn clone(&self) -> Self {
        Self {
            factory: Arc::clone(&self.factory),
            viewport: self.viewport,
            visible: self.visible,
            options: self.options,
        }
    }
}

/// Main-world window intent. The first attachment selects window presentation
/// in place of the legacy single offscreen frame. Removing the last window
/// produces no GPU work; call [`Self::use_offscreen`] to restore that legacy mode.
/// Handles are retained until a synchronized extraction retires their surfaces.
pub struct WindowRenderRequests<I: Instance + 'static> {
    enabled: bool,
    primary: Option<WindowId>,
    windows: BTreeMap<WindowId, WindowRequest<I>>,
}

impl<I: Instance + 'static> Default for WindowRenderRequests<I> {
    fn default() -> Self {
        Self {
            enabled: false,
            primary: None,
            windows: BTreeMap::new(),
        }
    }
}

impl<I: Instance + 'static> Clone for WindowRenderRequests<I> {
    fn clone(&self) -> Self {
        Self {
            enabled: self.enabled,
            primary: self.primary,
            windows: self.windows.clone(),
        }
    }
}

impl<I: Instance + 'static> Resource for WindowRenderRequests<I> {}

impl<I: Instance + 'static> WindowRenderRequests<I> {
    /// Attach a real platform window. Replacing an id retires its old surface
    /// after GPU completion. The factory retains the Arc for device recovery.
    pub fn attach<W>(&mut self, id: WindowId, window: Arc<W>, viewport: RenderViewport)
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        self.attach_factory(id, viewport, move |runtime| {
            runtime.instance().create_surface(
                Arc::clone(&window),
                runtime.device(),
                runtime.queue(),
            )
        });
    }

    /// Attach a backend-owned surface recipe (also useful for embedded hosts).
    /// The recipe must create a fresh surface on the supplied runtime's device
    /// each time, including after a device-generation change.
    pub fn attach_factory<F>(&mut self, id: WindowId, viewport: RenderViewport, factory: F)
    where
        F: Fn(&RenderRuntime<I>) -> Result<I::Surface, SurfaceError> + Send + Sync + 'static,
    {
        self.enabled = true;
        if self.primary.is_none() {
            self.primary = Some(id);
        }
        self.windows.insert(
            id,
            WindowRequest {
                factory: Arc::new(factory),
                viewport,
                visible: true,
                options: WindowSurfaceOptions::default(),
            },
        );
    }

    /// Update physical size and visibility without recreating the window handle.
    /// Hidden/zero-size windows neither acquire nor submit; other windows proceed.
    pub fn update(&mut self, id: WindowId, viewport: RenderViewport, visible: bool) -> bool {
        let Some(window) = self.windows.get_mut(&id) else {
            return false;
        };
        window.viewport = viewport;
        window.visible = visible;
        true
    }

    /// Change one window's preferred swapchain settings.
    pub fn set_options(&mut self, id: WindowId, options: WindowSurfaceOptions) -> bool {
        let Some(window) = self.windows.get_mut(&id) else {
            return false;
        };
        window.options = options;
        true
    }

    /// Remove a window. The render side releases it after GPU completion.
    pub fn remove(&mut self, id: WindowId) -> bool {
        let removed = self.windows.remove(&id).is_some();
        if removed && self.primary == Some(id) {
            self.primary = self.windows.keys().next().copied();
        }
        removed
    }

    /// The primary output used by cameras targeting `PrimaryWindow`.
    #[must_use]
    pub fn primary_window(&self) -> Option<WindowId> {
        self.primary.filter(|id| self.windows.contains_key(id))
    }

    /// Select the output used by cameras targeting `PrimaryWindow`.
    /// Returns false when the id is not currently attached.
    pub fn set_primary_window(&mut self, id: WindowId) -> bool {
        if !self.windows.contains_key(&id) {
            return false;
        }
        self.primary = Some(id);
        true
    }

    /// Whether this id already has an owned window recipe.
    pub fn contains(&self, id: WindowId) -> bool {
        self.windows.contains_key(&id)
    }

    /// Window ids in deterministic presentation order.
    pub fn ids(&self) -> impl Iterator<Item = WindowId> + '_ {
        self.windows.keys().copied()
    }

    /// Complete visible, nonempty window outputs, in stable id order.
    /// `None` selects offscreen rendering; `Some([])` submits no windows.
    pub fn render_outputs(&self) -> Option<Vec<(WindowId, RenderViewport)>> {
        self.enabled.then(|| {
            self.windows
                .iter()
                .filter_map(|(&id, request)| {
                    (request.visible && !request.viewport.is_empty())
                        .then_some((id, request.viewport))
                })
                .collect()
        })
    }

    /// Retire all windows and explicitly restore the original offscreen path.
    pub fn use_offscreen(&mut self) {
        self.enabled = false;
        self.windows.clear();
        self.primary = None;
    }
}

/// Optional render-world queues per window. An absent override renders the
/// global scene queue; an explicit empty queue renders only that window's clear.
/// Overrides persist until replaced/removed, so hosts control their update rate.
#[derive(Default, Resource)]
pub struct WindowRenderQueues(pub BTreeMap<WindowId, RenderQueues>);

/// Observable failure of a single window, leaving other windows runnable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowRenderError {
    /// Surface creation/configuration/acquisition/presentation failed.
    Surface(SurfaceError),
    /// A graph failed before submission.
    Graph(String),
    /// GPU completion could not be confirmed; resources have been retained.
    CompletionUnconfirmed,
}

/// Latest result of driving one window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowFrameStatus {
    /// Zero size, hidden, occluded, or temporarily unavailable.
    Skipped,
    /// Submitted and handed to the platform compositor.
    Presented {
        /// Runtime submission value (not a display-scanout guarantee).
        submission: u64,
    },
    /// A failure scoped to this window.
    Failed(WindowRenderError),
}

/// Exact result of one window-drive invocation.
///
/// The submission comes directly from `execute_tracked`; it is never inferred
/// from a runtime-wide counter. It is retained even when platform presentation
/// fails after GPU submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowDriveReceipt {
    pub(crate) handled: bool,
    pub(crate) first_submission: Option<u64>,
}

/// Per-frame camera inputs. The caller reconciles the union of all outputs
/// before driving; this host never reconciles one window in isolation.
pub(crate) struct SurfaceViewDriveContext<'a, I: Instance + 'static> {
    pub(crate) cameras: &'a crate::SurfaceViewQueues,
    pub(crate) targets: &'a mut SurfaceViewTargets<I::Device>,
    pub(crate) frame_index: u64,
    pub(crate) taa_history: &'a mut crate::TaaHistoryCache,
    pub(crate) live_taa_keys: &'a mut alloc::collections::BTreeSet<crate::TaaHistoryKey>,
    pub(crate) texture_imports: &'a crate::frame::FrameGraphTextureImports,
    pub(crate) composite_material_buffers:
        Option<crate::lighting_gpu::LightingCompositeMaterialBuffers>,
    pub(crate) registered_response_wgsl: Option<Arc<str>>,
    pub(crate) ember: Option<&'a crate::particle::EmberGpuAssetRegistry>,
    pub(crate) ember_external: &'a crate::particle::ExtractedEmberExternalGpuResources,
    pub(crate) fabric_frame: Option<&'a crate::ExtractedRenderFabricFrame>,
    pub(crate) fabric_device: &'a mut crate::fabric_frame::NativeRenderFabricDevice,
}

/// Record the completion fence for camera targets after a graph has submitted.
///
/// Submission is already known at this point, so bookkeeping failure must not
/// turn it into a panic or erase the caller's submission receipt. A subsequent
/// reconciliation can retry normal target ownership handling after the
/// diagnostic has been reported.
fn seal_surface_view_submission_bookkeeping<I>(
    runtime: &RenderRuntime<I>,
    targets: &mut SurfaceViewTargets<I::Device>,
    stats: &mut RenderFrameStats,
) where
    I: Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: FrameSync,
{
    if let Err(error) = targets.seal_submissions(runtime) {
        stats.surface_view_error = Some(crate::stats::SurfaceViewExecutionError::Target(error));
    }
}

struct WindowRenderFailure {
    error: WindowRenderError,
    submission: Option<u64>,
}

impl From<WindowRenderError> for WindowRenderFailure {
    fn from(error: WindowRenderError) -> Self {
        Self {
            error,
            submission: None,
        }
    }
}

struct WindowGpu<I: Instance + 'static> {
    factory: SurfaceFactory<I>,
    generation: u64,
    device_generation: u64,
    surface: I::Surface,
    config: SurfaceConfig,
    present: PresentPipeline<I::Device>,
    display_transform: DisplayTransformGpu,
    target: OwnedTarget<I::Device>,
    lifetime: Arc<WindowLifetime>,
    needs_reconfigure: bool,
    lost: bool,
}

struct WindowLifetime {
    in_flight: Arc<AtomicUsize>,
    destroy_allowed: Arc<AtomicBool>,
}

impl WindowLifetime {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            in_flight: Arc::new(AtomicUsize::new(0)),
            destroy_allowed: Arc::new(AtomicBool::new(true)),
        })
    }

    fn safe(&self) -> bool {
        self.destroy_allowed.load(Ordering::Acquire) && self.in_flight.load(Ordering::Acquire) == 0
    }

    fn completed(&self) {
        let _ = self
            .in_flight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                Some(count.saturating_sub(1))
            });
    }

    fn mark_idle(&self) {
        self.in_flight.store(0, Ordering::Release);
    }
}

struct OwnedTarget<D: RenderDevice> {
    device: Arc<D>,
    target: RenderTarget,
    lifetime: Arc<WindowLifetime>,
}

impl<D: RenderDevice> OwnedTarget<D> {
    fn new(device: Arc<D>, target: RenderTarget, lifetime: Arc<WindowLifetime>) -> Self {
        Self {
            device,
            target,
            lifetime,
        }
    }
}

impl<D: RenderDevice> std::ops::Deref for OwnedTarget<D> {
    type Target = RenderTarget;
    fn deref(&self) -> &Self::Target {
        &self.target
    }
}

impl<D: RenderDevice> Drop for OwnedTarget<D> {
    fn drop(&mut self) {
        if self.lifetime.safe() {
            self.target.destroy(&*self.device);
        }
    }
}

fn presentation_config() -> PresentationConfig {
    PresentationConfig {
        feedback: FeedbackSupport::Unsupported(UnsupportedFeedback::BackendApi),
        interval_ns: 16_666_667,
        max_frames_in_flight: 2,
        safety_margin_ns: 1_000_000,
        vrr: None,
    }
}

/// Render-world owner of all live surfaces and independent frame targets.
/// Installed by PrismRenderPlugin; no GPU object is shared with the main world.
pub struct WindowRenderTargets<I: Instance + 'static> {
    windows: BTreeMap<WindowId, WindowGpu<I>>,
    status: BTreeMap<WindowId, WindowFrameStatus>,
    next_generation: u64,
    bridge: PresentationBridge,
}

impl<I: Instance + 'static> Default for WindowRenderTargets<I> {
    fn default() -> Self {
        Self::with_bridge(PresentationBridge::new(PresentationHostClock::new(
            PresentationClockDomain(1),
        )))
    }
}

impl<I: Instance + 'static> WindowRenderTargets<I> {
    fn with_bridge(bridge: PresentationBridge) -> Self {
        Self {
            windows: BTreeMap::new(),
            status: BTreeMap::new(),
            next_generation: 0,
            bridge,
        }
    }
}

impl<I> Resource for WindowRenderTargets<I>
where
    I: Instance + Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Surface: Send + Sync + 'static,
{
}

impl<I: Instance + 'static> WindowRenderTargets<I> {
    /// The independently allocated color/depth pair, if prepared.
    pub fn target(&self, id: WindowId) -> Option<&RenderTarget> {
        self.windows.get(&id).map(|window| &*window.target)
    }

    /// The negotiated surface configuration.
    pub fn surface_config(&self, id: WindowId) -> Option<SurfaceConfig> {
        self.windows.get(&id).map(|window| window.config)
    }

    /// Last outcome for an attached window.
    pub fn status(&self, id: WindowId) -> Option<&WindowFrameStatus> {
        self.status.get(&id)
    }

    /// Number of live GPU target/surface pairs.
    pub fn len(&self) -> usize {
        self.windows.len()
    }

    /// Whether all GPU surfaces have been released.
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// Drain GPU work before releasing surfaces (required before platform
    /// suspension). Failure retains every resource for a later safe retry.
    pub fn release(&mut self, runtime: &RenderRuntime<I>) -> bool
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.release_with_lighting(runtime, None)
    }

    /// Shutdown with target-aware dependent eviction. Keep lighting alive until
    /// this succeeds. A replacement queue never proves old-device completion.
    pub(crate) fn release_with_lighting(
        &mut self,
        runtime: &RenderRuntime<I>,
        lighting: Option<&LightingGpuState<I>>,
    ) -> bool
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        let device = runtime.device_handle();
        let current = |gpu: &WindowGpu<I>| {
            gpu.device_generation == runtime.device_generation()
                && Arc::ptr_eq(&gpu.target.device, &device)
        };
        if self
            .windows
            .values()
            .any(|gpu| !current(gpu) && !gpu.lifetime.safe())
            || (self.windows.values().any(&current) && !runtime.wait_idle())
        {
            for (&id, gpu) in &self.windows {
                self.status.insert(
                    id,
                    WindowFrameStatus::Failed(WindowRenderError::CompletionUnconfirmed),
                );
            }
            return false;
        }
        for gpu in self.windows.values() {
            if current(gpu) {
                gpu.lifetime.mark_idle();
            }
            if !evict_window_target(gpu, lighting) {
                return false;
            }
        }
        for (&id, gpu) in &self.windows {
            self.bridge.unregister(PresentationTarget {
                id: id.0,
                generation: gpu.generation,
            });
        }
        self.windows.clear();
        self.status.clear();
        true
    }

    pub(crate) fn drive(
        &mut self,
        runtime: &RenderRuntime<I>,
        requests: &WindowRenderRequests<I>,
        overrides: &WindowRenderQueues,
        queues: &RenderQueues,
        functions: &DrawFunctions,
        lighting_context: Option<(&LightingGpuState<I>, &LightingPlan)>,
        trace: Option<TraceGraphRecorder>,
        stats: &mut RenderFrameStats,
    ) -> WindowDriveReceipt
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.drive_with_particles(
            runtime,
            requests,
            overrides,
            queues,
            functions,
            lighting_context,
            trace,
            None,
            stats,
        )
    }

    pub(crate) fn drive_with_particles(
        &mut self,
        runtime: &RenderRuntime<I>,
        requests: &WindowRenderRequests<I>,
        overrides: &WindowRenderQueues,
        queues: &RenderQueues,
        functions: &DrawFunctions,
        lighting_context: Option<(&LightingGpuState<I>, &LightingPlan)>,
        trace: Option<TraceGraphRecorder>,
        particle: Option<&crate::particle::ParticleGpuState>,
        stats: &mut RenderFrameStats,
    ) -> WindowDriveReceipt
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.drive_internal(
            runtime,
            requests,
            overrides,
            queues,
            functions,
            lighting_context,
            trace,
            particle,
            None,
            None,
            None,
            stats,
        )
    }

    pub(crate) fn drive_with_surface_views(
        &mut self,
        runtime: &RenderRuntime<I>,
        requests: &WindowRenderRequests<I>,
        overrides: &WindowRenderQueues,
        queues: &RenderQueues,
        functions: &DrawFunctions,
        lighting_context: Option<(&LightingGpuState<I>, &LightingPlan)>,
        trace: Option<TraceGraphRecorder>,
        particle: Option<&crate::particle::ParticleGpuState>,
        context: SurfaceViewDriveContext<'_, I>,
        stats: &mut RenderFrameStats,
    ) -> WindowDriveReceipt
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.drive_internal(
            runtime,
            requests,
            overrides,
            queues,
            functions,
            lighting_context,
            trace,
            particle,
            None,
            None,
            Some(context),
            stats,
        )
    }

    /// Production window driver with the native frame lifecycle attached.
    /// Focused presentation callers keep using `drive_with_surface_views`;
    /// RenderApp supplies the receipt for the complete native frame.
    pub(crate) fn drive_with_surface_views_native(
        &mut self,
        runtime: &RenderRuntime<I>,
        requests: &WindowRenderRequests<I>,
        overrides: &WindowRenderQueues,
        queues: &RenderQueues,
        functions: &DrawFunctions,
        lighting_context: Option<(&LightingGpuState<I>, &LightingPlan)>,
        trace: Option<TraceGraphRecorder>,
        particle: Option<&crate::particle::ParticleGpuState>,
        native_frame: &mut crate::NativeFrameExecution,
        context: SurfaceViewDriveContext<'_, I>,
        stats: &mut RenderFrameStats,
    ) -> WindowDriveReceipt
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.drive_internal(
            runtime,
            requests,
            overrides,
            queues,
            functions,
            lighting_context,
            trace,
            particle,
            None,
            Some(native_frame),
            Some(context),
            stats,
        )
    }

    /// Production window driver with the native frame lifecycle attached and
    /// one trace per camera view.
    ///
    /// Window presentation used to run frame work (trace, candidate build and
    /// GI) only for the first window driven in a frame
    /// (`frame_work = receipt.first_submission.is_none()`), because a frame
    /// owned one frame-global GI trace and one GI output. With per-view GI every
    /// routed window camera owns its own recorder and its own composite output,
    /// so the first-window gate no longer applies to camera views.
    pub(crate) fn drive_with_surface_views_native_and_view_traces(
        &mut self,
        runtime: &RenderRuntime<I>,
        requests: &WindowRenderRequests<I>,
        overrides: &WindowRenderQueues,
        queues: &RenderQueues,
        functions: &DrawFunctions,
        lighting_context: Option<(&LightingGpuState<I>, &LightingPlan)>,
        trace: Option<TraceGraphRecorder>,
        view_traces: &BTreeMap<crate::lighting_trace_gpu::GiViewKey, TraceGraphRecorder>,
        particle: Option<&crate::particle::ParticleGpuState>,
        native_frame: &mut crate::NativeFrameExecution,
        context: SurfaceViewDriveContext<'_, I>,
        stats: &mut RenderFrameStats,
    ) -> WindowDriveReceipt
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        self.drive_internal(
            runtime,
            requests,
            overrides,
            queues,
            functions,
            lighting_context,
            trace,
            particle,
            Some(view_traces),
            Some(native_frame),
            Some(context),
            stats,
        )
    }

    fn drive_internal(
        &mut self,
        runtime: &RenderRuntime<I>,
        requests: &WindowRenderRequests<I>,
        overrides: &WindowRenderQueues,
        queues: &RenderQueues,
        functions: &DrawFunctions,
        lighting_context: Option<(&LightingGpuState<I>, &LightingPlan)>,
        trace: Option<TraceGraphRecorder>,
        particle: Option<&crate::particle::ParticleGpuState>,
        view_traces: Option<&BTreeMap<crate::lighting_trace_gpu::GiViewKey, TraceGraphRecorder>>,
        mut native_frame: Option<&mut crate::NativeFrameExecution>,
        mut context: Option<SurfaceViewDriveContext<'_, I>>,
        stats: &mut RenderFrameStats,
    ) -> WindowDriveReceipt
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        let obsolete: Vec<_> = self
            .windows
            .iter()
            .filter_map(|(&id, gpu)| {
                let keep = requests.enabled
                    && requests.windows.get(&id).is_some_and(|request| {
                        request.visible
                            && !request.viewport.is_empty()
                            && gpu.device_generation == runtime.device_generation()
                            && Arc::ptr_eq(&gpu.target.device, &runtime.device_handle())
                            && Arc::ptr_eq(&gpu.factory, &request.factory)
                    });
                (!keep).then_some(id)
            })
            .collect();
        if !obsolete.is_empty() {
            let device = runtime.device_handle();
            let current = |gpu: &WindowGpu<I>| {
                gpu.device_generation == runtime.device_generation()
                    && Arc::ptr_eq(&gpu.target.device, &device)
            };
            let confirmed = !obsolete.iter().any(|id| {
                let gpu = &self.windows[id];
                !current(gpu) && !gpu.lifetime.safe()
            }) && (!obsolete.iter().any(|id| current(&self.windows[id]))
                || runtime.wait_idle());
            if !confirmed {
                for id in obsolete {
                    self.status.insert(
                        id,
                        WindowFrameStatus::Failed(WindowRenderError::CompletionUnconfirmed),
                    );
                }
                stats.frames_failed += 1;
                if let Some(native_frame) = native_frame.as_deref_mut() {
                    native_frame.failed_with("window retirement completion was unconfirmed");
                }
                return WindowDriveReceipt {
                    handled: true,
                    first_submission: None,
                };
            }
            // Preflight every dependency before releasing any target owner.
            for id in &obsolete {
                let gpu = &self.windows[id];
                if !evict_window_target(gpu, lighting_context.map(|(state, _)| state)) {
                    self.status.insert(
                        *id,
                        WindowFrameStatus::Failed(WindowRenderError::Graph(
                            "target dependency eviction failed".into(),
                        )),
                    );
                    stats.frames_failed += 1;
                    if let Some(native_frame) = native_frame.as_deref_mut() {
                        native_frame.failed_with("window target dependency eviction failed");
                    }
                    return WindowDriveReceipt {
                        handled: true,
                        first_submission: None,
                    };
                }
            }
            for id in obsolete {
                if let Some(gpu) = self.windows.remove(&id) {
                    if current(&gpu) {
                        gpu.lifetime.mark_idle();
                    }
                    self.bridge.unregister(PresentationTarget {
                        id: id.0,
                        generation: gpu.generation,
                    });
                }
            }
        }
        self.status
            .retain(|id, _| requests.windows.contains_key(id));
        if !requests.enabled {
            return WindowDriveReceipt::default();
        }
        let mut receipt = WindowDriveReceipt {
            handled: true,
            first_submission: None,
        };
        for (&id, request) in &requests.windows {
            stats.last_viewport = request.viewport;
            if let Some(gpu) = self.windows.get(&id) {
                self.bridge.set_active(
                    PresentationTarget {
                        id: id.0,
                        generation: gpu.generation,
                    },
                    request.visible && !request.viewport.is_empty(),
                );
            }
            let result = self.drive_window(
                id,
                request,
                runtime,
                overrides.0.get(&id).unwrap_or(queues),
                functions,
                lighting_context,
                trace.clone(),
                view_traces,
                particle,
                context.as_mut(),
                native_frame.as_deref_mut(),
                requests.primary_window() == Some(id),
                receipt.first_submission.is_none(),
                stats,
            );
            let status = match result {
                Ok(Some(submission)) => {
                    receipt.first_submission.get_or_insert(submission);
                    WindowFrameStatus::Presented { submission }
                }
                Ok(None) => {
                    stats.frames_skipped += 1;
                    WindowFrameStatus::Skipped
                }
                Err(failure) => {
                    if let Some(submission) = failure.submission {
                        receipt.first_submission.get_or_insert(submission);
                    }
                    stats.frames_failed += 1;
                    if let Some(native_frame) = native_frame.as_deref_mut() {
                        native_frame.failed_with(format!(
                            "window {} execution failed: {:?}",
                            id.0, failure.error
                        ));
                    }
                    WindowFrameStatus::Failed(failure.error)
                }
            };
            self.status.insert(id, status);
        }
        receipt
    }

    fn drive_window(
        &mut self,
        id: WindowId,
        request: &WindowRequest<I>,
        runtime: &RenderRuntime<I>,
        queues: &RenderQueues,
        functions: &DrawFunctions,
        lighting_context: Option<(&LightingGpuState<I>, &LightingPlan)>,
        trace: Option<TraceGraphRecorder>,
        view_traces: Option<&BTreeMap<crate::lighting_trace_gpu::GiViewKey, TraceGraphRecorder>>,
        particle: Option<&crate::particle::ParticleGpuState>,
        mut context: Option<&mut SurfaceViewDriveContext<'_, I>>,
        mut native_frame: Option<&mut crate::NativeFrameExecution>,
        is_primary: bool,
        frame_work: bool,
        stats: &mut RenderFrameStats,
    ) -> Result<Option<u64>, WindowRenderFailure>
    where
        I::Device: Send + Sync + 'static,
        I::Queue: FrameSync,
    {
        if request.viewport.is_empty() || !request.visible {
            return Ok(None);
        }
        let rebuild = self.windows.get(&id).is_some_and(|gpu| gpu.lost);
        if rebuild {
            if !runtime.wait_idle() {
                return Err(WindowRenderError::CompletionUnconfirmed.into());
            }
            if !evict_window_target(&self.windows[&id], lighting_context.map(|(state, _)| state)) {
                return Err(
                    WindowRenderError::Graph("target dependency eviction failed".into()).into(),
                );
            }
            if let Some(gpu) = self.windows.remove(&id) {
                gpu.lifetime.mark_idle();
                self.bridge.unregister(PresentationTarget {
                    id: id.0,
                    generation: gpu.generation,
                });
            }
        }
        if !self.windows.contains_key(&id) {
            let mut surface = (request.factory)(runtime).map_err(WindowRenderError::Surface)?;
            let config = negotiate(&surface, request).map_err(WindowRenderError::Surface)?;
            surface
                .configure(&config)
                .map_err(WindowRenderError::Surface)?;
            self.next_generation = self.next_generation.saturating_add(1).max(1);
            let lifetime = WindowLifetime::new();
            let device = runtime.device_handle();
            let target = OwnedTarget::new(
                Arc::clone(&device),
                RenderTarget::new(&*device, request.viewport.extent()),
                Arc::clone(&lifetime),
            );
            let display_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
            let display_transform = DisplayTransformGpu::new(
                display_device,
                target.view(),
                request.viewport.extent(),
                Arc::clone(&lifetime.in_flight),
                Arc::clone(&lifetime.destroy_allowed),
            )
            .map_err(|error| WindowRenderError::Graph(format!("display transform: {error:?}")))?;
            let present = PresentPipeline::new(
                Arc::clone(&device),
                display_transform.output_view(),
                config.format,
                Arc::clone(&lifetime.in_flight),
                Arc::clone(&lifetime.destroy_allowed),
            );
            let generation = self.next_generation;
            self.windows.insert(
                id,
                WindowGpu {
                    factory: Arc::clone(&request.factory),
                    generation,
                    device_generation: runtime.device_generation(),
                    surface,
                    config,
                    target,
                    display_transform,
                    present,
                    lifetime: Arc::clone(&lifetime),
                    needs_reconfigure: false,
                    lost: false,
                },
            );
            let target = PresentationTarget {
                id: id.0,
                generation,
            };
            self.bridge.register(target, presentation_config());
            self.bridge.set_active(target, request.visible);
        }
        let gpu = self.windows.get_mut(&id).expect("window prepared");
        let config = negotiate(&gpu.surface, request).map_err(WindowRenderError::Surface)?;
        if gpu.config != config || gpu.needs_reconfigure {
            if !runtime.wait_idle() {
                return Err(WindowRenderError::CompletionUnconfirmed.into());
            }
            if let Err(error) = gpu.surface.configure(&config) {
                gpu.lost = error == SurfaceError::Lost;
                return Err(WindowRenderError::Surface(error).into());
            }
            if gpu.target.viewport() != request.viewport || gpu.config.format != config.format {
                if !evict_window_target(gpu, lighting_context.map(|(state, _)| state)) {
                    return Err(WindowRenderError::Graph(
                        "target dependency eviction failed".into(),
                    )
                    .into());
                }
                gpu.lifetime.mark_idle();
                let lifetime = WindowLifetime::new();
                let device = runtime.device_handle();
                let target = OwnedTarget::new(
                    Arc::clone(&device),
                    RenderTarget::new(&*device, request.viewport.extent()),
                    Arc::clone(&lifetime),
                );
                let display_device: Arc<dyn RenderDevice + Send + Sync> = device.clone();
                let display_transform = DisplayTransformGpu::new(
                    display_device,
                    target.view(),
                    request.viewport.extent(),
                    Arc::clone(&lifetime.in_flight),
                    Arc::clone(&lifetime.destroy_allowed),
                )
                .map_err(|error| {
                    WindowRenderError::Graph(format!("display transform: {error:?}"))
                })?;
                let present = PresentPipeline::new(
                    Arc::clone(&device),
                    display_transform.output_view(),
                    config.format,
                    Arc::clone(&lifetime.in_flight),
                    Arc::clone(&lifetime.destroy_allowed),
                );
                // Drop dependent resources in reverse ownership order: the
                // present bind group references the transform output, and the
                // transform bind group references the scene target view.
                gpu.present = present;
                gpu.display_transform = display_transform;
                gpu.target = target;
                gpu.lifetime = lifetime;
            }
            gpu.config = config;
            gpu.needs_reconfigure = false;
        }
        let frame = match gpu.surface.acquire() {
            Ok(frame) => frame,
            Err(SurfaceError::Occluded | SurfaceError::Timeout) => return Ok(None),
            Err(error) => {
                gpu.needs_reconfigure = error == SurfaceError::Outdated;
                gpu.lost = error == SurfaceError::Lost;
                return Err(WindowRenderError::Surface(error).into());
            }
        };
        // A suboptimal frame is still valid for this present. Reconfigure on
        // the next drive, before its next acquire, rather than dropping work.
        if gpu.surface.is_suboptimal(&frame) {
            gpu.needs_reconfigure = true;
        }
        let lease = SurfaceLease {
            surface: &gpu.surface,
            frame: Some(frame),
        };
        let image = lease
            .surface
            .image(lease.frame.as_ref().expect("acquired frame"));
        if image.size != request.viewport.extent() || image.format != gpu.config.format {
            gpu.needs_reconfigure = true;
            return Err(WindowRenderError::Surface(SurfaceError::Outdated).into());
        }
        let material_buffers = context
            .as_deref()
            .and_then(|context| context.composite_material_buffers);
        if context.is_some() && lighting_context.is_some() && material_buffers.is_none() {
            stats.surface_view_error =
                Some(crate::stats::SurfaceViewExecutionError::MaterialSnapshotUnavailable);
            return Err(WindowRenderError::Graph(
                "canonical material snapshots are unavailable for the lighting composite".into(),
            )
            .into());
        }
        let manual_view_position = context
            .as_deref()
            .and_then(|context| {
                let mut cameras = context.cameras.iter().filter(|camera| {
                    let routed = match camera.surface.target {
                        prism_camera::RenderTarget::PrimaryWindow => is_primary,
                        prism_camera::RenderTarget::Window(window) => window == id.0,
                        prism_camera::RenderTarget::Texture(_) => false,
                    };
                    routed && crate::systems::surface_view_fits(&camera.surface, request.viewport)
                });
                match (cameras.next(), cameras.next()) {
                    (Some(camera), None) => Some(camera.surface.view_position),
                    _ => None,
                }
            })
            .unwrap_or([f32::NAN; 3]);
        let mut lighting = if let Some((lighting_gpu, plan)) = lighting_context {
            let material_buffers = material_buffers.ok_or_else(|| {
                WindowRenderError::Graph(
                    "canonical material snapshots are required for the lighting composite".into(),
                )
            })?;
            // A window presentation renders its own frame, so it never claims the
            // AOV capture: one export path describes one frame, and the export is
            // bound to the render world's offscreen frame in `execute_frame`.
            let pass = crate::aov::AovCapture::composite_pass(
                lighting_gpu,
                plan,
                &gpu.target,
                runtime,
                manual_view_position,
                material_buffers,
                context
                    .as_deref()
                    .and_then(|context| context.registered_response_wgsl.as_deref()),
                None,
            );
            Some(pass.ok_or_else(|| {
                WindowRenderError::Graph(
                    "lighting plan has no target-aware composite binding".into(),
                )
            })?)
        } else {
            None
        };
        if !frame_work {
            if let Some(pass) = lighting.as_mut() {
                pass.run_gi = false;
            }
        }
        let empty_imports = crate::frame::FrameGraphTextureImports::default();
        let imports = context
            .as_deref()
            .map(|context| context.texture_imports.clone())
            .unwrap_or(empty_imports);
        let mut inputs = Vec::new();
        let mut view_trace_slots: Vec<Option<TraceGraphRecorder>> = Vec::new();
        let needs_upscaler = context.as_deref().is_some_and(|context| {
            context.cameras.iter().any(|camera| {
                (match camera.surface.target {
                    prism_camera::RenderTarget::PrimaryWindow => is_primary,
                    prism_camera::RenderTarget::Window(window) => window == id.0,
                    prism_camera::RenderTarget::Texture(_) => false,
                }) && crate::systems::surface_view_fits(&camera.surface, request.viewport)
            })
        });
        let upscaler = if needs_upscaler {
            context
                .as_deref_mut()
                .and_then(|context| context.targets.ensure_upscaler(runtime))
        } else {
            None
        };
        let (
            view_cameras,
            view_targets,
            view_frame_index,
            registered_response_wgsl,
            fabric_frame,
            fabric_device,
        ) = match context.as_mut() {
                Some(view_context) => (
                    Some(&view_context.cameras),
                    Some(&view_context.targets),
                    Some(view_context.frame_index),
                    view_context.registered_response_wgsl.clone(),
                    view_context.fabric_frame,
                    Some(&mut *view_context.fabric_device),
                ),
                None => (None, None, None, None, None, None),
            };
        if let Some(view_cameras) = view_cameras {
            if !view_cameras.is_ready()
                || Some(view_cameras.frame_index) != view_frame_index
                || view_cameras.device_generation != runtime.device_generation()
            {
                stats.surface_view_error =
                    Some(crate::stats::SurfaceViewExecutionError::StaleQueues);
                return Err(WindowRenderError::Graph("stale surface view queues".into()).into());
            }
            for camera in view_cameras.iter() {
                let routed = match camera.surface.target {
                    prism_camera::RenderTarget::PrimaryWindow => is_primary,
                    prism_camera::RenderTarget::Window(window) => window == id.0,
                    prism_camera::RenderTarget::Texture(_) => false,
                };
                if !routed {
                    continue;
                }
                if !crate::systems::surface_view_fits(&camera.surface, request.viewport) {
                    continue;
                }
                let extent = crate::surface_view_targets::surface_view_render_extent(
                    camera.surface.viewport,
                    camera.surface.resolution_scale,
                );
                let key = SurfaceViewTargetKey::new(
                    camera.camera(),
                    SurfaceViewOutput::Window(id),
                    extent,
                );
                let target = view_targets
                    .as_ref()
                    .expect("camera targets accompany camera queues")
                    .get(runtime, key)
                    .ok_or_else(|| {
                    WindowRenderError::Graph(format!(
                        "missing reconciled surface view target: {key:?}"
                    ))
                })?;
                let (upscale_pipeline, upscale_bindings) = upscaler.ok_or_else(|| {
                    WindowRenderError::Graph(
                        "camera HDR upscaler is unavailable for the active device generation"
                            .into(),
                    )
                })?;
                let own_trace = view_traces.and_then(|traces| {
                    view_trace_key(traces.keys().copied(), camera.camera())
                        .and_then(|key| traces.get(&key).map(|recorder| (key, recorder.clone())))
                });
                let mut lighting = if let Some((state, plan)) = lighting_context {
                    let pass = match own_trace {
                        Some((key, _)) => state.target_pass_for_view(
                            plan,
                            key,
                            target,
                            runtime,
                            camera.surface.view_position,
                            material_buffers
                                .expect("validated canonical material snapshots"),
                            registered_response_wgsl.as_deref(),
                            // The window path owns no `AovCapture`: presentation
                            // composites plain, exactly as before the capture
                            // existed.
                            None,
                        ),
                        None => crate::aov::AovCapture::composite_pass(
                            state,
                            plan,
                            target,
                            runtime,
                            camera.surface.view_position,
                            material_buffers
                                .expect("validated canonical material snapshots"),
                            registered_response_wgsl.as_deref(),
                            None,
                        ),
                    };
                    Some(pass.ok_or_else(|| {
                        WindowRenderError::Graph(
                            "lighting plan has no target-aware surface-view composite binding"
                                .into(),
                        )
                    })?)
                } else {
                    None
                };
                // Per-view GI: whether this view traces is decided by its own
                // recorder, not by the frame's first-window gate. The legacy
                // single-trace path keeps that gate because a frame owned one
                // trace and one GI output.
                if view_traces.is_none() && !frame_work {
                    if let Some(pass) = lighting.as_mut() {
                        pass.run_gi = false;
                    }
                }
                let traces_gi = lighting.as_ref().is_some_and(|pass| pass.run_gi);
                view_trace_slots.push(if traces_gi {
                    own_trace.map(|(_, recorder)| recorder)
                } else {
                    None
                });
                inputs.push(crate::frame::SurfaceViewGraphInput {
                    camera: camera.camera(),
                    order: camera.surface.order,
                    clear: camera.surface.clear,
                    viewport: camera.surface.viewport,
                    exposure_stops: camera.surface.exposure_stops,
                    target,
                    surface: camera.surface,
                    queues: &camera.queues,
                    lighting,
                    upscale_pipeline,
                    upscale_bindings,
                });
            }
        }
        let prepared = if view_traces.is_some() {
            crate::frame::prepare_surface_view_graph_with_view_traces(
                &gpu.target,
                queues,
                functions,
                lighting,
                &mut view_trace_slots,
                &inputs,
                &imports,
                fabric_frame,
                fabric_device,
                crate::TaaOutput::Window(id.0),
                // Window presentation builds its graph with no caster context,
                // so the composite keeps its 1x1 fallback (unshadowed `1.0`).
                // The offscreen and texture-target paths own the shadow pass.
                None,
            )
        } else if let Some(fabric_device) = fabric_device {
            crate::frame::prepare_surface_view_graph_with_fabric(
                &gpu.target,
                queues,
                functions,
                lighting,
                if frame_work { trace } else { None },
                &inputs,
                &imports,
                fabric_frame,
                Some(fabric_device),
                crate::TaaOutput::Window(id.0),
                // Window presentation builds its graph with no caster context,
                // so the composite keeps its 1x1 fallback (unshadowed `1.0`).
                // The offscreen and texture-target paths own the shadow pass.
                None,
            )
        } else {
            crate::frame::prepare_surface_view_graph(
                &gpu.target,
                queues,
                functions,
                lighting,
                if frame_work { trace } else { None },
                &inputs,
                &imports,
                crate::TaaOutput::Window(id.0),
            )
        }
        .map_err(|error| {
            stats.surface_view_error =
                Some(crate::stats::SurfaceViewExecutionError::GraphAdmission);
            WindowRenderError::Graph(format!("surface graph admission: {error:?}"))
        })?;
        let prepared_taa_keys = prepared.taa_keys().to_vec();
        let draws = queues.len() as u64
            + inputs
                .iter()
                .map(|input| input.queues.len() as u64)
                .sum::<u64>();
        drop(inputs);
        if let Some(context) = context.as_deref_mut() {
            context.live_taa_keys.extend(prepared_taa_keys);
        }
        let empty_external = BTreeMap::new();
        let mut fallback_taa_history = crate::TaaHistoryCache::default();
        let taa_output = crate::TaaOutput::Window(id.0);
        let taa_frame = context.as_ref().map_or(0, |context| context.frame_index);
        let finalized = if let Some(context) = context.as_deref_mut() {
            crate::frame::finalize_surface_view_graph(
                prepared,
                particle,
                if frame_work { context.ember } else { None },
                context.ember_external.graph_imports(),
                context.frame_index,
                Some(runtime),
                context.fabric_frame,
                Some(&mut *context.fabric_device),
                taa_output,
                &mut *context.taa_history,
            )
        } else {
            crate::frame::finalize_surface_view_graph(
                prepared,
                particle,
                None,
                &empty_external,
                0,
                Some(runtime),
                None,
                None,
                taa_output,
                &mut fallback_taa_history,
            )
        };
        let (mut graph, color) = match finalized {
            Ok(result) => result,
            Err(error) => {
                if let Some(context) = context.as_deref_mut() {
                    context.taa_history.cancel_output(taa_output, taa_frame);
                } else {
                    fallback_taa_history.cancel_output(taa_output, taa_frame);
                }
                return Err(WindowRenderError::Graph(format!(
                    "surface graph finalization: {error:?}"
                ))
                .into());
            }
        };
        let transformed = gpu
            .display_transform
            .append(&mut graph, runtime.queue(), &OcioConfig::srgb(), color)
            .map_err(|error| WindowRenderError::Graph(format!("display transform: {error:?}")))?;
        gpu.present.append(&mut graph, transformed, image);
        let mut stages = *graph
            .blackboard()
            .get::<crate::frame::FrameGraphStages>()
            .expect("the host frame graph must publish its stage receipt");
        stages.present_source = transformed;
        stages.present_passes = 1;
        stages.assert_contract();
        graph.blackboard_mut().set(stages);
        let mut surface_stages = graph
            .blackboard()
            .get::<crate::frame::SurfaceViewGraphStages>()
            .expect("surface graph publishes its aggregate receipt")
            .clone();
        surface_stages.present_source = transformed;
        surface_stages.present_passes = 1;
        surface_stages.assert_contract();
        graph.blackboard_mut().set(surface_stages.clone());
        let passes = graph.pass_count() as u64;
        let particle_output = particle.and_then(|particle| particle.graph_output_lease(&graph));
        gpu.lifetime.in_flight.fetch_add(1, Ordering::AcqRel);
        let submission_result = match native_frame.as_deref_mut() {
            Some(native_frame) => {
                crate::native_frame::execute_native_graph(native_frame, runtime, graph)
            }
            None => runtime.execute_tracked(graph),
        };
        let submission = match submission_result {
            Ok(submission) => submission,
            Err(error) => {
                gpu.lifetime.in_flight.fetch_sub(1, Ordering::AcqRel);
                if let Some(context) = context.as_deref_mut() {
                    context.taa_history.cancel_output(taa_output, taa_frame);
                } else {
                    fallback_taa_history.cancel_output(taa_output, taa_frame);
                }
                return Err(WindowRenderError::Graph(format!("{error:?}")).into());
            }
        };
        if let Some(context) = context.as_deref_mut() {
            context
                .taa_history
                .mark_output_submitted(taa_output, taa_frame, submission);
        } else {
            fallback_taa_history.mark_output_submitted(taa_output, taa_frame, submission);
        }
        if let Some(output) = particle_output {
            // execute_tracked marks the token only after queue.submit succeeds.
            // Confirm before present (which may fail after successful submit).
            let confirmed = output.confirm_submitted();
            debug_assert!(confirmed);
        }
        // Seal immediately after known submission, before presentation can fail.
        // A pre-submit admission failure leaves frame-wide work available to
        // the next window; a present failure does not replay it.
        if let Some(context) = context.as_deref_mut() {
            seal_surface_view_submission_bookkeeping(runtime, context.targets, stats);
        }
        stats.execution_trace.graph = Some(stages);
        stats.execution_trace.surface_graph = Some(surface_stages.clone());
        stats.frames_submitted += 1;
        stats.passes_declared += passes;
        stats.draws_recorded += draws;
        stats.lighting_gpu_passes_recorded += u64::from(surface_stages.lighting_dispatches);
        stats.trace_gpu_dispatches_recorded += u64::from(surface_stages.trace_dispatches);
        stats.light_cull_passes_recorded += u64::from(surface_stages.light_cull_passes);
        if surface_stages.light_cull_passes != 0 {
            stats.light_cull_area_epsilon = crate::lighting_gpu::LIGHT_CULL_AREA_EPSILON;
        }
        // The counters exist only after this submission, so the copy starts now
        // and the published value is whatever the previous copy produced.
        if let Some((lighting_gpu, _)) = lighting_context {
            lighting_gpu.request_light_cull_overflow_readback(runtime);
            stats.light_cull_overflow_tiles =
                lighting_gpu.poll_light_cull_overflow(runtime.device_generation());
        }
        stats.ember_compute_passes_recorded += u64::from(surface_stages.ember_compute_passes);
        let target = PresentationTarget {
            id: id.0,
            generation: gpu.generation,
        };
        self.bridge.submitted(target, submission, None);
        let lifetime = Arc::clone(&gpu.lifetime);
        let bridge = self.bridge.clone();
        runtime.queue().on_submitted_work_done(Box::new(move || {
            lifetime.completed();
            bridge.retire_unpresented(target, submission);
        }));
        if let Err(error) = lease.present() {
            gpu.needs_reconfigure = error == SurfaceError::Outdated;
            gpu.lost = error == SurfaceError::Lost;
            // Submission already succeeded; only the presentation failed.
            return Err(WindowRenderFailure {
                error: WindowRenderError::Surface(error),
                submission: Some(submission),
            });
        }
        Ok(Some(submission))
    }
}

fn evict_window_target<I: Instance + 'static>(
    gpu: &WindowGpu<I>,
    lighting: Option<&LightingGpuState<I>>,
) -> bool
where
    I::Device: Send + Sync + 'static,
{
    lighting.is_none_or(|lighting| {
        lighting.evict_target(&gpu.target, &gpu.target.device, gpu.device_generation)
    })
}

fn negotiate<I: Instance>(
    surface: &I::Surface,
    request: &WindowRequest<I>,
) -> Result<SurfaceConfig, SurfaceError> {
    let caps = surface.capabilities();
    let format = request
        .options
        .format
        .filter(|format| caps.formats.contains(format))
        .or_else(|| caps.formats.first().copied())
        .ok_or(SurfaceError::Unsupported)?;
    let present_mode = if caps.present_modes.contains(&request.options.present_mode) {
        request.options.present_mode
    } else {
        *caps
            .present_modes
            .first()
            .ok_or(SurfaceError::Unsupported)?
    };
    let alpha_mode = if caps.alpha_modes.contains(&request.options.alpha_mode) {
        request.options.alpha_mode
    } else {
        *caps.alpha_modes.first().ok_or(SurfaceError::Unsupported)?
    };
    Ok(SurfaceConfig {
        format,
        present_mode,
        alpha_mode,
        width: request.viewport.width,
        height: request.viewport.height,
        desired_maximum_frame_latency: request.options.maximum_frame_latency.max(1),
    })
}

/// Unwinding and graph failures release the acquired image exactly once.
struct SurfaceLease<'a, S: Surface> {
    surface: &'a S,
    frame: Option<S::Frame>,
}
impl<S: Surface> SurfaceLease<'_, S> {
    fn present(mut self) -> Result<(), SurfaceError> {
        self.surface
            .present(self.frame.take().expect("owned frame"))
    }
}
impl<S: Surface> Drop for SurfaceLease<'_, S> {
    fn drop(&mut self) {
        if let Some(frame) = self.frame.take() {
            self.surface.discard(frame);
        }
    }
}

/// Narrow plugin hook: initialize the optional window path without changing the
/// existing render schedule, transform upload, or device-recovery driver.
pub(crate) fn install<I>(app: &mut App)
where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    let bridge = app
        .world()
        .get_resource::<PresentationBridge>()
        .cloned()
        .unwrap_or_else(|| {
            let bridge =
                PresentationBridge::new(PresentationHostClock::new(PresentationClockDomain(1)));
            app.insert_resource(bridge.clone());
            bridge
        });
    app.insert_resource(bridge.clone());
    app.init_resource::<WindowRenderRequests<I>>();
    let render = app
        .sub_app_mut(RenderApp)
        .expect("render sub-app installed");
    render.world.init_resource::<WindowRenderRequests<I>>();
    render
        .world
        .insert_resource(WindowRenderTargets::<I>::with_bridge(bridge));
    render.world.init_resource::<WindowRenderQueues>();
    app.add_extract(RenderApp, extract::<I>);
}

fn extract<I: Instance + 'static>(main: &mut World, render: &mut World) {
    render.insert_resource(main.resource::<WindowRenderRequests<I>>().clone());
}

pub(crate) fn shutdown<I>(world: &mut World)
where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    if let Some(mut windows) = world.remove_resource::<WindowRenderTargets<I>>() {
        windows.release(
            world
                .resource::<crate::RenderRuntimeResource<I>>()
                .runtime(),
        );
        world.insert_resource(windows);
    }
}

/// Opt-in connection to App's WinitRunner. Add after PrismRenderPlugin. Other
/// embedded hosts can directly update WindowRenderRequests instead.
#[cfg(feature = "winit")]
pub struct WinitPresentationPlugin<I>(core::marker::PhantomData<fn() -> I>);

#[cfg(feature = "winit")]
impl<I> Default for WinitPresentationPlugin<I> {
    fn default() -> Self {
        Self(core::marker::PhantomData)
    }
}

#[cfg(feature = "winit")]
impl<I> Plugin for WinitPresentationPlugin<I>
where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    fn build(&self, app: &mut App) {
        assert!(
            app.sub_app_mut(RenderApp).is_some(),
            "add PrismRenderPlugin first"
        );
        app.init_resource::<PresentationPacing>();
        app.insert_resource(prism_app::runner::WindowRenderBridge(publish_winit::<I>));
    }
}

#[cfg(feature = "winit")]
fn publish_winit<I>(
    app: &mut App,
    backend: &prism_window_winit::WinitBackend,
    ids: &[WindowId],
    suspended: bool,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    let requests = app.world_mut().resource_mut::<WindowRenderRequests<I>>();
    requests.enabled = true;
    requests.windows.retain(|id, _| ids.contains(id));
    for &id in ids {
        if let Some(window) = backend.window(id) {
            let size = window.inner_size();
            let viewport = RenderViewport::new(size.width, size.height);
            if !requests.contains(id) {
                requests.attach(id, Arc::clone(&window), viewport);
            }
            let visible = !suspended
                && window.is_visible().unwrap_or(true)
                && !window.is_minimized().unwrap_or(false)
                && !backend.realized(id).is_some_and(|state| state.occluded);
            requests.update(id, viewport, visible);
        }
    }
    if suspended {
        if let Some(render) = app.sub_app_mut(RenderApp) {
            shutdown::<I>(&mut render.world);
        }
    }
}

/// Key of the per-view trace that belongs to `camera`.
///
/// The revision in [`crate::lighting_trace_gpu::GiViewKey`] is deliberately not
/// part of the comparison: a window surface is rebuilt from the swapchain every
/// frame while a trace slot is keyed by the camera and the scene radiance
/// revision. Matching the full key would miss every recorder whose revision
/// moved and silently drop that view back to an unlit composite.
fn view_trace_key(
    keys: impl IntoIterator<Item = crate::lighting_trace_gpu::GiViewKey>,
    camera: prism_ecs::prelude::Entity,
) -> Option<crate::lighting_trace_gpu::GiViewKey> {
    keys.into_iter().find(|key| key.camera == Some(camera))
}

#[cfg(test)]
#[path = "../text/unit/presentation_view_trace_key.rs"]
mod view_trace_key_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../text/unit/window_path_evidence.rs"]
mod window_path_evidence_tests;
