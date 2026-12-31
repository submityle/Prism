//! Per-frame observability for the render sub-app.

use std::time::Duration;

use prism_ecs::prelude::{Entity, Resource};
use prism_render_architecture::diagnostics::counters::{
    NativeLatencySample, NativeLatencyStats, NativeLatencyWindow,
};
use prism_render_architecture::diagnostics::{FrameCounters, FrameStats, FrameWindow};

use crate::intent::RenderViewport;

/// Counters the render sub-app publishes about the work it has done.
///
/// This is the render world's honest account of what actually happened: how
/// many frames were recorded and submitted, how many failed, how many passes
/// each frame declared, and the viewport of the most recent one. Tests and
/// diagnostics read it through [`App::get_sub_app`](prism_app::App::get_sub_app).
#[derive(Clone, Debug, PartialEq, Resource)]
pub struct RenderFrameStats {
    /// Frames whose graph compiled, recorded, and submitted successfully.
    pub frames_submitted: u64,
    /// Render attempts rejected during validation, preparation, graph compilation,
    /// recording or submission. Preparation may already have submitted simulation
    /// work; this is not a count of attempts with zero GPU activity.
    pub frames_failed: u64,
    /// Shared-frame admission failure from the latest render attempt.
    pub fabric_frame_error: Option<crate::fabric_frame::NativeFabricFrameAdmissionError>,
    /// Legacy aggregate diagnostic for an entirely absent visibility-view set.
    /// Camera-local admission failures and batch preparation errors are reported
    /// by [`SurfaceViewQueues`](crate::SurfaceViewQueues). `None` does not prove
    /// that every camera was accepted or that any draw/GPU pass was produced.
    pub view_queue_rejection: Option<ViewQueueAdmissionRejection>,
    /// Batch-wide camera queue, target or graph failure from the latest attempt.
    pub surface_view_error: Option<SurfaceViewExecutionError>,
    /// Cameras excluded from individual outputs because their rect does not fit.
    /// A rejected camera does not discard other cameras or explicit queues.
    pub surface_view_output_rejections: Vec<SurfaceViewOutputRejection>,
    /// Active camera targets with no matching configured output this frame.
    pub surface_view_target_rejections: Vec<SurfaceViewTargetRejection>,
    /// Frames skipped because the extracted viewport was empty.
    pub frames_skipped: u64,
    /// The total number of passes declared across every recorded frame.
    pub passes_declared: u64,
    /// The total number of draws the queue stage produced.
    ///
    /// Separate from [`draws_recorded`](Self::draws_recorded) because they answer
    /// different questions: a frame can queue draws and fail before recording
    /// them, and a persistent gap between the two is how that shows up.
    pub draws_queued: u64,
    /// The total number of queued draws recorded across every recorded frame.
    pub draws_recorded: u64,
    /// Number of frames whose unified lighting/GI plan was compiled.
    pub lighting_plan_compiles: u64,
    /// Number of recipes admitted by the most recent plan.
    pub lighting_recipes_selected: u64,
    /// Number of recipes rejected by the most recent plan with a reason.
    pub lighting_recipes_rejected: u64,
    /// Number of recipe execution declarations admitted by the plan.
    pub lighting_executions_planned: u64,
    /// Number of cache invalidation effects observed by the latest plan.
    pub lighting_cache_invalidations: u64,
    /// Number of plan-to-DebugView snapshot synchronizations.
    pub lighting_debug_updates: u64,
    /// Number of selected recipes in the latest DebugView snapshot.
    pub lighting_debug_selected_recipes: u64,
    /// Number of structured rejection explanations in the latest DebugView snapshot.
    pub lighting_debug_rejections: u64,
    /// Frames for which the selected lighting plan recorded a real GPU pass.
    pub lighting_gpu_passes_recorded: u64,
    /// Canonical light-scene conversion failure for the latest attempted frame.
    /// A present value means that frame was rejected before GPU recording.
    pub lighting_input_error: Option<crate::lighting_scene::LightingSceneExtractError>,
    /// Stable-slot table preparation failure for the latest attempted frame.
    pub lighting_upload_error: Option<crate::lighting_gpu::LightingGpuPrepareError>,
    /// Trace compute dispatches recorded into host frame graphs.
    pub trace_gpu_dispatches_recorded: u64,
    /// Forward+ light-cull dispatches recorded into host frame graphs.
    ///
    /// Zero for every frame whose *ranged* light count (punctual plus area) is at
    /// or below one tile's token capacity: those frames run the untouched
    /// composite loops and dispatch nothing extra, so a rising value is exactly
    /// "the cull path engaged".
    pub light_cull_passes_recorded: u64,
    /// Tiles that fell back to the full light loops in the latest culled frame.
    ///
    /// `None` means the reading was not taken. The counter lives on the GPU
    /// (`LightingGpuPass::light_cull_overflow_counter`) and the engine never
    /// waits for it, so this field is filled only by a host that reads the
    /// buffer after the submission completes. The fallback itself is always
    /// correct: an overflowing tile keeps every punctual and every area light.
    pub light_cull_overflow_tiles: Option<u32>,
    /// Illuminance budget an area light must fall below to be culled this frame.
    ///
    /// `0.0` when the frame dispatched no cull pass. Otherwise it is
    /// [`crate::lighting_gpu::LIGHT_CULL_AREA_EPSILON`], repeated here because it
    /// is the only number a reader needs to translate "the area cull ran" into
    /// "no dropped area light could add more than this to a pixel of its tile":
    /// the cull pass drops an area light only when
    /// `luminance(radiance) * measure / d^2` — an upper bound of the composite's
    /// four sub-samples — is below it.
    pub light_cull_area_epsilon: f32,
    /// Taps one pixel may spend on area-light soft shadows.
    ///
    /// [`crate::shadow::composite::SHADOW_AREA_TAP_BUDGET`]: one blocker search
    /// plus one penumbra kernel for every shadowed area light inside the
    /// per-pixel budget. It is the worst case the composite can reach, not a
    /// measurement — the shader has no counter buffer to report per-pixel tap
    /// counts — and it is the number that says what a wide penumbra costs.
    pub area_shadow_tap_budget_per_pixel: u32,
    /// Largest penumbra kernel the area shadow path may request, in texels.
    ///
    /// [`crate::shadow::composite::SHADOW_AREA_MAX_PCF_TEXELS`], further capped
    /// inside the shader at half the live atlas resolution. A receiver whose
    /// geometry-derived penumbra exceeds it renders a narrower shadow than its
    /// light casts; the CPU mirror counts those clamps
    /// (`PenumbraKernel::clamped`) because the GPU path has nowhere to.
    pub area_shadow_penumbra_clamp_texels: f32,
    /// Taps one pixel may spend on spot-light shadow maps.
    ///
    /// [`crate::shadow::composite::SHADOW_SPOT_TAP_BUDGET`]: a 3x3 PCF for every
    /// spot layer a pixel reaches. Unlike the area path, a spot light has no
    /// per-pixel budget — it is shadowed exactly when it owns a layer — so the
    /// worst case is every spot slot at once, which is what this reports.
    pub spot_shadow_tap_budget_per_pixel: u32,
    /// Ember graph inputs successfully uploaded during preparation.
    pub ember_graphs_updated: u64,
    /// Ember updates that kept an older valid graph resident.
    pub ember_graphs_preserved: u64,
    /// Ember graph inputs that failed before any valid graph existed.
    pub ember_initial_failures: u64,
    /// Ember preparation error category from the latest attempted frame.
    pub ember_prepare_error: Option<crate::particle::EmberPrepareErrorKind>,
    /// Ember preparation outcome from the latest attempted frame.
    pub ember_prepare_outcome: crate::particle::EmberPrepareOutcome,
    /// Compute passes recorded for Ember graphs.
    pub ember_compute_passes_recorded: u64,
    /// Rolling CPU render-frame samples. GPU fields remain absent until the
    /// backend supplies timestamp and residency measurements.
    pub frame_window: FrameWindow,
    /// Most recent CPU render-frame duration in milliseconds.
    pub latest_cpu_frame_ms: Option<f32>,
    /// Bounded CPU-observed native submission/completion latency samples.
    ///
    /// This contains no GPU timestamp data: GPU execution time remains
    /// unavailable until the RHI supplies timestamp-query results.
    pub native_latency_window: NativeLatencyWindow,
    /// Cumulative command-buffer passes submitted to a real GPU backend.
    /// `None` is explicit: the active backend cannot execute GPU work.
    pub gpu_passes_submitted: Option<u64>,
    /// Cumulative logical dependency waits admitted by submitted graphs.
    pub logical_queue_waits: u64,
    /// Largest transient graph heap planned by a submitted graph.
    /// This is not a driver-reported residency measurement.
    pub peak_graph_resource_bytes: u64,
    /// CPU record time for the latest graph submission.
    pub latest_record_cpu_ms: Option<f32>,
    /// CPU queue submission time for the latest graph submission.
    pub latest_submit_cpu_ms: Option<f32>,
    /// CPU time spent waiting for the frame pacer before the latest submission.
    pub latest_queue_wait_cpu_ms: Option<f32>,
    /// Latest submitted-pass throughput measured over CPU record plus submit.
    pub latest_pass_throughput_per_sec: Option<f32>,
    /// Latest planned-resource throughput measured over CPU record plus submit.
    pub latest_resource_throughput_bytes_per_sec: Option<f32>,
    /// GPU timestamp duration, unavailable until the RHI supplies timestamps.
    pub latest_gpu_time_ms: Option<f32>,
    /// GPU residency, unavailable until the backend supplies residency data.
    pub gpu_resident_bytes: Option<u64>,
    runtime_submitted_graphs: u64,
    /// The viewport of the most recently recorded frame, empty or not.
    pub last_viewport: RenderViewport,
    /// The receipt for the most recently attempted frame graph execution.
    pub(crate) execution_trace: crate::systems::FrameExecutionTrace,
}

/// A failure that prevents safely consuming this frame's camera bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceViewExecutionError {
    /// Queue preflight failed; no camera bindings from this batch may execute.
    QueuePreparation(crate::SurfaceViewQueueError),
    /// Camera bindings were not published for this extraction/device generation.
    StaleQueues,
    /// Allocation or retirement could not complete safely.
    Target(crate::surface_view_targets::SurfaceViewTargetError),
    /// Target/lighting declarations failed the graph's admission contract.
    GraphAdmission,
    /// Two or more camera views were routed into one registered texture
    /// output. A lit texture output is one composite surface: its lighting
    /// pass takes a single camera position and camera buffer, so the frame is
    /// rejected at admission instead of compositing from an undefined view.
    MultiCameraTextureOutput {
        /// Number of camera views routed into the texture this frame.
        cameras: u32,
        /// Registered texture route id the views collide on.
        texture: u64,
    },
    /// The canonical material and execution-table snapshots are not available
    /// for this frame; a simplified non-material composite must not be used.
    MaterialSnapshotUnavailable,
}

/// One camera whose output-space viewport is outside a selected output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceViewOutputRejection {
    /// Full camera identity, not an index-only match.
    pub camera: Entity,
    /// Output on which this camera could not be rendered.
    pub output: crate::surface_view_targets::SurfaceViewOutput,
    /// Camera rectangle `[x, y, width, height]`.
    pub viewport: [u32; 4],
    /// Available physical output size.
    pub output_viewport: RenderViewport,
}

/// Camera whose stable target could not be resolved to a configured output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceViewTargetRejection {
    /// Full camera identity, including generation.
    pub camera: Entity,
    /// Requested engine-neutral destination.
    pub target: prism_camera::RenderTarget,
}

/// Legacy aggregate diagnostic retained for visibility producers with no views.
///
/// Multiple cameras are supported. Inspect [`SurfaceViewQueues`](crate::SurfaceViewQueues)
/// for camera-local rejections and whole-batch preparation failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewQueueAdmissionRejection {
    /// No camera produced a validated visibility snapshot, including empty work.
    MissingVisibilityView,
}

impl Default for RenderFrameStats {
    fn default() -> Self {
        Self {
            frames_submitted: 0,
            frames_failed: 0,
            fabric_frame_error: None,
            view_queue_rejection: None,
            surface_view_error: None,
            surface_view_output_rejections: Vec::new(),
            surface_view_target_rejections: Vec::new(),
            frames_skipped: 0,
            passes_declared: 0,
            draws_queued: 0,
            draws_recorded: 0,
            lighting_plan_compiles: 0,
            lighting_recipes_selected: 0,
            lighting_recipes_rejected: 0,
            lighting_executions_planned: 0,
            lighting_cache_invalidations: 0,
            lighting_debug_updates: 0,
            lighting_debug_selected_recipes: 0,
            lighting_debug_rejections: 0,
            lighting_gpu_passes_recorded: 0,
            lighting_input_error: None,
            lighting_upload_error: None,
            trace_gpu_dispatches_recorded: 0,
            light_cull_passes_recorded: 0,
            light_cull_overflow_tiles: None,
            light_cull_area_epsilon: 0.0,
            area_shadow_tap_budget_per_pixel: crate::shadow::composite::SHADOW_AREA_TAP_BUDGET,
            area_shadow_penumbra_clamp_texels: crate::shadow::composite::SHADOW_AREA_MAX_PCF_TEXELS,
            spot_shadow_tap_budget_per_pixel: crate::shadow::composite::SHADOW_SPOT_TAP_BUDGET as u32,
            ember_graphs_updated: 0,
            ember_graphs_preserved: 0,
            ember_initial_failures: 0,
            ember_prepare_error: None,
            ember_prepare_outcome: crate::particle::EmberPrepareOutcome::default(),
            ember_compute_passes_recorded: 0,
            frame_window: FrameWindow::new(240),
            latest_cpu_frame_ms: None,
            native_latency_window: NativeLatencyWindow::default(),
            gpu_passes_submitted: None,
            logical_queue_waits: 0,
            peak_graph_resource_bytes: 0,
            latest_record_cpu_ms: None,
            latest_submit_cpu_ms: None,
            latest_queue_wait_cpu_ms: None,
            latest_pass_throughput_per_sec: None,
            latest_resource_throughput_bytes_per_sec: None,
            latest_gpu_time_ms: None,
            gpu_resident_bytes: None,
            runtime_submitted_graphs: 0,
            last_viewport: RenderViewport::default(),
            execution_trace: crate::systems::FrameExecutionTrace::default(),
        }
    }
}

impl RenderFrameStats {
    /// Records the render schedule's measured CPU duration.
    ///
    /// `drive_render_schedule` calls this after the production native render
    /// schedule returns. Keep the same measurement in the native latency
    /// window so its P50/P95/P99 values are derived from real frame records,
    /// not a caller-supplied synthetic series.
    pub fn record_cpu_frame(&mut self, frame_index: u64, elapsed: Duration) {
        let milliseconds = (elapsed.as_secs_f64() * 1_000.0) as f32;
        if milliseconds.is_finite() {
            self.latest_cpu_frame_ms = Some(milliseconds);
            self.frame_window
                .push(FrameCounters::new(frame_index, milliseconds, None, None));
            self.native_latency_window.push(NativeLatencySample::new(
                frame_index,
                Some(elapsed),
                None,
                None,
                None,
            ));
        }
    }

    /// Returns the rolling render-frame statistics.
    #[must_use]
    pub fn frame_stats(&self) -> FrameStats {
        self.frame_window.stats()
    }

    /// Records CPU-observed latency for one native render attempt.
    ///
    /// The wall, record, and submit intervals are independent optional
    /// measurements so unavailable values remain absent. `cpu_completion` is
    /// the CPU-observed submission-to-completion interval, never a claim about
    /// GPU execution time.
    pub fn record_native_latency(
        &mut self,
        frame_index: u64,
        cpu_wall: Option<Duration>,
        cpu_record: Option<Duration>,
        cpu_submit: Option<Duration>,
        cpu_completion: Option<Duration>,
    ) {
        self.native_latency_window.push(NativeLatencySample::new(
            frame_index,
            cpu_wall,
            cpu_record,
            cpu_submit,
            cpu_completion,
        ));
    }

    /// Adds a completion measurement to the newest retained sample for a
    /// frame. Returns `false` if the submission sample has already rolled out
    /// of the bounded window.
    pub fn record_native_completion(&mut self, frame_index: u64, cpu_completion: Duration) -> bool {
        self.native_latency_window
            .record_completion(frame_index, cpu_completion)
    }

    /// Returns nearest-rank P50/P95/P99 CPU latency evidence for native work.
    #[must_use]
    pub fn native_latency_stats(&self) -> NativeLatencyStats {
        self.native_latency_window.stats()
    }

    /// Copies runtime submission telemetry into the app-owned frame stats.
    pub(crate) fn record_runtime_telemetry(
        &mut self,
        telemetry: prism_render_runtime::ExecutionTelemetry,
    ) {
        let submitted_graph = telemetry.submitted_graphs > self.runtime_submitted_graphs;
        self.runtime_submitted_graphs = telemetry.submitted_graphs;
        self.gpu_passes_submitted = telemetry.gpu_passes_submitted;
        self.logical_queue_waits = telemetry.logical_queue_waits;
        self.peak_graph_resource_bytes = telemetry.peak_graph_resource_bytes;
        self.latest_record_cpu_ms = telemetry.latest_record_cpu_ms;
        self.latest_submit_cpu_ms = telemetry.latest_submit_cpu_ms;
        self.latest_queue_wait_cpu_ms = telemetry.latest_queue_wait_cpu_ms;
        self.latest_pass_throughput_per_sec = telemetry.latest_pass_throughput_per_sec;
        self.latest_resource_throughput_bytes_per_sec =
            telemetry.latest_resource_throughput_bytes_per_sec;
        self.latest_gpu_time_ms = telemetry.latest_gpu_time_ms;
        self.gpu_resident_bytes = telemetry.gpu_resident_bytes;
        if submitted_graph {
            self.native_latency_window.record_latest_cpu_phases(
                duration_from_millis(telemetry.latest_record_cpu_ms),
                duration_from_millis(telemetry.latest_submit_cpu_ms),
            );
        }
    }

    /// Total frames the render schedule has run (submitted + failed + skipped).
    #[must_use]
    pub const fn frames_recorded(&self) -> u64 {
        self.frames_submitted + self.frames_failed + self.frames_skipped
    }
}

fn duration_from_millis(milliseconds: Option<f32>) -> Option<Duration> {
    milliseconds
        .filter(|value| value.is_finite() && *value >= 0.0)
        .map(|value| Duration::from_secs_f64(f64::from(value) / 1_000.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_render_sample_is_recorded_without_fabricating_gpu_values() {
        let mut stats = RenderFrameStats::default();
        stats.record_cpu_frame(7, Duration::from_millis(12));

        assert_eq!(stats.latest_cpu_frame_ms, Some(12.0));
        let frame_stats = stats.frame_stats();
        assert_eq!(frame_stats.sample_count, 1);
        assert_eq!(frame_stats.cpu_frame_ms.sample_count, 1);
        assert_eq!(frame_stats.gpu_frame_ms.sample_count, 0);
        assert_eq!(frame_stats.gpu_memory_bytes.sample_count, 0);
        assert_eq!(
            stats
                .frame_window
                .iter()
                .next()
                .map(|sample| sample.frame_index),
            Some(7)
        );
        assert_eq!(stats.gpu_passes_submitted, None);
        assert_eq!(stats.latest_gpu_time_ms, None);
        assert_eq!(stats.gpu_resident_bytes, None);
    }

    #[test]
    fn runtime_telemetry_preserves_unavailable_gpu_fields() {
        let mut stats = RenderFrameStats::default();
        stats.record_runtime_telemetry(prism_render_runtime::ExecutionTelemetry {
            submitted_graphs: 1,
            gpu_passes_submitted: None,
            logical_queue_waits: 3,
            peak_graph_resource_bytes: 8192,
            latest_record_cpu_ms: Some(1.0),
            latest_submit_cpu_ms: Some(0.5),
            latest_queue_wait_cpu_ms: None,
            latest_pass_throughput_per_sec: Some(200.0),
            latest_resource_throughput_bytes_per_sec: Some(1_638_400.0),
            latest_gpu_time_ms: None,
            gpu_resident_bytes: None,
        });

        assert_eq!(stats.logical_queue_waits, 3);
        assert_eq!(stats.peak_graph_resource_bytes, 8192);
        assert_eq!(stats.gpu_passes_submitted, None);
        assert_eq!(stats.latest_gpu_time_ms, None);
        assert_eq!(stats.gpu_resident_bytes, None);
    }

    #[test]
    fn runtime_cpu_phases_are_not_reused_for_a_frame_without_new_submission() {
        let mut stats = RenderFrameStats::default();
        stats.record_cpu_frame(1, Duration::from_millis(4));
        stats.record_runtime_telemetry(prism_render_runtime::ExecutionTelemetry {
            submitted_graphs: 1,
            gpu_passes_submitted: None,
            logical_queue_waits: 0,
            peak_graph_resource_bytes: 0,
            latest_record_cpu_ms: Some(2.0),
            latest_submit_cpu_ms: Some(1.0),
            latest_queue_wait_cpu_ms: None,
            latest_pass_throughput_per_sec: None,
            latest_resource_throughput_bytes_per_sec: None,
            latest_gpu_time_ms: None,
            gpu_resident_bytes: None,
        });
        stats.record_cpu_frame(2, Duration::from_millis(5));
        stats.record_runtime_telemetry(prism_render_runtime::ExecutionTelemetry {
            submitted_graphs: 1,
            gpu_passes_submitted: None,
            logical_queue_waits: 0,
            peak_graph_resource_bytes: 0,
            latest_record_cpu_ms: Some(99.0),
            latest_submit_cpu_ms: Some(99.0),
            latest_queue_wait_cpu_ms: None,
            latest_pass_throughput_per_sec: None,
            latest_resource_throughput_bytes_per_sec: None,
            latest_gpu_time_ms: None,
            gpu_resident_bytes: None,
        });

        let latency = stats.native_latency_stats();
        assert_eq!(latency.cpu_record.sample_count, 1);
        assert_eq!(latency.cpu_record.p50, Duration::from_millis(2));
        assert_eq!(latency.cpu_submit.sample_count, 1);
        assert_eq!(latency.cpu_submit.p50, Duration::from_millis(1));
    }

    #[test]
    fn native_latency_records_cpu_percentiles_without_claiming_gpu_time() {
        let mut stats = RenderFrameStats::default();
        for milliseconds in 1..=100u64 {
            let latency = Duration::from_millis(milliseconds);
            stats.record_native_latency(
                milliseconds,
                Some(latency),
                Some(latency),
                Some(latency),
                Some(latency),
            );
        }

        let latency = stats.native_latency_stats();
        assert_eq!(latency.cpu_wall.p50, Duration::from_millis(50));
        assert_eq!(latency.cpu_wall.p95, Duration::from_millis(95));
        assert_eq!(latency.cpu_wall.p99, Duration::from_millis(99));
        assert_eq!(latency.cpu_completion.sample_count, 100);
        assert_eq!(stats.latest_gpu_time_ms, None);
        assert_eq!(stats.gpu_resident_bytes, None);
    }

    #[test]
    fn native_completion_updates_only_the_matching_retained_submission() {
        let mut stats = RenderFrameStats::default();
        stats.record_native_latency(
            23,
            Some(Duration::from_millis(4)),
            Some(Duration::from_millis(1)),
            Some(Duration::from_millis(1)),
            None,
        );

        assert!(stats.record_native_completion(23, Duration::from_millis(6)));
        assert!(!stats.record_native_completion(24, Duration::from_millis(6)));
        assert_eq!(
            stats.native_latency_stats().cpu_completion.p95,
            Duration::from_millis(6)
        );
    }
}
